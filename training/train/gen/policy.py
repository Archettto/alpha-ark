"""The generator as a policy for stage 2: decoding with the evaluator's extra legality (online.Batch xmask / prio),
recording the actions, and the teacher-forced replay of recorded sequences with gradients (log-probabilities, exact
per-step KL to a reference model, per-step entropy).

A step picks a piece i among the selectable ones (not placed, at least one legal (tile, facing); constrained summon
owners first) and then (tile, facing) among its legal ones: log π = log p(i) + log p(tile, dir | i). The per-step KL and
entropy are those of the joint step distribution: KL = KL(p_i ‖ q_i) + Σ_i p_i KL(p(·|i) ‖ q(·|i)), same for H.

The summon phase (2026-12-18; a batch with bt['late'], online.feats): a summon slot is selectable only once no operator is, and
its step has one more action — index NT·4 = stay in the 整备区 (the only one when no tile is legal for it): log p(td | i) =
log σ(g_i) + log p(tile, dir | i) for a tile, log σ(−g_i) for staying (g: model.forward's gate). The second distribution is
returned one column wider (NT·4 + 1), so the sampling, the entropy, the KL and the replay below are the same code; a slot that
stayed has cur_t = −2.
"""
import os

import torch
import torch.nn.functional as F

from model import geometry, masked_logsoftmax

NEG = -1e9


def gate_greedy(model):
    """the greedy choice of the summon phase, as engine/src/gen.rs summon_gate_greedy: True = field or stay first, then the best tile
    (a generator on the real ways, cfg.routes 2); False = the joint argmax, which sets the whole "stay" probability against one tile's
    share of "field" (an older one). SH_SUMMON_GREEDY=gate | joint overrides both"""
    v = os.environ.get('SH_SUMMON_GREEDY') or ''
    if v not in ('', 'gate', 'joint'): raise ValueError(f'SH_SUMMON_GREEDY={v}: gate or joint')
    return v == 'gate' if v else model.cfg.get('routes', 1) == 2


def greedy_ok(bt, lpl, sel, legal, gate):
    """the entries [B,P,NT·4(+1)] a greedy step may take; gate: in the summon phase σ(g) ≥ 0.5 fields, then the best tile"""
    ok = legal & sel[:, :, None]
    if gate and 'late' in bt:
        tiles = legal[:, :, :-1].any(2); field = tiles & (lpl[:, :, -1] <= -0.6931471)
        ok = ok & torch.cat([(field | ~bt['late'])[:, :, None].expand(-1, -1, legal.shape[2] - 1), (~field)[:, :, None]], 2)
    return ok


def step_dists(model, bt, cur_t, cur_d, geo, xmask, prio):
    """→ lpp [B,P] (log p(i), selectable only), lpl [B,P,NT*4] (log p(td|i)), sel [B,P], legal [B,P,NT*4], remaining [B,P]"""
    late = bt.get('late')
    if late is not None: return _step_dists_sm(model, bt, cur_t, cur_d, geo, xmask, prio, late)
    plog, llog, legal, remaining = model(bt, cur_t, cur_d, geo)
    B, P, NT, _ = llog.shape
    legal = (legal & xmask).reshape(B, P, NT * 4)
    sel = remaining & legal.any(2)
    pr = sel & prio
    sel = torch.where(pr.any(1, keepdim=True), pr, sel)
    lpp = masked_logsoftmax(plog.float(), sel, 1)
    lpl = masked_logsoftmax(llog.float().reshape(B, P, NT * 4), legal | ~sel[:, :, None], 2)
    return lpp, lpl, sel, legal, remaining


def _step_dists_sm(model, bt, cur_t, cur_d, geo, xmask, prio, late):
    """step_dists with the summon phase: lpl / legal are [B,P,NT*4+1] (the last column: the summon stays in the 整备区)"""
    plog, llog, legal, remaining, glog = model(bt, cur_t, cur_d, geo, ret_gate=True)
    B, P, NT, _ = llog.shape
    legal = (legal & xmask).reshape(B, P, NT * 4)
    has = legal.any(2)
    sel = remaining & (has | late)                       # a summon with no legal tile is still decided (it stays)
    pr = sel & prio
    sel = torch.where(pr.any(1, keepdim=True), pr, sel)
    ops = sel & ~late
    sel = torch.where(ops.any(1, keepdim=True), ops, sel)   # the operators first
    lpp = masked_logsoftmax(plog.float(), sel, 1)
    lpl = masked_logsoftmax(llog.float().reshape(B, P, NT * 4), legal | ~sel[:, :, None], 2)
    g = glog.float()
    zero = torch.zeros_like(g); neg = torch.full_like(g, NEG)
    lgf = torch.where(late, torch.where(has, F.logsigmoid(g), neg), zero)
    lgs = torch.where(late, torch.where(has, F.logsigmoid(-g), zero), neg)
    lplx = torch.cat([lpl + lgf[..., None], lgs[..., None]], 2)
    legalx = torch.cat([legal, (late & remaining)[..., None]], 2)
    return lpp, lplx, sel, legalx, remaining


def td_place(td, NT):
    """a step's second action → (deploy-tile index, facing); the stay action NT*4 → (−2, 0)"""
    stay = td >= NT * 4
    return torch.where(stay, torch.full_like(td, -2), td // 4), torch.where(stay, torch.zeros_like(td), td % 4)


def joint_entropy(lpp, lpl, sel, legal):
    pp = lpp.exp() * sel
    hl = -(lpl.exp() * lpl).masked_fill(~legal, 0).sum(2)
    return -(pp * lpp.masked_fill(~sel, 0)).sum(1) + (pp * hl).sum(1)


def joint_kl(lpp, lpl, qpp, qpl, sel, legal):
    pp = lpp.exp() * sel
    kp = (pp * (lpp - qpp).masked_fill(~sel, 0)).sum(1)
    kl = (lpl.exp() * (lpl - qpl)).masked_fill(~legal, 0).sum(2)
    return kp + (pp * kl).sum(1)


@torch.no_grad()
def decode(model, B_, tb, mode='sample', temp=1.0, gen=None, amp=None):
    """B_: online.Batch. → cur_t, cur_d [B,T], logp [B] (temperature 1), act_i / act_td / lp_step [B,S], ent [B] (sum of
    per-step entropies), ok [B] (every operator placed)"""
    bt = B_.bt
    model.eval(); gate = gate_greedy(model)
    geo = geometry(tb, bt['frg'], bt['tiles'], bt['route'])
    cur_t, cur_d = B_.init_cur()
    B, P = bt['fsl'].shape
    NT = bt['tiles'].shape[1]
    dev = cur_t.device
    ar = torch.arange(B, device=dev)
    act_i = torch.full((B, P), -1, dtype=torch.long, device=dev); act_td = torch.full((B, P), -1, dtype=torch.long, device=dev)
    lps = torch.zeros(B, P, device=dev); ent = torch.zeros(B, device=dev)
    amp = amp or (lambda: torch.autocast(device_type='cpu', enabled=False))
    for k in range(P):
        with amp(): lpp, lpl, sel, legal, remaining = step_dists(model, bt, cur_t, cur_d, geo, B_.xmask, B_.prio)
        act = sel.any(1)
        if not act.any(): break
        NT4 = lpl.shape[2]
        if mode == 'greedy':
            joint = (lpp[:, :, None] + lpl).masked_fill(~greedy_ok(bt, lpl, sel, legal, gate), NEG).reshape(B, -1)
            a = joint.argmax(1); i = a // NT4; td = a % NT4
        else:
            pi = torch.softmax(lpp / temp, 1) if temp != 1.0 else lpp.exp()
            pi = torch.where(act[:, None], pi, torch.ones_like(pi) / P)
            i = torch.multinomial(pi, 1, generator=gen).squeeze(1)
            ll = lpl[ar, i].masked_fill(~legal[ar, i], NEG)
            pt = torch.softmax(ll / temp, 1)
            pt = torch.where(act[:, None], pt, torch.ones_like(pt) / NT4)
            td = torch.multinomial(pt, 1, generator=gen).squeeze(1)
        lp = lpp[ar, i] + lpl[ar, i, td]
        ent += torch.where(act, joint_entropy(lpp, lpl, sel, legal), torch.zeros_like(lp))
        lps[:, k] = torch.where(act, lp, torch.zeros_like(lp))
        act_i[:, k] = torch.where(act, i, torch.full_like(i, -1)); act_td[:, k] = torch.where(act, td, torch.full_like(td, -1))
        slot = torch.where(act, bt['fsl'][ar, i], torch.zeros_like(i))
        nt, nd = td_place(td, NT)
        cur_t[ar, slot] = torch.where(act, nt, cur_t[ar, slot]); cur_d[ar, slot] = torch.where(act, nd, cur_d[ar, slot])
    fpos = torch.gather(torch.cat([cur_t, torch.full((B, 1), -1, dtype=cur_t.dtype, device=dev)], 1), 1, bt['fsl'])
    ok = ((fpos >= 0) | ~bt['fval']).all(1) if 'late' not in bt else ((fpos >= 0) | ~bt['fval'] | (bt['late'] & (fpos == -2))).all(1)
    return cur_t, cur_d, lps.sum(1), act_i, act_td, lps, ent, ok


def replay(model, ref, B_, tb, act_i, act_td, lp_old, adv, beta=0.05, ent_coef=0.0, clip=0.2, rows=384, n_seq=None, amp=None, bc=None):
    """Teacher-forced replay of recorded sequences (one per batch row of B_) with gradients; accumulates the gradient of
      Σ over sequences of  Σ_steps [ −min(r·A, clip(r)·A) + β·KL(π ‖ π_ref) − ent_coef·H − bc·log π ]  / n_seq
    (r = π / π_old per step; bc: an optional per-sequence weight [B], the imitation of a group's best layout by real battles,
    unclipped). Rows (sequence, step) are processed in chunks of `rows`. → dict of batch means"""
    bt = B_.bt
    B, P = act_i.shape
    dev = act_i.device
    n_seq = n_seq or B
    T = bt['tok_t'].shape[1]; NT = bt['tiles'].shape[1]
    init_t, init_d = B_.init_cur()
    # final placement and the step at which each slot was placed
    fin_t, fin_d = init_t.clone(), init_d.clone()
    step_of = torch.full((B, T + 1), 10 ** 6, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    for k in range(P):
        a = act_i[:, k] >= 0
        if not a.any(): continue
        slot = bt['fsl'][ar[a], act_i[a, k]]
        nt, nd = td_place(act_td[a, k], NT)
        fin_t[ar[a], slot] = nt; fin_d[ar[a], slot] = nd; step_of[ar[a], slot] = k
    step_of = step_of[:, :T]
    rn, rk = torch.nonzero(act_i >= 0, as_tuple=True)
    out = dict(pg=0.0, kl=0.0, ent=0.0, bc=0.0, ratio_dev=0.0, clipfrac=0.0, n_rows=int(len(rn)))
    amp = amp or (lambda: torch.autocast(device_type='cpu', enabled=False))
    model.eval(); ref.eval()   # no dropout: the replayed log-probabilities equal the sampled ones (ratio 1 on-policy)
    for a in range(0, len(rn), rows):
        n = rn[a:a + rows]; k = rk[a:a + rows]
        sub = {key: v[n] for key, v in bt.items()}
        cur_t = torch.where(step_of[n] < k[:, None], fin_t[n], init_t[n]); cur_d = torch.where(step_of[n] < k[:, None], fin_d[n], init_d[n])
        with torch.no_grad(): geo = geometry(tb, sub['frg'], sub['tiles'], sub['route'])
        xm, pr = B_.xmask[n], B_.prio[n]
        with amp(): lpp, lpl, sel, legal, _ = step_dists(model, sub, cur_t, cur_d, geo, xm, pr)
        with torch.no_grad():
            with amp(): qpp, qpl, _, _, _ = step_dists(ref, sub, cur_t, cur_d, geo, xm, pr)
        j = torch.arange(len(n), device=dev)
        i = act_i[n, k]; td = act_td[n, k]
        lp = lpp[j, i] + lpl[j, i, td]
        ratio = torch.exp(lp - lp_old[n, k])
        A = adv[n]
        pg = -torch.minimum(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A)
        kl = joint_kl(lpp, lpl, qpp, qpl, sel, legal)
        ent = joint_entropy(lpp, lpl, sel, legal)
        loss = pg.sum() + beta * kl.sum() - ent_coef * ent.sum()
        if bc is not None:
            w = bc[n]
            bcl = -(w * lp.float()).sum()
            loss = loss + bcl
        (loss / n_seq).backward()
        with torch.no_grad():
            out['pg'] += pg.sum().item() / n_seq; out['kl'] += kl.sum().item() / n_seq; out['ent'] += ent.sum().item() / n_seq
            if bc is not None: out['bc'] += bcl.item() / n_seq
            out['ratio_dev'] += (ratio - 1).abs().sum().item(); out['clipfrac'] += ((ratio - 1).abs() > clip).float().sum().item()
    out['ratio_dev'] /= max(1, len(rn)); out['clipfrac'] /= max(1, len(rn))
    return out
