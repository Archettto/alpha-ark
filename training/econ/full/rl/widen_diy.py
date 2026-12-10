"""Widen a full-control policy for 选择自编 (ECON_DIY=1, 2026-12-02; ../diy.mjs), so PPO can warm-start from a net trained
without it. What changes (every existing input reads the same weights, so the widened net scores every non-DIY candidate
and every observation exactly as before — the 62 new columns are 0 outside ECON_DIY):
  embT     a 13th row (cands.T.DIY = 12) = a copy of the BUY row (bringing an operator is a purchase for the whole match)
  s0       62 zero columns appended after the ban block (diy.mjs DIY_OBS: the bring step, what was brought, its stock)
  embC     the 自选 slot rows (chess_char_{5,6}_diyN_{a,b}: their pieces never appeared in training, so the rows are still
           the random init) = the mean of the trained rows of the same tier and elite flag, as remap_version.py fills a
           new operator
  embY     the buckets no 机变 card ever used (they are only read by the 选择自编 candidates and the 自选 pieces now, Y =
           cands.diyHashY(charId:skill)) = row 0, the "no Y" row every other candidate reads; buckets the cards use stay
           (`--cards <rollout dirs>`: where to look for the cards' buckets, default every econ/runs/* rollout)
  fit      (`--stop-p p`, default 0.5; 0 = off) the two rows only the 选择自编 step reads — the DIY type row (above: its
           start) and the STOP candidate's own Y bucket (cands.Y_DIY_STOP; start: row 0) — are fitted so the widened policy
           starts at P(STOP) ≈ p and near-uniform over the offered (operator, skill) candidates. Copied rows alone give
           out-of-distribution logits (round 0, DIY features read through BUY weights): the best operator ~25–40 logits
           above STOP, so the policy always brings 2 + 2, nearly the same operators every game. Fit: Adam on the
           cross-entropy to that target over the bring steps of a calibration rollout (ECON_DIY=1, `--calib-games` games,
           seeds from 9,100,000, played with the unfitted widened net; `--calib-dir` reuses one).
The input must have the ban block (nets from full4 on) and 12 types; it may be widened for ECON_MORPHFEAT already (widen_morph.py,
either order: the calibration rollout then runs with ECON_MORPHFEAT=1). Run with the ECON_VERSION (and SP_REPO) of the net.
python widen_diy.py <in.pt | in export prefix> <out prefix> [--stop-p 0.5] [--calib-games 64] [--calib-dir d] [--jobs 6] [--cards dir ...]
  → <out>.pt + export <out> (+ .json)   (an export input has no CS / IS buffers: the current vocab's are used)"""
import sys, os, glob, json, subprocess, tempfile, shutil
import numpy as np, torch
import torch.nn.functional as F
from full_net import Net, n_types, n_dyn, export, vocab, ECON, FULL, load, batch, to_device, seg_logsoftmax

DIY_OBS = 62                     # ../diy.mjs DIY_OBS
T_BUY, T_CARD, T_DIY = 1, 10, 12
Y_STOP = 5                       # ../cands.mjs Y_DIY_STOP
NAMES = {'s0.w': 's0.weight', 's0.b': 's0.bias', 's1.w': 's1.weight', 's1.b': 's1.bias', 'v.w': 'v.weight', 'v.b': 'v.bias',
         'c1s.w': 'c1s.weight', 'c1.b': 'c1s.bias', 'c1x.w': 'c1x.weight', 'c2.w': 'c2.weight', 'c2.b': 'c2.bias', 'c3.w': 'c3.weight', 'c3.b': 'c3.bias',
         'embT': 'embT.weight', 'embC': 'embC.weight', 'embI': 'embI.weight', 'embY': 'embY.weight'}


def load_any(path, V):
    if path.endswith('.pt'):
        ck = torch.load(path, map_location='cpu')
        return {k: v.clone() for k, v in ck['state'].items()}, ck['D']
    spec = json.load(open(path + '.json')); f = np.fromfile(path, np.float32); off = 0; st = {}
    for name, shape in spec['tensors']:
        n = int(np.prod(shape)); st[NAMES[name]] = torch.from_numpy(f[off:off + n].reshape(shape).copy()); off += n
    assert off == len(f), (off, len(f))
    cs = torch.tensor(V['chessStatic'], dtype=torch.float32); is_ = torch.tensor(V['itemStatic'], dtype=torch.float32)
    st['CS'] = torch.cat([torch.zeros(1, cs.shape[1]), cs]); st['IS'] = torch.cat([torch.zeros(1, is_.shape[1]), is_])
    return st, st['s0.weight'].shape[1]


def card_buckets(dirs):
    """the Y buckets 机变 card candidates used in these rollouts (ct == CARD)"""
    used, games = set(), 0
    for d in dirs:
        try:
            ct = np.fromfile(os.path.join(d, 'ct.u8'), np.uint8); cy = np.fromfile(os.path.join(d, 'cY.u8'), np.uint8)
            if len(ct) != len(cy) or not len(ct): continue
            used |= set(np.unique(cy[ct == T_CARD]).tolist()); games += len(json.load(open(os.path.join(d, 'games.json')))['games'])
        except (OSError, ValueError, KeyError): continue
    return used, games


def calibrate(st, D1, nT, V, roll, target, iters=400):
    """fit the two rows only the 选择自编 step reads — embT[DIY] (every bring / STOP candidate) and embY[Y_STOP] (STOP) — so
    that on the rollout's bring steps the policy is close to P(STOP) = target and uniform over the offered (operator,
    skill) candidates: Adam on the cross-entropy to that distribution (the trunk and every other weight frozen)"""
    meta, d = load(roll)
    first = d['ct'][d['off']]; steps = np.where((d['kc'] > 1) & (first == T_DIY))[0]
    assert len(steps), f'{roll}: no 选择自编 steps (ECON_DIY=1 rollout?)'
    net = Net(D1, V, nT=nT, dyn=n_dyn(st)); net.load_state_dict(st)
    for q in net.parameters(): q.requires_grad_(False)
    T = to_device(d, 'cpu'); s_, seg, ci, _ = batch(d, steps, 'cpu', T); n = len(steps)
    stop = (T['ct'][ci] == T_DIY) & (T['cY'][ci] == Y_STOP)
    assert int(stop.sum()) == n, (int(stop.sum()), n)
    kc = torch.as_tensor(d['kc'][steps]); tgt = torch.where(stop, torch.tensor(target), ((1 - target) / (kc - 1).float())[seg])
    with torch.no_grad(): hs = net.c1s(net.state(T['obs'][s_].float()))[seg]   # the frozen trunk, once
    t, A, B, I, Y, dyn = T['ct'][ci], T['cA'][ci], T['cB'][ci], T['cI'][ci], T['cY'][ci], T['cd'][ci].float()
    rT = net.embT.weight[T_DIY].clone().requires_grad_(True); rS = net.embY.weight[Y_STOP].clone().requires_grad_(True)
    def logp():
        x = net.cand_x(t, A, B, I, Y, dyn)
        dT, dC, dY = net.embT.weight.shape[1], net.embC.weight.shape[1], net.embY.weight.shape[1]
        oY = dT + 2 * (dC + net.CS.shape[1]) + net.embI.weight.shape[1] + net.IS.shape[1]
        x = torch.cat([rT.expand(len(t), dT), x[:, dT:oY], torch.where(stop[:, None], rS.expand(len(t), dY), x[:, oY:oY + dY]), x[:, oY + dY:]], 1)
        lg = net.c3(F.relu(net.c2(F.relu(hs + net.c1x(x)))))[:, 0]
        return seg_logsoftmax(lg, seg, n)
    def stats(la):
        p = la.exp(); ps = p[stop]
        q = torch.where(stop, torch.zeros_like(p), p / (1 - ps)[seg])          # the bring candidates' conditional distribution
        H = -torch.zeros(n).index_add(0, seg, q * torch.log(q.clamp_min(1e-30)))
        return float(ps.mean()), float((H / torch.log((kc - 1).float())).mean())
    with torch.no_grad(): p0, h0 = stats(logp())
    opt = torch.optim.Adam([rT, rS], lr=0.05)
    for _ in range(iters):
        loss = -(tgt * logp()).sum() / n; opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): p1, h1 = stats(logp())
    st['embT.weight'][T_DIY] = rT.detach(); st['embY.weight'][Y_STOP] = rS.detach()
    return dict(steps=int(n), games=len(meta['games']), pStop0=p0, pStop=p1, entropy0=h0, entropy=h1, target=target, loss=float(loss.detach()), dir=os.path.abspath(roll))


def main():
    a = sys.argv[1:]
    src, dst = a[0], a[1]
    opt = lambda k, dflt: a[a.index(k) + 1] if k in a else dflt
    stop_p = float(opt('--stop-p', 0.5)); cgames = int(opt('--calib-games', 64)); cdir = opt('--calib-dir', None); jobs = opt('--jobs', '6')
    cards = a[a.index('--cards') + 1:] if '--cards' in a else sorted({os.path.dirname(p) for p in glob.glob(os.path.join(ECON, 'runs', '**', 'ct.u8'), recursive=True)})
    V = vocab()
    st, D0 = load_any(src, V)
    nT = n_types(st)
    assert nT == 12, f'{src}: {nT} candidate types (already widened?)'
    assert st['embC.weight'].shape[0] == len(V['chess']) + 1, 'the net does not match this ECON_VERSION vocab'
    # types: the DIY row from BUY
    E = st['embT.weight']; st['embT.weight'] = torch.cat([E, E[T_BUY:T_BUY + 1].clone()])
    # observation: 62 zero columns after the ban block
    W = st['s0.weight']; st['s0.weight'] = torch.cat([W, torch.zeros(W.shape[0], DIY_OBS)], 1); D1 = D0 + DIY_OBS
    # the 自选 slot rows: mean of the trained rows of the same tier / elite flag
    C = st['embC.weight']; cs = V['chessStatic']; nd = 0
    for i, cid in enumerate(V['chess']):
        if '_diy' not in cid: continue
        t, e = round(cs[i][0] * 6), cs[i][1]
        same = [j + 1 for j, s in enumerate(cs) if round(s[0] * 6) == t and s[1] == e and s[7] == 0]
        if same: C[i + 1] = C[same].mean(0); nd += 1
    # Y buckets the cards never used → the "no Y" row
    used, games = card_buckets(cards)
    Y = st['embY.weight']; free = [y for y in range(1, Y.shape[0]) if y not in used]
    if Y_STOP in used: print(f'warning: the STOP bucket {Y_STOP} is used by a 机变 card in these rollouts', file=sys.stderr)
    for y in free: Y[y] = Y[0]
    info = {'from': os.path.abspath(src), 'cardBuckets': sorted(int(x) for x in used), 'cardGames': games}
    net = Net(D1, V, nT=nT + 1, dyn=n_dyn(st)); net.load_state_dict(st)
    print(f'{src} → {dst}: D {D0} → {D1}, types 12 → 13 (DIY = BUY row), {nd} 自选 slot rows = tier means, '
          f'{len(free)} Y rows = row 0 (cards used {len(used)} buckets in {games} games of {len(cards)} rollouts)', flush=True)
    if stop_p > 0:
        if not cdir:
            # the calibration rollout: the uncalibrated widened net, ECON_DIY=1, sampled
            tmp = tempfile.mkdtemp(prefix='widen_diy_'); export(net, os.path.join(tmp, 'net')); cdir = os.path.join(tmp, 'roll')
            env = {**os.environ, 'ECON_DIY': '1', **({'ECON_MORPHFEAT': '1'} if n_dyn(st) > 48 else {})}   # a net widened by widen_morph.py
            r = subprocess.run(['node', os.path.join(FULL, 'env_full.mjs'), cdir, 'policy', str(cgames), '9100000', os.path.join(tmp, 'net'), '0', jobs], cwd=FULL, env=env, capture_output=True, text=True)
            if r.returncode != 0: sys.exit(r.stderr[-2000:])
        info['calib'] = calibrate(st, D1, nT + 1, V, cdir, stop_p)
        if '--calib-dir' not in a: shutil.rmtree(os.path.dirname(cdir), ignore_errors=True)
        net.load_state_dict(st)
        c = info['calib']; print(f"DIY type row + STOP row fitted on {c['steps']} bring steps of {c['games']} games: mean P(STOP) {c['pStop0']:.4f} → {c['pStop']:.4f}, "
                                 f"entropy of the operator choice / log n {c['entropy0']:.3f} → {c['entropy']:.3f}")
    torch.save({'state': net.state_dict(), 'D': D1, 'widen_diy': info}, dst + '.pt'); export(net, dst)
    print(f'→ {dst}.pt + export {dst}')


if __name__ == '__main__':
    main()
