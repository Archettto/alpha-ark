# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""The placement generator against the learned scorer (2026-12-14, the placement loop).

rl_gen.py's policy step with the battles replaced by the scorer: per iteration B states are drawn from recent ECON_GEN_LABEL
records (normal and leader, the states the current generator + scorer reach), K layouts are sampled from the generator
(temperature 1, online.plan_of's legality), the scorer rates them and the state's own start layout (scorer_ref.rate: normal
−LP + LAM × (layers + temp + pos), leader share + leader_w × kill-speed), and the generator takes rl_gen's update: advantage =
the sample's value − the leave-one-out mean of the state's valid samples, over a running std per kind, clipped; loss = the
clipped PPO term + β · KL(π ‖ π_ref) − c · H (policy.replay). π_ref is --ref (the loop's anchor, default --init), so the
generator cannot run far from layouts real battles have checked; the next loop round labels its proposals with battles and
corrects the scorer where it was fooled.

usage: python gen_critic.py --init gen.pt --scorer scorer.pt --labels DIR[,DIR…] --out OUT [--ref ref.pt] [--iters 200]
       [--B 64] [--K 16] [--leader-frac 0.3] [--lr 2e-5] [--beta 0.05] [--clip 0.2]
→ OUT/gen.pt (the generator, load_gen format), OUT/hist.jsonl (per iteration: sample − start and best − start per kind by
the scorer, KL, entropy). env: ECON_VERSION, SP_REPO, SH_TABLES (as serve_gen.py)
"""
import os, sys, json, gzip, glob, time, argparse, random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import online as O
import policy as PL
import scorer_ref as SR

ap = argparse.ArgumentParser()
ap.add_argument('--init', required=True); ap.add_argument('--ref', default=''); ap.add_argument('--scorer', required=True)
ap.add_argument('--labels', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--iters', type=int, default=200); ap.add_argument('--B', type=int, default=64); ap.add_argument('--K', type=int, default=16)
ap.add_argument('--leader-frac', type=float, default=0.3); ap.add_argument('--max-states', type=int, default=200000)
ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--gclip', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=0.05); ap.add_argument('--kl-target', type=float, default=0.0)
ap.add_argument('--ent-floor', type=float, default=1.0); ap.add_argument('--ent-coef', type=float, default=0.02)
ap.add_argument('--clip', type=float, default=0.2); ap.add_argument('--adv-clip', type=float, default=5.0); ap.add_argument('--adv-ema', type=float, default=0.99)
ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--rows', type=int, default=768)
ap.add_argument('--dev', default=''); ap.add_argument('--bf16', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
T0 = time.time()
def log(*a): print(time.strftime('%Y-%m-%d %H:%M:%S'), f'[{(time.time() - T0) / 60:6.1f}m]', *a, flush=True)
dev = torch.device(args.dev or ('cuda' if torch.cuda.is_available() else 'cpu'))
amp = (lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16)) if (args.bf16 and dev.type == 'cuda') else None
rng = np.random.RandomState(args.seed); random.seed(args.seed); torch.manual_seed(args.seed)

# ---- states: the label records (a record is the state itself plus start / cands / …) ----
files = sorted(f for d in args.labels.split(',') for f in glob.glob(f'{d}/**/*.jsonl*', recursive=True))
NORM, LEAD = [], []
for f in files:
    op = gzip.open if f.endswith('.gz') else open
    with op(f, 'rt') as fh:
        for line in fh:
            try: s = json.loads(line)
            except json.JSONDecodeError: continue
            if not s.get('cands') or not s.get('start'): continue
            (LEAD if s.get('boss') else NORM).append(line)
random.shuffle(NORM); random.shuffle(LEAD)
NORM, LEAD = NORM[:args.max_states], LEAD[:args.max_states]
log(f'states: {len(NORM)} normal, {len(LEAD)} leader from {len(files)} files')
if not NORM and not LEAD: sys.exit('no states')

model, ck0 = O.load_gen(args.init, dev)
ref, _ = O.load_gen(args.ref or args.init, dev)
for p in ref.parameters(): p.requires_grad_(False)
scorer = SR.load_scorer(args.scorer, dev)
log(f'generator {args.init} (ref {args.ref or args.init}), scorer {args.scorer} (leader_w {getattr(scorer, "leader_w", 0.2)}), device {dev}')
TB = dict(n=-1, tb=None)
def tables():
    if TB['n'] != len(O.EXTRA_RG): TB['tb'] = O.range_tables(dev); TB['n'] = len(O.EXTRA_RG)
    return TB['tb']
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
ST = dict(beta=args.beta, adv_std={'normal': None, 'leader': None})

def draw(n):
    nl = min(len(LEAD), int(round(n * args.leader_frac))) if LEAD else 0
    nn = n - nl if NORM else 0
    if nn == 0: nl = min(n, len(LEAD))
    out = []
    for pool, k in ((NORM, nn), (LEAD, nl)):
        for line in random.sample(pool, min(k, len(pool))):
            s = json.loads(line)
            f, why = O.feats(s)
            if f is None: continue
            out.append((s, f))
    return out

def sample(batch, K):
    F = [f for _, f in batch]; S = [s for s, _ in batch]
    Bt = O.Batch(F, dev, rep=K)
    g = torch.Generator(device=dev); g.manual_seed(int(rng.randint(2 ** 31)))
    ct, cd, lp, ai, atd, lps, ent, ok = PL.decode(model, Bt, tables(), 'sample', gen=g, amp=amp)
    ctn, cdn, okn = ct.cpu().numpy(), cd.cpu().numpy(), ok.cpu().numpy()
    plans = [[O.plan_of(S[b], F[b]['kind'], Bt.tiles_np[b * K + k], ctn[b * K + k], cdn[b * K + k]) if okn[b * K + k] else None for k in range(K)] for b in range(len(batch))]
    nsteps = (ai >= 0).sum(1).clamp(min=1)
    return dict(Bt=Bt, plans=plans, ai=ai, atd=atd, lps=lps, ent_step=float((ent / nsteps).mean()), K=K)

def rate(batch, plans):
    """scorer values [B, K] (nan = no legal plan) and of each state's start [B]"""
    items = [(s, [s['start']] + [p for p in plans[b] if p is not None]) for b, (s, _) in enumerate(batch)]
    vals = SR.rate(scorer, dev, items)
    V = np.full((len(batch), len(plans[0])), np.nan); V0 = np.zeros(len(batch))
    for b, v in enumerate(vals):
        V0[b] = v[0]; j = 1
        for k, p in enumerate(plans[b]):
            if p is None: continue
            V[b, k] = v[j]; j += 1
    return V, V0

def advantages(batch, V):
    isb = np.array([bool(s['boss']) for s, _ in batch])
    A = np.zeros_like(V)
    for b in range(len(batch)):
        ok = ~np.isnan(V[b])
        if ok.sum() >= 2: A[b, ok] = (V[b, ok] - V[b, ok].mean()) * ok.sum() / (ok.sum() - 1)
    for kind, m in (('normal', ~isb), ('leader', isb)):
        if not m.any(): continue
        a = A[m][~np.isnan(V[m])]
        if len(a) < 2: continue
        sd = float(a.std()); old = ST['adv_std'][kind]
        ST['adv_std'][kind] = sd if old is None else args.adv_ema * old + (1 - args.adv_ema) * sd
        A[m] = A[m] / max(ST['adv_std'][kind], 1e-6)
    return np.clip(np.nan_to_num(A), -args.adv_clip, args.adv_clip), isb

def save(path):
    cfg = dict(model.cfg); cfg['NB'] = model.idemb.weight.shape[0]
    torch.save({'model': model.state_dict(), 'cfg': cfg, 'stage': 'critic', 'epoch': it, 'init': args.init, 'ref': args.ref or args.init,
                'scorer': args.scorer, 'args': vars(args)}, path + '.tmp')
    os.replace(path + '.tmp', path)

hist = open(f'{args.out}/hist.jsonl', 'a')
it = 0
for it in range(1, args.iters + 1):
    batch = draw(args.B)
    if len(batch) < 2: continue
    smp = sample(batch, args.K)
    V, V0 = rate(batch, smp['plans'])
    A, isb = advantages(batch, V)
    ent_coef = args.ent_coef if smp['ent_step'] < args.ent_floor else 0.0
    out = {}
    for ep in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        adv = torch.as_tensor(A.reshape(-1), dtype=torch.float32, device=dev)
        o = PL.replay(model, ref, smp['Bt'], tables(), smp['ai'], smp['atd'], smp['lps'], adv, beta=ST['beta'], ent_coef=ent_coef, clip=args.clip, rows=args.rows, amp=amp)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.gclip)); opt.step()
        out = {k: o[k] for k in ('pg', 'kl', 'ent')}; out['gnorm'] = gn; out['clipfrac'] = o['clipfrac']
    if args.kl_target > 0:
        if out['kl'] > 1.5 * args.kl_target: ST['beta'] = min(10.0, ST['beta'] * 1.5)
        elif out['kl'] < args.kl_target / 1.5: ST['beta'] = max(1e-4, ST['beta'] / 1.5)
    rec = dict(it=it, beta=ST['beta'], ent_step=smp['ent_step'], **out)
    for kind, m in (('normal', ~isb), ('leader', isb)):
        if not m.any(): continue
        d = V[m] - V0[m][:, None]
        rec[kind] = dict(n=int(m.sum()), smean=float(np.nanmean(d)), sbest=float(np.nanmean(np.nanmax(d, 1))))
    hist.write(json.dumps(rec) + '\n'); hist.flush()
    if it % 10 == 0 or it == args.iters:
        log(f'it {it}: sample − start by the scorer: normal {rec.get("normal", {}).get("smean", float("nan")):+.3f} (best {rec.get("normal", {}).get("sbest", float("nan")):+.3f}), '
            f'leader {rec.get("leader", {}).get("smean", float("nan")):+.4f} (best {rec.get("leader", {}).get("sbest", float("nan")):+.4f}) | KL {out["kl"]:.4f} β {ST["beta"]:.3g} ent/step {smp["ent_step"]:.3f} clipfrac {out["clipfrac"]:.3f}')
save(f'{args.out}/gen.pt')
log(f'done: {args.out}/gen.pt after {it} iterations')
