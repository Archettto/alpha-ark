# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Stage-1 generators under real battles (the Rust evaluator, stronghold-rs `sh_env serve`): are the v5r gains of
layouts far from the built-in one real?

States: economy-policy games on the evaluator (`states`): a mixed set (pn, every leader round) and a leader-only set
(pn 0). Per state, every method's plan is battled on the same --seeds shared seeds (paired with the built-in layout):
  built-in · g1 / g2 / g3 greedy · best of 16 samples by v5r (g1, g2, g3) · generator picker (built-in + greedy + 16
  samples, v5r, normal rounds change only for a predicted gain > 0.5; g1, g3) · edit picker (built-in + 63 random
  edits, leader rounds 1–2 steps + 3 refinement rounds, v5r, same gate; = evaluate.edit_pick with the evaluator's
  legality) · best of 16 by real battles on --sel-seeds other seeds (g1, g2: an upper bound for a perfect scorer).
A plan the evaluator rejects counts as the built-in layout (the fallback an env would use) and is reported.
Also: the v5r-predicted gain of each pick next to its real gain, and how well v5r ranks the 16 samples of a state
(Spearman with their real values on the selection seeds).

usage: python validate_real.py --sh-env BIN --net NET --out DIR [--threads 3] [--n-mix 400] [--n-boss 150] ...
env: ECON_VERSION, SP_REPO, SH_SIMDATA, SH_TABLES as for the evaluator
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import online as O
import policy as PL
import scorer_ref, evaluate
from evalsrv import Evaluator

ap = argparse.ArgumentParser()
ap.add_argument('--sh-env', required=True); ap.add_argument('--net', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--threads', type=int, default=3); ap.add_argument('--nice', type=int, default=0)
ap.add_argument('--n-mix', type=int, default=400); ap.add_argument('--n-boss', type=int, default=150)
ap.add_argument('--seed-mix', type=int, default=971000000); ap.add_argument('--seed-boss', type=int, default=972000000)
ap.add_argument('--pn', type=float, default=0.4); ap.add_argument('--hardban', type=float, default=0.3)
ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--sel-seeds', type=int, default=8)
ap.add_argument('--K', type=int, default=16); ap.add_argument('--gate', type=float, default=0.5)
here = os.path.dirname(os.path.abspath(__file__))
ap.add_argument('--g1', default=f'{here}/../../models/gen/g1/gen_b_best.pt'); ap.add_argument('--g2', default=f'{here}/../../models/gen/g2/gen_b_best.pt')
ap.add_argument('--g3', default=f'{here}/../../models/gen/g3/gen_b_best.pt'); ap.add_argument('--scorer', default=f'{here}/../../models/scorer_v5r.pt')
ap.add_argument('--dev', default='cpu'); ap.add_argument('--memfrac', type=float, default=0.15); ap.add_argument('--chunk', type=int, default=32)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
T0 = time.time()
def log(*a): print(time.strftime('%Y-%m-%d %H:%M:%S'), f'[{(time.time()-T0)/60:5.1f}m]', *a, flush=True)
dev = torch.device(args.dev)
if dev.type == 'cuda': torch.cuda.set_per_process_memory_fraction(args.memfrac)
torch.manual_seed(0)
log(f'args {vars(args)}; ECON_VERSION {os.environ.get("ECON_VERSION")}')

# ---- states ----
ev = Evaluator(args.sh_env, args.threads, cap=args.n_mix + args.n_boss + 64, log=log, stderr_path=f'{args.out}/serve.err', nice=args.nice)
S = []
for n, seed0, pn in ((args.n_mix, args.seed_mix, args.pn), (args.n_boss, args.seed_boss, 0.0)):
    if not n: continue
    got, done = ev.states(n, seed0, args.net, hardban=args.hardban, pn=pn, boss='all')
    log(f'states: {len(got)} from {done["games"]} games (seed0 {seed0}, pn {pn}) in {done["ms"]/1000:.1f} s')
    S += got
ids, states, F = [], [], []
skipped = {}
for i, s in S:
    f, why = O.feats(s)
    if f is None: skipped[why] = skipped.get(why, 0) + 1; continue
    ids.append(i); states.append(s); F.append(f)
notes = {}
for f in F:
    for x in f['note']: notes[x] = notes.get(x, 0) + 1
isb = np.array([bool(s['boss']) for s in states])
log(f'{len(states)} states ({int((~isb).sum())} normal, {int(isb.sum())} leader; skipped {skipped}; notes {notes}); '
    f'token-rule owners in {sum(1 for f in F if f["prio"].any())} states, pinned in {sum(1 for f in F if f["pinned"].any())}')

# ---- generation ----
TB = dict(n=-1, tb=None)
def tables():   # range tables, rebuilt when a 自选 piece brought a new range grid (online.EXTRA_RG; rl_gen.tables)
    if TB['n'] != len(O.EXTRA_RG): TB['tb'] = O.range_tables(dev); TB['n'] = len(O.EXTRA_RG)
    return TB['tb']
G = {}
for name in ('g1', 'g2', 'g3'):
    model, ck = O.load_gen(getattr(args, name), dev)
    gen = torch.Generator(device=dev); gen.manual_seed(1 + len(G))
    gr, sm, ent = [], [], []
    t0 = time.time()
    for a in range(0, len(F), args.chunk):
        Fc, Sc = F[a:a + args.chunk], states[a:a + args.chunk]
        Bt = O.Batch(Fc, dev)
        ct, cd, *_ = PL.decode(model, Bt, tables(), 'greedy')
        ct, cd = ct.cpu().numpy(), cd.cpu().numpy()
        gr += [O.plan_of(s, f['kind'], Bt.tiles_np[b], ct[b], cd[b]) for b, (s, f) in enumerate(zip(Sc, Fc))]
        Bt = O.Batch(Fc, dev, rep=args.K)
        ct, cd, lp, ai, _, _, e, ok = PL.decode(model, Bt, tables(), 'sample', gen=gen)
        ct, cd = ct.cpu().numpy(), cd.cpu().numpy()
        ent += list((e / (ai >= 0).sum(1).clamp(min=1)).cpu().numpy())
        for b, (s, f) in enumerate(zip(Sc, Fc)):
            sm.append([O.plan_of(s, f['kind'], Bt.tiles_np[b * args.K + k], ct[b * args.K + k], cd[b * args.K + k]) for k in range(args.K)])
    nbad = sum(p is None for p in gr) + sum(p is None for L in sm for p in L)
    nill = sum(O.plan_legal(s, p) is not None for s, p in zip(states, gr) if p) + sum(O.plan_legal(s, p) is not None for s, L in zip(states, sm) for p in L if p)
    G[name] = dict(greedy=[p or s['start'] for p, s in zip(gr, states)], samples=[[p or s['start'] for p in L] for L, s in zip(sm, states)])
    log(f'{name}: {ck["cfg"]["d"]}d L{ck["cfg"]["L"]}, greedy + {args.K} samples in {time.time()-t0:.0f} s; unplaced {nbad}, Python-illegal {nill}; '
        f'entropy/step {np.mean(ent):.2f}; greedy = built-in {np.mean([C.plan_sig(p) == C.plan_sig(s["start"]) for p, s in zip(G[name]["greedy"], states)])*100:.1f}%')
    del model

# ---- v5r ratings and picks ----
scorer = scorer_ref.load_scorer(args.scorer, dev)
t0 = time.time()
items = [(s, [s['start'], G['g1']['greedy'][j], G['g2']['greedy'][j], G['g3']['greedy'][j]] + G['g1']['samples'][j] + G['g2']['samples'][j] + G['g3']['samples'][j])
         for j, s in enumerate(states)]
R5 = scorer_ref.rate(scorer, dev, items)
log(f'v5r: {sum(len(x[1]) for x in items)} plans in {time.time()-t0:.0f} s')
K = args.K


def edit_pick(states, rng, gate):
    """evaluate.edit_pick with the evaluator's legality (an edit that breaks a summon's range rule is dropped)"""
    out = []
    for s in states:
        lg = evaluate.legal_of(s); boss = bool(s['boss'])
        def mutate(p):
            k = 1 if not boss else (2 if rng.random() < 0.4 else 1)
            q = p
            for _ in range(k): q = evaluate.edit(q, lg, rng) or q
            # the edit works on operators only: summons / items stay; complete the plan with them
            have = {u for u, *_ in q}
            q = q + [[x['uid'], x['at'], x.get('d') or 'RIGHT'] for x in s['pieces'] if x.get('at') and x['uid'] not in have]
            return q if O.plan_legal(s, q) is None else p
        seen, plans = set(), []
        def add(ps):
            fresh = []
            for p in ps:
                g = C.plan_sig(p)
                if g in seen: continue
                seen.add(g); fresh.append(p)
            return fresh
        plans = add([s['start']] + [mutate(s['start']) for _ in range(63)])
        vals = list(scorer_ref.rate(scorer, dev, [(s, plans)])[0])
        if boss:
            for _ in range(3):
                top = np.argsort(vals)[::-1][:6]
                new = add([mutate(plans[j]) for j in top for _ in range(8)])
                if new: plans += new; vals += list(scorer_ref.rate(scorer, dev, [(s, new)])[0])
        v = np.array(vals); j = int(v.argmax())
        if not boss and v[j] - v[0] <= gate: j = 0
        out.append((plans[j], float(v[j]), len(plans)))
    return out


t0 = time.time()
EP = edit_pick(states, np.random.RandomState(0), args.gate)
log(f'edit picker: {np.mean([x[2] for x in EP]):.0f} candidates per state, changed {np.mean([C.plan_sig(x[0]) != C.plan_sig(s["start"]) for x, s in zip(EP, states)])*100:.1f}%, {time.time()-t0:.0f} s')

M = {}   # method -> list of (plan, v5r rating)
for j, s in enumerate(states):
    v = R5[j]
    def put(name, plan, r): M.setdefault(name, []).append((plan, float(r)))
    put('built-in', s['start'], v[0])
    for gi, name in enumerate(('g1', 'g2', 'g3')):
        put(f'{name} greedy', G[name]['greedy'][j], v[1 + gi])
        vs = v[4 + gi * K: 4 + (gi + 1) * K]; k = int(vs.argmax())
        put(f'{name} best-of-{K} v5r', G[name]['samples'][j][k], vs[k])
        if name in ('g1', 'g3'):   # generator picker: built-in + greedy + samples, gate on normal rounds
            cand = np.concatenate([[v[0], v[1 + gi]], vs]); c = int(cand.argmax())
            if not s['boss'] and cand[c] - v[0] <= args.gate: c = 0
            plan = s['start'] if c == 0 else G[name]['greedy'][j] if c == 1 else G[name]['samples'][j][c - 2]
            put(f'{name} picker v5r', plan, cand[c])
    put('edit picker v5r', EP[j][0], EP[j][1])

# ---- battles ----
rs = np.random.RandomState(20261202)
seeds = [int(x) for x in rs.randint(1, 2 ** 31 - 1, args.seeds)]
sel_seeds = [int(x) for x in rs.randint(1, 2 ** 31 - 1, args.sel_seeds)]


def battle(plans_per_state, seeds, label):
    """unique plans per state, one eval call each (pipelined) → per state {sig: (v, err)}"""
    t0 = time.time(); out = []; nb = 0; ms = []
    for a in range(0, len(states), 16):
        reqs, uq = [], []
        for j in range(a, min(len(states), a + 16)):
            u = {}
            for p in plans_per_state[j]: u.setdefault(C.plan_sig(p), p)
            uq.append(list(u)); reqs.append((ids[j], list(u.values()), seeds))
        for j, (r, sigs) in enumerate(zip(ev.eval_many(reqs), uq)):
            if 'error' in r: raise RuntimeError(f'eval {a + j}: {r["error"]}')
            out.append({g: (r['v'][k], r['err'][k]) for k, g in enumerate(sigs)})
            nb += len(seeds) * sum(1 for e in r['err'] if e is None); ms.append(r['wall_ms'])
    dt = time.time() - t0
    log(f'battles ({label}): {nb} in {dt:.0f} s = {nb/dt:.0f}/s on {args.threads} threads')
    return out


sel = battle([[s['start']] + G['g1']['samples'][j] + G['g2']['samples'][j] for j, s in enumerate(states)], sel_seeds, f'selection, {args.sel_seeds} seeds')
for name in ('g1', 'g2'):
    for j, s in enumerate(states):
        vals = [sel[j][C.plan_sig(p)][0] for p in G[name]['samples'][j]]
        vals = [-1e9 if x is None else x for x in vals]
        k = int(np.argmax(vals))
        M.setdefault(f'{name} best-of-{K} real', []).append((G[name]['samples'][j][k], float('nan')))
names = list(M)
res = battle([[M[n][j][0] for n in names] for j in range(len(states))], seeds, f'evaluation, {args.seeds} seeds')

# ---- statistics ----
rows = []
for j, s in enumerate(states):
    b = res[j][C.plan_sig(s['start'])]
    assert b[1] is None, b
    r = dict(boss=bool(s['boss']), hidden=bool(s.get('hidden')), round=s['round'], seed=s['match']['seed'], v_start=b[0], v5r_start=M['built-in'][j][1], m={})
    for n in names:
        plan, r5 = M[n][j]
        v, e = res[j][C.plan_sig(plan)]
        r['m'][n] = dict(v=b[0] if e else v, err=e, changed=C.plan_sig(plan) != C.plan_sig(s['start']), v5r=r5,
                         moved=evaluate.layout_diff(s['start'], plan)[0] / max(1, sum(1 for p in s['pieces'] if p.get('at') and not p.get('kind'))))
    # v5r ranking of the 16 g1 / g2 samples vs their real values on the selection seeds
    for gi, name in enumerate(('g1', 'g2')):
        rv = np.array([sel[j][C.plan_sig(p)][0] if sel[j][C.plan_sig(p)][0] is not None else np.nan for p in G[name]['samples'][j]])
        pv = R5[j][4 + gi * K: 4 + (gi + 1) * K]
        ok = ~np.isnan(rv)
        rk = lambda x: np.argsort(np.argsort(x))
        r[f'{name}_rho'] = float(np.corrcoef(rk(pv[ok]), rk(rv[ok]))[0, 1]) if ok.sum() > 2 and np.std(rv[ok]) > 0 and np.std(pv[ok]) > 0 else np.nan
        r[f'{name}_smean'] = float(np.nanmean(rv)) - sel[j][C.plan_sig(s['start'])][0]
        r[f'{name}_smax_sel'] = float(np.nanmax(rv)) - sel[j][C.plan_sig(s['start'])][0]
    rows.append(r)

lines = []
def out(s=''): lines.append(s); log(s)
summ = {}
for kind, pick in (('normal', lambda r: not r['boss']), ('leader', lambda r: r['boss']), ('leader: final assault', lambda r: r['boss'] and not r['hidden']), ('leader: hidden core', lambda r: r['boss'] and r['hidden'])):
    R = [r for r in rows if pick(r)]
    if not R: continue
    out(f'### {kind}: {len(R)} states, built-in mean v {np.mean([r["v_start"] for r in R]):.3f} ({args.seeds} seeds)')
    out('| method | Δv vs built-in ± SE | better / worse | changed | moved | v5r-predicted Δ | illegal |')
    out('|---|---|---|---|---|---|---|')
    summ[kind] = {}
    for n in names:
        d = np.array([r['m'][n]['v'] - r['v_start'] for r in R])
        p5 = np.array([r['m'][n]['v5r'] - r['v5r_start'] for r in R])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        ch = np.mean([r['m'][n]['changed'] for r in R]); mv = np.mean([r['m'][n]['moved'] for r in R])
        ne = sum(1 for r in R if r['m'][n]['err'])
        eps = 1e-9
        out(f'| {n} | {d.mean():+.3f} ± {se:.3f} | {np.mean(d > eps)*100:.0f}% / {np.mean(d < -eps)*100:.0f}% | {ch*100:.0f}% | {mv*100:.0f}% | '
            + (f'{np.nanmean(p5):+.3f}' if not np.all(np.isnan(p5)) else '–') + f' | {ne} |')
        summ[kind][n] = dict(n=len(d), mean=float(d.mean()), se=float(se), better=float(np.mean(d > eps)), worse=float(np.mean(d < -eps)), changed=float(ch), moved=float(mv),
                             v5r_pred=float(np.nanmean(p5)) if not np.all(np.isnan(p5)) else None, illegal=ne)
    for name in ('g1', 'g2'):
        sm = np.array([r[f'{name}_smean'] for r in R]); sx = np.array([r[f'{name}_smax_sel'] for r in R])
        out(f'- {name} samples on the selection seeds: mean Δ {np.nanmean(sm):+.3f} ± {np.nanstd(sm, ddof=1)/np.sqrt(len(sm)):.3f}, best of {K} (in-sample) {np.nanmean(sx):+.3f}; '
            f'v5r vs real rank correlation within a state (Spearman over the {K} samples) {np.nanmean([r[f"{name}_rho"] for r in R]):+.3f}')
        summ[kind][f'{name}_samples'] = dict(mean=float(np.nanmean(sm)), best_in_sample=float(np.nanmean(sx)), rho=float(np.nanmean([r[f'{name}_rho'] for r in R])))
    out()
json.dump(dict(args=vars(args), seeds=seeds, sel_seeds=sel_seeds, summary=summ, rows=rows), open(f'{args.out}/validate.json', 'w'), indent=1)
open(f'{args.out}/validate.md', 'w').write('\n'.join(lines) + '\n')
ev.close()
log('done')
