"""Paired comparison of placement pickers in real-battle economy runs (same seeds, same economy net): ECON_PICK (edit
picker), ECON_GEN (generator picker, train/gen/serve_gen.py) or the built-in layout only.
usage: ECON_REAL_TB_MODE=linear python3 pick_compare.py <ref_dir> <dir> [<dir> …] [--md out.md]
Per run: dead before the Final Assault, FA cleared, Hidden Core reached / cleared, R (real_reward.py, its env settings),
normal rounds survived, kill times of the cleared fights (in-game s: mean / median), picks per game, changed / applied /
fallbacks / errors, pick time per pick. Against the reference (first dir), paired by seed: ΔR ± SE (paired t) and the
exact McNemar p of each rate.
"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_reward as RR

args = [a for a in sys.argv[1:] if not a.startswith('--')]
md = sys.argv[sys.argv.index('--md') + 1] if '--md' in sys.argv else None
if md in args: args.remove(md)


def load(d):
    g = json.load(open(os.path.join(d, 'games.json')))['games']
    return {x['seed']: x for x in g if x.get('real') and not x.get('err')}


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def med(v): v = sorted(v); return v[len(v) // 2] if v else None


rates = [('dead', 'dead before FA', lambda r: bool(r['dead'])), ('faWin', 'FA cleared', lambda r: bool(r['win'])),
         ('hid', 'HC reached', lambda r: bool(r['hid'])), ('hcl', 'HC cleared', lambda r: bool(r['hcl']))]
runs = [(os.path.basename(d.rstrip('/')), load(d)) for d in args]
seeds = sorted(set.intersection(*[set(g) for _, g in runs]))
lines = [f'{len(seeds)} paired seeds; reward: surv {RR.SURV:g} fa {RR.FA:g} hc {RR.HC:g}, time bonus {RR.TB_DESC}; reference {runs[0][0]}', '',
         '| run | dead before FA | FA cleared | HC reached | HC cleared | R ± SE | ΔR vs ref ± SE | rounds survived | FA kill s mean / med | HC kill s mean / med | time bonus | picks / game | changed | applied | fallbacks | errors | ms / pick |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
ref = runs[0][1]
Rref = {s: RR.reward(ref[s]['real']) for s in seeds}
out = {}
for name, G in runs:
    rl = [G[s]['real'] for s in seeds]
    R = [RR.reward(x) for x in rl]
    n = len(R); mR = sum(R) / n; se = (sum((x - mR) ** 2 for x in R) / (n - 1) / n) ** 0.5
    d = [R[i] - Rref[s] for i, s in enumerate(seeds)]; md_ = sum(d) / n; sd = (sum((x - md_) ** 2 for x in d) / max(1, n - 1) / n) ** 0.5
    ft = [x['faSec'] for x in rl if x.get('win') and x.get('faSec') is not None]; ht = [x['hcSec'] for x in rl if x.get('hcl') and x.get('hcSec') is not None]
    P = [p for x in rl for p in (x.get('picks') or [])]
    pm = sum(x.get('pickMs') or 0 for x in rl) / max(1, len(P))
    cell = []
    for k, lab, f in rates:
        v = sum(1 for x in rl if f(x)) / n
        if name != runs[0][0]:
            b = sum(1 for s in seeds if f(G[s]['real']) and not f(ref[s]['real'])); c = sum(1 for s in seeds if not f(G[s]['real']) and f(ref[s]['real']))
            cell.append(f'{v * 100:.1f}% (p {mcnemar(b, c):.2g})')
        else: cell.append(f'{v * 100:.1f}%')
    surv = sum(RR.survived(x) for x in rl) / n
    tb = sum(RR.time_bonus(x) for x in rl) / n
    fb = sum(1 for p in P if p[1] >= 0 and len(p) > 6 and p[6]); er = sum(1 for p in P if p[1] == -1)
    lines.append(f'| {name} | ' + ' | '.join(cell) + f' | {mR:.2f} ± {se:.2f} | ' + (f'{md_:+.2f} ± {sd:.2f}' if name != runs[0][0] else '–')
                 + f' | {surv:.2f} | ' + (f'{sum(ft) / len(ft):.1f} / {med(ft):.1f}' if ft else '–') + ' | ' + (f'{sum(ht) / len(ht):.1f} / {med(ht):.1f}' if ht else '–')
                 + f' | {tb:.2f} | {len(P) / n:.1f} | {sum(1 for p in P if p[1] == 1) / max(1, len(P)) * 100:.0f}% | {sum(1 for p in P if p[2] == 1) / max(1, len(P)) * 100:.0f}% | {fb} | {er} | {pm:.1f} |')
    out[name] = dict(R=mR, se=se, dR=md_, dse=sd, **{k: sum(1 for x in rl if f(x)) / n for k, _, f in rates}, fa_kill=ft and sum(ft) / len(ft), hc_kill=ht and sum(ht) / len(ht), picks=len(P), fallbacks=fb, errors=er, ms_per_pick=pm)
print('\n'.join(lines))
if md: open(md, 'w').write('\n'.join(lines) + '\n')
