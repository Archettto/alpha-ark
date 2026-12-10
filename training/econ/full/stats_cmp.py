"""Side-by-side Markdown of several eval_stats.py lines (one evaluation each, same seeds): outcome, bond make-up of the
lineup at the Final Assault prep (round 14) and operator pick rates.
python3 stats_cmp.py <label>=<eval_stats .json> [...] [--ops N] [--min-pick P] [--min-field F]   (ECON_VERSION / SP_REPO for tiers)

  outcome   hidden core cleared, dead, total layers at round 14
  bonds     main core bond (most layers) shares; bond active shares (bonds active in ≥ 3% of some run's games); the commonest
            builds (main core + the two add-on bonds with most layers), the union of each run's top builds
  operators 抓取率 = preps in which it was bought / preps in which the shop offered it (normal and elite merged by name), for
            operators whose rate reaches --min-pick (0.25) in some run, by tier; a rate from fewer than --min-offers (100) offered
            preps is shown as —; 上场率 = share of round-14 boards it is on, for operators reaching --min-field (0.10) in some run
            (round-6 operators are on boards without being bought: the shop offers them a few times per 1000 games)"""
import json, os, sys, importlib.util as ilu

HERE = os.path.dirname(os.path.abspath(__file__))
spec = ilu.spec_from_file_location('econ_version', os.path.join(HERE, '..', 'version.py')); ver = ilu.module_from_spec(spec); spec.loader.exec_module(ver)

args = [a for a in sys.argv[1:] if '=' in a and not a.startswith('--')]
opt = lambda k, d: float(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
MINP, MINF, NOPS, MINO = opt('--min-pick', 0.25), opt('--min-field', 0.10), int(opt('--ops', 40)), opt('--min-offers', 100)
runs = [(l, json.load(open(p, encoding='utf-8'))) for l, p in (a.split('=', 1) for a in args)]
L = [l for l, _ in runs]
TIER = {}
try:
    chess = json.load(open(os.path.join(ver.data_dir(), 'chess.json'), encoding='utf-8'))
    for c in (chess if isinstance(chess, list) else chess.values()): TIER.setdefault(c['name'], c['tier'])
except OSError:
    pass

pc = lambda x: '—' if x is None else f'{100 * x:.0f}%'
pc1 = lambda x: '—' if x is None else f'{100 * x:.1f}%'


def table(head, rows):
    print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
    for r in rows: print('| ' + ' | '.join(str(x) for x in r) + ' |')
    print()


print('### 结果\n')
table(['', *L], [['隐藏核心通过', *[pc1(d['o']['hcl']) for _, d in runs]], ['阵亡', *[pc1(d['o']['dead']) for _, d in runs]],
                 ['第 14 轮总层数（均值）', *[f"{d['bd']['lay'][0]:.0f}" if 'bd' in d else '—' for _, d in runs]]])

if any((d.get('rd') or {}).get('lay') for _, d in runs):
    print('### 每回合开战时的总层数（中位数，括号内 10%–90%；只算打到这一战的局）\n')
    LR = lambda d, r: ((d.get('rd') or {}).get('lay') or [None] * 15)[r - 1] if len((d.get('rd') or {}).get('lay') or []) >= r else None
    cell = lambda v: '—' if not v else f'{v[4]:.0f}（{v[2]:.0f}–{v[6]:.0f}）'
    table(['回合', *L], [[('隐藏核心' if r == 15 else '决战' if r == 14 else r), *[cell(LR(d, r)) for _, d in runs]] for r in range(1, 16)])

print('### 盟约构成（第 14 轮决战前的阵容）\n')
cores = sorted({c for _, d in runs for c, v in d.get('bd', {}).get('core', {}).items() if v >= 0.005}, key=lambda c: (c == '无', -max(d.get('bd', {}).get('core', {}).get(c, 0) for _, d in runs)))
table(['主核心盟约', *L], [[('无核心' if c == '无' else c), *[pc(d.get('bd', {}).get('core', {}).get(c, 0)) for _, d in runs]] for c in cores])
bs = sorted({b for _, d in runs for b, v in d.get('bd', {}).get('b', {}).items() if v[0] >= 0.03}, key=lambda b: -max(d.get('bd', {}).get('b', {}).get(b, [0])[0] for _, d in runs))
table(['盟约激活率（平均层数）', *L], [[b, *[(lambda v: f'{pc(v[0])}（{v[2]:.0f}）' if v else '—')(d.get('bd', {}).get('b', {}).get(b)) for _, d in runs]] for b in bs])
blds = {}
for _, d in runs:
    for k, v in d.get('bd', {}).get('build', [])[:6]: blds[k] = max(blds.get(k, 0), v)
bl = sorted(blds, key=lambda k: -blds[k])
fmt_b = lambda k: k.replace('无 + ', '无核心 + ', 1) if k.startswith('无 + ') else k
table(['常见搭配（主核心 + 两个附加盟约）', *L], [[fmt_b(k), *[pc(dict(map(tuple, d.get('bd', {}).get('build', []))).get(k)) for _, d in runs]] for k in bl])

print('### 干员抓取率（商店提供时买下的比例）\n')
names = sorted({n for _, d in runs for n in d.get('op', {})})
get = lambda d, n, i: (d.get('op', {}).get(n) or [None] * 4)[i] if len(d.get('op', {}).get(n) or []) > i else None
rate = lambda d, n: get(d, n, 0) if (get(d, n, 2) or 0) * d['n'] >= MINO else None   # 抓取率 from enough offered preps
sel = [n for n in names if max((rate(d, n) or 0) for _, d in runs) >= MINP]
sel = sorted(sel, key=lambda n: (TIER.get(n, 9), -max((rate(d, n) or 0) for _, d in runs)))[:NOPS]
table(['干员', '阶', *L], [[n, TIER.get(n, '?'), *[pc(rate(d, n)) for _, d in runs]] for n in sel])
fsel = sorted([n for n in names if max((get(d, n, 3) or 0) for _, d in runs) >= MINF], key=lambda n: -max((get(d, n, 3) or 0) for _, d in runs))
if fsel:
    print('第 14 轮上场率（在场上的局占比）\n')
    table(['干员', '阶', *L], [[n, TIER.get(n, '?'), *[pc(get(d, n, 3)) for _, d in runs]] for n in fsel])
