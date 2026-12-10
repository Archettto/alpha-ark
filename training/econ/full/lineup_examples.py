"""Example games at quantiles of the round-14 lineup's total layers (real.l14: the lineup at the end of the round-14 prep,
before onPrepEnd; the total is the active bonds' layers, as eval_stats bd.lay): for each quantile the game with exactly that
total (lowest seed among ties), its bonds (members, tier, layers), the board's operators and items, and how it ended; with the hidden-core clear rate and the commonest builds of the games within ±5 points of the
quantile.
python3 lineup_examples.py <eval dir> [--q 0.1,0.3,0.5,0.7,0.9] [--label <text>]   (ECON_VERSION / SP_REPO as the run)"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_stats as ES

opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
d = sys.argv[1].rstrip('/')
Q = [float(x) for x in opt('--q', '0.1,0.3,0.5,0.7,0.9').split(',')]
LABEL = opt('--label', os.path.basename(os.path.dirname(d)))
DT = ES.Data()
try:
    ITEM = {i['id']: i.get('name', i['id']) for i in ES._list(json.load(open(os.path.join(ES.ver.data_dir(), 'items.json'), encoding='utf-8')))}
except OSError:
    ITEM = {}
try:
    GOLD = {c['chessId'] for c in ES._list(json.load(open(os.path.join(ES.ver.data_dir(), 'chess.json'), encoding='utf-8'))) if c.get('isGolden')}
except OSError:
    GOLD = set()
bname = lambda l: (lambda k: '无核心' + k[1:] if k.startswith('无') else k)(ES.build(l['bonds'], DT)[1])
G = [g for g in json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))['games'] if not g.get('err')]
act = lambda l: {b: v for b, v in (l.get('bonds') or {}).items() if isinstance(v, list) and len(v) >= 3 and v[1] > 0}
tot = lambda l: sum(v[2] for v in act(l).values())
E = sorted(((tot(l), g['seed'], g) for g in G for l in [ES.l14_of(g)] if l), key=lambda t: (t[0], t[1]))
n = len(E)
yn = lambda x: '打穿' if x else '没打穿'
print(f'## {LABEL}：第 14 轮总层数各分位的例局（{n} 局打到第 14 轮）\n')
print('分位数：' + '，'.join(f'{round(q * 100)}% = {E[min(n - 1, int(q * n))][0]:.0f}' for q in Q) + '\n')
for q in Q:
    v = E[min(n - 1, int(q * n))][0]
    t, seed, g = next(x for x in E if x[0] == v)
    l = ES.l14_of(g); r = g.get('real') or {}
    A = act(l)
    end = f"决战{yn(r.get('win'))}" + (f"，隐藏核心{yn(r.get('hcl'))}" if r.get('hid') else '')
    if r.get('hcl') and r.get('hcSec') is not None: end += f"（{r['hcSec']:.1f} 秒）"
    lp = r.get('lp') or []
    lay14 = next((x[5] for x in lp if x[0] == 14 and len(x) > 5), None)   # sh_env 0285406+: layers as the Final Assault starts
    hid = r.get('hidSum')   # those + the Final Assault's layer gains (the Hidden Core's threshold)
    print(f"### {round(q * 100)}%：{t:.0f} 层（种子 {seed}，搭配 {bname(l)}）\n")
    print(f"{end}；" + (f"决战开战时（备战结束结算后）{lay14:.0f} 层，" if lay14 is not None else '') + f"加上决战中涨的层数共 {hid:.0f} 层（隐藏核心门槛按这个算）\n")
    band = E[max(0, int((q - 0.05) * n)):min(n, int((q + 0.05) * n) + 1)]   # the games within ±5 points of the quantile
    cnt = collections.Counter(bname(ES.l14_of(x[2])) for x in band)
    hc = sum(1 for x in band if (x[2].get('real') or {}).get('hcl')) / len(band)
    print(f"这一档（{round(max(0, q - 0.05) * 100)}–{round(min(1, q + 0.05) * 100)}%，{band[0][0]:.0f}–{band[-1][0]:.0f} 层，{len(band)} 局）隐藏核心打穿 {100 * hc:.0f}%，常见搭配："
          + '，'.join(f'{k} {100 * c / len(band):.0f}%' for k, c in cnt.most_common(3)) + '\n')
    print('| 盟约 | 人数 | 阶 | 层数 |'); print('|---|---|---|---|')
    for b, x in sorted(A.items(), key=lambda kv: (-kv[1][2], kv[0])):
        nm = DT.BN.get(b, b) + ('（核心）' if b in DT.CORE else '')
        print(f'| {nm} | {x[0]:.0f} | {x[1]} | {x[2]:.0f} |')
    print()
    off = [(DT.BN.get(b, b), v[2]) for b, v in (l.get('bonds') or {}).items() if b not in A and v[2]]
    if off: print('未激活但有层数：' + '，'.join(f'{nm} {x:.0f}' for nm, x in off) + '\n')
    ops = []
    for p in l.get('board') or []:
        nm = (DT.NAME.get(p[0]) or DT.op(p[0])) + ('·精锐' if p[0] in GOLD else '')
        its = [ITEM.get(i, i) for i in (p[1] if len(p) > 1 and isinstance(p[1], list) else [])]
        ops.append(nm + (f"（{'、'.join(its)}）" if its else ''))
    print('场上：' + '，'.join(ops) + '\n')
