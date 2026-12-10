"""Bond shares, layers, builds and operator pick rates of real-battle economy runs on any data version (ECON_VERSION).
Run dirs from `dump` mode (games.json + lineups.json + the step arrays; obs/cd not needed).
python3 lineup_bonds.py <round> <label>=<run_dir> [...]   → Markdown on stdout
  * bonds at the end of <round>'s prep (14 = the Final Assault prep), games still alive then: share of games where the bond is
    active, mean members and layers when active, its share of all layers; the main core bond (most layers) and builds
  * total layers (permanent, summed over bonds): mean / median / share ≥ 350 (the Hidden Core's single-player bar)
  * operators (normal + elite merged): 抓取率 = preps in which it was bought / preps in which a BUY candidate offered it,
    share of games that bought it at least once, share of <round> boards it is on"""
import json, sys, os, collections, numpy as np
import importlib.util as _ilu
_vs = _ilu.spec_from_file_location('econ_version', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, list) else list(chess.values())
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
BN = {b['bondId']: b['name'] for b in bonds}; CORE = {b['bondId'] for b in bonds if b.get('isCore')}
NAME = {c['chessId']: c['name'] for c in chess}; TIER = {c['name']: c['tier'] for c in chess}; CB = {c['name']: [BN.get(b, b) for b in c.get('bonds', [])] for c in chess}
VOC = json.load(open(_ver.econ_path('full/vocab.json')))['chess']
RD = int(sys.argv[1]); arms = [a.split('=', 1) for a in sys.argv[2:]]
mean = lambda v: sum(v) / max(1, len(v)); med = lambda v: sorted(v)[len(v) // 2] if v else 0
P = print

def load(d):
    G = {g['seed']: g for g in json.load(open(f'{d}/games.json'))['games'] if not g.get('err')}
    L = {g['seed']: next((x for x in g['lineup'] if x['r'] == RD), None) for g in json.load(open(f'{d}/lineups.json'))}
    return G, {s: x for s, x in L.items() if x and s in G}

def build(x):
    c = [(v[2], v[0], b) for b, v in x['bonds'].items() if b in CORE and v[1] > 0]; core = max(c)[2] if c else None
    ad = sorted(((v[2], b) for b, v in x['bonds'].items() if b not in CORE and v[1] > 0 and v[2] > 0), reverse=True)[:2]
    return BN.get(core, '无'), ' + '.join([BN.get(core, '无')] + [BN[b] for _, b in sorted(ad, key=lambda t: t[1])])

D = {lab: load(d) for lab, d in arms}
P(f'## 第 {RD} 回合休整期结束时的盟约（只算还活着的局）\n')
P('| 盟约 | 核心? | ' + ' | '.join(f'{l}：激活局占比 / 激活时人数 / 激活时层数 / 层数占比' for l, _ in arms) + ' |'); P('|---|---|' + '---|' * len(arms))
rows = []
for b in BN:
    row = []
    for l, _ in arms:
        G, L = D[l]; act = [x['bonds'][b] for x in L.values() if b in x['bonds'] and x['bonds'][b][1] > 0]
        tot = sum(v[2] for x in L.values() for k, v in x['bonds'].items() if v[1] > 0)
        row.append((len(act) / max(1, len(L)), mean([v[0] for v in act]), mean([v[2] for v in act]), sum(v[2] for v in act) / max(1, tot)))
    rows.append((b, row))
rows.sort(key=lambda t: -t[1][-1][0])
for b, row in rows:
    if all(r[0] == 0 for r in row): continue
    P(f"| {BN[b]} | {'核心' if b in CORE else '附加'} | " + ' | '.join(f'{100 * a:.0f}% / {m:.1f} / {ly:.0f} / {100 * sh:.0f}%' for a, m, ly, sh in row) + ' |')
P('\n## 层数与主核心\n')
for l, _ in arms:
    G, L = D[l]; lay = [sum(v[2] for v in x['bonds'].values() if v[1] > 0) for x in L.values()]
    P(f'- **{l}**（{len(L)} 局活到第 {RD} 回合，共 {len(G)} 局）：总层数 平均 {mean(lay):.0f}、中位 {med(lay):.0f}、≥350 的占 {100 * mean([x >= 350 for x in lay]):.0f}%')
    mc = collections.Counter(build(x)[0] for x in L.values()); bc = collections.Counter(build(x)[1] for x in L.values())
    P('  - 主核心：' + '；'.join(f'{k} {100 * v / len(L):.0f}%' for k, v in mc.most_common(8)))
    P('  - 常见组合：' + '；'.join(f'{k} {100 * v / len(L):.0f}%' for k, v in bc.most_common(6)))

def ops(d, G, L):
    kc = np.fromfile(f'{d}/kc.i32', np.int32); a = np.fromfile(f'{d}/a.i16', np.int16); ct = np.fromfile(f'{d}/ct.u8', np.uint8)
    cA = np.fromfile(f'{d}/cA.u16', np.uint16); rd = np.fromfile(f'{d}/round.i16', np.int16); off = np.cumsum(kc) - kc
    h = json.load(open(f'{d}/games.json'))
    offered = collections.Counter(); bought = collections.Counter(); gb = collections.Counter(); ng = 0
    for g in h['games']:
        if g.get('err'): continue
        ng += 1; s, n = g['start'], g['n']; seen = collections.defaultdict(set); got = collections.defaultdict(set)
        for i in range(s, s + n):
            o, k = off[i], kc[i]; t = ct[o:o + k]; A = cA[o:o + k]; r = int(rd[i])
            for ti, ai in zip(t.tolist(), A.tolist()):
                if ti == 1 and ai: seen[r].add(NAME[VOC[ai - 1]])
            if t[a[i]] == 1 and A[a[i]]: got[r].add(NAME[VOC[A[a[i]] - 1]])
        for r in seen:
            for nm in seen[r]: offered[nm] += 1
            for nm in got[r] & seen[r]: bought[nm] += 1
        for nm in set().union(*got.values()) if got else set(): gb[nm] += 1
    field = collections.Counter(nm for x in L.values() for nm in {NAME[b[1]] for b in x['board']})
    return ng, offered, bought, gb, len(L), field

O = {l: ops(d, *D[l]) for l, d in arms}; ref = arms[-1][0]
NEW = ['镜匠', '截云', '诗怀雅']
P(f'\n## 干员（按 {ref} 第 {RD} 回合上场率排序，前 30，另加新干员）：抓取率 / 买过的局 / 第 {RD} 回合上场\n')
P('| 干员 | 阶 | 盟约 | ' + ' | '.join(l for l, _ in arms) + ' |'); P('|---|---|---|' + '---|' * len(arms))
ng, off_, bo, gb, nb, fi = O[ref]
for nm in [n for n, _ in fi.most_common(30)] + [n for n in NEW if n not in dict(fi.most_common(30))]:
    row = []
    for l, _ in arms:
        n_, o_, b_, g_, nb_, f_ = O[l]
        row.append(f"{100 * b_[nm] / o_[nm]:.0f}% / {100 * g_[nm] / n_:.0f}% / {100 * f_[nm] / max(1, nb_):.0f}%" if o_[nm] else f"– / – / {100 * f_[nm] / max(1, nb_):.0f}%")
    P(f"| {nm}{'（新）' if nm in NEW else ''} | {TIER.get(nm, '')} | {'、'.join(CB.get(nm, []))} | " + ' | '.join(row) + ' |')
if len(arms) >= 2:
    a0 = arms[0][0]; n0, o0, b0, g0, nb0, f0 = O[a0]
    diff = sorted({*fi, *f0}, key=lambda nm: -(fi[nm] / max(1, nb) - f0[nm] / max(1, nb0)))
    P(f'\n### 第 {RD} 回合上场率变化最大（{ref} − {a0}）\n')
    P('- 上升：' + '，'.join(f"{nm} {100 * f0[nm] / max(1, nb0):.0f}% → {100 * fi[nm] / max(1, nb):.0f}%" for nm in diff[:10]))
    P('- 下降：' + '，'.join(f"{nm} {100 * f0[nm] / max(1, nb0):.0f}% → {100 * fi[nm] / max(1, nb):.0f}%" for nm in diff[::-1][:10]))
