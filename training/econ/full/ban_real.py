"""Real-battle runs (env_full.mjs dump + ECON_REAL=1) split by the match's greyed bonds, and operator pick / field rates.
python3 ban_real.py <bans.json> <label>=<run_dir> [...]   → Markdown on stdout
  * bans.json: per-seed draw (runs/bans_9300000.json); a run made with ECON_HARDBAN=1 (games.json hardBan) counts as 两个都灰
  * groups: 都没灰 / 只灰精准 / 只灰奥术 / 两个都灰 (× 莱塔尼亚 in the picked core group or not): games, death before the FA,
    FA cleared, Hidden Core cleared, mean reward (real_reward.py), layers at the end of the round-14 prep, top builds
  * operators (by name, normal + elite merged): 抓取率 = preps in which it was bought / preps in which a BUY candidate offered it
    (in the shop and affordable with bench space), share of games bought at least once, share of round-14 boards it is on"""
import json, sys, os, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_reward import reward
import os as _os, importlib.util as _ilu   # ECON_VERSION's data (../version.py; default act3autochess-v3_1 as before)
_vs = _ilu.spec_from_file_location('econ_version', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, list) else list(chess.values())
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
BN = {b['bondId']: b['name'] for b in bonds}; CORE = {b['bondId'] for b in bonds if b.get('isCore')}
NAME = {c['chessId']: c['name'] for c in chess}; TIER = {c['name']: c['tier'] for c in chess}; CB = {c['name']: [BN.get(b, b) for b in c.get('bonds', [])] for c in chess}
VOC = json.load(open(_ver.econ_path('full/vocab.json')))['chess']   # the version's vocab (V3_1: full/vocab.json as before)
B = {b['seed']: b for b in json.load(open(sys.argv[1]))}; arms = [a.split('=', 1) for a in sys.argv[2:]]
mean = lambda v: sum(v) / max(1, len(v)); med = lambda v: sorted(v)[len(v) // 2] if v else 0
P = print

def load(d):
    h = json.load(open(f'{d}/games.json')); G = {g['seed']: g for g in h['games'] if g.get('real') and not g.get('err')}
    L = {g['seed']: next((x for x in g['lineup'] if x['r'] == 14), None) for g in json.load(open(f'{d}/lineups.json'))}
    return h, G, L

def group(seed, g):
    b = B.get(seed); d = b['drawn'] if b else []
    p, a = ('精准' in d, '奥术' in d) if not g.get('hardBan') else (True, True)
    k = '两个都灰' if p and a else '只灰精准' if p else '只灰奥术' if a else '都没灰'
    return k, ('莱塔尼亚' in b['choice'][0]) if b else None

def build(x):
    c = [(v[2], v[0], b) for b, v in x['bonds'].items() if b in CORE]; core = max(c)[2] if c else None
    ad = sorted(((v[2], b) for b, v in x['bonds'].items() if b not in CORE and v[1] > 0 and v[2] > 0), reverse=True)[:2]
    return ' + '.join([BN.get(core, '无')] + [BN[b] for _, b in sorted(ad, key=lambda t: t[1])])

D = {lab: load(d) for lab, d in arms}
P('## 按置灰分组（真实战斗）：局数 / 领袖战前阵亡 / 突袭通过 / 打穿核心 / 平均奖励 / 第 14 回合层数中位\n')
P('| 分组 | ' + ' | '.join(l for l, _ in arms) + ' |'); P('|---|' + '---|' * len(arms))
for k in ('都没灰', '只灰精准', '只灰奥术', '两个都灰', '全部'):
    for leth in (None, True, False):
        row = []
        for l, _ in arms:
            h, G, L = D[l]
            ss = [s for s, g in G.items() if (k == '全部' or group(s, g)[0] == k) and (leth is None or group(s, g)[1] == leth)]
            if not ss: row.append('–'); continue
            r = [G[s]['real'] for s in ss]; lay = [sum(v[2] for v in L[s]['bonds'].values()) for s in ss if L.get(s)]
            row.append(f"{len(ss)} / {100 * mean([x['dead'] for x in r]):.0f}% / {100 * mean([x['win'] for x in r]):.0f}% / {100 * mean([x['hcl'] for x in r]):.0f}% / {mean([reward(x) for x in r]):.1f} / {med(lay):.0f}")
        if all(c == '–' for c in row): continue
        if k == '全部' and leth is not None: continue
        P(f"| {k}{'' if leth is None else '·有莱塔尼亚' if leth else '·无莱塔尼亚'} | " + ' | '.join(row) + ' |')

P('\n## 各分组第 14 回合最常见的组合（前 4）\n')
for k in ('都没灰', '只灰精准', '只灰奥术', '两个都灰'):
    for l, _ in arms:
        h, G, L = D[l]; X = [L[s] for s, g in G.items() if group(s, g)[0] == k and L.get(s)]
        if not X: continue
        c = collections.Counter(build(x) for x in X)
        P(f'- {k} · **{l}**（{len(X)} 局）：' + '；'.join(f'{b} {100 * v / len(X):.0f}%' for b, v in c.most_common(4)))

def ops(d, G, L):
    kc = np.fromfile(f'{d}/kc.i32', np.int32); a = np.fromfile(f'{d}/a.i16', np.int16); ct = np.fromfile(f'{d}/ct.u8', np.uint8)
    cA = np.fromfile(f'{d}/cA.u16', np.uint16); rd = np.fromfile(f'{d}/round.i16', np.int16); off = np.cumsum(kc) - kc
    h = json.load(open(f'{d}/games.json'))
    offered = collections.Counter(); bought = collections.Counter(); games_bought = collections.Counter(); ng = 0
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
        for nm in set().union(*got.values()) if got else set(): games_bought[nm] += 1
    boards = [x for x in L.values() if x]; field = collections.Counter(nm for x in boards for nm in {NAME[b[1]] for b in x['board']})
    return ng, offered, bought, games_bought, len(boards), field

O = {l: ops(d, D[l][1], D[l][2]) for l, d in arms}
ref = arms[-1][0]
P(f'\n## 干员（按 {ref} 第 14 回合上场率排序，前 30）：抓取率 / 买过的局 / 第 14 回合上场\n')
P('| 干员 | 阶 | 盟约 | ' + ' | '.join(l for l, _ in arms) + ' |'); P('|---|---|---|' + '---|' * len(arms))
ng, off_, bo, gb, nb, fi = O[ref]
for nm, _ in fi.most_common(30):
    row = []
    for l, _ in arms:
        n_, o_, b_, g_, nb_, f_ = O[l]
        row.append(f"{100 * b_[nm] / o_[nm]:.0f}% / {100 * g_[nm] / n_:.0f}% / {100 * f_[nm] / max(1, nb_):.0f}%" if o_[nm] else f"– / – / {100 * f_[nm] / max(1, nb_):.0f}%")
    P(f"| {nm} | {TIER.get(nm, '')} | {'、'.join(CB.get(nm, []))} | " + ' | '.join(row) + ' |')
if len(arms) >= 2:
    a0 = arms[-2][0]; n0, o0, b0, g0, nb0, f0 = O[a0]
    diff = sorted({*fi, *f0}, key=lambda nm: -(fi[nm] / max(1, nb) - f0[nm] / max(1, nb0)))
    P(f'\n### 第 14 回合上场率变化最大（{ref} − {a0}）\n')
    P('- 上升：' + '，'.join(f"{nm} {100 * f0[nm] / max(1, nb0):.0f}% → {100 * fi[nm] / max(1, nb):.0f}%" for nm in diff[:10]))
    P('- 下降：' + '，'.join(f"{nm} {100 * f0[nm] / max(1, nb0):.0f}% → {100 * fi[nm] / max(1, nb):.0f}%" for nm in diff[::-1][:10]))
