"""选择自编 (ECON_DIY=1) statistics of env_full.mjs output dirs: what the seat brought, and where the brought 自选 pieces
showed up afterwards (shop BUY candidates by 调度中心 level, reward offers, the hand / board), from games.json `diy` and the
trajectory arrays (a candidate is a 自选 piece when its A is a DIY slot of the vocab; the 调度中心 level is the
observation's column 18 × 6, GarrisonFarm's encoding).
python3 diy_stats.py <out_dir> [<out_dir> ...]      (ECON_VERSION as the run)"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util as _ilu
_vs = _ilu.spec_from_file_location('econ_version', os.path.join(os.path.dirname(HERE), 'version.py')); version = _ilu.module_from_spec(_vs); _vs.loader.exec_module(version)
V = json.load(open(version.econ_path('full/vocab.json'), encoding='utf-8'))
TYPES = V['types'] + ['DIY']
T = {t: i for i, t in enumerate(TYPES)}
DIYA = {i + 1: c for i, c in enumerate(V['chess']) if '_diy' in c}
TIER = {a: int(c.split('_')[2]) for a, c in DIYA.items()}           # chess_char_<tier>_diyN_<a|b>
try:
    _DIY = json.load(open(os.path.join(version.data_dir(), 'backups.json'), encoding='utf-8'))['diy']
    OPS, PROTO = _DIY['operators'], {c for v in _DIY['prototypes'].values() for c in v}
except (OSError, KeyError):
    OPS, PROTO = {}, set()
name = lambda c: OPS.get(c, {}).get('name', c)


def one(d):
    meta = json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))
    G = [g for g in meta['games'] if not g.get('err')]
    D, N = meta['D'], meta['N']
    rd = lambda f, dt: np.fromfile(os.path.join(d, f), dt)
    kc = rd('kc.i32', np.int32); off = np.concatenate([[0], np.cumsum(kc)[:-1]]); a = rd('a.i16', np.int16)
    ct, cA, rnd = rd('ct.u8', np.uint8), rd('cA.u16', np.uint16), rd('round.i16', np.int16)
    obs = np.memmap(os.path.join(d, 'obs.f16'), np.float16, 'r', shape=(N, D))
    out = collections.OrderedDict()
    P = [g['diy']['picks'] for g in G if g.get('diy') and g['diy'].get('picks') is not None]
    n5 = [sum(1 for p in x if p[0] == 5) for x in P]; n6 = [sum(1 for p in x if p[0] == 6) for x in P]
    out['games'] = len(G); out['with bring record'] = len(P)
    out['brought (tier 5 / tier 6), games'] = {f'{i}+{j}': sum(1 for x, y in zip(n5, n6) if (x, y) == (i, j)) for i in range(3) for j in range(3) if any((x, y) == (i, j) for x, y in zip(n5, n6))}
    out['mean brought tier 5 / 6'] = [round(float(np.mean(n5)), 3) if P else 0, round(float(np.mean(n6)), 3) if P else 0]
    ops = collections.Counter((p[0], name(p[1]), p[2] + 1, p[1] in PROTO) for x in P for p in x)
    out['top picks (tier, operator, skill)'] = [f'{t}阶 {n} S{s}{" 原型" if pr else ""}: {c}' for (t, n, s, pr), c in ops.most_common(12)]
    out['distinct operators brought'] = len({p[1] for x in P for p in x})
    # where the brought pieces appear
    seen = collections.Counter(); lvl_buy = {5: collections.Counter(), 6: collections.Counter()}; lvl_off = {5: collections.Counter(), 6: collections.Counter()}; chosen = collections.Counter()
    leak = 0; per_game_buy = []
    for g in G:
        s, n = g['start'], g['n']; brought = bool(g.get('diy') and g['diy'].get('picks'))
        nb = 0
        for i in range(s, s + n):
            o, k = off[i], kc[i]
            for j in range(o, o + k):
                A = int(cA[j])
                if A not in DIYA or ct[j] == T['DIY']: continue
                if not brought: leak += 1
                tn = TYPES[ct[j]]; seen[tn] += 1
                if ct[j] == T['BUY']: lvl_buy[TIER[A]][int(round(float(obs[i, 18]) * 6))] += 1; nb += 1
                if ct[j] == T['OFFER']: lvl_off[TIER[A]][int(round(float(obs[i, 18]) * 6))] += 1
                if j == o + a[i]: chosen[f'{tn} 第{int(rnd[i])}回合' if tn in ('BUY', 'OFFER') else tn] += 1
        per_game_buy.append(nb)
    out['自选-piece candidates by type'] = dict(seen)
    out['BUY candidates of a brought piece by 调度中心 level (tier 5)'] = dict(sorted(lvl_buy[5].items()))
    out['BUY candidates of a brought piece by 调度中心 level (tier 6)'] = dict(sorted(lvl_buy[6].items()))
    out['OFFER candidates of a brought piece by 调度中心 level (tier 5)'] = dict(sorted(lvl_off[5].items()))
    out['OFFER candidates of a brought piece by 调度中心 level (tier 6)'] = dict(sorted(lvl_off[6].items()))
    dr = collections.Counter()
    for g in G:
        for k, v in ((g.get('diy') or {}).get('draws') or {}).items(): dr[k] += v
    out['pool draws of a brought piece (shop / reward / grant, tier)'] = dict(sorted(dr.items()))
    out['chosen 自选-piece actions'] = dict(sorted(chosen.items(), key=lambda x: -x[1])[:20])
    out['自选-piece candidates in games that brought nothing (must be 0)'] = leak
    out['games with a brought piece in the shop'] = sum(1 for x in per_game_buy if x)
    if any(g.get('real') for g in G):
        R = [g['real'] for g in G if g.get('real')]
        out['real: dead / FA win / HC clear'] = [round(float(np.mean([bool(r[k]) for r in R])), 3) for k in ('dead', 'win', 'hcl')]
    out['R mean'] = round(float(np.mean([g['R'] for g in G])), 3) if G else 0
    return out


if __name__ == '__main__':
    for d in sys.argv[1:]:
        print(f'== {d}')
        for k, v in one(d).items(): print(f'  {k}: {v}')
