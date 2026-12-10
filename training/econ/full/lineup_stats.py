"""Actions per prep and final lineups of economy runs (env_full.mjs `dump` mode: games.json + lineups.json + the step arrays).
python3 lineup_stats.py <round> <label>=<run_dir> [...]   → Markdown on stdout
  * actions: the chosen candidate type of every decision step (a.i16 into ct.u8 via kc.i32), per game and per round (per game
    still in play that round); forced steps (one candidate) count too
  * lineup at the end of <round>'s prep (14 = the Final Assault prep): main core bond (the core bond with the most layers, ties →
    more members), add-on bonds, layers (the permanent ones, summed over bonds), elites, shop level"""
import json, sys, collections, numpy as np
import os as _os, importlib.util as _ilu   # ECON_VERSION's data (../version.py; default act3autochess-v3_1 as before)
_vs = _ilu.spec_from_file_location('econ_version', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, list) else list(chess.values())
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
BN = {b['bondId']: b['name'] for b in bonds}; CORE = {b['bondId'] for b in bonds if b.get('isCore')}
GOLD = {c['chessId'] for c in chess if c.get('isGolden')}
TYPES = ['END', 'BUY', 'SELL', 'REFRESH', 'LEVEL', 'FREEZE', 'FIELD', 'BENCH', 'EQUIP', 'OFFER', 'CARD', 'LINK', 'DIY']
ZH = dict(END='结束', BUY='购买', SELL='出售', REFRESH='刷新', LEVEL='升本', FREEZE='冻结', FIELD='上场', BENCH='下场', EQUIP='装备', OFFER='选赠品', CARD='选卡', LINK='选目标', DIY='选择自编')
R = int(sys.argv[1]); arms = [a.split('=', 1) for a in sys.argv[2:]]
mean = lambda v: sum(v) / max(1, len(v))
med = lambda v: sorted(v)[len(v) // 2] if v else 0

def actions(d):
    h = json.load(open(f'{d}/games.json')); kc = np.fromfile(f'{d}/kc.i32', np.int32); a = np.fromfile(f'{d}/a.i16', np.int16)
    ct = np.fromfile(f'{d}/ct.u8', np.uint8); rd = np.fromfile(f'{d}/round.i16', np.int16)
    off = np.cumsum(kc) - kc; t = ct[off + a]
    per_round = collections.defaultdict(collections.Counter); alive = collections.Counter(); per_game = collections.Counter(); ng = 0
    for g in h['games']:
        if g.get('err'): continue
        ng += 1; s, n = g['start'], g['n']
        for r in set(rd[s:s + n].tolist()): alive[r] += 1
        for ti, r in zip(t[s:s + n].tolist(), rd[s:s + n].tolist()): per_round[r][TYPES[ti]] += 1; per_game[TYPES[ti]] += 1
    return ng, per_game, per_round, alive

def lineups(d):
    L = json.load(open(f'{d}/lineups.json')); out = []
    for g in L:
        x = next((x for x in g['lineup'] if x['r'] == R), None)
        if x: out.append(dict(x, seed=g['seed']))
    return len(L), out

def reals(d):
    return {g['seed']: g['real'] for g in json.load(open(f'{d}/games.json'))['games'] if g.get('real') and not g.get('err')}

A = {lab: actions(d) for lab, d in arms}; Lu = {lab: lineups(d) for lab, d in arms}; RE = {lab: reals(d) for lab, d in arms}
labs = [l for l, _ in arms]
P = print
P('## 每局操作次数（平均）\n')
P('| 操作 | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
for ty in [t for t in TYPES if t != 'DIY' or any(A[l][1]['DIY'] for l in labs)] + ['合计（不含结束）']:   # DIY only for ECON_DIY runs
    row = []
    for l in labs:
        ng, pg, _, _ = A[l]
        v = sum(c for k, c in pg.items() if k != 'END') if ty.startswith('合计') else pg[ty]
        row.append(f'{v / ng:.1f}')
    P(f'| {ZH.get(ty, ty)} | ' + ' | '.join(row) + ' |')
P('\n## 每回合操作次数（不含结束，按当回合还在局里的局数平均）\n')
P('| 回合 | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
for r in range(1, 16):
    row = []
    for l in labs:
        _, _, pr, al = A[l]
        row.append(f'{sum(c for k, c in pr[r].items() if k != "END") / al[r]:.1f}' if al[r] else '–')
    P(f'| {r} | ' + ' | '.join(row) + ' |')
P('\n## 每回合的升本 / 刷新 / 购买 / 出售（每局平均）\n')
P('| 回合 | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
for r in range(1, 16):
    row = []
    for l in labs:
        _, _, pr, al = A[l]
        row.append(' / '.join(f'{pr[r][k] / al[r]:.2f}' for k in ('LEVEL', 'REFRESH', 'BUY', 'SELL')) if al[r] else '–')
    P(f'| {r} | ' + ' | '.join(row) + ' |')

P(f'\n## 第 {R} 回合休整期结束时的阵容\n')
P('| | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
def lay(x): return sum(v[2] for v in x['bonds'].values())
rows = [('到达的局数', lambda n, X: f'{len(X)} / {n}'),
        ('商店等级（平均）', lambda n, X: f"{mean([x['lvl'] for x in X]):.2f}"),
        ('场上人数', lambda n, X: f"{mean([len(x['board']) for x in X]):.2f}"),
        ('场上精锐', lambda n, X: f"{mean([sum(b[1] in GOLD for b in x['board']) for x in X]):.2f}"),
        ('总层数 中位数（四分位）', lambda n, X: f"{med([lay(x) for x in X]):.0f}（{sorted(lay(x) for x in X)[len(X) // 4]:.0f}–{sorted(lay(x) for x in X)[3 * len(X) // 4]:.0f}）" if X else '–'),
        ('总层数 > 350', lambda n, X: f"{100 * mean([lay(x) > 350 for x in X]):.0f}%"),
        ('激活的叠层盟约数', lambda n, X: f"{mean([sum(1 for b, v in x['bonds'].items() if v[1] > 0 and v[2] > 0) for x in X]):.2f}")]
for name, f in rows: P(f'| {name} | ' + ' | '.join(f(*Lu[l]) for l in labs) + ' |')

def main_core(x):
    c = [(v[2], v[0], b) for b, v in x['bonds'].items() if b in CORE]
    return max(c)[2] if c else None
P('\n### 主盟约（层数最多的核心盟约）：占比 / 层数中位数 / 平均人数\n')
names = collections.Counter(main_core(x) for l in labs for x in Lu[l][1])
P('| 主盟约 | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
for b, _ in names.most_common():
    row = []
    for l in labs:
        X = [x for x in Lu[l][1] if main_core(x) == b]
        pct = f"{100 * len(X) / max(1, len(Lu[l][1])):.0f}%"
        row.append((pct if b is None else f"{pct} / {med([x['bonds'][b][2] for x in X]):.0f} / {mean([x['bonds'][b][0] for x in X]):.1f}") if X else '–')
    P(f"| {BN.get(b, b) if b else '无'} | " + ' | '.join(row) + ' |')
P('\n### 附加盟约（激活 = 档位 > 0）：激活占比 / 激活时层数中位数\n')
addon = collections.Counter(b for l in labs for x in Lu[l][1] for b, v in x['bonds'].items() if b not in CORE and v[1] > 0)
P('| 盟约 | ' + ' | '.join(labs) + ' |'); P('|---|' + '---|' * len(labs))
for b, _ in addon.most_common(12):
    row = []
    for l in labs:
        X = [x['bonds'][b] for x in Lu[l][1] if b in x['bonds'] and x['bonds'][b][1] > 0]
        row.append(f"{100 * len(X) / max(1, len(Lu[l][1])):.0f}% / {med([v[2] for v in X]):.0f}" if X else '–')
    P(f'| {BN.get(b, b)} | ' + ' | '.join(row) + ' |')
P('\n### 常见组合（主盟约 + 层数最多的两个附加盟约），各列前 6\n')
for l in labs:
    def combo(x):
        ad = sorted(((v[2], b) for b, v in x['bonds'].items() if b not in CORE and v[1] > 0 and v[2] > 0), reverse=True)[:2]
        return ' + '.join([BN.get(main_core(x), '无')] + [BN[b] for _, b in sorted(ad, key=lambda t: t[1])])
    c = collections.Counter(combo(x) for x in Lu[l][1]); n = len(Lu[l][1])
    P(f'- **{l}**：' + '；'.join(f'{k} {100 * v / n:.0f}%' for k, v in c.most_common(6)))

if any(RE[l] for l in labs):
    P('\n### 按主盟约的结果（真实战斗，到达第 14 回合的局）：局数 / 突袭通过 / 打穿核心\n')
    P('| 主盟约 | ' + ' | '.join(l for l in labs if RE[l]) + ' |'); P('|---|' + '---|' * sum(1 for l in labs if RE[l]))
    for b, _ in names.most_common():
        row = []
        for l in labs:
            if not RE[l]: continue
            X = [RE[l][x['seed']] for x in Lu[l][1] if main_core(x) == b and x['seed'] in RE[l]]
            row.append(f"{len(X)} / {100 * mean([r['win'] for r in X]):.0f}% / {100 * mean([r['hcl'] for r in X]):.0f}%" if X else '–')
        P(f"| {BN.get(b, b) if b else '无'} | " + ' | '.join(row) + ' |')
    P('\n### 按第 14 回合总层数的结果（真实战斗）：局数 / 突袭通过 / 进入核心 / 打穿核心\n')
    bins = [(0, 300), (300, 500), (500, 700), (700, 900), (900, 99999)]
    P('| 总层数 | ' + ' | '.join(l for l in labs if RE[l]) + ' |'); P('|---|' + '---|' * sum(1 for l in labs if RE[l]))
    for lo, hi in bins:
        row = []
        for l in labs:
            if not RE[l]: continue
            X = [RE[l][x['seed']] for x in Lu[l][1] if lo <= lay(x) < hi and x['seed'] in RE[l]]
            row.append(f"{len(X)} / {100 * mean([r['win'] for r in X]):.0f}% / {100 * mean([r['hid'] for r in X]):.0f}% / {100 * mean([r['hcl'] for r in X]):.0f}%" if X else '–')
        P(f"| {lo}–{hi if hi < 99999 else ''} | " + ' | '.join(row) + ' |')
