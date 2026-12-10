"""Readable per-bond zone formulas from zones.json (measure_zones.mjs) → ZONES.md.
For each bond × tier × (member / all-operator part): the median over operators of each zone at every layer count, with a
straight-line fit zone ≈ a + b·L, and the spread across operators (p25–p75 at L = 100). The DAMAGE zone is what is left
after the operator's own ATK and ASPD response (the same residual score5.mjs uses). usage: python3 zone_report.py"""
import json, statistics as st, collections
Z = json.load(open('zones.json')); T = json.load(open('cycle_dps2.json')); LAY = Z['layers']; M = T['mults']
import os
V = os.path.join(os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol'))), 'data/versions/act3autochess-v3_1')
bonds = json.load(open(V + '/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values()); BN = {b['bondId']: b['name'] for b in bonds}
def dps_at(row, m):
    if m <= M[0]: return row[0] * m
    for i in range(1, len(M)):
        if m <= M[i]: f = (m - M[i - 1]) / (M[i] - M[i - 1]); return row[i - 1] + f * (row[i] - row[i - 1])
    return row[-1] + (row[-1] - row[-2]) / (M[-1] - M[-2]) * (m - M[-1])
def aspd_ratio(op, a):
    c = op.get('aspd'); L, v = c['levels'], c['dps']
    if not v[0] > 0: return max(0.2, (100 + a) / 100)
    y = [x / v[0] for x in v]
    return max(0.2, y[0] + (y[1] - y[0]) * (a - L[0]) / (L[1] - L[0]) if a <= L[1] else y[1] + (y[2] - y[1]) * (a - L[1]) / (L[2] - L[1]))
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for tk, op in Z['ops'].items():
    if op.get('err') or not op['base']['main'] > 0 or tk not in T['ops']: continue
    row = T['ops'][tk]['t']['300/30']; t1 = dps_at(row, 1)
    for b, tiers in op['bonds'].items():
        who = '成员' if b in op['own'] else '全员效果'
        for ti, rows in tiers.items():
            for r in rows:
                pred = (dps_at(row, r['atk']) / t1 if t1 > 0 else r['atk']) * aspd_ratio(T['ops'][tk], r['aspd'])
                amp = min(10, max(0.3, r['main'] / pred)) if pred > 0 else 1
                rid = sum(v for v in r['rider'].values())
                agg[(b, ti, who)][r['L']].append((100 * (r['atk'] - 1) * (1 + (op['base'].get('selfPct') or 0)), r['aspd'], amp, rid, r['pen']))
def lin(ys):
    xs = LAY; mx, my = st.mean(xs), st.mean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx; return my - b * mx, b
def fmt(a, b, unit=''):
    if abs(b) < 1e-4: return f'{a:.2f}{unit}'
    return f'{a:.2f} {"+" if b >= 0 else "−"} {abs(b):.4f}·L{unit}'
out = ['# 盟约乘区公式（模拟器实测拟合）', '',
       '每名干员单独对 1 个木桩（防御 300、法抗 30）打 90 秒，盟约分别设为 3 人 / 6 人档、0–300 层，从模拟器里直接读干员的攻击、攻速，',
       '攻击 +% 是局外加攻（盟约 + 装备，彼此相加），已按既定规则还原为不被技能稀释的值：模拟器里盟约和技能加攻相加，测到的倍率 r 换算为 (r − 1) ×（1 + 该干员技能自带的平均加攻），后者由 measure_cal.mjs 校准；',
       '伤害区 = 扣掉攻击和攻速后剩下的倍率（含命中时的乘区、技力类效果），附带 = 盟约附带伤害 ÷ 攻击 ÷ 秒（法术按法抗 30 测）。',
       '下表是所有干员的中位数和直线拟合（L = 层数）；打分时每名干员用**自己的**实测曲线，不用这张表，除非它没有测过（调和、未测干员）。',
       '括号里是 L = 100 时各干员的 25%–75% 分位，体现不同干员之间的差别。', '',
       '| 盟约 | 档 | 对象 | 干员数 | 攻击 +% | 攻速 + | 伤害区 × | 附带（×攻击/秒） | 无视防御/法抗 |', '|---|---|---|---|---|---|---|---|---|']
for (b, ti, who), byL in sorted(agg.items(), key=lambda kv: (BN.get(kv[0][0], kv[0][0]), kv[0][1], kv[0][2])):
    n = len(byL[0])
    if n < 3: continue
    medz = [[st.median(x[i] for x in byL[L]) for i in range(5)] for L in LAY]
    if all(abs(m[0]) < 0.1 and abs(m[1]) < 0.5 and abs(m[2] - 1) < 0.02 and m[3] < 0.005 for m in medz): continue
    cells = []
    for i, unit in ((0, '%'), (1, ''), (2, ''), (3, '')):
        a, bb = lin([m[i] for m in medz]); vals = sorted(x[i] for x in byL[100])
        spread = f' ({vals[len(vals) // 4]:.2f}–{vals[3 * len(vals) // 4]:.2f})' if i in (0, 2) else ''
        if i == 0: spread = f' ({vals[len(vals) // 4]:.0f}–{vals[3 * len(vals) // 4]:.0f})'
        cells.append((fmt(a, bb, '') if i else fmt(a, bb, '')) + spread)
    out.append(f"| {BN.get(b, b)} | {'3 人' if ti == '1' else '6 人'} | {who} | {n} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {medz[-1][4]:.0%} |")
out += ['', '突袭的攻速是 50 层起全员 +50 的阶跃，表里的直线只是近似。卡西米尔的攻击按「每次有干员部署 +20%，至多 50% + 1%×层数」，开场全队部署，用 min(上限, 20% × 场上人数)。萨尔贡、谢拉格、维多利亚、突袭成员攻击、阿戈尔、灵巧光环、乌萨斯临时层用公式（单人对木桩测不出），见 `score6.mjs` 文件头。']
open('ZONES.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
