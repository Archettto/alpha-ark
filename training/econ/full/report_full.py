"""Report for a full-control run: training curve, held-out comparison with the rule AI (same seeds), R14 lineups,
decision statistics.   python3 report_full.py <run_dir> <dump_model> <dump_rule> <out.md> [name of the second arm]"""
import json, sys, os, re, statistics as st, collections
run, dm, dr, out = sys.argv[1:5]
N2 = sys.argv[5] if len(sys.argv) > 5 else '原版规则 AI'
import os as _os, importlib.util as _ilu   # ECON_VERSION's data (../version.py; default act3autochess-v3_1 as before)
_vs = _ilu.spec_from_file_location('econ_version', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, dict) else {c['chessId']: c for c in chess}
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values()); BN = {b['bondId']: b['name'] for b in bonds}
NOSTACK = {b['bondId'] for b in bonds if b.get('noStack')}
items = json.load(open(f'{V}/items.json')); items = items if isinstance(items, list) else list(items.values()); IN = {i['id']: i['name'] for i in items}
bossd = json.load(open(f'{V}/bosses.json')); bossd = bossd if isinstance(bossd, list) else list(bossd.values()); BOSSN = {b['bossId']: b['name'] for b in bossd}
TYPES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vocab.json')))['types'] + ['DIY']   # DIY: 选择自编 (ECON_DIY=1, cands.T.DIY)
TYPE_ZH = {'END': '结束', 'BUY': '买', 'SELL': '卖', 'REFRESH': '刷新', 'LEVEL': '升级', 'FREEZE': '锁店', 'FIELD': '上场', 'BENCH': '下场', 'EQUIP': '装备', 'OFFER': '选报价', 'CARD': '选机变卡', 'LINK': '选目标'}
q = lambda a, p: sorted(a)[int(p * (len(a) - 1))] if a else float('nan')
L = []
w = L.append

# ---- training curve
log = [l for l in open(os.path.join(run, 'log.txt'), encoding='utf-8')]
curve = [(int(re.search(r'iter (\d+)', l).group(1)), float(re.search(r'greedy eval 200: R ([\d.-]+) median ([\d.-]+)', l).group(2))) for l in log if 'greedy eval' in l]
w('# 全决策经济模型：训练结果\n')
w(f'训练 {len(log)} 轮 PPO（每轮 400 局），每 10 轮在固定的 200 个种子上做一次贪心评估。\n')
w('| 轮次 | ' + ' | '.join(str(i) for i, _ in curve) + ' |'); w('|---|' + '---|' * len(curve)); w('| 贪心评估中位数 | ' + ' | '.join(f'{m:.1f}' for _, m in curve) + ' |\n')

def games(d): return {g['seed']: g for g in json.load(open(os.path.join(d, 'games.json')))['games'] if not g.get('err')}
gm, gr = games(dm), games(dr)
seeds = sorted(set(gm) & set(gr))
rm = [gm[s]['R'] for s in seeds]; rr = [gr[s]['R'] for s in seeds]
w(f'## 留出种子对比（{len(seeds)} 局，种子 9,300,000 起，模型贪心 vs {N2}，同种子）\n')
w('| | 平均 | 10% | 25% | 中位数 | 75% | 90% | 最高 |'); w('|---|---|---|---|---|---|---|---|')
for name, a in (('模型', rm), (N2, rr)):
    w(f"| {name} | {st.mean(a):.1f} | {q(a,.1):.1f} | {q(a,.25):.1f} | **{q(a,.5):.1f}** | {q(a,.75):.1f} | {q(a,.9):.1f} | {max(a):.1f} |")
wins = sum(1 for a, b in zip(rm, rr) if a > b)
w(f'\n模型在 {wins}/{len(seeds)} 局中分数更高。\n')

def lineups(d): return {g['seed']: g for g in json.load(open(os.path.join(d, 'lineups.json')))}
lm, lr = lineups(dm), lineups(dr)
def at(g, r): return next((x for x in g['lineup'] if x['r'] == r), None)
def stats(Lx, r):
    X = [at(g, r) for g in Lx.values() if at(g, r)]
    if not X: return None
    lay = [sum(v[2] for b, v in x['bonds'].items() if v[1] >= 1) for x in X]
    return dict(lvl=q([x['lvl'] for x in X], .5), elite=q([sum(1 for p in x['per'] if p['elite']) for x in X], .5), layers=q(lay, .5), layers90=q(lay, .9),
                nb=q([sum(1 for b, v in x['bonds'].items() if v[1] >= 1 and b not in NOSTACK) for x in X], .5), n6=st.mean(1 if any(v[1] >= 2 and b in BN and b not in NOSTACK and v[0] >= 6 for b, v in x['bonds'].items()) else 0 for x in X))
w('## 后期阵容统计（第 10 / 12 / 14 回合布阵结束，中位数）\n')
w('| | 回合 | 商店等级 | 场上精锐 | 激活盟约总层数（中位 / 90%） | 激活的叠层盟约数 | 有 6 人核心盟约的比例 |'); w('|---|---|---|---|---|---|---|')
for name, Lx in (('模型', lm), (N2, lr)):
    for r in (10, 12, 14):
        s = stats(Lx, r)
        if s: w(f"| {name} | {r} | {s['lvl']} | {s['elite']} | {s['layers']} / {s['layers90']} | {s['nb']} | {100*s['n6']:.0f}% |")
w('')
def arche(Lx):
    a = collections.defaultdict(list)
    for g in Lx.values():
        x = at(g, 14)
        if not x: continue
        act = sorted(((v[2], b) for b, v in x['bonds'].items() if v[1] >= 1 and b not in NOSTACK), reverse=True)
        a[' + '.join(BN.get(b, b) for _, b in act[:2]) or '无'].append(x['score']['total'])
    return a
for name, Lx in (('模型', lm), (N2, lr)):
    a = arche(Lx); n = sum(len(v) for v in a.values())
    w(f'**{name}的流派**（第 14 回合层数最多的两个激活盟约）：' + '；'.join(f'{k} {100*len(v)/n:.0f}%（均分 {st.mean(v):.0f}）' for k, v in sorted(a.items(), key=lambda kv: -len(kv[1]))[:8]) + '\n')

def show(g, x):
    w(f"- 种子 {g['seed']}，领袖 {BOSSN.get(x.get('boss'), x.get('boss'))}（{x.get('bossPair')}），**{x['score']['total']:.1f} 分** = 伤害 {x['score']['dmg']:.1f} + 生存 {x['score']['surv']:.1f} − {x['score']['pen']:.1f}，商店 {x['lvl']} 级")
    w('  - 盟约：' + '，'.join(f"{BN.get(b, b)} {v[0]}人 {v[2]}层" for b, v in sorted(x['bonds'].items(), key=lambda kv: (-kv[1][1], -kv[1][2])) if v[1]))
    itm = {k: ids for k, cid, d, ids in x['board']}
    for p in sorted(x['per'], key=lambda p: -p['dmg'])[:6]:
        eq = '、'.join(IN.get(i, i) for i in itm.get(p['tile'], []))
        src = '；'.join(f"{s['k']}" + (f" 攻+{round(100*s['atk'])}%" if s.get('atk') else '') + (f" 攻速+{round(s['aspd'])}" if s.get('aspd') else '') + (f" 伤害×{s['amp']:.2f}" if abs(s.get('amp', 1) - 1) > 0.005 else '') + (f" 附伤{s['rider']:.2f}" if s.get('rider') else '') for s in p.get('src', []))
        w(f"  - {p['name']}{'★' if p['elite'] else ''}：DPS {p.get('dps', 0)}，伤害分 {p['dmg']:.1f}{('，装备 ' + eq) if eq else ''}{('（' + src + '）') if src else ''}")
for name, Lx in (('模型', lm), (N2, lr)):
    R14 = sorted([(g, at(g, 14)) for g in Lx.values() if at(g, 14)], key=lambda gx: -gx[1]['score']['total'])
    w(f'## {name}：分数最高的 3 局\n')
    for g, x in R14[:3]: show(g, x)
    w(f'\n## {name}：中位附近的 2 局\n')
    mid = len(R14) // 2
    for g, x in R14[mid - 1: mid + 1]: show(g, x)
    w('')

# ---- decision statistics (chosen candidate types per game)
def decisions(d):
    import numpy as np
    meta = json.load(open(os.path.join(d, 'games.json')))
    kc = np.fromfile(os.path.join(d, 'kc.i32'), dtype=np.int32); a = np.fromfile(os.path.join(d, 'a.i16'), dtype=np.int16).astype(np.int64)
    ct = np.fromfile(os.path.join(d, 'ct.u8'), dtype=np.uint8)
    off = np.concatenate([[0], np.cumsum(kc)[:-1]])
    chosen = ct[off + a]; n = len(meta['games'])
    return {TYPES[t]: (chosen == t).sum() / n for t in range(len(TYPES))}
try:
    dmd, drd = decisions(dm), decisions(dr)
    w('## 每局平均决策次数\n'); w(f'| 决策 | 模型 | {N2} |'); w('|---|---|---|')
    for t in TYPES:
        if t != 'DIY' or dmd[t] or drd[t]: w(f'| {TYPE_ZH.get(t, t)} | {dmd[t]:.1f} | {drd[t]:.1f} |')
except Exception as e:
    w(f'（决策统计失败：{e}）')
open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L[:40]))
