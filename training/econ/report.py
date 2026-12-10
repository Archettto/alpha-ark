"""Summarise late-game lineups from env.mjs dump runs.
usage: python3 report.py <lineups.json> [label] [--examples N]
"""
import json, sys, collections, statistics as st

import os
REPO = os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol')))
V = f'{REPO}/data/versions/act3autochess-v3_1'
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, dict) else {c['chessId']: c for c in chess}
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
BN = {b['bondId']: b['name'] for b in bonds}; NOSTACK = {b['bondId'] for b in bonds if b.get('noStack')}
items = json.load(open(f'{V}/items.json')); items = items if isinstance(items, list) else list(items.values()); IN = {i['id']: i['name'] for i in items}
bossd = json.load(open(f'{V}/bosses.json')); bossd = bossd if isinstance(bossd, list) else list(bossd.values()); BOSSN = {b['bossId']: b['name'] for b in bossd}

L = json.load(open(sys.argv[1])); label = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else ''
NEX = int(sys.argv[sys.argv.index('--examples') + 1]) if '--examples' in sys.argv else 5
med = lambda a: sorted(a)[len(a) // 2] if a else float('nan')
def at(g, r): return next((x for x in g['lineup'] if x['r'] == r), None)
R14 = [(g, at(g, 14)) for g in L if at(g, 14)]
print(f'== {label} {len(R14)} games reaching the R14 prep ==')
sc = [x['score']['total'] for g, x in R14]
print(f"score R14: mean {st.mean(sc):.1f} median {med(sc):.1f}  (damage {st.mean(x['score']['dmg'] for g, x in R14):.1f}, survival {st.mean(x['score']['surv'] for g, x in R14):.1f}, late penalty {st.mean(x['score']['pen'] for g, x in R14):.2f})")
for r in (10, 12, 14):
    X = [at(g, r) for g in L if at(g, r)]
    print(f"  R{r}: shop level median {med([x['lvl'] for x in X])} (lv6 {100*st.mean(x['lvl'] >= 6 for x in X):.0f}%), elites on board {med([sum(1 for p in x['per'] if p['elite']) for x in X])}, total layers {med([sum(v[2] for v in x['bonds'].values()) for x in X])}, active stacking bonds {med([sum(1 for b, v in x['bonds'].items() if v[1] >= 1 and b not in NOSTACK) for x in X])}")
# archetype = the two active stacking bonds with the most layers
arch = collections.defaultdict(list)
for g, x in R14:
    act = sorted(((v[2], b) for b, v in x['bonds'].items() if v[1] >= 1 and b not in NOSTACK), reverse=True)
    key = ' + '.join(BN.get(b, b) for _, b in act[:2]) or '无'
    arch[key].append((x['score']['total'], [v for v, _ in act[:2]]))
print('\narchetypes (two most-stacked active bonds) — share, mean score, median layers of the two:')
for k, v in sorted(arch.items(), key=lambda kv: -len(kv[1]))[:12]:
    print(f"  {k:16s} {100*len(v)/len(R14):5.1f}%  score {st.mean(s for s, _ in v):6.1f}  layers {med([l[0] for _, l in v if l])}/{med([l[1] for _, l in v if len(l) > 1])}")
ops = collections.Counter(p['name'] + ('★' if p['elite'] else '') for g, x in R14 for p in x['per'])
print('\nmost fielded at R14:', '，'.join(f'{k} {100*n/len(R14):.0f}%' for k, n in ops.most_common(15)))

def show(g, x):
    print(f"\n- seed {g['seed']}  leader {BOSSN.get(x.get('boss'), x.get('boss'))} (DEF/RES {x.get('bossPair')})  score {x['score']['total']:.1f} = damage {x['score']['dmg']:.1f} + survival {x['score']['surv']:.1f} − {x['score']['pen']:.1f}  shop {x['lvl']}")
    print('  bonds: ' + '，'.join(f"{BN.get(b, b)} {v[0]}人 {v[2]}层{'' if v[1] else '(未激活)'}" for b, v in sorted(x['bonds'].items(), key=lambda kv: (-kv[1][1], -kv[1][2])) if v[1] or v[2] >= 20))
    it = {k: ids for k, cid, d, ids in x['board']}
    for p in sorted(x['per'], key=lambda p: -p['dmg']):
        c = chess.get(p['id'], {}); eq = '、'.join(IN.get(i, i) for i in it.get(p['tile'], []))
        print(f"    {p['name']}{'★' if p['elite'] else ''} {c.get('tier')}阶 {c.get('profession')} {p['type'] or '-'}  伤害分 {p['dmg']:.2f}（倍率 {p['mult']}，攻×{p['atkMul']} 攻速+{p['aspd']} 增伤×{p['amp']} 附伤+{p['extra']}{' 穿透30%' if p.get('pen') else ''}）{('  装备：' + eq) if eq else ''}")
    if x.get('bench'): print('  备战区：' + '、'.join(chess.get(i, {}).get('name', i) + ('★' if chess.get(i, {}).get('isGolden') else '') for i in x['bench']))

srt = sorted(R14, key=lambda gx: -gx[1]['score']['total'])
print('\n== top lineups ==')
for g, x in srt[:NEX]: show(g, x)
print('\n== median lineups ==')
mid = len(srt) // 2
for g, x in srt[max(0, mid - NEX // 2): mid - NEX // 2 + NEX]: show(g, x)
