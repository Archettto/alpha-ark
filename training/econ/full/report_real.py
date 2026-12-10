"""Real-battle comparison of two economy models on the same seeds (ECON_REAL=1 games.json, paired by seed).
python3 report_real.py <dir_a> <dir_b> <out.md> [title]   — a = the reference (e.g. the init model), b = the new model"""
import json, sys, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from real_reward import reward, survived, time_bonus, SURV, FA, HC, TB_ON, TB_DESC
from collections import Counter

def load(d):
    g = json.load(open(f'{d}/games.json', encoding='utf-8'))['games']
    return {x['seed']: x for x in g if x.get('real') and not x.get('err')}

def mcnemar(b, c):   # exact two-sided p for discordant counts b (only A) and c (only B)
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

A, B = load(sys.argv[1]), load(sys.argv[2]); out = sys.argv[3]; title = sys.argv[4] if len(sys.argv) > 4 else ''
seeds = sorted(set(A) & set(B))
mean = lambda v: sum(v) / max(1, len(v))
rows = [
    ('领袖战前阵亡', lambda r: r['dead']),
    ('终局突袭通过', lambda r: r['win']),
    ('进入隐秘核心', lambda r: r['hid']),
    ('隐秘核心打穿', lambda r: r['hcl']),
]
L = [f'# 真实战斗对比 {title}'.rstrip(), '', f'{len(seeds)} 个种子（{seeds[0]}–{seeds[-1]}）配对；A = `{sys.argv[1]}`，B = `{sys.argv[2]}`', '',
     '| | A | B | 只有 A | 只有 B | p（McNemar） |', '|---|---|---|---|---|---|']
for name, f in rows:
    a = [bool(f(A[s]['real'])) for s in seeds]; b = [bool(f(B[s]['real'])) for s in seeds]
    oa = sum(x and not y for x, y in zip(a, b)); ob = sum(y and not x for x, y in zip(a, b))
    L.append(f'| {name} | {sum(a)} ({100 * mean(a):.1f}%) | {sum(b)} ({100 * mean(b):.1f}%) | {oa} | {ob} | {mcnemar(oa, ob):.3g} |')
tb = f'，时间奖励 {TB_DESC}' if TB_ON else ''
L.append(f"| 平均奖励（存活 {SURV:g} + 突袭 {FA:g} + 核心 {HC:g}{tb}） | {mean([reward(A[s]['real']) for s in seeds]):.2f} | {mean([reward(B[s]['real']) for s in seeds]):.2f} | | | |")
if TB_ON:
    # kill times (seconds of the in-game 120 s countdown) of the cleared fights that recorded them; old runs have none
    kt = lambda G, k, ok: [G[s]['real'][k] for s in seeds if G[s]['real'].get(ok) and G[s]['real'].get(k) is not None]
    fm = lambda v: f'{mean(v):.1f} 秒（{len(v)} 局）' if v else '–'
    L.append(f"| 其中时间奖励（平均） | {mean([time_bonus(A[s]['real']) for s in seeds]):.2f} | {mean([time_bonus(B[s]['real']) for s in seeds]):.2f} | | | |")
    L.append(f"| 突袭通过的用时（游戏内秒，倒计时 120） | {fm(kt(A, 'faSec', 'win'))} | {fm(kt(B, 'faSec', 'win'))} | | | |")
    L.append(f"| 核心打穿的用时 | {fm(kt(A, 'hcSec', 'hcl'))} | {fm(kt(B, 'hcSec', 'hcl'))} | | | |")
L.append(f"| 存活的普通回合（平均，满 13） | {mean([survived(A[s]['real']) for s in seeds]):.2f} | {mean([survived(B[s]['real']) for s in seeds]):.2f} | | | |")
L.append(f"| 突袭打掉的血量比例（平均） | {mean([A[s]['real']['fa'] for s in seeds]):.3f} | {mean([B[s]['real']['fa'] for s in seeds]):.3f} | | | |")
L.append(f"| 核心打掉的血量比例（平均） | {mean([A[s]['real']['hc'] for s in seeds]):.3f} | {mean([B[s]['real']['hc'] for s in seeds]):.3f} | | | |")
fl = lambda G: [G[s]['real']['faLp'] for s in seeds if G[s]['real'].get('faLp') is not None]
L.append(f"| 进入突袭时的生命（到达的局） | {mean(fl(A)):.1f} | {mean(fl(B)):.1f} | | | |")
L += ['', '## 阵亡回合', '', '| 回合 | ' + ' | '.join(str(r) for r in range(2, 14)) + ' |', '|---|' + '---|' * 12]
for nm, G in (('A', A), ('B', B)):
    c = Counter(G[s]['real']['round'] for s in seeds if G[s]['real']['dead'])
    L.append(f'| {nm} | ' + ' | '.join(str(c.get(r, 0)) for r in range(2, 14)) + ' |')
L += ['', '## 每回合（休整期开始时的生命 / 结束时的商店等级 / 上场人数，只算还活着的局）', '', '| 回合 | A 生命 | B 生命 | A 商店 | B 商店 | A 上场 | B 上场 | A 局数 | B 局数 |', '|---|---|---|---|---|---|---|---|---|']
for r in range(1, 16):
    def col(G, i):
        v = [t[i] for s in seeds for t in G[s]['real']['lp'] if t[0] == r and len(t) > i]
        return v
    la, lb = col(A, 1), col(B, 1)
    if not la and not lb: continue
    fm = lambda v, k: f'{mean(v):.{k}f}' if v else '–'
    L.append(f'| {r} | {fm(la, 1)} | {fm(lb, 1)} | {fm(col(A, 2), 2)} | {fm(col(B, 2), 2)} | {fm(col(A, 3), 2)} | {fm(col(B, 3), 2)} | {len(la)} | {len(lb)} |')
open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
