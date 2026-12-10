"""Readable replays of traced games (env_full.mjs with ECON_TRACE=1 → traces.json).
python3 trace_report.py <traces.json> <out.md> <seed> [seed…]"""
import json, sys, re
import os as _os, importlib.util as _ilu   # ECON_VERSION's data (../version.py; default act3autochess-v3_1 as before)
_vs = _ilu.spec_from_file_location('econ_version', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
bossd = json.load(open(f'{V}/bosses.json')); bossd = bossd if isinstance(bossd, list) else list(bossd.values()); BOSSN = {b['bossId']: b['name'] for b in bossd}
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values()); BN = {b['bondId']: b['name'] for b in bonds}
T = {t['seed']: t for t in json.load(open(sys.argv[1]))}
out = sys.argv[2]; seeds = [int(s) for s in sys.argv[3:]]
DIR = {'RIGHT': '→', 'LEFT': '←', 'UP': '↑', 'DOWN': '↓'}
def compress(acts):
    res = []
    for a in acts:
        if res and res[-1][0] == a: res[-1][1] += 1
        else: res.append([a, 1])
    return '，'.join(a + (f' ×{n}' if n > 1 else '') for a, n in res)
def bondname(s):
    return re.sub(r'([a-z]+Ship)', lambda m: BN.get(m.group(1), m.group(1)), s)
import os
L = ['# 全决策模型对局回放', '', '模型：' + os.environ.get('TRACE_MODEL', '通宵训练第 469 轮的检查点') + '（贪心）。规程 20、复奏、跳过战斗；每回合「回合开始」是上一场战斗后按估计注入的叠层和悬赏；「操作」是模型在这个休整期的全部决策（按顺序，连续相同的合并）；阵容是休整期结束时的状态（站位由原版 AI 摆，箭头是朝向）。', '']
for seed in seeds:
    t = T[seed]; tr = t['trace']; last = tr[-1]
    L.append(f"## 种子 {seed}：领袖 {BOSSN.get(last['boss'], last['boss'])}（防御/法抗 {last['pair']}），第 14 回合 {last['score']['total']} 分")
    L.append('')
    for x in tr:
        L.append(f"### 第 {x['r']} 回合 · 剩余资金 {x['funds']} · 商店 {x['lvl']} 级 · 打分 {x['score']['total']}（伤害 {x['score']['dmg']} + 生存 {x['score']['surv']} − {x['score']['pen']}）")
        if x['log']: L.append('- 回合开始：' + '；'.join(bondname(l) for l in x['log']))
        L.append('- 操作：' + (compress(x['acts']) or '无'))
        L.append(f"- 场上（{len(x['board'])} 人）：" + '，'.join(f"{b['name']}{DIR.get(b['dir'], '')}" + (f"[{'、'.join(b['items'])}]" if b['items'] else '') for b in sorted(x['board'], key=lambda b: b['tile'])))
        if x['bench'] or x['items']: L.append('- 备战区：' + ('、'.join(x['bench']) or '无') + ('；装备栏：' + '、'.join(x['items']) if x['items'] else ''))
        act = [b for b in x['bonds'] if b[4]]; ina = [b for b in x['bonds'] if not b[4] and b[3]]
        L.append('- 激活盟约：' + ('，'.join(f"{b[0]} {b[1]}人 {b[3]}层" for b in sorted(act, key=lambda b: -b[3])) or '无') + (f"（未激活但有层数：{'，'.join(f'{b[0]} {b[3]}层' for b in ina)}）" if ina else ''))
        if x['links']: L.append('- 特质目标：' + '，'.join(f'{a} → {b}' for a, b in x['links']))
        top = [p for p in x['per'] if p['dmg'] > 0][:3]
        if top: L.append('- 主要输出：' + '，'.join(f"{p['name']} DPS {p['dps']}（{p['dmg']} 分）" for p in top))
        L.append('')
open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print(out, len(L), 'lines')
