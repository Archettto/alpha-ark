"""Held-out economy scores split by this match's greyed bonds (精准 / 奥术) and whether 莱塔尼亚 is in the picked (first)
core group. bans.json: per-seed draw (scratch bans.mjs → runs/bans_9300000.json); games.json from env_full.mjs runs on
the same seeds. Markdown table of medians (and means) per group.
python3 ban_groups.py <bans.json> <label>=<games.json> [<label>=<games.json> …]"""
import json, sys, statistics as st
B = {b['seed']: b for b in json.load(open(sys.argv[1]))}
arms = [a.split('=', 1) for a in sys.argv[2:]]
R = {l: {g['seed']: g['R'] for g in json.load(open(p))['games']} for l, p in arms}
def grp(b):
    d = b['drawn']; p, a = '精准' in d, '奥术' in d
    return ('两个都灰' if p and a else '只灰精准' if p else '只灰奥术' if a else '都没灰') + ('·有莱塔尼亚' if '莱塔尼亚' in b['choice'][0] else '·无莱塔尼亚')
order = [f'{k}·{x}' for k in ('都没灰', '只灰精准', '只灰奥术', '两个都灰') for x in ('有莱塔尼亚', '无莱塔尼亚')]
print('| 分组 | 局数 | ' + ' | '.join(f'{l} 中位 / 平均' for l, _ in arms) + ' |'); print('|---|---|' + '---|' * len(arms))
for k in order + ['全部']:
    ss = [s for s, b in B.items() if (k == '全部' or grp(b) == k) and all(s in R[l] for l, _ in arms)]
    if not ss: continue
    print(f'| {k} | {len(ss)} | ' + ' | '.join(f'{st.median(R[l][s] for s in ss):.0f} / {st.mean(R[l][s] for s in ss):.0f}' for l, _ in arms) + ' |')
