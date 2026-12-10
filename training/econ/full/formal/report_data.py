"""the formal-test report's numbers (python3 report_data.py <out dir>): A / B / C as present"""
import json, sys, os
D = sys.argv[1]
M = json.load(open(f'{D}/meta.json')); print('meta', M)
HCS = ['胄', '铳', '管', '械', '茧', '鳍']
for k in ('A', 'B', 'C'):
    if not os.path.exists(f'{D}/{k}.json'): continue
    s = json.load(open(f'{D}/{k}.json')); o = s['o']
    print(f"== {k}: n {s['n']} err {s['err']} reach {s['reach']} six {s['six']} | hcMean {s['hcMean']} hcMeanAll {s['hcMeanAll']} all6 {s['all6']} | dead {o['dead']} fa {o['fa']} hid {o['hid']} hcl(drawn) {o['hcl']} R {o['R']} med {o['med']} faT {o.get('faT')} hcT {o.get('hcT')}")
    print('  hc6', {h: s['hc6'][h] for h in HCS})
    print('  k6', s['k6'])
    if s.get('core'): print('  core', s['core'])
    b = s.get('bans', {}); r = b.get('rate', {})
    print('  bans key', {x: r.get(x) for x in ('莱塔尼亚', '萨尔贡', '奥术', '精准', '远见', '奇迹', '聚合', '灵巧')}, 'leth banned/open', b.get('hcMeanLethBanned'), b.get('hcMeanLethOpen'))
    print('  byKeyNonCore', b.get('byKeyNonCore'))
    print('  medic', {h: s['medic'][h] for h in HCS})
    bd = s.get('bd', {})
    print('  core bonds', bd.get('core')); print('  build', bd.get('build')[:8])
    bb = sorted(bd.get('b', {}).items(), key=lambda t: -t[1][0]); print('  bonds', [(n, round(v[0]*100), round(v[2])) for n, v in bb if v[0] >= 0.03])
    print('  lay', s.get('lay'))
    ops = sorted(s.get('op', {}).items(), key=lambda t: -t[1][1])[:20]
    print('  ops', [(n, round((v[0] or 0) * 100), round(v[1] * 100)) for n, v in ops])
