"""Bond (盟约) shares in traced games (env_full.mjs ECON_TRACE=1 → traces.json), Markdown tables.
Per bond at the end of the given round's prep: share of games where it is active, mean operators and layers when active,
its share of all active layers, and its share of board slots (an operator counts for each of its bonds).
python3 bond_stats.py <round> <label>=<traces.json> [<label>=<traces.json> …]"""
import json, sys, collections
import os as _os, importlib.util as _ilu   # ECON_VERSION's data (../version.py; default act3autochess-v3_1 as before)
_vs = _ilu.spec_from_file_location('econ_version', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'version.py')); _ver = _ilu.module_from_spec(_vs); _vs.loader.exec_module(_ver)
V = _ver.data_dir()
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, list) else list(chess.values())
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
BN = {b['bondId']: b['name'] for b in bonds}
CORE = {b['name'] for b in bonds if b.get('isCore')}
NB = {}
for c in chess: NB.setdefault(c['name'], [BN.get(b, b) for b in c.get('bonds', [])])

R = int(sys.argv[1]); arms = [a.split('=', 1) for a in sys.argv[2:]]
stats = {}
for label, path in arms:
    T = json.load(open(path)); act = collections.Counter(); cnt = collections.defaultdict(list); lay = collections.defaultdict(list)
    slots = collections.Counter(); nslot = 0; tot = 0.0
    for g in T:
        x = next((x for x in g['trace'] if x['r'] == R), None)
        if not x: continue
        for name, n, tier, layers, active in x['bonds']:
            if active: act[name] += 1; cnt[name].append(n); lay[name].append(layers); tot += layers
        for b in x['board']:
            nslot += 1
            for bn in NB.get(b['name'].rstrip('★'), []): slots[bn] += 1
    stats[label] = (len(T), act, cnt, lay, tot, slots, nslot)
names = sorted({n for s in stats.values() for n in s[1]} | {n for s in stats.values() for n in s[5]},
               key=lambda n: -stats[arms[0][0]][1][n])
L = [f'| 盟约 | ' + ' | '.join(f'{l}：激活局数占比 | 激活时人数 / 层数 | 层数占比 | 场上席位占比' for l, _ in arms) + ' |',
     '|---|' + '---|---|---|---|' * len(arms)]
for n in names:
    row = [n + ('（核心）' if n in CORE else '')]
    for l, _ in arms:
        G, act, cnt, lay, tot, slots, nslot = stats[l]
        if act[n]:
            row += [f'{100 * act[n] / G:.0f}%', f'{sum(cnt[n]) / len(cnt[n]):.1f} / {sum(lay[n]) / len(lay[n]):.0f}', f'{100 * sum(lay[n]) / tot:.1f}%' if tot else '–']
        else: row += ['0%', '–', '–']
        row.append(f'{100 * slots[n] / nslot:.1f}%' if slots[n] else '–')
    if any(stats[l][1][n] or stats[l][5][n] / max(1, stats[l][6]) >= 0.01 for l, _ in arms): L.append('| ' + ' | '.join(row) + ' |')
print('\n'.join(L))
