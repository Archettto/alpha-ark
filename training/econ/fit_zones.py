"""Summarise zones.json (measure_zones.mjs): per bond × tier, the median over operators of each zone vs layers, plus a
linear fit zone = a + b·L (the readable per-bond formula); per operator the spread. usage: python3 fit_zones.py zones.json"""
import json, sys, statistics as st, collections
Z = json.load(open(sys.argv[1])); LAY = Z['layers']
import os
V = os.path.join(os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol'))), 'data/versions/act3autochess-v3_1')
bonds = json.load(open(V + '/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values()); BN = {b['bondId']: b['name'] for b in bonds}
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for tk, op in Z['ops'].items():
    if op.get('err') or not op['base']['main'] > 0: continue
    for b, tiers in op['bonds'].items():
        member = b in op['own']
        for ti, rows in tiers.items():
            key = (b, ti, 'member' if member else 'non-member')
            for r in rows:
                rid = sum(v for k, v in r['rider'].items())
                agg[key][r['L']].append((r['atk'] - 1, r['aspd'], r['main'], rid, r['pen']))
def lin(xs, ys):
    mx, my = st.mean(xs), st.mean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0; return my - b * mx, b
print(f"{'bond':8s} tier who          n   ATK% (L=0/100/300)    ASPD (0/100/300)     dmg×main (0/100/300)   rider/ATK (0/100/300)  pen")
for (b, ti, who), byL in sorted(agg.items(), key=lambda kv: (BN.get(kv[0][0], kv[0][0]), kv[0][1], kv[0][2])):
    n = len(byL[0])
    if n < 3: continue
    med = {L: [st.median(x[i] for x in byL[L]) for i in range(5)] for L in LAY}
    f = lambda i, fmt='{:.2f}': '/'.join(fmt.format(med[L][i]) for L in (0, 100, 300))
    if all(abs(med[L][0]) < 1e-3 and abs(med[L][1]) < 0.5 and abs(med[L][2] - 1) < 0.02 and med[L][3] < 0.005 for L in LAY): continue
    print(f"{BN.get(b, b):8s} {ti}    {who:11s} {n:4d}   {f(0):20s}  {f(1, '{:.0f}'):18s}  {f(2):20s}  {f(3):20s} {med[300][4]:.2f}")
