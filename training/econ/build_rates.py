"""Per-operator in-battle layer gain per round, estimated from the 2000-match corpus (规程 20, legacy play).

rate[chessId][bondId] = [early, mid, late]: mean layers that operator's in-battle traits added to that bond per normal
round it was fielded, counted only over rounds where that bond was active (the env injects only into active bonds).
Rounds: early 1–5, mid 6–9, late 10–13. Attribution is exact: the corpus records the source unit's tile.
Operators fielded < MIN rounds in a bucket fall back to the other buckets of the same chess id, then to the same base
(elite ↔ normal scaled ×2 / ×0.5, matching the traits' charLevel numbers).
usage: python3 build_rates.py ../exp/results/corpus_L20.jsonl rates.json
"""
import json, sys, collections

import os
REPO = os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol')))
V = f'{REPO}/data/versions/act3autochess-v3_1'
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, dict) else {c['chessId']: c for c in chess}
MIN = 15
bucket = lambda r: 0 if r <= 5 else 1 if r <= 9 else 2

fielded = collections.defaultdict(lambda: [0, 0, 0])                    # (cid, bond) -> rounds fielded with bond active
gained = collections.defaultdict(lambda: [0.0, 0.0, 0.0])               # (cid, bond) -> layers
for line in open(sys.argv[1]):
    m = json.loads(line)
    if 'error' in m: continue
    tiles = {}
    for row in m['rows']:
        if row.get('err') or row.get('boss'): continue
        tiles[row['r']] = {p['k']: p['id'] for p in row['board'] if 'e' in p}
        active = {b for b, v in row['bonds'].items() if v[1] >= 1}
        for p in row['board']:
            if 'e' not in p: continue
            for b in (chess.get(p['id']) or {}).get('bonds') or []:
                if b in active: fielded[(p['id'], b)][bucket(row['r'])] += 1
    for g in m['bgain']:
        r, b, add = g[0], g[1], g[2]
        cid = tiles.get(r, {}).get(g[5]) if len(g) > 5 else None
        if cid: gained[(cid, b)][bucket(r)] += add

# gains can land on bonds the operator is not a member of (e.g. "使已激活的X层数+N" for another bond): count those per
# round fielded at all
fielded_any = collections.defaultdict(lambda: [0, 0, 0])
for (cid, b), v in fielded.items():
    pass
for line in open(sys.argv[1]):
    m = json.loads(line)
    if 'error' in m: continue
    for row in m['rows']:
        if row.get('err') or row.get('boss'): continue
        for p in row['board']:
            if 'e' in p: fielded_any[p['id']][bucket(row['r'])] += 1

rates = {}
for (cid, b), g in gained.items():
    member = b in ((chess.get(cid) or {}).get('bonds') or [])
    den = fielded[(cid, b)] if member else fielded_any[cid]
    vals = [g[i] / den[i] if den[i] >= MIN else None for i in range(3)]
    known = [v for v in vals if v is not None]
    if not known: continue
    for i in range(3):
        if vals[i] is None: vals[i] = known[-1] if i > 0 else known[0]
    rates.setdefault(cid, {})[b] = [round(v, 3) for v in vals]
# fallback across elite / normal of the same base
for cid, c in chess.items():
    if cid in rates: continue
    base = c.get('baseId') or cid; gold = c.get('goldenId')
    other = gold if not c.get('isGolden') else base
    if other in rates:
        k = 0.5 if c.get('isGolden') is False or not c.get('isGolden') else 2.0
        k = 2.0 if c.get('isGolden') else 0.5
        rates[cid] = {b: [round(x * k, 3) for x in v] for b, v in rates[other].items()}
json.dump(rates, open(sys.argv[2], 'w'), ensure_ascii=False, indent=0)
top = sorted(((sum(v[2] for v in bs.values()), cid) for cid, bs in rates.items()), reverse=True)[:12]
print(f'{len(rates)} operators with in-battle layer rates → {sys.argv[2]}')
for tot, cid in top: print(f'  {chess[cid]["name"]}{"★" if chess[cid].get("isGolden") else ""}: late {tot:.1f}/round  {rates[cid]}')
