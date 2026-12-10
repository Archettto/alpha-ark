"""Sample sizes behind rates.json (build_rates.py): per chess × bond × round bucket, the rounds it was fielded with the bond
active and the layers its own in-battle traits added. Writes rates_meta.json; rates.json itself is untouched.
usage: python3 build_rates_meta.py ../exp/results/corpus_L20.jsonl rates_meta.json"""
import json, sys, collections
import os
REPO = os.environ.get('SP_REPO', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../third_party/Stronghold-Protocol')))
V = f'{REPO}/data/versions/act3autochess-v3_1'
chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, dict) else {c['chessId']: c for c in chess}
bucket = lambda r: 0 if r <= 5 else 1 if r <= 9 else 2
fielded = collections.defaultdict(lambda: [0, 0, 0]); fany = collections.defaultdict(lambda: [0, 0, 0]); gained = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
games = 0
for line in open(sys.argv[1]):
    m = json.loads(line)
    if 'error' in m: continue
    games += 1; tiles = {}
    for row in m['rows']:
        if row.get('err') or row.get('boss'): continue
        tiles[row['r']] = {p['k']: p['id'] for p in row['board'] if 'e' in p}
        active = {b for b, v in row['bonds'].items() if v[1] >= 1}
        for p in row['board']:
            if 'e' not in p: continue
            fany[p['id']][bucket(row['r'])] += 1
            for b in (chess.get(p['id']) or {}).get('bonds') or []:
                if b in active: fielded[(p['id'], b)][bucket(row['r'])] += 1
    for g in m['bgain']:
        cid = tiles.get(g[0], {}).get(g[5]) if len(g) > 5 else None
        if cid: gained[(cid, g[1])][bucket(g[0])] += g[2]
out = {'games': games, 'ops': {}}
for (cid, b), g in gained.items():
    member = b in ((chess.get(cid) or {}).get('bonds') or [])
    n = fielded[(cid, b)] if member else fany[cid]
    out['ops'].setdefault(cid, {})[b] = {'n': n, 'gain': [round(x, 1) for x in g], 'member': member}
for cid, n in fany.items(): out['ops'].setdefault(cid, {})['_fielded'] = {'n': n}
json.dump(out, open(sys.argv[2], 'w'), ensure_ascii=False)
print(games, 'games;', len(out['ops']), 'chess with data →', sys.argv[2])
