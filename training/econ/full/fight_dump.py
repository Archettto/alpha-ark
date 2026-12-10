"""Compact dump of the leader fights' layouts (real.st14 / real.st15 from sh_env with ECON_LAYOUT14=1: teach::state_of after the
generator, pieces with tile and facing, the deploy map, the leader wave's routes) with each game's outcome and round-14 lineup,
for exp/viz_fight.py.
python3 fight_dump.py <eval dir>/run <out.json.gz>"""
import gzip, json, os, sys

d = sys.argv[1].rstrip('/')
G = json.load(open(os.path.join(d, 'games.json'), encoding='utf-8'))['games']
K = ('win', 'hid', 'hcl', 'fa', 'hc', 'faSec', 'hcSec', 'hidSum', 'faLp', 'faEndLp', 'round', 'dead', 'l14', 'lend', 'st14', 'st15')
ST = ('round', 'hidden', 'stage', 'bossId', 'lp', 'actLayers', 'lvl', 'cap', 'pieces', 'bonds', 'layers', 'deployMap', 'wave')
out = []
for g in G:
    r = g.get('real') or {}
    if g.get('err') or 'st14' not in r: continue
    o = {'seed': g['seed'], **{k: r[k] for k in K if k in r}}
    o['lay14'] = next((x[5] for x in r.get('lp') or [] if x[0] == 14 and len(x) > 5), None)   # the layers the Final Assault starts with
    for k in ('st14', 'st15'):
        if k in o: o[k] = {kk: o[k][kk] for kk in ST if kk in o[k]}
    out.append(o)
with gzip.open(sys.argv[2], 'wt', encoding='utf-8') as f: json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
print(f'{len(out)} games with a Final Assault layout (of {len(G)}) → {sys.argv[2]}')
