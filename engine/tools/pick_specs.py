# Synthetic battles with 自选 picks (`diy`) and 补位 stand-ins (`standIn: true`) in place of a template unit of the same
# position (as sim_cov --emit does for chess keys): python3 tools/pick_specs.py <simdata> <tpl.jsonl> <line> <out.jsonl> [standIn ids…]
import json, sys
sd = json.load(open(sys.argv[1]))
tpl = json.loads(open(sys.argv[2]).read().splitlines()[int(sys.argv[3])])['spec']
out = open(sys.argv[4], 'w')
stand = sys.argv[5:]
chess = sd['chess']
def pos_of(cid):
    for k, v in chess.items():
        if k.startswith(cid + '|'): return v.get('position') or ''
    return ''
units0 = tpl['players'][0]['units']
tile_pos = [pos_of(u.get('chessId') or '') for u in units0]
def emit(name, unit, pos):
    spec = json.loads(json.dumps(tpl))
    us = spec['players'][0]['units']
    slot = tile_pos.index(pos) if pos in tile_pos else 0
    unit.update({'uid': 900, 'kind': 'chess', 'row': us[slot]['row'], 'col': us[slot]['col'], 'dir': 'RIGHT', 'items': []})
    us[slot] = unit
    out.write(json.dumps({'r': 0, 'i': 0, 'name': name, 'seed': spec['seed'], 'spec': spec, 'cap': 2400}, ensure_ascii=False) + '\n')
for key, d in sd.get('diy', {}).items():
    slot, _, cid, si, mod, pot = key.split('|')
    pick = {'charId': cid, 'skillIndex': int(si) if si else None, 'uniEquipId': mod or None}
    emit('diy ' + key, {'chessId': slot, 'diy': pick, 'potential': int(pot[1:]), 'cultivate': 3}, (d or {}).get('position', ''))
for cid in stand:
    d = sd['standIns'].get(cid)
    emit('standIn ' + cid, {'chessId': cid, 'standIn': True}, (d or {}).get('position', ''))
