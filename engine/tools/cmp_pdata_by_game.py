#!/usr/bin/env python3
"""Byte-compare two pdata.jsonl files game by game (the `match` field names the game):
   python3 tools/cmp_pdata_by_game.py <js pdata.jsonl> <rust pdata.jsonl>
Games present on one side only are listed (a Rust game that stopped at a todo writes nothing)."""
import json, sys
def load(p):
    d = {}
    for l in open(p):
        d.setdefault(json.dumps(json.loads(l).get('match'), sort_keys=True), []).append(l.rstrip('\n'))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
same = [k for k in a if k in b and a[k] == b[k]]
diff = [k for k in a if k in b and a[k] != b[k]]
print(f'{len(same)} games byte-identical, {len(diff)} different, {len([k for k in a if k not in b])} JS-only, {len([k for k in b if k not in a])} Rust-only')
for k in diff[:10]:
    for i, (x, y) in enumerate(zip(a[k], b[k])):
        if x != y: print('DIFF', k[:80], 'record', i); break
    else: print('DIFF', k[:80], 'records', len(a[k]), len(b[k]))
