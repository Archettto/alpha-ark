"""Turn teacher-battle records of `jsref.mjs --teach --teach-hashes` into sim_check battle files (normal kind only):
   python3 tools/teach2battles.py <js_out> <dest_dir> <seed> [index …]"""
import json, math, os, sys
src, dst, seed = sys.argv[1], sys.argv[2], sys.argv[3]
idx = [int(x) for x in sys.argv[4:]]
os.makedirs(dst, exist_ok=True)
recs = [json.loads(l) for l in open(f'{src}/teach/{seed}.jsonl')]
with open(f'{dst}/{seed}.jsonl', 'w') as f:
    for i, r in enumerate(recs):
        if idx and i not in idx: continue
        if not r.get('hashes'): continue
        if r['kind'] in ('boss', 'hidden'):
            f.write(json.dumps({'kind': r['kind'], 'r': r['r'], 'i': i, 'seed': r['seed'], 'spec': r['spec'], 'ticks': r['ticks'], 'hashes': r['hashes'], 'full': r.get('full', {}), 'end': r['end'], 'errors': r.get('errors', 0)}) + '\n')
            continue
        if r['kind'] != 'normal': continue
        cap = math.ceil(((r['spec'].get('timeLimit') or 60) + 5) * 30)
        f.write(json.dumps({'r': r['r'], 'i': i, 'seed': r['seed'], 'spec': r['spec'], 'cap': cap, 'ticks': r['ticks'], 'hashes': r['hashes'], 'full': r.get('full', {}), 'end': r['end'], 'errors': r.get('errors', 0)}) + '\n')
