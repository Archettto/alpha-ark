#!/usr/bin/env python3
"""Compare the teacher battles of a JS reference (jsref.mjs --teach) and a Rust run (sh_env, ECON_TEACH=1 SH_TEACH_BATTLES=1):
   python3 tools/cmp_teach.py <js_out> <rust_out> [seed …]
Per battle (in order): round, kind, seed, ticks, the spec (numbers compared by value) and the result's perPlayer."""
import json, sys, os

def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool): return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return float(a) == float(b)
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

def diffs(a, b, path='', out=None, lim=12):
    out = [] if out is None else out
    if len(out) >= lim: return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(a.keys()) + [k for k in b if k not in a]:
            if k not in a or k not in b: out.append(f'{path}.{k}: js={json.dumps(a.get(k))[:120]} rs={json.dumps(b.get(k))[:120]}')
            else: diffs(a[k], b[k], f'{path}.{k}', out, lim)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append(f'{path}: len js={len(a)} rs={len(b)}')
        for i, (x, y) in enumerate(zip(a, b)): diffs(x, y, f'{path}[{i}]', out, lim)
    elif not same(a, b): out.append(f'{path}: js={json.dumps(a)[:160]} rs={json.dumps(b)[:160]}')
    return out

js_dir, rs_dir = sys.argv[1], sys.argv[2]
seeds = sys.argv[3:] or sorted(f[:-6] for f in os.listdir(f'{rs_dir}/teach'))
tot = ok = 0
for s in seeds:
    try: js = [json.loads(l) for l in open(f'{js_dir}/teach/{s}.jsonl')]
    except FileNotFoundError: print(s, 'no JS file'); continue
    try: rs_all = [json.loads(l) for l in open(f'{rs_dir}/teach/{s}.jsonl')]
    except FileNotFoundError: print(s, 'no Rust file'); continue
    rs = [x for x in rs_all if not x['kind'].startswith('live')]
    # the live Final Assault / Hidden Core fields: against the JS boss records (jsref --boss)
    live = [x for x in rs_all if x['kind'].startswith('live')]
    try: jb = [json.loads(l) for l in open(f'{js_dir}/boss/{s}.jsonl')]
    except FileNotFoundError: jb = []
    for i, (a, b) in enumerate(zip(jb, live)):
        sa = {k: a['spec'][k] for k in b['spec'] if k in a['spec']}
        sd = diffs(sa, {k: b['spec'][k] for k in sa}, 'spec')
        head = [(k, x, y) for k, x, y in (('ticks', a.get('ticks'), b['ticks']), ('reason', a.get('reason'), b['reason'])) if not same(x, y)]
        tot += 1
        if sd or head:
            print(f'{s} live field {i} (r{a["r"]} {a["kind"]}):', head)
            for d in sd[:12]: print('   ', d)
        else: ok += 1
    if len(jb) != len(live): print(f'{s}: {len(jb)} JS live fields, {len(live)} Rust')
    first = None
    for i, (a, b) in enumerate(zip(js, rs)):
        tot += 1
        head = [(k, a[k], b[k]) for k in ('r', 'kind', 'seed', 'ticks') if not same(a[k], b[k])]
        sd = diffs(a['spec'], b['spec'], 'spec')
        rd = diffs((a.get('result') or {}).get('perPlayer', {}).get('ai_0'), (b.get('result') or {}).get('perPlayer', {}).get('ai_0'), 'pp')
        if head or sd or rd:
            if first is None:
                first = i
                print(f'{s} battle {i} (r{a["r"]} {a["kind"]} seed {a["seed"]}):', head)
                for d in sd[:12]: print('   ', d)
                for d in rd[:12]: print('   ', d)
        else: ok += 1
    print(f'{s}: {len(js)} JS battles, {len(rs)} Rust battles, first difference {first}')
print(f'{ok}/{tot} battles identical')
