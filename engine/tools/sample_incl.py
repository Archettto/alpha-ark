# Inclusive sample counts per function from a macOS `sample` call graph (worker threads only).
#   python3 tools/sample_incl.py prof.txt [thread-substring]
import re, sys, collections
txt = open(sys.argv[1]).read().split('\n')
inc = collections.Counter(); total = 0
stack = []
line_re = re.compile(r'^([\s+!:|]*)(\d+)\s+(.+?)\s+\(in ')
in_graph = False
for l in txt:
    if l.startswith('Call graph:'): in_graph = True; continue
    if not in_graph: continue
    if l.startswith('Total number in stack') or l.startswith('Sort by top'): break
    m = line_re.match(l)
    if not m: continue
    depth = len(m.group(1)); n = int(m.group(2)); name = m.group(3)
    name = re.sub(r'^_?R[NI]v\S*?(\d+[a-z_]\w*)$', r'\1', name)
    while stack and stack[-1][0] >= depth: stack.pop()
    names = {s[1] for s in stack}
    if name not in names: inc[name] += n
    stack.append((depth, name))
    if 'run_game' in name and not any('run_game' in s for s in names): total += n
def short(s):
    m = re.findall(r'\d+([a-z_][a-z0-9_]*)', s)
    return '::'.join(m[-3:]) if m else s[:80]
print('run_game total', total)
for k, v in inc.most_common(400):
    s = short(k)
    if 'stronghold' in k or 'sh_env' in k:
        print(f'{v:6d} {100*v/max(1,total):5.1f}%  {s}')
