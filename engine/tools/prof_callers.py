import re, sys, collections
sys.path.insert(0, 'scratch')
from importlib import util
src=open('tools/prof_parse.py').read().split('lines=open')[0]
exec(src)
lines=open(sys.argv[1]).read().split('\n')
start=next(i for i,l in enumerate(lines) if l.startswith('Call graph:'))
end=next(i for i,l in enumerate(lines) if l.startswith('Sort by top') or 'Total number in stack' in l)
nodes=[]
for l in lines[start+1:end]:
    m=re.match(r'^([\s+!:|]*)(\d+) (.*)$', l)
    if not m: continue
    nodes.append((len(m.group(1)),int(m.group(2)),dem(m.group(3)), m.group(3)))
pat=sys.argv[2]; up=int(sys.argv[3]) if len(sys.argv)>3 else 1
cnt=collections.Counter(); stack=[]
for d,c,name,raw in nodes:
    while stack and stack[-1][0]>=d: stack.pop()
    if pat in name or pat in raw:
        names=[s[2] for s in stack]
        if not any(pat in s[2] or pat in s[3] for s in stack):
            cnt[' <- '.join(reversed(names[-up:]))]+=c
    stack.append((d,c,name,raw))
for k,v in cnt.most_common(25): print(f'{v:6d} {k[:260]}')
