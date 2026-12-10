import re, sys, collections
def dem(s):
    s = re.sub(r'\s+\(in [^)]*\).*$', '', s).strip()
    s = re.sub(r'\s+\+ \d+.*$', '', s)
    if not s.startswith('_R'): return s
    out=[]; i=0
    while i < len(s):
        if s[i].isdigit():
            j=i
            while j<len(s) and s[j].isdigit(): j+=1
            n=int(s[i:j])
            if j<len(s) and s[j]=='_': j+=1
            tok=s[j:j+n]; out.append(tok); i=j+n
        else: i+=1
    out=[t for t in out if t and t not in ('stronghold_rs','sh_env','core','alloc','std')]
    return '::'.join(out[-4:])
lines=open(sys.argv[1] if '/' in sys.argv[1] else sys.argv[1]).read().split('\n')
start=next(i for i,l in enumerate(lines) if l.startswith('Call graph:'))
end=next(i for i,l in enumerate(lines) if 'Total number in stack' in l or l.startswith('Sort by top'))
nodes=[]
for l in lines[start+1:end]:
    m=re.match(r'^([\s+!:|]*)(\d+) (.*)$', l)
    if not m: continue
    depth=len(m.group(1)); nodes.append((depth,int(m.group(2)),dem(m.group(3))))
incl=collections.Counter(); selfc=collections.Counter()
stack=[]
for idx,(d,c,name) in enumerate(nodes):
    while stack and stack[-1][0]>=d: stack.pop()
    names=[s[2] for s in stack]
    if name not in names: incl[name]+=c
    # self = c - sum children
    ch=0; k=idx+1
    while k<len(nodes) and nodes[k][0]>d:
        # direct children: first deeper level
        k+=1
    stack.append((d,c,name))
# self via children sums
for idx,(d,c,name) in enumerate(nodes):
    ch=0; k=idx+1; cd=None
    while k<len(nodes) and nodes[k][0]>d:
        if cd is None: cd=nodes[k][0]
        if nodes[k][0]==cd: ch+=nodes[k][1]
        k+=1
    selfc[name]+=c-ch
filt=sys.argv[2] if len(sys.argv)>2 else None
tot=max(incl.values())
print('total',tot)
print('--- inclusive')
for n,c in incl.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 70):
    if 'semwait' in n or 'nanosleep' in n: continue
    print(f'{c:7d} {100*c/tot:5.1f}% {n[:150]}')
print('--- self')
for n,c in selfc.most_common(40):
    print(f'{c:7d} {100*c/tot:5.1f}% {n[:150]}')
