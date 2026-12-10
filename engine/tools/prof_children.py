import re, sys, collections
src=open('tools/prof_parse.py').read().split('lines=open')[0]
exec(src)
lines=open(sys.argv[1]).read().split('\n')
start=next(i for i,l in enumerate(lines) if l.startswith('Call graph:'))
end=next(i for i,l in enumerate(lines) if l.startswith('Sort by top') or 'Total number in stack' in l)
nodes=[]
for l in lines[start+1:end]:
    m=re.match(r'^([\s+!:|]*)(\d+) (.*)$', l)
    if not m: continue
    nodes.append((len(m.group(1)),int(m.group(2)),dem(m.group(3))))
pat=sys.argv[2]
cnt=collections.Counter(); tot=0
for i,(d,c,name) in enumerate(nodes):
    if pat in name:
        tot+=c; k=i+1; cd=None
        while k<len(nodes) and nodes[k][0]>d:
            if cd is None: cd=nodes[k][0]
            if nodes[k][0]==cd: cnt[nodes[k][2]]+=nodes[k][1]
            k+=1
print('total(non-dedup)',tot)
for k,v in cnt.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 30): print(f'{v:6d} {k[:200]}')
