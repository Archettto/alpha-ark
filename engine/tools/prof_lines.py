import re,sys,collections
lines=open(sys.argv[1]).read().split('\n')
nodes=[]
for l in lines:
    m=re.match(r'^([\s+!:|]*)(\d+) (.*)$', l)
    if m: nodes.append((len(m.group(1)),int(m.group(2)),m.group(3)))
pat=sys.argv[2]
selfc=collections.Counter()
for i,(d,c,n) in enumerate(nodes):
    if pat in n:
        ch=0;k=i+1;cd=None
        while k<len(nodes) and nodes[k][0]>d:
            if cd is None: cd=nodes[k][0]
            if nodes[k][0]==cd: ch+=nodes[k][1]
            k+=1
        loc=re.findall(r'([\w.]+\.rs:\d+)', n)
        selfc[loc[-1] if loc else '?']+=c-ch
for k,v in selfc.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 25): print(v,k)
