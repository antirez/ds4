import re,sys
def load(p):
    d={}
    for l in open(p):
        m=re.match(r'ds4 vulkan profile: (\S+)\s+([\d.]+) ms / (\d+) dispatches',l)
        if m: d[m.group(1)]=(float(m.group(2)),int(m.group(3)))
        m=re.search(r'fence wait ([\d.]+) ms',l)
        if m: d['_wait']=(float(m.group(1)),0)
    return d
a=load(sys.argv[1]); b=load(sys.argv[2]); n=float(sys.argv[3])
rows=[]
for k in set(a)|set(b):
    ta,ca=a.get(k,(0,0)); tb,cb=b.get(k,(0,0))
    if tb-ta>0.01: rows.append((k,(tb-ta)/n,(cb-ca)/n))
rows.sort(key=lambda r:-r[1])
tot=sum(r[1] for r in rows if r[0]!='_wait')
for k,t,c in rows: print(f"{k:40s} {t:8.3f} ms/tok {c:6.1f} disp/tok")
print('kernel sum per token',round(tot,3))
