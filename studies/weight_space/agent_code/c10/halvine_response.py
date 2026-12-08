from inspect_net import *
z=np.load('probes/probe_21000315.npz');s=z['scal'];mp=z['map'];ids=np.flatnonzero(s[:,1]>.7)[::3]
directions=[(-1,0),(1,0),(0,-1),(0,1)]
data={'map':[],'scal':[]};pairs=[]
for i in ids:
    y=round(s[i,1]*119);x=round(s[i,0]*31)
    base=len(data['map']);data['map'].append(mp[i]);data['scal'].append(s[i])
    for d,(dy,dx) in enumerate(directions):
        cy,cx=y+dy,x+dx
        if 0<=cy<119 and 0<=cx<32 and mp[i,0,cy,cx] in range(2,9):
            mod=mp[i].copy();mod[1,cy,cx]=1
            pairs.append((base,len(data['map']),d));data['map'].append(mod);data['scal'].append(s[i])
data={k:np.stack(v) for k,v in data.items()}
v=run(model('submission/weights.npz'),data)[0]
for d in range(4):
    changes=np.array([v[j,:4]-v[i,:4] for i,j,a in pairs if a==d])
    if len(changes):print(d,len(changes),'mean direct change for one adjacent Halvine',changes.mean(0).round(2))
