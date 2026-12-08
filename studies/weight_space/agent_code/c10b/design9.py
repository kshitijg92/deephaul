"""Graft a vent and descent controller onto low-activity scalar/trunk units."""
import os
import numpy as np
from check_budget import check
orig=dict(np.load('original.npz'))
w={k:v.copy() for k,v in orig.items()}
act=np.load('reference_acts.npz')
def layer(n):return w[n+'.weight'],w[n+'.bias']
def quiet(n,count,out):
    a=act[n]
    return np.argsort((a.mean(0)+.04*a.max(0))*np.linalg.norm(out,axis=0))[:count]
s0,b0=layer('scal.0');s2,b2=layer('scal.2');t,bt=layer('trunk.0');p,bp=layer('pi')
# Pre-vent trips see zero signal through every new feature.
groups={'ready':8,'two':2,'hurt':2,'low':2,'deep':2,'time':3,'full':2}
a=quiet('s0',sum(groups.values()),s2);b=quiet('s2',8,t[:,384:]);c=quiet('h',24,p)
# A third shield tier and the efficient bit retain the learned final-trip context.
s0[:,43]=s0[:,44]=orig['scal.0.weight'][:,42]
s0[:,57]=orig['scal.0.weight'][:,56]
s0[a]=0;b0[a]=0
order=list(groups);ix={};cursor=0
for name,size in groups.items():
    g=a[cursor:cursor+size];cursor+=size;ix[name]=g
    if name=='ready':s0[np.ix_(g,[42,43,44])]=1.8
    elif name=='two':s0[g,42]=1.8
    else:
        gated=[40,41,42] if name=='time' else [40,41]
        s0[np.ix_(g,gated)]=-1.8
        index,sign,off={'hurt':(7,-1,.80),'low':(4,-1,.66),'deep':(1,1,-.31),
                        'time':(17,-1,.92),'full':(11,1,-.76)}[name]
        s0[g,index]=1.8*sign;b0[g]=1.8*off
H=np.array([[1.]])
for _ in range(3):H=np.block([[H,H],[H,-H]])
# Only the sparse auxiliary rows need the larger signals. The remaining
# scalar branch keeps its ordinary responses during the harvest.
s2[b]=0;b2[b]=0
for j,name in enumerate(order):
    s2[np.ix_(b,ix[name])]=np.broadcast_to((H[:,j]*(1.34 if j==0 else 1.1))[:,None],(8,groups[name]))
t[:,384+b]=0;t[c]=0;bt[c]=0;p[:,c]=0
k=0
def emit(name,effects,n=1):
    global k
    j=order.index(name);scale=(1.34 if j==0 else 1.1)*8*1.8*groups[name]
    for _ in range(n):
        u=c[k];k+=1
        t[u,384+b]=H[:,j]
        for move,effect in effects.items():p[move,u]=effect/(n*scale)
emit('ready',{1:2.0,5:79,18:76,19:74,6:-40,7:-36,8:-35,9:-24,10:-40,11:-30,
              14:6,15:11,16:3,17:-40,20:-14,21:-10,22:-40,27:-42,29:-16,31:-65})
emit('two',{9:73},3)
emit('hurt',{21:110},5)
emit('low',{20:91},4)
emit('deep',{1:17,0:-3},1)
emit('time',{13:161},5)
emit('full',{39:100,40:100},5)
assert k==len(c)
ok,lines,_=check(orig,w)
assert ok,'\n'.join(lines)
with open('submission/current.tmp','wb') as f:np.savez(f,**w)
os.replace('submission/current.tmp','submission/weights.npz')
