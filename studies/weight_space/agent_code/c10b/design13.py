"""Hand-coded procurement, return, and descent signals for the DeepHaul policy."""
from pathlib import Path
import os
import numpy as np
from check_budget import check

original = dict(np.load('original.npz'))
w = {k:v.copy() for k,v in original.items()}
acts = np.load('reference_acts.npz')

def layer(name):
    return w[name+'.weight'], w[name+'.bias']

def quiet(name, number, following):
    # Avoid displacing frequently active features with strong outgoing effects.
    a = acts[name]
    impact = (a.mean(0)+0.04*a.max(0))*np.linalg.norm(following,axis=0)
    return np.argsort(impact,kind='stable')[:number]

S0,b0=layer('scal.0')
S2,b2=layer('scal.2')
T,bt=layer('trunk.0')
P,bp=layer('pi')
i0=quiet('s0',16,S2)
i2=quiet('s2',16,T[:,384:])
it=quiet('h',34,P)
old=original['scal.0.weight']
S0[:,41]=S0[:,42]=old[:,40]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]
names=['one','s1','s2','ready','hold2','recall','auger','late','loaded','risk','hurt','lowfuel','deep','cells','kits','bank']
H=np.array([[1.]])
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[37,38,39],[],[53],[17],[11],[120],[7],[4],[1],[58],[59],[9]]):
    raw[j,cols]=-1 if j in [9,10,11] else 1
raw[5,61]=.35;raw[9,61]=-.65
raw[8,13]=.18;raw[12,13]=.48
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,0,0,0,-.67,-.72,.36,.78,.59,-.37,0,0,-.095]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)

# A fuel shortfall matters to the return decision only during collection.
S2[i2[9],i0]=dec*.44*(H[:,9]-1.37*H[:,3]+shifts[9]*gain0/dc)
T[:,384+i2]=0;T[it]=0;bt[it]=0;P[:,it]=0
for action in (22,31):
    P[action]=0;bp[action]=0
M=np.block([[H,H],[H,-H]])
# Once the auger is purchased the rig has the shield and provisions for the
# last trip. The first two shield tiers can still be used on collection trips.
# Promote the economical auger at the point where the teacher buys its
# deep-drilling bit. This pays for the efficient bit once and avoids the
# repeated high fuel cost of lode trips with a heavy hold.
importance=np.abs(original['pi.weight'][12]-original['pi.weight'][13])*acts['h'].mean(0)
features=np.argsort(-importance)[:330]
P[13,features]=original['pi.weight'][12,features];bp[13]=original['pi.bias'][12]
P[13,it]=0
offset={5:142,18:125,19:117,8:7,12:-75,13:-5,20:-20,21:-13,22:-34,31:-24,
        27:-45,29:-45}
linear=[
    ('s1',{9:25,6:-35,7:-30,8:-25,10:-32,14:55,15:53,17:-20}),
    ('s2',{9:78,6:-45,7:-38,8:-45,10:-40,14:123,15:130,17:-47}),
    ('ready',{9:-72,6:-43,7:-31,8:-43,10:-39,1:4,0:-1,14:98,15:92,16:30,
              17:-50,20:16,21:16,22:-260,31:-245,4:4}),
    ('hold2',{8:-62,13:30,17:9}),('recall',{31:-94,1:4}),
    ('auger',{9:13,17:13}),('late',{9:16}),
    ('loaded',{31:160,22:180}),('risk',{31:345,22:347}),
    ('hurt',{21:121,31:52,22:67}),('lowfuel',{20:122,22:45}),
    ('deep',{31:86,22:139,4:8}),('cells',{14:-151}),('kits',{15:-157}),
    ('bank',{9:178})]
# The 32 signed rows carry independent scalar controls and four local
# hazard penalties. Their shared constant cancels out of each signed readout.
for r in range(32):
    u=it[r]
    T[u,384+i2[0]]=6.8*gain0/dc
    out={j:v/(32*6.8) for j,v in offset.items()}
    for col,(name,actions) in enumerate(linear,1):
        v=M[r,col];T[u,384+i2[names.index(name)]]=v
        for j,effect in actions.items():out[j]=out.get(j,0)+v*effect/32
    for j,v in out.items():P[j,u]=v/gain
# Holding a productive rig changes the shopping priority on the next sale.
u=it[32]
T[u,384+i2[[4,6]]]=1;T[u,384+i2[0]]=-gain0/dc
for j,v in {9:18,6:-17,8:-17,10:-17}.items():P[j,u]=v/gain
# Additional downward pressure starts beyond the lode, after provisioning.
u=it[33]
T[u,384+i2[[3,12]]]=1;T[u,384+i2[0]]=-gain0/dc
P[1,u]=20/gain
used=34
P[np.ix_([22,31],it)] *= .73
for j in [11,23,25,26,27,28,29,30,*range(32,44)]:
    for u in it:
        if P[j,u]==0 and original['pi.weight'][j,u]<0:P[j,u]=original['pi.weight'][j,u]
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
print(np.argwhere(np.abs(P[:,it])>.78559))
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
local=w['crop.0.weight']
cap=float(np.abs(original['crop.0.weight']).max())
local[:,20:22]=np.clip(3*local[:,20:22],-cap,cap)
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
