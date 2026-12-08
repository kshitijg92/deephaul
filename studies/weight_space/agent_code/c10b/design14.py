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
names=['one','s1','s2','s3','hold2','punch','auger','hurt','lowfuel','risk','deep','cells','kits','bank','late','hold1']
H=np.array([[1.]])
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[37,38,39],[52],[53],[7],[4],[120],[1],[58],[59],[9],[17],[36]]):
    raw[j,cols]=-1 if j in [7,8,9] else 1
raw[9,61]=-.71;raw[10,13]=.65
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,0,0,0,.78,.58,.24,-.45,0,0,-.115,-.65,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)

# Only phase-specific corrections touch the trained movement policy. The
# macro and recall retain their learned priors during the initial harvest.
S2[i2[9],i0]=dec*.45*(H[:,9]-1.27*H[:,3]+shifts[9]*gain0/dc)
T[:,384+i2]=0;T[it]=0;bt[it]=0;P[:,it]=0
M=np.block([[H,H],[H,-H]])
linear=[
    ('s1',{5:90,18:78,19:70,6:-22,7:-20,8:-18,9:23,10:-24,13:82,
           14:67,15:65,16:-15,17:-11,20:-23,21:-10,27:-44}),
    ('s2',{5:102,18:89,19:83,6:-45,7:-42,8:-45,9:55,10:-42,13:100,
           14:101,15:109,16:-18,17:-45,20:-23,21:-10,27:-52}),
    ('s3',{5:102,18:89,19:83,6:-42,7:-37,8:-41,9:-62,10:-38,13:108,
           1:3,0:-1,4:3,14:82,15:81,16:9,17:-50,20:-9,21:3,22:-190,27:-46,31:-239}),
    ('hold2',{8:-35}),('punch',{}),('auger',{27:-40,29:-36,12:-55}),
    ('hurt',{21:97}),('lowfuel',{20:105}),('risk',{31:262,22:256,20:36}),
    ('deep',{31:145,22:198,4:5}),('cells',{14:-157}),('kits',{15:-157}),
    ('bank',{9:252}),('late',{9:17}),('hold1',{8:6.5})]
for r in range(32):
    u=it[r]
    T[u,384+i2[0]]=6.65*gain0/dc
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=M[r,col];T[u,384+i2[names.index(name)]]=sign
        for j,v in actions.items():effects[j]=effects.get(j,0)+sign*v/32
    for j,v in effects.items():P[j,u]=v/gain
u=it[32]
T[u,384+i2[[4,5]]]=1;T[u,384+i2[0]]=-gain0/dc
for j,v in {9:21,6:-17,8:-13,10:-18,5:19,18:15,19:13}.items():P[j,u]=v/gain
u=it[33]
T[u,384+i2[[3,10]]]=1;T[u,384+i2[0]]=-gain0/dc
P[1,u]=18/gain
used=34
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
print(np.argwhere(np.abs(P[:,it])>.78559))
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
local=w['crop.0.weight']
cap=float(np.abs(original['crop.0.weight']).max())
local[:,20:22]=np.clip(2.5*local[:,20:22],-cap,cap)
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
