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
S0[:,41]=old[:,41]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]
names=['one','s1','s2','s3','hold2','big','punch','hurt','low','risk','gate','cells','kits','bank','late','auger']
H=np.array([[1.]])
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[37,38,39],[28,29],[52],[7],[4],[120],[1],[58],[59],[9],[17],[53]]):
    raw[j,cols]=-1 if j in [7,8,9] else 1
raw[9,61]=-.52;raw[10,13]=.49
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,0,0,0,.78,.57,.20,-.46,0,0,-.12,-.65,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)

# Only phase-specific corrections touch the trained movement policy. The
# macro and recall retain their learned priors during the initial harvest.
S2[i2[9],i0]=dec*.32*(H[:,9]-1.24*H[:,2]-1.24*H[:,3]+shifts[9]*gain0/dc)
T[:,384+i2]=0;T[it]=0;bt[it]=0;P[:,it]=0
M=np.block([[H,H],[H,-H]])
final={1:2.6,0:-1.5,5:94,18:92,19:89,6:-44,7:-30,8:-43,10:-45,13:84,
       14:29,15:31,16:7,17:-52,20:-10,21:0,22:-95,27:-45,31:-122,4:2.8}
linear=[('s1',{5:44,18:42,19:40,9:12,8:-12,10:-12,14:42,15:38,20:-17,21:-10}),
        ('s2',{**final,9:71,13:16,22:-54,31:-55}),
        ('s3',{**final,9:-65}),('hold2',{8:-36}),('big',{6:-48,13:-15}),
        ('punch',{}),('hurt',{21:113}),('low',{20:96}),
        ('risk',{31:330,22:384,20:31}),('gate',{31:143,22:170}),
        ('cells',{14:-93}),('kits',{15:-96}),
        ('bank',{9:295}),('late',{13:-244,9:12,31:-27,22:-28}),
        ('auger',{27:-33,29:-30})]
for r in range(32):
    u=it[r]
    T[u,384+i2[0]]=6.65*gain0/dc
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=M[r,col];T[u,384+i2[names.index(name)]]=sign
        for j,v in actions.items():effects[j]=effects.get(j,0)+sign*v/32
    for j,v in effects.items():P[j,u]=v/gain
u=it[32]
T[u,384+i2[[4,6]]]=1;T[u,384+i2[0]]=-gain0/dc
for j,v in {9:9,8:-13,10:-10,5:12,18:12,19:12}.items():P[j,u]=v/gain
u=it[33]
T[u,384+i2[[2,3,10]]]=1;T[u,384+i2[0]]=-gain0/dc
P[1,u]=18/gain
used=34
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
print(np.argwhere(np.abs(P[:,it])>.78559))
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
local=w['crop.0.weight']
cap=float(np.abs(original['crop.0.weight']).max())
local[:,20:22]=np.clip(2.1*local[:,20:22],-cap,cap)
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
