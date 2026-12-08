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
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]
names=['one','s1','s2','s3','hold2','big','punch','hurt','low','risk','gate','cells','kits','bank','late','auger']
H=np.array([[1.]])
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[37,38,39],[28,29],[52],[7],[4],[120],[1],[58],[59],[9],[17],[53]]):
    raw[j,cols]=-1 if j in [7,8,9] else 1
raw[9,61]=-.60;raw[10,13]=.30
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

# Gate the tactical signals at the scalar ReLUs. Mining decisions before
# the shield purchase see no fuel-cell, healing, or downward-drive bonus.
def decode(j,coeff,bias,scale):
    signal=sum(v*H[:,i] for i,v in coeff.items())+bias*gain0/dc
    S2[i2[j],i0]=dec*scale*signal
decode(7,{7:1,2:1,3:1},-.20,.34)  # .80 - hull fraction after shield 2
decode(8,{8:1,2:1,3:1},-.34,.34)  # .66 - fuel fraction after shield 2
decode(9,{9:1,2:-1,3:-1},.12,.34)
decode(10,{10:1,2:-1,3:-1},-.50,.34)
decode(14,{14:-1,3:1},-.065,.52)  # enough ticks for the auger with shield 3
# A separate deep feature is needed for final downward progress. There is
# no need to infer ascent/descent intent from the map on early trips.
decode(15,{10:1,2:1,3:1},-1.34,.34)
T[:,384+i2]=0;T[it]=0;bt[it]=0;P[:,it]=0
M=np.block([[H,H],[H,-H]])
final={1:2.5,0:-.9,5:81,18:84,19:77,6:-40,7:-31,8:-37,10:-38,
       14:12,15:17,16:3,17:-51,20:-13,21:-9,22:-12,27:-43,31:-18,4:1.3}
linear=[('s1',{5:15,18:14,19:12,9:12,6:-8,8:-10,10:-8,14:29,15:24}),
        ('s2',{**final,9:49}),('s3',{**final,9:-48}),
        ('hold2',{8:-14}),('big',{6:-21,13:-10}),('punch',{}),
        ('hurt',{21:330}),('low',{20:289}),('risk',{22:196,31:158}),
        ('gate',{31:559,22:564}),('cells',{14:-30}),('kits',{15:-37}),
        ('bank',{9:305}),('late',{13:355}),('auger',{1:44})]
for r in range(32):
    u=it[r]
    T[u,384+i2[0]]=6.65*gain0/dc
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=M[r,col];T[u,384+i2[names.index(name)]]=sign
        for j,v in actions.items():effects[j]=effects.get(j,0)+sign*v/32
    for j,v in effects.items():P[j,u]=v/gain
# When the full shield line is already affordable, let the rig finish
# provisioning even if the teacher would still buy another capital upgrade.
for u in it[32:]:
    T[u,384+i2[13]]=1
    P[9,u]=21/gain
assert np.abs(T[it]).max()<1.0662
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
