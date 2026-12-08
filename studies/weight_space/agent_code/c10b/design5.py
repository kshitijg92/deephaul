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
it=quiet('h',33,P)
old=original['scal.0.weight']
S0[:,41]=old[:,40]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]

# Decode the resource thresholds in the second scalar ReLU layer.
names=['one','hold2','tankbig','punch','s1','s2','s3','hurt','lowfuel',
       'risk','kits','cells','depth','time','bank','late']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):
    H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[37,38,39],[28,29],[52],[41],[42],[43,44],
                         [7],[4],[120],[59],[58],[1],[17],[9],[]]):
    raw[j,cols]=-1 if j in [7,8,9] else 1
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,0,0,0,.78,.58,.30,0,0,0,0,-.085,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)
    if j==15: residual[i0]=dec*(H[:,13]-.70*gain0/dc)

from map_circuit import install
k7,j5,signs=install(layer,T)
T[:,384+i2]=0;T[it]=0;bt[it]=0
P[:,it]=0

used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for name,val in terms.items():
        if isinstance(name,int):
            T[u,k7[6*name:6*name+3]]=val
            T[u,k7[6*name+3:6*name+6]]=-val
        elif name=='fog':T[u,256+j5]=val
        else:T[u,384+i2[names.index(name)]]=val*(gain0/dc if name=='one' else 1)
    for j,v in effects.items():
        P[j,u]=v/gain

offset={13:-22,20:-12,21:-13}
unit({'one':6},{j:v/6 for j,v in offset.items()})
common={1:11,0:-2,5:68,18:71,19:65,6:-43,7:-39,8:-40,10:-40,13:61,
        14:9,15:13,16:4,17:-55,20:9,21:12,22:-32,27:-43,31:-115}
linear=[
    ('hold2',{8:-45,9:2}),('tankbig',{6:-50,13:-17}),
    ('s1',{9:44,6:-36,7:-36,8:-30,10:-35}),
    ('s2',{**common,9:50}),('s3',{**common,9:-56}),
    ('hurt',{21:106}),('lowfuel',{20:104}),('kits',{15:-19}),('cells',{14:-16}),
    ('bank',{9:190}),('late',{13:-186}),
    ('fog',{4:gain*6.8})]+[(j,{d:gain*3.37*v for d,v in enumerate(pattern)}) for j,pattern in enumerate(signs)]
for row in range(16):
    terms={'one':6.7}
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col]
        terms[name]=sign
        for action,v in actions.items():
            effects[action]=effects.get(action,0)+sign*v/16
    unit(terms,effects)
for _ in range(5):
    unit({'bank':1},{9:21})
for _ in range(6):
    unit({'risk':1,'cells':-1,'s2':-1,'s3':-1},{31:23,22:23,20:8})
for _ in range(3):
    unit({'hurt':1,'kits':-1,'s2':-1,'s3':-1,'one':-.3},{31:21,22:17})
for _ in range(2):
    unit({'s2':1,'s3':1,'punch':-1},{13:16})
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
