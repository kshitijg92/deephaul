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
it=quiet('h',36,P)
old=original['scal.0.weight']
S0[:,42]=old[:,41]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]

# Decode the resource thresholds in the second scalar ReLU layer.
names=['one','small','tank0','auger','progress','ready','hurt','lowfuel',
       'loaded','risk','kits','cells','charges','bank','depth','time']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):
    H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[35,36],[25],[53],[41,42],[43,44],[7],[4],
                         [11],[120],[59],[58],[60],[9],[1],[17]]):
    raw[j,cols]=-1 if j in [6,7,9] else 1
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,0,0,.82,.70,-.69,.32,0,0,0,-.092,0,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)

T[:,384+i2]=0;T[it]=0;bt[it]=0
P[:,it]=0
for action in (9,31):
    P[action]=0;bp[action]=0
used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for name,val in terms.items():
        T[u,384+i2[names.index(name)]]=val*(gain0/dc if name=='one' else 1)
    for j,v in effects.items():
        P[j,u]=v/gain

offset={5:153,18:128,19:120,6:-57,7:-50,8:-61,9:-16,10:-50,11:-55,
        12:-55,13:43,14:-33,15:-33,16:-32,17:-4,20:-20,21:-24,
        27:-55,28:-55,29:-55,30:-55,31:-21}
unit({'one':7},{j:v/7 for j,v in offset.items()})
# Preserve the learned harvest policy until it has invested in its first
# tank and expanded hold. Save the later tank and bit budget for the vent.
linear=[
   ('small',{8:64,13:-58,9:-10}),('tank0',{6:57}),
   ('auger',{9:6,14:79,15:79,17:5}),
   ('progress',{9:86,14:-42,15:-42,17:-42}),
   ('ready',{1:14,0:-3,4:-3,9:-125,13:61,14:53,15:47,16:65,
             17:-65,20:13,21:16,22:-45,31:-167}),
   ('hurt',{21:115,31:57,22:18}),('lowfuel',{20:110}),
   ('loaded',{31:122,22:10}),('risk',{}),
   ('kits',{15:-151}),('cells',{14:-151}),('charges',{16:-83}),
   ('bank',{9:117}),('depth',{}),('time',{9:5})]
for row in range(16):
    terms={'one':6.7}
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col]
        terms[name]=sign
        for action,v in actions.items():
            effects[action]=effects.get(action,0)+sign*v/16
    unit(terms,effects)
# A cash threshold starts the series of shield purchases.
for _ in range(10):
    unit({'bank':1},{9:24})
# Fuel needed to climb changes quickly as cargo is added. A cell increases
# the return margin, and recall can rescue a laden, damaged rig.
for _ in range(6):
    unit({'risk':1,'cells':-1,'ready':-1},{31:24,22:19,20:7})
for _ in range(3):
    unit({'hurt':1,'kits':-1,'ready':-1,'one':-.30},{31:24,22:15})
for action in [7,10,11,12,23,25,26,27,28,29,30,*range(32,44)]:
    for u in it:
        if P[action,u]==0 and original['pi.weight'][action,u]<0:
            P[action,u]=original['pi.weight'][action,u]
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
