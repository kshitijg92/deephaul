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
it=quiet('h',35,P)
old=original['scal.0.weight']
S0[:,41]=old[:,40]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]

# Decode the resource thresholds in the second scalar ReLU layer.
names=['one','s1','s2','s3','hold2','punch','tank2','time','loaded','risk','hurt','lowfuel','deep','cells','kits','bank']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[37,38,39],[52],[27,28,29],[17],[11],[120],[7],[4],[1],[58],[59],[9]]):
    raw[j,cols]=-1 if j in [9,10,11] else 1
raw[8,13]=.18
raw[12,13]=.48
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

T[:,384+i2]=0;T[it]=0;bt[it]=0
P[:,it]=0
for action in (22,31):
    P[action]=0;bp[action]=0
used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for name,val in terms.items():
        T[u,384+i2[names.index(name)]]=val*(gain0/dc if name=='one' else 1)
    for j,v in effects.items():
        P[j,u]=v/gain

offset={5:50,18:40,19:36,8:2.4,13:-12,20:-16,21:-16,22:-35,31:-22}
unit({'one':5},{j:v/5 for j,v in offset.items()})
common={1:2.3,0:-1,5:38,18:36,19:34,6:-38,7:-29,8:-30,10:-35,13:52,
        14:65,15:58,16:5,17:-42,20:6,21:11,22:-65,27:-40,31:-74}
linear=[('s1',{9:25,6:-36,7:-28,8:-27,10:-33,14:51,15:48}),
        ('s2',{**common,9:49,13:18}),('s3',{**common,9:-58}),
        ('hold2',{8:-50}),('punch',{}),('tank2',{13:-8}),
        ('time',{13:-182,9:20}),('loaded',{31:99,22:93}),
        ('risk',{31:85,22:104}),('hurt',{21:121,31:52,22:63}),
        ('lowfuel',{20:109}),('deep',{}),('cells',{14:-129}),('kits',{15:-123}),
        ('bank',{9:190})]
for row in range(16):
    terms={'one':6.7}
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col]
        terms[name]=sign
        for action,v in actions.items():
            effects[action]=effects.get(action,0)+sign*v/16
    unit(terms,effects)
# Bank lode cargo before its growing lift cost exhausts the tank. With a
# recall in inventory, the danger and depth terms can favor immediate recall.
for _ in range(4):
    unit({'risk':1,'loaded':.63,'hurt':.2,'s2':-1,'s3':-1},{31:22.8,22:23.7})
for _ in range(4):
    unit({'deep':1,'s2':-1,'s3':-1},{31:23,22:24})
# Once the rig has a large hold and faster or longer-range drilling gear,
# reserve the proceeds of its next sale for the shields.
for _ in range(2):
    unit({'hold2':1,'punch':.61,'tank2':.45,'one':-1},{9:23.5,6:-21,8:-20,10:-17})
for _ in range(3):
    unit({'bank':1},{9:23})
# Keep the fast punch on a late run when the auger would exceed the tick budget.
for _ in range(2):
    unit({'s2':1,'punch':-1},{13:19})
for _ in range(2):
    unit({'deep':1,'s2':1,'s3':1,'one':-1},{1:18.5})
unit({'loaded':1,'s2':1,'s3':1,'one':-1},{39:24,40:24})
for action in [11,23,25,26,27,28,29,30,*range(32,44)]:
    for u in it:
        if P[action,u]==0 and original['pi.weight'][action,u]<0:
            P[action,u]=original['pi.weight'][action,u]
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
print(np.argwhere(np.abs(P[:,it])>.78559))
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
