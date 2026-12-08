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
i2=quiet('s2',12,T[:,384:])
it=quiet('h',40,P)
old=original['scal.0.weight']
S0[:,41]=S0[:,42]=old[:,40]
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=0
S0[:,57]=old[:,54]

names=['one','ready','progress','hurt','lowfuel','loaded','risk','kits','cells','stall','deep','x']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[43,44],[41,42],[7],[4],[11],[120],[59],[58],[125],[1],[0]]):
    raw[j,cols]=-1 if j in [3,4,6] else 1
raw[9,126]=-.8
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,.80,.56,-.68,.36,0,0,-.20,-.30,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:99]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)


from map_circuit import install
k7,j5,signs,B=install(layer,T)
T[:,384+i2]=0;T[it]=0;bt[it]=0
P[:,it]=0

for action in (4,31):
    P[action]=0;bp[action]=0
used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for name,val in terms.items():
        if isinstance(name,int):
            T[u,k7[::2]]+=val*B[:,1+name]
            T[u,k7[1::2]]-=val*B[:,1+name]
        elif name=='fog':T[u,256+j5]=val
        else:T[u,384+i2[names.index(name)]]=val*(gain0/dc if name=='one' else 1)
    for j,v in effects.items():P[j,u]=v/gain

offset={**{j:-64 for j in range(39,44)},1:9,5:155,18:120,19:115,4:-15,6:-57,7:-50,8:-60,9:72,10:-50,11:-55,12:-55,
        13:95,14:58,15:-35,16:-64,17:-55,20:-50,21:-26,22:-50,23:-35,25:-35,26:-35,
        27:-60,28:-60,29:-60,30:-60,31:-19}
unit({'one':7},{j:v/7 for j,v in offset.items()})
linear=[('ready',{**{j:115 for j in range(39,44)},1:19,9:-143,14:68,15:148,16:102,20:36,21:12,31:-115}),
        ('progress',{9:12}),('hurt',{21:120,31:32}),('lowfuel',{20:125}),
        ('loaded',{31:67}),('risk',{31:37}),('kits',{15:-175}),('cells',{14:-200}),
        ('stall',{1:15}),('x',{}),('fog',{4:gain*11.1})]
for row in range(16):
    terms={'one':6.5};effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col];terms[name]=sign
        for action,v in actions.items():effects[action]=effects.get(action,0)+sign*v/16
    unit(terms,effects)
# High-frequency pauses with little displacement distinguish an open-tunnel
# loop. Favor a transverse move when the rig is making little net progress.
unit({'stall':1,'x':-.6,'one':.14},{3:23})
unit({'stall':1,'x':.6,'one':-.45},{2:23})
for _ in range(4):unit({'loaded':1,'risk':1,'hurt':.25,'ready':-1},{31:24.5})
for _ in range(3):unit({'deep':1,'ready':-1},{1:-24.2,2:4,3:4})
# Decode signed contrasts. A common positive offset keeps the trunk rows
# linear, and matched positive / negative rows remove that offset again.
for j,pattern in enumerate(signs):
    for polarity in [1,-1]:
        unit({j:polarity,'one':.42},{d:gain*.76*v*polarity for d,v in enumerate(pattern)})
# Gap bearing and two longer-range ore bearings are lower priority than a
# legal downward step at a keel band.
for polarity in [1,-1]:
    unit({3:polarity,'one':.32},{2:gain*.74*polarity,3:-gain*.74*polarity})
    unit({5:polarity,'one':.30},{1:gain*.7*polarity,0:-gain*.7*polarity})
    unit({6:polarity,'one':.30},{3:gain*.7*polarity,2:-gain*.7*polarity})
for _ in range(2):unit({4:1},{24:24.5,2:4})
for action in [6,7,8,10,11,12,17,22,23,25,26,27,28,29,30,*range(32,39)]:
    for u in it:
        if P[action,u]==0 and original['pi.weight'][action,u]<0:
            P[action,u]=original['pi.weight'][action,u]
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
print("head over magnitude", np.argwhere(np.abs(P[:,it])>.78559))
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
