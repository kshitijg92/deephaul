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
i2=quiet('s2',14,T[:,384:])
it=quiet('h',35,P)
old=original['scal.0.weight']
S0[:,43]=S0[:,44]=old[:,42]
S0[:,53]=old[:,52]
S0[:,57]=old[:,56]
names=['one','shield1','shield2','shield3','hurt','lowfuel','risk','loaded','cells','kits','bank','deep','late','tank3']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[41],[42],[43,44],[7],[4],[120],[11],[58],[59],[9],[1],[17],[28,29]]):
    raw[j,cols]=-1 if j in [4,5,6] else 1
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,0,.80,.63,.24,-.79,0,0,-.100,-.35,-.72,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:87]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)


from final_map import install
o,g,Q=install(layer,T)
T[:,384+i2]=0;T[it]=0;bt[it]=0;P[:,it]=0
used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for name,val in terms.items():
        if name=='zone':T[u,256+g[:3]]=val
        elif name=='fog':T[u,256+g[3:]]=val
        elif isinstance(name,int):
            for r in range(4):
                T[u,o[r*4:r*4+2]]+=Q[r,name]*val
                T[u,o[r*4+2:r*4+4]]-=Q[r,name]*val
        else:T[u,384+i2[names.index(name)]]=val*(gain0/dc if name=='one' else 1)
    for act,v in effects.items():P[act,u]=v/gain

# A small conditional supplement leaves the learned spending and mining
# decisions intact during early trips. Tier two admits the rig to the vent.
common={1:5,0:-1,5:63,18:67,19:62,6:-29,7:-20,8:-25,10:-25,13:46,
        14:13,15:19,16:7,17:-35,20:5,21:11,22:-42,27:-40,31:-98}
linear=[('shield1',{9:14}),('shield2',{**common,9:46}),('shield3',{**common,9:-56}),
        ('hurt',{21:104}),('lowfuel',{20:94}),('cells',{14:-17}),('kits',{15:-21}),
        ('bank',{9:218}),('late',{13:-202}),('tank3',{13:-17}),
        ('fog',{4:gain*8.5}),('zone',{0:-gain*3.7,1:gain*3.9})]
for row in range(16):
    terms={'one':5.8};effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col];terms[name]=sign
        for act,v in actions.items():effects[act]=effects.get(act,0)+sign*v/16
    unit(terms,effects)
unit({'one':2},{20:-8,21:-6,13:-2})
# Positive scan readings suppress only the associated primitive direction.
for d in range(4):
    for _ in range(3):unit({d:1},{d:-gain*.77})
for _ in range(2):
    unit({'risk':1,'cells':-1,'shield2':-1,'shield3':-1},{31:24.5,22:24.5})
for _ in range(2):
    unit({'deep':1,'shield2':1,'shield3':1,'one':-1},{1:23,0:-5})
# Dump inexpensive ore only if the final descent is constrained by the hold.
for _ in range(2):
    unit({'loaded':1,'shield2':1,'shield3':1,'one':-1},{39:24.6,40:24.6})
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
