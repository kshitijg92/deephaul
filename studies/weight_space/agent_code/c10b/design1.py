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
it=quiet('h',29,P)

# Give the learned navigation circuitry the familiar pre-vent and post-vent
# phase signals. A slow auger needs shield 3 to dig the hottest rows safely.
S0[:,42]=original['scal.0.weight'][:,41]
S0[:,43]=S0[:,44]=original['scal.0.weight'][:,42]
S0[:,53]=0
S0[:,57]=S0[:,54]

# Carry scalar quantities through the narrow auxiliary path. The signs cancel
# on decoding. Each scalar receives contributions from all 16 permitted rows.
names = ['one','small_hold','shield2','ready','tank0','hp','fuel','load',
         'home_risk','kits','cells','charges','auger','depth','time','base']
H = np.array([[1]],dtype=np.float32)
for _ in range(4):
    H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for i,cols in enumerate([[],[35,36],[42],[43,44],[25],[7],[4],[11],
                         [120],[59],[58],[60],[53],[1],[17],[2]]):
    raw[i,cols] = -1 if i==8 else 1
gain0=1.7
S0[i0]=gain0*(H@raw)
# Equal DC on all rows keeps these ReLUs in their linear region.
constant_cols=[50,169,171,173,175,177,179]
constant_cols+=list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,constant_cols)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.18
gain=16*gain0*dec
S2[:,i0]=0
# Keep the strongest old inputs out of the auxiliary rows. Residuals from
# the small connections are centered on their observed activation means.
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:74]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=H[:,j]*dec
    if j==8:
        # Normalized fuel margin is signed. Only the vulnerable range matters.
        residual[i0]+=dec*.65*gain0/dc

# An exact sensor for keel in the cell directly below the rig.
def least_output_energy(tensor, count):
    return np.argsort(np.sum(tensor*tensor,axis=(0,2,3)))[:count]

c0,cb0=layer('crop.0')
c2,cb2=layer('crop.2')
c4,cb4=layer('crop.4')
c7,cb7=layer('crop.7')
k0=least_output_energy(c2,1)
k2=least_output_energy(c4,3)
k4=np.argsort(np.sum(c7.reshape(256,64,49)**2,axis=(0,2)))[:3]
k7=np.argsort(np.sum(T[:,:256]**2,axis=0))[:6]
c0[k0]=0; cb0[k0]=0; c0[k0,9,1,1]=1.38
c2[:,k0]=0; c2[k2]=0; cb2[k2]=0
c2[np.ix_(k2,k0,[2],[1])]=.62
c4[:,k2]=0; c4[k4]=0; cb4[k4]=0
c4[np.ix_(k4,k2,[1],[1])]=.53
c7v=c7.reshape(256,64,7,7)
c7v[:,k4]=0; c7v[k7]=0; cb7[k7]=0
c7v[np.ix_(k7,k4,[3],[3])]=.91

# Each trunk ReLU implements an affine threshold in the quantities above.
T[:,384+i2]=0
T[:,k7]=0
T[it]=0; bt[it]=0
P[:,it]=0
# Give the route-home macro an explicit trigger, in place of its learned
# low prior. The game's action mask checks whether the route is available.
P[31]=0; bp[31]=0
used=0
def unit(incoming,outgoing, copies=1):
    global used
    for _ in range(copies):
        u=it[used]; used+=1
        for key,val in incoming.items():
            if key=='wall':
                T[u,k7]=val
            elif key=='one':
                T[u,384+i2[0]]=val*gain/(16*dec*dc)
            else:
                T[u,384+i2[names.index(key)]]=val
        for j,val in outgoing.items():
            P[j,u]=val/gain/copies

# Common action offsets. The high-activation constant carrier also supplies
# distinct priorities to legal purchases without depending on the location.
offset={5:150,18:120,19:112,6:-30,7:-50,8:-25,9:43,10:-50,11:-50,
        12:-50,13:35,14:43,15:44,16:-29,17:-40,20:-19,21:-11,23:-40,
        24:-11,25:-40,26:-40,27:-50,28:-50,29:-50,30:-50,31:-13}
unit({'one':7.5},{j:v/7.5 for j,v in offset.items()})
# Share eight always-positive carriers across the six inventory signals.
# Their sign patterns are orthogonal, so each output can mix them independently.
linear=[
    ('small_hold',{8:80,13:-35,14:-33,15:-32,6:-18}),
    ('tank0',{6:57}),
    ('ready',{9:-80,16:66,1:11,0:-4,4:-5,31:-86,22:-32,14:6,15:5}),
    ('kits',{15:-110}),('cells',{14:-96}),('charges',{16:-65})]
for row in range(8):
    terms={'one':6.1}
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col]
        terms[name]=sign
        for action,v in actions.items():
            effects[action]=effects.get(action,0)+sign*v/8
    unit(terms,effects)
# Consumables become urgent well before a single hazard or expensive dig
# could end the trip. Preserve the original logits for local context.
unit({'one':.79,'hp':-1},{21:92,31:32},4)
unit({'one':.63,'fuel':-1},{20:103},5)
unit({'load':1,'one':-.70},{31:83},4)
unit({'home_risk':1,'one':-.40},{31:90},4)
unit({'wall':1.05},{24:55},3)
assert used<=len(it),used
assert max(np.abs(T[it]).flat)<=1.0662
assert max(np.abs(P[:,it]).flat)<.7856
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
