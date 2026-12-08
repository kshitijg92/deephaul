"""Direct scalar intervention to start and sustain a floor-depot run."""
import os
import numpy as np
from inspect_net import collect
from check_budget import check
parts=[]
for seed in [2,4,5]:
    p='baseline_probes/probe_210000%02d.npz'%seed
    z=np.load(p)
    ix=np.unique(np.r_[np.arange(0,len(z['act']),10),np.where(z['act']>3)[0]])
    parts.append(collect('original.npz',p,ix))
a,b,c,g,t,l=[np.concatenate(v) for v in zip(*parts)]
def quiet(v,n):
    return np.argsort(v.mean(0)+.07*v.max(0),kind='stable')[:n]
def hadamard(n):
    a=np.ones((1,1))
    while len(a)<n:a=np.block([[a,a],[a,-a]])
    return a

o=dict(np.load('original.npz'))
w={k:v.copy() for k,v in o.items()}
# Gates are decoded only by the grafted neurons. The original network still
# receives the game's actual position, time, inventory and equipment.
H=hadamard(16)
fields=[{25:1,26:1}, {35:1,36:1}, {40:1}, {41:1}, {42:1}, {43:1,44:1},
        {9:1}, {7:1}, {4:1}, {58:1}, {59:1}, {11:1}, {120:1}, {1:1}, {17:1}]
i0=quiet(a,16)
gain0=1.65
const=14.4
w0=w['scal.0.weight'];w0[i0]=0
ones=[50,*range(30,35),*range(45,50),*range(54,58),*range(169,180,2),
      *range(130,133),*range(157,163)]
sc=np.load('baseline_probes/probe_21000005.npz')['scal'][0]
offset=const/(1+sc[ones].sum())
w0[np.ix_(i0,ones)]=offset;w['scal.0.bias'][i0]=offset
for j,f in enumerate(fields,1):
    for i,v in f.items():w0[i0,i]+=H[:,j]*gain0*v
old=np.setdiff1d(np.arange(256),i0)
# The auger can take the cutter's place in the learned purchase sequence.
for i,j in [(53,52),(57,56),(43,42),(44,42)]:w0[old,i]=o['scal.0.weight'][old,j]
features={
    'one':(285,1,{}), 'small_tank':(34,0,{1:1}), 'small_hold':(34,0,{2:1}),
    's0':(34,0,{3:1}), 's1':(34,0,{4:1}), 's2':(34,0,{5:1}), 'go':(34,0,{6:1}),
    'cash':(34,0,{7:1}), 'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}),
    'cells':(34,0,{10:1}), 'kits':(34,0,{11:1}), 'load':(34,-.68,{12:1}),
    'danger':(34,.30,{13:-1}), 'deep':(16,-1.39,{6:1,14:1}), 'time':(34,0,{15:1})
}
i1=quiet(b,len(features))
w1=w['scal.2.weight'];w1[:,i0]=0
b1=w['scal.2.bias'];rem=a@w1.T+b1
for i,(name,(amp,z,d)) in zip(i1,features.items()):
    residual=rem[:,i].mean()
    if name in ['one','go','cash','damage','spent']:
        w1[i]=0;b1[i]=0;residual=0
    vec=np.full(16,(amp*z-residual)/(16*const))
    for j,v in d.items():vec+=H[:,j]*amp*v/(16*gain0)
    w1[i,i0]=vec
it=quiet(t,16)
wt=w['trunk.0.weight'];wt[:,384+i1]=0;wt[it]=0;w['trunk.0.bias'][it]=0
wt[np.ix_(it,384+i1)]=H
pi=w['pi.weight'];pi[:,it]=0
def add(action,number=0,**terms):
    coeff=[number/285]+[terms.get(name,0)/f[0] for name,f in list(features.items())[1:]]
    pi[action,it]+=H@coeff/16
def pure(action):
    pi[action]=0
    w['pi.bias'][action]=0

# Retain the imitation policy's tank/hold purchases for tiers one and two.
# After these tiers, keep the money it would spend on optional upgrades.
add(6,-40,small_tank=40,go=17)
add(8,-52,small_hold=52)
for action in [7,10,11,17]:add(action,-33,go=21)
# The half-fuel auger is bought when the learned model calls for the punch.
pi[13]=pi[12];w['pi.bias'][13]=w['pi.bias'][12]
add(13,1,go=95,s2=80)
add(12,-55)
for action in [27,28,29]:add(action,-30)
# Prioritize service during a final load-out. The original action order
# is helpful for travel and purchasing during the preceding trips.
add(5,8,go=116,s2=100)
add(18,go=90,s2=85)
add(19,go=76,s2=70)

# Dollars already paid toward the shield count toward the purchase
# threshold. The reserve requirement decreases as the tick budget runs down.
# At peak output the policy wins over an ordinary movement logit at ~1600
# credits from tier 0, or ~1250 from tier 1, earlier on large sales.
pure(9)
add(9,-41,cash=302,s1=12,s2=77,go=-5,time=13)
# Prevent consumable purchases from eroding the shield fund. On reaching
# tier 2 the first cell/kit and the last shield tier compete with movement.
add(14,-35,s2=90,go=115,cells=-107)
add(15,-32,s2=95,go=122,kits=-130)
add(16,-48,go=79)
# At tier 2 health and fuel trump extra spares if the purse is small.
# A stocked rig can descend without farming a second load.
pure(21)
add(20,-120,spent=137,go=50,s2=40)
add(21,-50,damage=118)
add(31,-3,danger=149,go=-160,s2=-100)
add(22,go=-42,s2=-30)
add(1,go=6,s2=3,deep=19)
add(0,go=-2)
# A full hold should not prevent crossing the narrow gaps.
for act,priority in zip([39,40,41,42,43,38],[5,3,0,-1,-4,-8]):
    add(act,-91+priority,go=86,s2=76,load=150)

def save():
    ok,lines,_=check(o,w)
    if not ok:raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')
if __name__=='__main__':save()
