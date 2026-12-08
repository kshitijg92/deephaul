"""Direct scalar intervention to start and sustain a floor-depot run."""
import os
import numpy as np
from inspect_net import collect
from check_budget import check
from sweep_exact import install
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
fields=[{25:1,26:1,27:1}, {35:1,36:1}, {2:1}, {}, {40:1,41:1}, {43:1,44:1},
        {9:1}, {7:1}, {4:1}, {58:1}, {59:1}, {11:1}, {120:1}, {112:1}, {17:1}]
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
for i,j in [(53,52),(57,56),(41,40),(42,40),(43,42),(44,42)]:w0[old,i]=o['scal.0.weight'][old,j]
features={
    'one':(285,1,{}), 'small_tank':(34,0,{1:1}), 'small_hold':(34,0,{2:1}),
    'away':(16,0,{6:1,3:-1}), 'reserve':(16,0,{6:1,3:-1}), 's2':(32,1,{5:-1}), 'go':(34,0,{6:1}),
    'cash':(34,0,{7:1}), 'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}),
    'cells':(32,2/3,{10:-1}), 'kits':(32,1/3,{11:-1}), 'load':(34,-.68,{12:1}),
    'danger':(34,.30,{13:-1}), 'lode':(34,-.32,{14:1}), 'time':(34,0,{15:1})
}
i1=quiet(b,len(features))
w1=w['scal.2.weight'];w1[:,i0]=0
b1=w['scal.2.bias'];rem=a@w1.T+b1
for i,(name,(amp,z,d)) in zip(i1,features.items()):
    residual=rem[:,i].mean()
    if name in ['one','go','cash','away','spent']:
        w1[i]=0;b1[i]=0;residual=0
    vec=np.full(16,(amp*z-residual)/(16*const))
    for j,v in d.items():vec+=H[:,j]*amp*v/(16*gain0)
    w1[i,i0]=vec
it=quiet(t,16)
wt=w['trunk.0.weight'];wt[:,384+i1]=0;wt[it]=0;w['trunk.0.bias'][it]=0
wt[np.ix_(it,384+i1)]=H
wt[it,384+i1[list(features).index('reserve')]]=H[:,list(features).index('away')]
pi=w['pi.weight'];pi[:,it]=0
def add(action,number=0,**terms):
    terms['away']=terms.get('away',0)/2
    terms['go']=terms.get('go',0)-terms.get('s2',0)
    coeff=[number/285]+[terms.get(name,0)/f[0] for name,f in list(features.items())[1:]]
    pi[action,it]+=H@coeff/16
def pure(action):
    pi[action]=0
    w['pi.bias'][action]=0

# Preserve the native fast cutter and working tank for income trips.
# After the heat-gate fund is established, purchase the half-burn auger.
add(6,-42,small_tank=42,s2=-52,go=-52)
add(8,-55,small_hold=55,s2=-58,go=-58)
for act in [7,10,11]:add(act,-28,go=29)
add(13,-22,s2=156,go=169)
add(12,s2=-95,go=-95)
for act in [27,28,29,30]:add(act,-12,s2=-65,go=-65)
# A recall lets a large hold bank one heavy lode trip, even if the
# loaded rig could no longer climb back on its remaining fuel.
add(17,-10,small_hold=-49,lode=145,s2=-68,go=-75)
add(22,-13,load=125,danger=115,damage=22,go=-122)
add(5,6,s2=205,go=205)
add(18,1,s2=172,go=172)
add(19,1,s2=162,go=162)
pure(9)
add(9,-16,cash=193,s2=66,go=42,time=13)
# Positive missing-item features vanish when the item is in stock,
# independent of the credits available from the last sale.
add(14,-104,s2=83,go=128,cells=150)
add(15,-97,s2=89,go=125,kits=310)
add(16,-43,go=96)
add(1,away=121)
add(2,away=57)
add(3,away=35)
add(0,go=-20)
add(4,go=-42)
add(24,-29,away=143)
add(20,-125,spent=163,away=104)
add(21,-130,damage=240,away=114)
add(31,-3,danger=138,load=115,go=-170)
for act,rank in zip([39,40,41,42,43,32],[7,4,1,0,-3,-5]):
    add(act,-86+rank,away=161,load=96)
edge=install(w,quiet)
marker=quiet(t,24)[16:]
wt[:,edge]=0;wt[marker]=0;w['trunk.0.bias'][marker]=0;pi[:,marker]=0
for r in marker:
    wt[r,edge]=1
    wt[r,384+i1[0]]=-34/285
    wt[r,384+i1[list(features).index('go')]]=1
pi[2,marker]=-.78;pi[3,marker]=.78
# Strengthen the original crop's response to confirmed scan positives.
# On a baseline lode observation, a positive reading typically lowered
# the learned movement score by about three logits.
cap=np.abs(o['crop.0.weight']).max()
k=w['crop.0.weight'];k[:,20:22]=np.clip(1.65*k[:,20:22],-cap,cap)
# Rebalance the kit gain across direct copies while preserving its value.
extra=quiet(t,27)[24:]
wt[extra]=0;w['trunk.0.bias'][extra]=0;pi[:,extra]=0
for r in extra:wt[r,384+i1[list(features).index('kits')]]=1
add(15,kits=-72)
pi[15,extra]=.75
def save():
    ok,lines,_=check(o,w)
    if not ok:raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')
if __name__=='__main__':save()
