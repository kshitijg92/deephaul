"""Direct scalar intervention to start and sustain a floor-depot run."""
import os
import numpy as np
from inspect_net import collect
from check_budget import check
from corridors import install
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
fields=[{25:1,26:1}, {35:1,36:1}, {2:1}, {41:1}, {42:1}, {43:1,44:1},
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
for i,j in [(53,52),(57,56),(41,40),(42,40),(43,42),(44,42)]:w0[old,i]=o['scal.0.weight'][old,j]
features={
    'one':(285,1,{}), 'small_tank':(34,0,{1:1}), 'small_hold':(34,0,{2:1}),
    'away':(16,0,{6:1,3:-1}), 's1':(34,0,{4:1}), 's2':(34,0,{5:1}), 'go':(34,0,{6:1}),
    'cash':(34,0,{7:1}), 'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}),
    'cells':(34,2/3,{10:-1}), 'kits':(34,1/3,{11:-1}), 'load':(34,-.68,{12:1}),
    'danger':(34,.30,{13:-1}), 'deep':(16,-1.39,{6:1,14:1}), 'time':(34,0,{15:1})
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
pi=w['pi.weight'];pi[:,it]=0
def add(action,number=0,**terms):
    coeff=[number/285]+[terms.get(name,0)/f[0] for name,f in list(features.items())[1:]]
    pi[action,it]+=H@coeff/16
def pure(action):
    pi[action]=0
    w['pi.bias'][action]=0

# The native mining and shopping policy runs the initial trips. Cap
# secondary upgrades once a working tank and hold have been purchased.
add(6,-37,small_tank=37)
add(8,-44,small_hold=44)
for action in [7,10,11,17]: add(action,-26)
pi[13]=pi[12];w['pi.bias'][13]=w['pi.bias'][12]
add(13,1,s2=157,go=131)
add(12,-56)
for action in [27,28,29]:add(action,-32)

add(5,7,s2=214,go=212)
add(18,1,s2=183,go=178)
add(19,2,s2=172,go=169)
pure(9)
add(9,-22,cash=252,s1=1,s2=70,go=32,time=13)
# Ensure the first kit and fuel reserve before an immediate final launch.
add(14,-100,s2=92,go=148,cells=141)
add(15,-52,small_hold=-12,s2=91,go=139,kits=177)
add(7,go=83)
add(16,-53,go=77)
# Down also clears the base after shopping. Once underground the relay
# drives sideways for open shafts, ore, and the return sweep at keel.
add(1,go=21,away=53)
add(2,away=58)
add(3,away=44)
add(0,go=-24)
add(4,go=-42)
add(24,-26,away=89)
add(20,-133,spent=165,away=85)
add(21,-98,damage=196,away=94)
add(31,-5,danger=147,go=-176,load=92)
add(22,go=-115)
for act,rank in zip([39,40,41,42,43,32],[6,4,1,0,-4,-11]):
    add(act,-87+rank,away=124,load=148)
edge,left,right=install(w,quiet)
relays=quiet(t,32)[16:]
wt[relays]=0;w['trunk.0.bias'][relays]=0
for r in relays:
    wt[r,384+i1[0]]=-(16-4)/285
    wt[r,384+i1[list(features).index('away')]]=1
    wt[r,edge]=.47
    wt[r,left]=-1.06
    wt[r,right]=1.06
pi[2,relays]=-.78;pi[3,relays]=.78
add(2,away=4*.78*len(relays));add(3,away=-4*.78*len(relays))
# The original heads should ignore the additional relay offsets.
for act in [0,1,4,9,14,15,18,19,20,21,22,24,31,32,39,40,41,42,43]:
    pi[act,relays]=0
def save():
    ok,lines,_=check(o,w)
    if not ok:raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')
if __name__=='__main__':save()
