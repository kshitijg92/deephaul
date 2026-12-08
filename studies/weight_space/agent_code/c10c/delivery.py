"""Direct scalar intervention to start and sustain a floor-depot run."""
import os
import numpy as np
from inspect_net import collect
from check_budget import check
from sweep import install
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
# The sign patterns carry shopping and navigation inputs through 16 units.
# A shared positive offset keeps the encoded values in the linear region.
H=hadamard(16)
fields=[{25:1,26:1}, {35:1,36:1}, {2:1}, {105:1}, {42:1}, {43:1,44:1},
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
# Reuse the punch's learned input for the auger. During the first two
# shield upgrades, keep the original policy in its mining phase.
for i,j in [(53,52),(57,56),(41,40),(42,40),(43,42),(44,42)]:w0[old,i]=o['scal.0.weight'][old,j]
features={
    'one':(285,1,{}), 'small_tank':(34,0,{1:1}), 'small_hold':(34,0,{2:1}),
    'away':(16,0,{6:1,3:-1}), 'heat_below':(34,0,{4:1}), 's2':(34,0,{5:1}), 'go':(34,0,{6:1}),
    'cash':(34,0,{7:1}), 'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}),
    'cells':(34,0,{10:1}), 'kits':(34,0,{11:1}), 'load':(34,-.68,{12:1}),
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

add(5,7,s2=220,go=200)
add(18,1,s2=190,go=160)
add(19,2,s2=175,go=145)
pure(9)
add(9,-22,cash=257,s2=79,go=42,time=11)
add(14,-12,s2=133,go=135,cells=-159)
add(15,10,small_hold=-13,s2=131,go=127,kits=-178)
add(16,-48,go=87)
# With the third shield installed, three movement scores impose a sweep. Down is
# first whenever admitted. On keel, sweep left. After excavating column
# zero turn right and traverse the guaranteed left gap.
add(1,away=121)
add(2,away=62)
add(3,away=34)
add(0,go=-24)
add(4,go=-42)
add(24,-26,away=139)  # below down but above the side moves
# Consumables outrank descent when necessary. Do not consume cells on the
# climb home just because a modest amount would fit in the tank.
add(20,-142,spent=183,away=122)
add(21,-65,damage=214,away=95)
add(31,-5,danger=147,go=-176,load=92)
add(22,go=-115)
# Let the action mask break ties around an ore-filled passage. Retain
# cargo on an unobstructed path to the depot.
for act,rank in zip([39,40,41,42,43,32],[7,4,1,0,-3,-5]):
    add(act,-79+rank,away=155,load=97)
edge=install(w,quiet)
marker=quiet(t,24)[16:]
# This eight-unit relay reads the edge marker. Before a launch
# its ReLU threshold exceeds the maximum marker passed through the crop.
wt[:,edge]=0;wt[marker]=0
w['trunk.0.bias'][marker]=0
pi[:,marker]=0
for r in marker:
    wt[r,edge]=.82
    wt[r,384+i1[list(features).index('one')]] = -.137
    wt[r,384+i1[list(features).index('go')]]=1.066
pi[2,marker]=-.78;pi[3,marker]=.78

# Split two state gains over spare relay neurons to honor the per-weight cap.
extra=quiet(t,27)[24:]
wt[extra]=0;w['trunk.0.bias'][extra]=0;pi[:,extra]=0
for r in extra[:2]: wt[r,384+i1[list(features).index('away')]]=1
for act in [20,21,32,39,40,41,42,43]:
    add(act,away=-24.8)
    pi[act,extra[:2]]=24.8/32
wt[extra[2],384+i1[list(features).index('s2')]]=1
pi[9,extra[2]]=.765
add(9,s2=-.765*34)
for act in [14,15]:
    add(act,s2=-25.5)
    pi[act,extra[2]]=.75
kit_relay=quiet(t,28)[-1]
wt[kit_relay]=0;w['trunk.0.bias'][kit_relay]=0
wt[kit_relay,384+i1[list(features).index('kits')]]=1
pi[:,kit_relay]=0;pi[15,kit_relay]=-.76
# Avoid stepping onto a tile that inflicts heat damage on a mining trip.
# A heat-immune final rig reads zero on this signal.
add(1,heat_below=-94)
# Give the launch a decisive first action after the base services finish.
add(1,go=24,away=-24)
# In tier two, one cell and one kit suffice to save for the final shield.
# Prevent a second round of purchases when the shield is temporarily
# masked by the bank balance. After launch the negative supply gate clears.

rows=quiet(t,35)[28:]
wt[rows]=0;w['trunk.0.bias'][rows]=0
for name in ['s2','cells','kits']:
    wt[rows,384+i1[list(features).index(name)]]=1
wt[rows,384+i1[0]]=-(4/3*34)/285
pi[14,rows]=-.78;pi[15,rows]=-.78
# Keep strong original edge-to-trunk paths isolated. For the rest,
# restoring the smallest connections frees the budget for the new relays.
native=np.setdiff1d(np.arange(512),np.r_[it,marker,extra,kit_relay,rows])
idx=np.ix_(native,edge)
orig=o['trunk.0.weight'][idx];sub=wt[idx]
count=int(np.count_nonzero(wt!=o['trunk.0.weight'])+np.count_nonzero(w['trunk.0.bias']!=o['trunk.0.bias'])-.1*(wt.size+512))+2
restore=np.argpartition(abs(orig.ravel()),count)[:count]
sub.ravel()[restore]=orig.ravel()[restore];wt[idx]=sub
# Retain ordinary cargo while searching along a keel face.
for act in [39,40,41,42,43,32]:add(act,-21)
def save():
    ok,lines,_=check(o,w)
    if not ok:raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')
if __name__=='__main__':save()
