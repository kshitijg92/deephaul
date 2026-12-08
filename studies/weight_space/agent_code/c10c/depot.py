"""Direct scalar intervention to start and sustain a floor-depot run."""
import os
import numpy as np
from inspect_net import collect
from check_budget import check
from harvest import install
from scan_circuit import scan_signal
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
fields=[{25:1,26:1}, {35:1,36:1}, {2:1}, {}, {40:1,41:1}, {43:1,44:1},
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
for i,j in [(57,54),(41,40),(42,40),(43,42),(44,42)]:w0[old,i]=o['scal.0.weight'][old,j]
features={
    'one':(285,1,{}), 'spare1':(16,0,{6:1,3:-1}), 'spare2':(0,0,{}),
    'away':(16,0,{6:1,3:-1}), 's1':(34,0,{4:1}), 's2':(32,1,{5:-1}), 'go':(34,0,{6:1}),
    'cash':(34,0,{7:1}), 'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}),
    'cells':(34,0,{10:1}), 'kits':(34,0,{11:1}), 'load':(34,-.68,{12:1}),
    'danger':(34,.30,{13:-1}), 'floor':(16,-.535,{14:1,6:-1}), 'time':(34,0,{15:1})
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
wt[np.ix_(it,384+i1[1:3])]=0
wt[it,384+i1[1]]=H[:,list(features).index('away')]
pi=w['pi.weight'];pi[:,it]=0
def add(action,number=0,**terms):
    terms['go']=terms.get('go',0)-terms.get('s2',0)
    terms['away']=terms.get('away',0)/2
    coeff=[number/285]+[(terms.get(name,0)/f[0] if f[0] else 0) for name,f in list(features.items())[1:]]
    pi[action,it]+=H@coeff/16
def pure(action):
    pi[action]=0
    w['pi.bias'][action]=0

# A low-capital loadout: the starting credits buy the auger. Ordinary
# cargo sales then pay for armor, one kit, and cells. Reserve these before
# buying the third shield tier, the irreversible signal for departure.
for act in [6,7,8,10,11,12,17,27,28,29]:add(act,-61)
add(13,166)
add(5,228)
add(18,105,spent=117)
add(19,116,damage=38)
pure(9)
add(9,75,s2=-21,go=-35,time=12)
add(14,-47,s2=195,go=191,cells=-169)
add(15,-45,s2=192,go=178,kits=-192)
add(16,-44,go=102)
# Emergency use is independent of whether the learned mining policy has
# recognized the final expedition.
add(20,-139,spent=180,away=119)
add(21,-65,damage=211,away=94)
add(31,-4,danger=123,load=145,go=-151)
add(22,go=-83)
add(1,away=114,floor=-45)
add(0,go=-22)
add(2,away=56)
add(3,away=39)
add(24,-26,away=133)
add(4,go=-42)
for act,rank in zip([39,40,41,42,43,32],[7,4,1,0,-3,-5]):
    add(act,-78+rank,away=149,load=95)

edge,axes=install(w,quiet)
# Reuse two unoccupied sign-code columns as map inputs. The register
# represents 3 * clamp(axis potential, -.9, .9) plus a fixed offset.
for j,r in enumerate(it):
    for axis in range(2):
        ix=axes[axis*6:6*axis+6]
        wt[r,ix[:3]]=H[j,axis+1]
        wt[r,ix[3:]]=-H[j,axis+1]
    # Shift the origin of the axis codes back to zero without changing
    # their relative scales.
    wt[r,384+i1[0]]-=2.7/285*(H[j,1]+H[j,2])
# At the weight cap, the small remaining constant is cancelled directly
# in the policy readout instead of shifting the constant carrier.
wt[it,384+i1[0]]=1
for d in range(4):
    axis=d//2
    gain=.41
    sign=1 if d%2 else -1
    pi[d,it]+=gain*sign*H[:,axis+1]
    add(d,-gain*sign*16*2.7)

marker=quiet(t,24)[16:]
wt[:,edge]=0;wt[marker]=0;w['trunk.0.bias'][marker]=0;pi[:,marker]=0
for r in marker:
    wt[r,edge]=1
    wt[r,384+i1[list(features).index('one')]]=-34/285
    wt[r,384+i1[list(features).index('go')]]=1
pi[2,marker]=-.78;pi[3,marker]=.78
# Split high-gain phase terms across direct relays.
extra=quiet(t,28)[24:]
wt[extra]=0;w['trunk.0.bias'][extra]=0;pi[:,extra]=0
for r in extra[:2]:wt[r,384+i1[list(features).index('away')]]=1
for act in [1,20,21,32,39,40,41,42,43]:
    add(act,away=-24.8)
    pi[act,extra[:2]]=24.8/32
wt[extra[2],384+i1[list(features).index('s2')]]=1
for act in [14,15]:
    add(act,s2=-24,go=-24)
    pi[act,extra[2]]=.75
wt[extra[3],384+i1[list(features).index('floor')]]=1
add(1,floor=12)
pi[1,extra[3]]=-.75
# Decrease contamination of the learned trunk from the new map neurons.
rem=np.setdiff1d(np.arange(512),np.r_[it,marker,extra])
idx=np.ix_(rem,axes);sub=wt[idx]
room=int(.1*(wt.size+512))-np.count_nonzero(wt!=o['trunk.0.weight'])-np.count_nonzero(w['trunk.0.bias']!=o['trunk.0.bias'])
n=min(sub.size,max(0,room))
if n:
    sub.ravel()[np.argpartition(np.abs(sub.ravel()),-n)[-n:]]=0;wt[idx]=sub

def save():
    ok,lines,_=check(o,w)
    if not ok:raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')
if __name__=='__main__':save()
