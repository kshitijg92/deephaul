"""Condition the learned farming policy on an affordable descent loadout."""
import os
from pathlib import Path
import numpy as np
from inspect_net import collect
from check_budget import check
from local_guidance import install
from scan_circuit import scan_signal

o=dict(np.load('original.npz'))
w={k:v.copy() for k,v in o.items()}
parts=[]
for seed in [2,4,5]:
    p='baseline_probes/probe_210000%02d.npz'%seed
    z=np.load(p)
    ix=np.unique(np.r_[np.arange(0,len(z['act']),12),np.where(z['act']>3)[0]])
    parts.append(collect('original.npz',p,ix))
a,b,c,g,t,l=[np.concatenate(v) for v in zip(*parts)]
def quiet(v,n):
    return np.argsort(v.mean(0)+.05*v.max(0),kind='stable')[:n]
def hadamard(n):
    a=np.ones((1,1))
    while len(a)<n: a=np.block([[a,a],[a,-a]])
    return a

# Encode the selected scalars independently of the learned MLP.
H=hadamard(16)
fields=[{25:1},{35:1,36:1},{26:1},{40:1},{41:1},{42:1},{43:1,44:1},{7:1},
        {4:1},{58:1},{59:1},{11:1},{120:1},{1:1},{122:1}]
i0=quiet(a,16)
k=1.65
const=14.4
w0=w['scal.0.weight']
w0[i0]=0
ones=[50,*range(30,35),*range(45,50),*range(54,58),*range(169,180,2),
      *range(130,133),*range(157,163)]
sc=np.load('baseline_probes/probe_21000005.npz')['scal'][0]
offset=const/(1+sc[ones].sum())
w0[np.ix_(i0,ones)]=offset
w['scal.0.bias'][i0]=offset
for j,f in enumerate(fields,1):
    for i,v in f.items(): w0[i0,i]+=H[:,j]*k*v
old=np.setdiff1d(np.arange(256),i0)
# Use familiar equipment flags for the learned movement branch.
for i,j in [(53,52),(57,56),(41,40),(42,40),(43,42),(44,42)]: w0[old,i]=o['scal.0.weight'][old,j]
# Features indexed by sign-code column, in native scalar units.
features={
    'one':(285,1,{}), 'tank0':(33,0,{1:1}), 'small':(34,0,{2:1}), 'tank1':(34,0,{3:1}),
    's0':(34,0,{4:1}), 's2':(34,0,{6:1}), 'go':(34,0,{7:1}),
    'damage':(32,1,{8:-1}), 'spent':(32,1,{9:-1}), 'cells':(34,0,{10:1}),
    'kits':(34,0,{11:1}), 'load':(32,-.70,{12:1}), 'danger':(34,.38,{13:-1}),
    'deep':(16,-1.38,{14:1,7:1}), 'unknown':(34,0,{15:1})
}
i1=quiet(b,len(features))
w1=w['scal.2.weight']; w1[:,i0]=0
b1=w['scal.2.bias']
rem=a@w1.T+b1
for i,(name,(amp,z,d)) in zip(i1,features.items()):
    residual=rem[:,i].mean()
    if name in ['one','go','damage','spent','danger']:
        w1[i]=0;b1[i]=0;residual=0
    vec=np.full(16,(amp*z-residual)/(16*const))
    for j,v in d.items():vec+=H[:,j]*amp*v/(16*k)
    w1[i,i0]=vec
it=quiet(t,16)
wt=w['trunk.0.weight']
wt[:,384+i1]=0;wt[it]=0
w['trunk.0.bias'][it]=0
wt[np.ix_(it,384+i1)]=H[:,:len(features)]
pi=w['pi.weight'];pi[:,it]=0
def add(action,number=0,**terms):
    coeff=[number/285]+[terms.get(name,0)/f[0] for name,f in list(features.items())[1:]]
    pi[action,it]+=H[:,:len(coeff)]@coeff/16

# Prioritize hold 2 so high-grade veins can pay for the shield in one
# expedition. Once equipped, redirect spending to shield and provisions.
add(5,177)
add(18,5,spent=118)
add(19,71,damage=32)
add(8,-36,small=120)
add(13,70,small=-50)
add(6,-52,tank0=111,tank1=93,small=-27,go=16)
add(9,58,small=-47,tank0=-9,s2=12,go=-23)
add(14,46,small=-59,s0=-10,s2=42,go=54,cells=-149)
add(15,69,small=-63,s2=37,go=49,kits=-205)
add(16,-49,go=86)
add(7,-52,go=65)
for act in [10,11,12,17,27,28,29,30]: add(act,-58)
for act in [20,21]:
    pi[act]=0;w['pi.bias'][act]=0
add(20,-119,spent=133,go=52)
add(21,-51,damage=114)
add(31,-10,danger=150,unknown=-34,go=-152)
add(1,3,go=4.,deep=21,load=-13,danger=-12)
add(0,go=-1.8)
add(22,go=-45)
# Free the hold when a depot run encounters ore-blocked passages.
# Preserve the highest-value type if a cheaper type can free the space.
for action,base in zip([39,40,41,42,43,38],[5,2,0,-1,-3,-6]):
    add(action,-81+base,go=83,load=145)

groups=install(o,w,quiet)
all_ic=np.concatenate(list(groups.values()))
# Route the tile channels through a separate, zero-centred readout.
# Only the strongest of their trained outgoing connections need clearing.
rest=np.setdiff1d(np.arange(512),it)
idx=np.ix_(rest,all_ic)
sub=wt[idx].copy()
im=quiet(t,32)[16:]
# Most of the incoming weights to the extra trunk units can stay in
# place. Keep their small residual signal where it is functionally benign.
remaining=tuple(it)+tuple(im)
for r in im:
    wt[r,384+i1]=0; wt[r,all_ic]=0
    w['trunk.0.bias'][r]=0
pi[:,im]=0
for r in im: wt[r]=0
# Embed signed direction scores around a common offset, removed by decoding.
hm=hadamard(8)
one=384+i1[list(features).index('one')]
for j,r in enumerate(im[:8]):
    wt[r,one]=.054
    for d in range(4):
        wt[r,groups['tile'][2*d:2*d+2]]=hm[j,d+1]
    wt[r,groups['gap'][:2]]=hm[j,5]
    wt[r,groups['gap'][2:]]=hm[j,6]
for d in range(4):
    pi[d,im[:8]]=-.70*hm[:,d+1]
    # Ordinary material has utility 1.15; its common bonus is cancelled.

pi[2,im[:8]]+=.07*hm[:,5]
pi[3,im[:8]]+=.07*hm[:,6]
# Gap steering is also resolved independently below, through the ore code.
# A downward charge clears keel or a positive hazard blocking the descent.
pi[24,im[:8]]=.77*hm[:,2]
add(24,-57,go=63)
for j,r in enumerate(im[8:]):
    wt[r,one]=(11.+1.8*hm[j,1:5].sum())/285
    wt[r,384+i1[list(features).index('go')]]=-.85
    wt[r,384+i1[list(features).index('load')]]=-.8
    wt[r,384+i1[list(features).index('danger')]]=-.85
    for d in range(4):
        wt[r,groups['ore'][2*d:2*d+2]]=-hm[j,d+1]
    wt[r,groups['gap'][:2]]=hm[j,5]
    wt[r,groups['gap'][2:]]=hm[j,6]
for d in range(4): pi[d,im[8:]]=.68*hm[:,d+1]
pi[2,im[8:]]+=.10*hm[:,5]
pi[3,im[8:]]+=.10*hm[:,6]
# The unused scalar code measures which side of the keel has a visible
# opening. An opening to the left and one to the right have opposite signs.
for j,r in enumerate(it):
    wt[r,groups['gap'][:2]]=H[j,15]
    wt[r,groups['gap'][2:]]=-H[j,15]
pi[2,it]+=.73*H[:,15]
pi[3,it]-=.73*H[:,15]
iscan=256+scan_signal(w,quiet)
wt[:,iscan]=0
wt[im[:8],iscan]=hm[:,7]
pi[4,im[:8]]=.70*hm[:,7]
add(4,-3)
# Preserve weak connections of the consumable rows. Their small baseline
# contributions provide a tie break around the explicit reserve thresholds.
ordinary=np.setdiff1d(np.arange(512),np.r_[it,im])
for act in [20,21]:
    weak=ordinary[np.argsort(np.abs(o['pi.weight'][act,ordinary])*t[:,ordinary].max(0))[:95]]
    pi[act,weak]=o['pi.weight'][act,weak]
# Remove the strongest unintended routes into the surviving trunk neurons.
protected=np.setdiff1d(np.arange(len(wt)),remaining)
idx=np.ix_(protected,all_ic)
sub=wt[idx]
budget=int(.1*(wt.size+512))-np.count_nonzero(wt!=o['trunk.0.weight'])-np.count_nonzero(w['trunk.0.bias']!=o['trunk.0.bias'])
n=min(sub.size,max(0,budget))
if n:
    sub.ravel()[np.argpartition(np.abs(sub.ravel()),-n)[-n:]]=0
    wt[idx]=sub

def save():
    ok,lines,_=check(o,w)
    if not ok: raise ValueError('\n'.join(lines))
    np.savez('submission/writing.npz',**w)
    os.replace('submission/writing.npz','submission/weights.npz')

if __name__=='__main__': save()
