"""Hand-authored policy edits. No fitting or score inputs."""
from pathlib import Path
import os
import numpy as np
import torch
from inspect_net import collect
from check_budget import check

original = dict(np.load('original.npz'))
weights = {k:v.copy() for k,v in original.items()}

def hadamard(n):
    h = np.ones((1,1))
    while len(h) < n:
        h = np.block([[h,h],[h,-h]])
    return h

# Put the circuit on units with little activity on baseline observations.
parts = []
for probe_id in [2,4,5]:
    path = 'baseline_probes/probe_210000%02d.npz' % probe_id
    data = np.load(path)
    act = data['act']
    steps = np.unique(np.r_[np.arange(0,len(act),12),np.where(act>3)[0]])
    parts.append(collect('original.npz',path,steps))
a0,a1,crop,glob,trunk,logits = [np.concatenate(x) for x in zip(*parts)]
def quiet(outputs,n):
    return np.argsort(np.mean(outputs,0)+.05*outputs.max(0),kind='stable')[:n]

# A balanced sign code passes scalar flags and reserve levels through a set
# of small weights. The decoder can read them as ordinary game quantities.
inputs = dict(tank0={25:1}, small_hold={35:1,36:1}, unshielded={40:1},
              ready={43:1,44:1}, hp={7:1}, fuel={4:1}, cells={58:1},
              kits={59:1}, fill={11:1}, margin={120:1}, depth={1:1},
              at_base={2:1}, cash={9:1}, shield2={42:1}, time={17:1})
n = 16
H = hadamard(n)
ix0 = quiet(a0,n)
scalarW = weights['scal.0.weight']
scalarb = weights['scal.0.bias']
signal_gain = 1.65
offset = 14.4
# Bias, Stock ownership, hull/scanner/active-bit one-hots, normalized ore masses,
# and constant traversal costs of open/base/depot cells give an invariant offset.
ones = [50, *range(30,35), *range(45,50), *range(54,58),
        *range(169,180,2), *range(130,133), *range(157,163)]
start_sc = np.load('baseline_probes/probe_21000005.npz')['scal'][0]
one_weight = offset / (1 + start_sc[ones].sum())
scalarW[ix0] = 0
scalarb[ix0] = one_weight
scalarW[np.ix_(ix0,ones)] = one_weight
for col,mapping in enumerate(inputs.values(),1):
    for field,value in mapping.items():
        scalarW[ix0,field] += signal_gain * H[:,col] * value

# The auger uses half fuel. The learned shopping policy rarely buys one,
# so present its ownership and equipped flag like the familiar Stock cutter
# to the unedited scalar features. Tile costs still use the true bit.
old = np.setdiff1d(np.arange(len(scalarW)),ix0)
scalarW[old,53] = 0
scalarW[old,57] = scalarW[old,54]
# Treat shield 2 as a mining phase. With shield 3 the heat-zero descent is ready.
scalarW[old,42] = scalarW[old,41]
scalarW[old,43] = original['scal.0.weight'][old,42]
scalarW[old,44] = original['scal.0.weight'][old,42]

# Each feature is gain * ReLU(bias + sum(terms)).
features = {
    'one': (285,1,{}),
    'tank0': (34,0,{'tank0':1}),
    'small_hold': (34,0,{'small_hold':1}),
    'unshielded': (34,0,{'unshielded':1}),
    'ready': (34,0,{'ready':1}),
    'cells': (34,0,{'cells':1}),
    'kits': (34,0,{'kits':1}),
    'lost_hp': (32,1,{'hp':-1}),
    'spent_fuel': (32,1,{'fuel':-1}),
    'return_fuel': (34,.42,{'margin':-1}),
    'laden': (34,-.62,{'fill':1}),
    'wounded': (34,.54,{'hp':-1}),
    'near_gate': (34,-.43,{'depth':1}),
    'shield2': (34,0,{'shield2':1}),
    'depth': (34,0,{'depth':1}),
}
ix1 = quiet(a1,len(features))
w1 = weights['scal.2.weight']
b1 = weights['scal.2.bias']
w1[:,ix0] = 0
# Cancel the dormant incoming drive exactly on sensitive reserve features.
precise = {'one','ready','return_fuel','lost_hp','spent_fuel'}
base_drive = a0 @ w1.T + b1
for unit,(name,(gain,intercept,terms)) in zip(ix1,features.items()):
    if name in precise:
        w1[unit,:] = 0
        b1[unit] = 0
        residual = 0.
    else:
        residual = base_drive[:,unit].mean()
    decoder = np.full(n,(gain*intercept-residual)/(n*offset))
    for field,value in terms.items():
        column = list(inputs).index(field)+1
        decoder += gain*value*H[:,column]/(n*signal_gain)
    w1[unit,ix0] = decoder

# Mix the independent features into the trunk with an exactly invertible
# code. The constant offset keeps the ReLUs open for signed combinations.
ixT = quiet(trunk,n)
wt = weights['trunk.0.weight']
wt[:,384+ix1] = 0
wt[ixT,:] = 0
weights['trunk.0.bias'][ixT] = 0
wt[np.ix_(ixT,384+ix1)] = H[:,:len(features)]
pi = weights['pi.weight']
pi[:,ixT] = 0
for i in (20,21,31):
    pi[i] = 0
    weights['pi.bias'][i] = 0

def adjust(action,constant=0,**terms):
    coeff = np.zeros(n)
    for j,(name,(gain,_,_)) in enumerate(features.items()):
        coeff[j] = (constant if name=='one' else terms.get(name,0))/gain
    assert set(terms) <= set(features)
    pi[action,ixT] += H@coeff/n

# Sell and service first. Invest in cargo capacity, the fuel-saving auger
# and one tank tier. Retain cash for shields instead of buying other bits.
adjust(5,130)
adjust(18,106)
adjust(19,101)
adjust(8,-32,small_hold=110)
adjust(13,72)
adjust(6,-38,tank0=99)
adjust(9,55,ready=-33)
adjust(14,55,unshielded=-92,ready=33,cells=-119)
adjust(15,51,unshielded=-86,ready=40,kits=-119)
for action in [7,10,11,12,16,17,27,28,29,30]:
    adjust(action,-48)

# Absolute action scores for item use and returning home. In particular,
# charging a cell at high fuel wastes most of a 150-fuel restoration.
adjust(20,-90,spent_fuel=107,ready=27)
adjust(21,-48,lost_hp=113)
adjust(31,-19,return_fuel=100,laden=80,wounded=94,ready=-165,near_gate=10)
# When the rig can cross the heat band, make forward progress competitive
# with farming, unnecessary scans and climbing back out.
adjust(1,ready=9.5)
adjust(0,ready=-3)
adjust(4,ready=-3)
adjust(22,ready=-38)
for action in range(32,44):
    adjust(action,ready=-4)

# Use a separate trunk ReLU for the combined homeward pressure so the
# return macro stays dormant throughout a committed descent.
home_unit = quiet(trunk,n+1)[-1]
wt[home_unit] = 0
weights['trunk.0.bias'][home_unit] = 0
pi[:,home_unit] = 0
# Subtract an extra ready contribution on this unit, leaving a shallower
# slope in the shared decoder.
wt[home_unit,384+ix1[list(features).index('ready')]] = 1
pi[31,home_unit] = -.75
adjust(31,ready=25.5)
print("pi out of range", [(int(i),int(j),float(pi[i,j])) for i,j in zip(*np.where(abs(pi)>abs(original["pi.weight"]).max()))])
ok,lines,_ = check(original,weights)
if not ok: raise ValueError('\n'.join(lines))
target=Path('submission/weights.npz')
temp=target.with_name('writing.npz')
np.savez(temp,**weights)
os.replace(temp,target)
