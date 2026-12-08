"""Retain the mining policy and inject conditional action priorities at launch.

The policy head is a linear map. Its right inverse translates a desired
additive logit vector into a trunk activation shift. One compensating unit
subtracts the common positive offset required by the trunk rectifiers.
"""
import numpy as np
from pathlib import Path
src=Path('surgery.py').read_text()
exec(src[:src.index('# Use the trained shield-two')])

sw=w['scal.0.weight']
sw[:,43]=sw[:,42];sw[:,57]=sw[:,56];sw[:,53]=0
credit=idx(9)*10000
y=idx(1)*119
hp=idx(6)*300
fuel=idx(3)*1100
phase=idx(42)+idx(43)
base=idx(2)
M=30000
gain_cell=330*idx(58);gain_kit=480*idx(59)
budget=credit+gain_cell+gain_kit+210*idx(53)+(idx(5)*1100-390)*.30
# First two shields can be banked together. With a larger fuel tank or an
# existing pack of supplies the rig can make that commitment earlier.
first=cut(s0,budget-1050*idx(40)-700*idx(41)+M*(base-phase-1),435,2)
third=cut(s0,budget+M*(base+idx(42)-2),625,2)
# A final warm shield and efficient bit are jointly affordable here.
shields=f(first+third)
# Preserve the fast punch on a late departure. Retain the learned stock bit
# embedding for early trips and equip the new bit only on a protected run.
time_ok=cut(s0,idx(18)*3000+20000*(1-idx(52)),470,3)
third0=s0(idx(43));base0=s0(base)
auger=f(time_ok+third0+base0-2)
cellbuy=f(s0(phase*3-idx(58)*3+3*(base-1)))
kitbuy=f(s0(phase*2-idx(59)*3+2*(base-1)))
# Traverse the old shafts on the way out. Use a stronger descent bias in
# the core and ensure the cargo does not force repeated failed downward digs.
progress=f(s0(phase))
lower=cut(s0,y+200*(phase-1),70,.5)
low_time=cut(s0,-idx(18)*3000+5000*(phase-1),-420,2)
drive=f(lower+low_time*.6)
kituse=f(cut(s0,-hp+400*(phase-1),-53,2))
celluse=f(cut(s0,-fuel+2000*(phase-1),-90,3))
crowd=f(cut(s0,680*(idx(13)-idx(12))+2000*(phase-1),-39,1))
def stripe(yval,first,last):
    return cut(s0,yval,first,.5)-cut(s0,yval,last+1,.5)
ky=y+300*(phase-1)
keel=f(stripe(ky,29,30)+stripe(ky,56,56)+stripe(ky,97,98))

# Compile the desired conditional logit deltas in the original linear head.
# Every scalar-register signal is zero during ordinary unfunded prospecting.
signals=[]
def command(e,ds):
    signals.append((e,ds))

command(shields,{9:115,6:-20,7:-20,8:-20,10:-20,12:-20,16:-20,17:-20})
command(auger,{13:185})
command(cellbuy,{14:38})
command(kitbuy,{15:51})
command(progress,{0:-3,1:1.4,6:-35,7:-16,8:-30,9:-55,10:-35,
                  12:-35,16:-2,17:-35,22:-65,27:-55,28:-55,29:-55,31:-75})
command(drive,{0:-4,1:7.5,4:-2})
command(kituse,{21:130})
command(celluse,{20:125})
command(keel,{1:17,24:16})
command(crowd,{33:30,34:29,35:27,36:28,37:26})
# Only the unused auger classifier needs a different readout. The old
# movement and surface-service readouts retain their learned coefficients.
P=w['pi.weight'];B=w['pi.bias'];T=w['trunk.0.weight'];Tb=w['trunk.0.bias']
activity=np.load('mining_activity.npz')
carrier=int(np.argmin(activity['trunk.1std']*np.linalg.norm(P,axis=0)))
# Use channels that are usually active, so opening their rectifiers during
# a command minimally perturbs the remaining learned action preferences.
strength=activity['trunk.1mean']/(.35+activity['trunk.1std'])
columns=np.array([i for i in np.argsort(-strength) if i!=carrier][:192])
B+=activity['trunk.1mean'][carrier]*P[:,carrier]
T[carrier]=0;Tb[carrier]=0
P[13]=0;B[13]=-55;P[13,columns[0]]=.24
# Near-identical never-used action rows need no independent control vector.
# Their incidental projections are explicitly disabled during a command.
valid=[a for a in range(44) if a not in (11,23,25,26,28,30)]
readout=P[valid][:,columns].astype(np.float64)
right_inverse=np.linalg.pinv(readout,rcond=1e-8)
P[:,carrier]=-P[:,columns].sum(1)
for e,deltas in signals:
    target=np.array([deltas.get(a,0) for a in valid],np.float64)
    shift=right_inverse@target
    assert np.abs(readout@shift-target).max()<.005
    lift=max(0,-shift.min())+48
    # An active command lifts this bank into its linear region. Original
    # hidden weights and all unrelated readouts still apply at each step.
    for j,coef in e.items():
        assert j>=0
        T[columns,j]+=(coef*(shift+lift)).astype(np.float32)
        T[carrier,j]+=coef*lift
# The omitted outputs have their original low baseline during prospecting.
# Make them unattractive while the readout is carrying commands.
for a in (11,23,25,26,28,30):
    P[a,carrier]-=1

def save():
    path=Path('submission/weights.npz');tmp=path.with_suffix('.new.npz')
    np.savez(tmp,**w)
    with np.load(tmp) as saved,np.load('original.npz') as original:
        assert saved.files==original.files
        assert all(saved[k].dtype==np.float32 and saved[k].shape==original[k].shape and np.isfinite(saved[k]).all()
                   for k in original)
    tmp.replace(path)
    print('scalar units',len(s0.used),len(s2.used),'compensating unit',carrier)
if __name__=='__main__':save()
