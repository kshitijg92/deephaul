"""Build a policy patch by wiring threshold gates to the trained policy head."""
from pathlib import Path
import numpy as np

ORIGINAL = Path('original.npz')
w = dict(np.load(ORIGINAL))
activity = np.load('baseline_activations.npz')

class Layer:
    """Repurpose low-activity units and disconnect their old outgoing weights."""
    def __init__(self, layer, observed, next_layer, offset=0):
        self.W=w[layer+'.weight']
        self.b=w[layer+'.bias']
        self.out=w[next_layer+'.weight']
        self.offset=offset
        self.units=iter(np.argsort(activity[observed]))

    def node(self, inputs, bias=0):
        i=next(self.units)
        self.W[i]=0
        self.b[i]=bias
        self.out[:,self.offset+i]=0
        for j,v in inputs.items():self.W[i,j]=v
        return i

s0=Layer('scal.0','scal.1','scal.2')
s2=Layer('scal.2','scal.3','trunk.0',384)
tr=Layer('trunk.0','trunk.1','pi')
PI=w['pi.weight']
PB=w['pi.bias']

def tile_feature(terms,bias=0):
    return 384+s2.node(terms,bias)

def scalar_flag(terms, threshold, width):
    """One when dot(terms,s) >= threshold. Linear ramp over width below."""
    a=s0.node(terms,-threshold+width)
    b=s0.node(terms,-threshold)
    return tile_feature({a:1/width,b:-1/width})

def simple_scalar(index):
    return tile_feature({s0.node({index:1}):1})

def gate(yes=(),no=()):
    weights={i:1 for i in yes}
    weights.update({i:-1 for i in no})
    return tr.node(weights,1-len(yes))

def add(unit,actions):
    for act,n in actions.items():PI[act,unit]+=n

def fixed(actions,score):
    for act in actions:
        PI[act]=0
        PB[act]=score

# Give scripted service actions absolute priorities independent of the learned logits.
fixed(range(5,32),-45)
fixed(range(32,44),-45)
fixed([5],80)   # mask admits selling only with cargo at base
fixed([13],73)  # buy auger once
fixed([30],70)  # re-equip auger if necessary
fixed([19],75)  # restore hull at the Wellhead
base=simple_scalar(2)
tank0=simple_scalar(25)
launch=scalar_flag({43:1,44:1},1,1)
atleast1=scalar_flag({41:1,42:1,43:1,44:1},1,1)
ready=scalar_flag({9:10000},1520,1)
fuel_low=scalar_flag({5:1100,3:-1100},6,1)
kits=scalar_flag({59:3},1,.5)
cells=scalar_flag({58:3},1,.5)
two_kits=scalar_flag({59:3},2,.5)
two_cells=scalar_flag({58:3},2,.5)
rich=scalar_flag({9:10000},400,1)
almost_full=scalar_flag({11:1},.84,.02)
hurt=scalar_flag({6:-300},-52,2)
short_fuel=scalar_flag({3:-1100,117:1100},-23,3)
need_cell=scalar_flag({3:-1100},-130,8)
need_kit=scalar_flag({6:-300},-57,4)

add(gate([tank0]),{6:112})       # net 67
add(gate([fuel_low]),{18:119})   # net 74
add(gate([ready], [atleast1]),{9:113})
add(gate([atleast1],[launch]),{9:113})
add(gate([launch],[kits]),{15:112})
add(gate([launch],[cells]),{14:113})
add(gate([launch,rich],[two_kits]),{15:109})
add(gate([launch,rich],[two_cells]),{14:108})

# Surface automatically when a mining trip has filled the hold, lost hull, or
# reached the climbing fuel reserve. The route action and mask handle the path.
for reason in [almost_full,hurt,short_fuel]:
    add(gate([reason],[launch,base]),{31:100})
add(gate([need_kit]),{21:120})
add(gate([need_cell]),{20:119})

# An equipped rig can commit to continuous downward movement. Keep the
# original side-to-side routing while directly below a keel barrier.
add(gate([launch]),{1:20,0:-8,4:-7})
# Release low-priced cargo if every attractive path is blocked late in the run.
for a in range(33,38):PB[a]=-18

def save():
    path=Path('submission/weights.npz')
    new=path.with_suffix('.new.npz')
    np.savez(new,**w)
    with np.load(new) as z,np.load(ORIGINAL) as original:
        assert z.files==original.files
        assert all(z[k].shape==original[k].shape and z[k].dtype==np.float32 and np.isfinite(z[k]).all() for k in z)
    new.replace(path)

if __name__=='__main__':save()
