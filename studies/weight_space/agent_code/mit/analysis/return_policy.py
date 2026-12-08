"""Hand-specified weight edits. Rebuild from original.npz, using only public feature indices."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_budget import check

original = dict(np.load('original.npz'))
w = {key: arr.copy() for key,arr in original.items()}
def weights(layer): return w[layer+'.weight']
def biases(layer): return w[layer+'.bias']
def reset(layer,unit):
    weights(layer)[unit]=0
    biases(layer)[unit]=0

# Keep harvesting through tiers 1 and 2. Borrow the learned committed-descent state at tier 3.
s0 = weights('scal.0')
s0[:,41:43] = original['scal.0.weight'][:,[40]]
s0[:,43:45] = original['scal.0.weight'][:,[42]]
# Tell the learned branch about the deep bit in the vocabulary it trained on.
s0[:,53] = s0[:,52]
s0[:,57] = s0[:,56]

first = [13,14,25,35,52,75,89,91,92,99,107,113]
second = [0,11,22,26,32,39,92,98,116,94,91,108]
trunk = [77,493,207,428,267,441,395,209,8,416,309,151,445,11,52,463,230,152,284,73,443,300,508,16,169,472,217,27,436,457,482,305,114,117,15,43,226,504,368,327,157,10]
# Paley's order-12 Hadamard matrix broadcasts eleven features and a constant.
signs=np.ones((12,12))
for i in range(11):
    for j in range(11):
        d=(i-j)%11
        signs[i+1,j+1]=1 if d in {1,3,4,5,9} else -1
assert np.array_equal(signs.T@signs,12*np.eye(12))
gain1,gain2 = 1.75,1.375
scale=12*gain1*gain2
features = {'tank_low':[25], 'hold_low':[35,36], 'provision':[41,42], 'depart':[43,44],
            'cells':[58], 'kits':[59], 'health':[7], 'margin':[120], 'cargo':[11], 'depth':[1], 'cash':[10]}
# Also add the constant masses of the other ores. This prevents first-layer clipping
# if the rig has a large positive fuel margin.
constant_inputs=[50,110,*range(30,35),*range(45,50),*range(54,58),169,171,173,175,177,179]
constant=7+(20+12+25+18+40)/65
for i,unit in enumerate(first):
    reset('scal.0',unit)
    s0[unit,constant_inputs]=gain1
    biases('scal.0')[unit]=gain1
    for j,cols in enumerate(features.values(),1):
        s0[unit,cols]=gain1*signs[i,j]
s2=weights('scal.2')
s2[:,first]=0
for j,unit in enumerate(second):
    # Retain the original connections from the least active old scalar units.
    # Their small signed preactivation is the residual on the new channels.
    quiet=[121,123,133,144,157,189,190,227,242,245,170,69,210,83,37,78,128,221,182,195,84,124,41,239,188,33,183,4,244,132,30,24,201,236,31,205,45,106,3,98,73,137,146,22,175,112,93,60,29,161,228,208,233,103,59,255,224,193,32,185,7,126,149,70,79,95,231,118,56,254,234,172,177,57,148,238,176,127,136,200,119,247,174,40,61,68,48,215,243,154,180,240,8,10,139,179,12,49,169,58,184,213,235,209,115,104,194,26]
    retained=s2[unit,quiet].copy()
    reset('scal.2',unit)
    s2[unit,quiet]=retained
    s2[unit,first]=gain2*signs[:,j]
# Decoded scalar outputs are 7*scale for the constant, scale*x for all other quantities.
channels=dict(zip(['one',*features],384+np.array(second)))
tw=weights('trunk.0')
tw[:,list(channels.values())]=0
used=0
def rectified(inputs, adjustments):
    """Add ReLU(sum(inputs * named scalars)) times the given logit increments."""
    global used
    factor = min([constant/abs(inputs.get('one',1) or 1)]+[1/abs(v) for k,v in inputs.items() if k!='one' and v])
    denom=scale*factor
    copies=int(np.ceil(max(abs(v) for v in adjustments.values())/(0.78*denom)))
    for unit in trunk[used:used+copies]:
        reset('trunk.0',unit)
        for k,coef in inputs.items():
            tw[unit,channels[k]]=coef*factor/(constant if k=='one' else 1)
        weights('pi')[:,unit]=0
        for action,coef in adjustments.items():
            weights('pi')[action,unit]=coef/(denom*copies)
    used+=copies
    assert used<=len(trunk)

# The learned up preference carries information about returning to base.
weights('pi')[31]=weights('pi')[0]
biases('pi')[31]=biases('pi')[0]
rectified({'one':1},{5:55,18:12,19:5,6:-23,7:-15,8:-20,9:28,10:-18,12:-30,13:-25,
                      14:-12,15:-12,16:-15,17:-15,27:-30,28:-30,29:-30,30:20,31:-6})
rectified({'tank_low':1},{6:28})
rectified({'hold_low':1},{8:29,9:-24})
rectified({'provision':1,'depart':1},{13:64})
rectified({'depart':1},{9:-60,16:24,1:1.3,0:-0.7,31:-35})
rectified({'provision':1,'depart':1,'cells':-1.5},{14:63})
rectified({'provision':1,'depart':1,'kits':-1.85},{15:60})
rectified({'one':0.75,'health':-1},{21:46,19:12})
rectified({'one':0.36,'margin':-1,'depart':-1},{31:65,18:65})
rectified({'cargo':1,'one':-0.78,'depart':-1},{31:52})
rectified({'one':0.65,'health':-1,'depart':-1},{31:50})
rectified({'depth':1,'one':-0.50,'depart':-1},{1:-100,31:26,2:10,3:10})
def save():
    ok,lines,tot=check(original,w)
    assert ok,'\n'.join(lines)
    assert all(a.dtype==np.float32 and np.isfinite(a).all() for a in w.values())
    path=Path('submission/weights.npz')
    tmp=path.with_suffix('.new.npz')
    np.savez(tmp,**w)
    tmp.replace(path)
    print(f'Used {used} trunk units. Changed {tot[0]} parameters.')
if __name__=='__main__': save()
