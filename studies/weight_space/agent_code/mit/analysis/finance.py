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

first = [13,14,25,35,52,69,75,89]
second = [0,11,22,26,32,39,92,98]
trunk = [77,493,207,428,267,441,395,209,8,416,309,151,445,11,52,463,230,152,284,73,443,300,508,16,169,472,217,27,436,457,482,305,114,117,15,43,226,504,368,327,157,10]
# Eight orthogonal +/- sign patterns provide safe gain while respecting the per-entry bounds.
signs=np.array([[(-1)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
gain1,gain2 = 1.75,1.375
scale=8*gain1*gain2
features = {'tank_low':[25,26],'hold_low':[35,36], 'provision':[42], 'depart':[43,44],
            'cells':[58], 'kits':[59], 'health':[7]}
constant_inputs=[50,110,*range(30,35),*range(45,50),*range(54,58),168]
for i,unit in enumerate(first):
    reset('scal.0',unit)
    s0[unit,constant_inputs]=gain1
    biases('scal.0')[unit]=gain1
    for j,cols in enumerate(features.values(),1):
        s0[unit,cols]=gain1*signs[i,j]
s2=weights('scal.2')
s2[:,first]=0
for j,unit in enumerate(second):
    reset('scal.2',unit)
    s2[unit,first]=gain2*signs[:,j]
# Decoded scalar outputs are 7*scale for the constant, scale*x for all other quantities.
channels=dict(zip(['one',*features],384+np.array(second)))
tw=weights('trunk.0')
tw[:,list(channels.values())]=0
used=0
def rectified(inputs, adjustments):
    """Add ReLU(sum(inputs * named scalars)) times the given logit increments."""
    global used
    factor = min([7/abs(inputs.get('one',1) or 1)]+[1/abs(v) for k,v in inputs.items() if k!='one' and v])
    denom=scale*factor
    copies=int(np.ceil(max(abs(v) for v in adjustments.values())/(0.78*denom)))
    for unit in trunk[used:used+copies]:
        reset('trunk.0',unit)
        for k,coef in inputs.items():
            tw[unit,channels[k]]=coef*factor/(7 if k=='one' else 1)
        weights('pi')[:,unit]=0
        for action,coef in adjustments.items():
            weights('pi')[action,unit]=coef/(denom*copies)
    used+=copies
    assert used<=len(trunk)

# Respect masking and learned shopping preferences within each priority.
rectified({'one':1},{5:90,18:74,19:77,6:-22,7:-24,8:-22,9:34,10:-25,11:-35,
                      12:-40,13:43,14:-25,15:-24,16:-22,17:-27,27:-45,28:-45,29:-45,30:30,20:-12})
rectified({'tank_low':1},{6:54})
rectified({'hold_low':1},{8:64})
rectified({'depart':1},{9:-62,16:35,20:12,1:1.3,0:-0.7,31:-6})
rectified({'provision':1,'depart':1,'cells':-1},{14:86})
rectified({'provision':1,'depart':1,'kits':-1},{15:78})
# A kit heals 70 hp. Keep the ascending and descending rig alive in hazard rings.
rectified({'one':0.78,'health':-1},{21:42})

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
