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
trunk = [77,493,207,428,267,441,395,209,8,416,309,151,445,11,52,463,230,152,284,73,443,300,508,16,169,472,217,27,436,457,482,305,114,117,15,43,226,504,368,327,157,10,277,239,92,473,18,381,387,339,175,180,190,341]
# Paley's order-12 Hadamard matrix broadcasts eleven features and a constant.
signs=np.ones((12,12))
for i in range(11):
    for j in range(11):
        d=(i-j)%11
        signs[i+1,j+1]=1 if d in {1,3,4,5,9} else -1
assert np.array_equal(signs.T@signs,12*np.eye(12))
gain1,gain2 = 1.75,1.375
scale=12*gain1*gain2
features = {'tank_low':[25], 'route_risk':[122,123,119], 'provision':[41,42], 'depart':[43,44],
            'cells':[58], 'kits':[59], 'health':[7], 'margin':[120], 'cargo':[11], 'depth':[1], 'fuel':[4]}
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
from map_fields import install
map_units=install(w)
tw=weights('trunk.0')
tw[:,map_units]=0
tw[:,list(channels.values())]=0
used=0
# Keep the original low-activity map inputs to these trunk units.
quiet_map=[64, 75, 76, 109, 119, 139, 159, 198, 202, 222, 240, 260, 266, 272, 273, 283, 288, 289, 301, 314, 315, 316, 323, 324, 339, 345, 346, 358, 361, 363, 377, 383, 12, 274, 306, 343, 337, 375, 359, 305, 206, 89, 319, 317, 322, 350, 22, 295, 280, 6, 262, 128, 258, 348, 349, 355, 332, 357, 291, 329, 279, 304, 369, 364, 257, 296, 378, 376, 341, 373, 250, 352, 318, 311, 303, 297, 259, 380, 292, 290, 362, 256, 333, 340, 294, 268, 261, 335, 300, 299, 267, 293, 365, 307, 264, 347, 244, 368, 302, 309, 263, 356, 360, 313, 270, 353, 382, 330, 371, 308, 351, 367, 328, 312, 372, 285, 320, 278, 331, 298, 269, 25, 354, 287, 325]
def reset_trunk(unit):
    residual=tw[unit,quiet_map].copy()
    reset('trunk.0',unit)
    tw[unit,quiet_map]=residual
def clear_head(unit):
    # Inhibitory connections to jettison and unused lateral blast actions can stay.
    active=list(range(23))+[24,27,28,29,30,31]
    weights('pi')[active,unit]=0
def rectified(inputs, adjustments):
    """Add ReLU(sum(inputs * named scalars)) times the given logit increments."""
    global used
    factor = min([constant/abs(inputs.get('one',1) or 1)]+[1/abs(v) for k,v in inputs.items() if k!='one' and v])
    denom=scale*factor
    copies=int(np.ceil(max(abs(v) for v in adjustments.values())/(0.78*denom)))
    for unit in trunk[used:used+copies]:
        reset_trunk(unit)
        for k,coef in inputs.items():
            tw[unit,channels[k]]=coef*factor/(constant if k=='one' else 1)
        clear_head(unit)
        for action,coef in adjustments.items():
            weights('pi')[action,unit]=coef/(denom*copies)
    used+=copies
    assert used<=len(trunk)

# The learned up preference carries information about returning to base.
weights('pi')[31]=weights('pi')[0]
biases('pi')[31]=biases('pi')[0]
rectified({'one':1},{5:90,18:64,19:26,6:-20,7:-20,8:-36,9:43,10:-20,12:-36,
                      13:-16,14:-20,15:-13,16:-17,17:-26,20:-18,27:-35,28:-35,29:-35,30:20,31:-5})
rectified({'tank_low':1},{6:25})
rectified({'provision':1,'depart':1},{13:62})
rectified({'depart':1},{9:-66,16:32,20:26,1:1.5,0:-1,31:-32})
rectified({'provision':1,'depart':1,'cells':-1.5},{14:61})
rectified({'provision':1,'depart':1,'kits':-1.85},{15:61})
rectified({'one':0.80,'health':-1},{21:60})
rectified({'one':0.30,'margin':-1,'depart':-1,'route_risk':-1},{31:52})
rectified({'cargo':1,'one':-0.80,'depart':-1,'route_risk':-1},{31:62})
rectified({'depth':1,'one':-0.48,'depart':-1},{1:-65,2:8,3:8})
rectified({'one':.22,'fuel':-1},{20:88})
# Bounded spatial steering keeps large ore fields from swamping service and safety actions.
for action,source in enumerate(map_units):
    ceiling=9 if action!=4 else 12
    for shift,sign in [(0,1),(ceiling,-1)]:
        unit=trunk[used]
        used+=1
        reset_trunk(unit)
        tw[unit,source]=1
        tw[unit,channels['depart']]=-1 if action!=4 else -.4
        tw[unit,channels['one']]=-shift/(constant*scale)
        clear_head(unit)
        weights('pi')[action,unit]=sign*.76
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
