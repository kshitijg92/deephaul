"""Compile a reserve for the final descent into the original policy."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_budget import check
orig=dict(np.load('original.npz'))
w={k:v.copy() for k,v in orig.items()}
def W(l): return w[l+'.weight']
def b(l): return w[l+'.bias']
def reset(l,unit):
    W(l)[unit]=0
    b(l)[unit]=0
s0=W('scal.0')
# The trained descent cue is shield 2; use it at full heat protection too.
s0[:,43:45]=s0[:,[42]]
s0[:,57]=s0[:,56]
# Keep some route length context; refund the outward commute in the learned fuel fraction.
s0[:,124]=.25*s0[:,124]+.40*s0[:,4]
cash=[13,14,25,35,52,75,89,91,92,99,107,113]
bits=[121,123,133,144,157,189,190,227]
cash2=[0,11,22,26]
guard2=[32,39]
bits2=[92,98,116,94,91]
# Six identical second-layer relays give the reserve threshold enough gain.
for u in cash:
    reset('scal.0',u)
    coeff={9:1,3:.022,5:-.022,6:.06,8:-.06,17:.015,41:.035,42:.105,
           43:-1,44:-1,53:.021,58:.033,59:.048,2:1,50:-1}
    for col,k in coeff.items(): s0[u,col]=1.8*k
    b('scal.0')[u]=-1.8*.142
# While away from base, injury without a kit and uncovered heat are urgent home cues.
u=cash[-1];reset('scal.0',u)
b('scal.0')[u]=1.8*.79
s0[u,[7,59,2]]=[-1.8,-1.8,-1.8]
u=cash[-2];reset('scal.0',u)
s0[u,104]=1.8
edge=cash[-3];reset('scal.0',edge)
s0[edge,[105,106,107,108]]=[1.8,1.1,.55,.18]
# Eight orthogonal sign patterns relay four tier indicators.
flags={'tank_done':list(range(27,30)), 'hold_done':list(range(37,40)),
       'shield2':[42], 'ready':[43,44]}
H=np.array([[(-1)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
amp=8*1.75*1.375
for i,u in enumerate(bits):
    reset('scal.0',u)
    b('scal.0')[u]=1.75
    s0[u,[50,110,*range(30,35),*range(45,50),*range(54,58),169]]=1.75
    for j,cols in enumerate(flags.values(),1): s0[u,cols]=1.75*H[i,j]
    s0[u,59]=-1.75*H[i,6]
    s0[u,35:37]=-1.75*H[i,6]
    s0[u,112]=1.75*H[i,6]*.85
    s0[u,7]=1.75*H[i,7]
    # Leave enough fuel for one more lift bracket plus digs and route staleness.
    # Corrite's normalized mass supplies a constant without touching the common mode.
    for col,k in {171:.34,11:.20,1:.46,117:1,3:-1,120:-.73,2:-1}.items():
        s0[u,col]=1.75*H[i,5]*k
s2=W('scal.2')
s2[:,bits]=0
for u in cash2:
    reset('scal.2',u)
    s2[u,cash]=1.375
    s2[u,edge]=0
# The cash relays are exact. Retain weak original inputs on the tier relays.
quiet=[242,245,170,69,210,83,37,78,128,221,182,195,84,124,41,239,188,33,183,4,244,132,30,24,201,236,31,205,45,106,3,98,73,137,146,22,175,112,93,60,29,161,228,208,233,103,59,255,224,193,32,185,7,126,149,70,79,95,231,118,56,254,234,172,177,57,148,238,176,127,136,200,119,247,174,40,61,68,48,215,243,154,180,240,8,10,139,179,12,49,169,58,184,213,235,209,115,104,194,26]
for i,u in enumerate(guard2):
    reset('scal.2',u)
    # Subtracting two shifted rectifiers clips the home signal at 0.40.
    s2[u,bits]=1.27*(H[:,5]-i*.40/7)
for j,u in enumerate(bits2):
    other=[k for k in range(256) if k not in quiet and k not in cash and k not in bits]
    smaller=np.argsort(abs(s2[u,other]))[:49]
    keep=quiet+[other[k] for k in smaller]
    retained=s2[u,keep].copy()
    reset('scal.2',u)
    s2[u,keep]=retained
    s2[u,bits]=1.375*H[:,j]
# Two quieter scalar units keep their trained background and gain a stock or health signal.
kitunit,hpunit=108,33
s2[kitunit,bits]=1.375*H[:,6]
s2[hpunit,bits]=1.375*H[:,7]
heatunit=100;reset('scal.2',heatunit);s2[heatunit,edge]=1.375
tw=W('trunk.0');pi=W('pi')
diff=orig['pi.weight'][1]-(orig['pi.weight'][2]+orig['pi.weight'][3])/2
tw[:,384+heatunit]=-np.sign(diff)
# At the learned deep-bit purchase, buy the fuel-efficient bit.
pi[13]=pi[12];b('pi')[13]=b('pi')[12]
tw[:,384+np.array([kitunit,hpunit])]=0
bank=np.array(cash2)+384
tier=dict(zip(['one',*flags],np.array(bits2)+384))
tw[:,list(tier.values())]=0
tw[:,bank]=0
tw[:,384+np.array(guard2)]=0
trunk=[77,493,207,428,267,441,395,209,8,416,309,151,445,11,52,463,230,152,284,73,443,300,508,16,169,472,217,27,436,457,482,305,114,117,15,43,226,504,368,327,157,10,277,239,92,473,18,381,387,339]
used=0
def unit():
    global used
    u=trunk[used]
    used+=1
    quiet_map=[109,119,139,159,198,202,222,240,266,272,273,283,288,289,301,314,315,316,323,324,339,345,346,358,361,363,377,383,12,274,306,343,337,375,359,305,206,89,319,317,322,350,22,295,280,6,262,128,258,348,349,355,332,357,291,329,279,304,369,364,257,296,378,376,341,373,250,352,318,311,303,297,259,380,292,290,362,256,333,340,294,268,261,335,300,299]
    retained=tw[u,quiet_map].copy()
    reset('trunk.0',u)
    tw[u,quiet_map]=retained
    pi[:32,u]=0
    return u
pi[31]=pi[0];b('pi')[31]=b('pi')[0]
for _ in range(12):
    u=unit()
    tw[u,bank]=1.05
    tw[u,384+guard2[0]]=1.05
    tw[u,384+guard2[1]]=-1.05
    tw[u,tier['ready']]=-1.05
    tw[u,tier['shield2']]=-1.05
    pi[9,u]=.76
    pi[31,u]=.72
    pi[1,u]=-.52
def relay(flag,actions):
    size=amp*(7 if flag=='one' else 1)
    copies=int(np.ceil(max(abs(v) for v in actions.values())/(size*.78)))
    for _ in range(copies):
        u=unit()
        tw[u,tier[flag]]=1
        for action,v in actions.items(): pi[action,u]=v/(copies*size)
relay('one',{5:55,18:33,6:-25,8:32,9:-12,10:-19,17:-14,15:9,12:-36,21:-6,27:-26,31:-6})
relay('tank_done',{6:-14})
relay('hold_done',{8:-44,6:25})
relay('shield2',{9:29})
relay('ready',{9:-32,13:52,14:4,15:2,16:5,1:3.8,0:-1.2,27:-32,29:-32,30:24,
               18:15,19:35,5:15,31:-10})
# Buy a kit before another cell on the final trip when the kit slot is empty.
for _ in range(4):
    u=unit()
    tw[u,384+kitunit]=1
    pi[15,u]=.75
# A kit covers the next high-damage event in a hazard ring.
for _ in range(3):
    u=unit()
    tw[u,tier['one']]=.74/7
    tw[u,384+hpunit]=-1
    pi[21,u]=.75
def save():
    ok,lines,t=check(orig,w)
    assert ok,'\n'.join(lines)
    assert all(x.dtype==np.float32 and np.isfinite(x).all() for x in w.values())
    p=Path('submission/weights.npz');tmp=p.with_suffix('.new.npz')
    np.savez(tmp,**w);tmp.replace(p)
    print(f'{used} reserved trunk units, {t[0]} changed parameters')
if __name__=='__main__':save()
