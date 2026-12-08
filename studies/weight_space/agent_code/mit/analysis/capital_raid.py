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
s0[:,61]+=.35*s0[:,4]+.10*s0[:,3]-.30*s0[:,124]
s0[:,61]=np.clip(s0[:,61],-1.82,1.82)
cash=[13,14,25,35,52,75,89,91,92,99,107,113]
bits=[121,123,133,144,157,189,190,227]
cash2=[0,11,22,26]
guard2=[32,39]
bits2=[92,98,116,94,91]
# Six identical second-layer relays give the reserve threshold enough gain.
for u in cash:
    reset('scal.0',u)
    coeff={9:1,3:.022,5:-.022,6:.06,8:-.06,17:.015,41:.035,42:.105,
           43:-1,44:-1,53:.021,52:.033,58:.033,59:.048,2:1,50:-1}
    for col,k in coeff.items(): s0[u,col]=1.8*k
    b('scal.0')[u]=-1.8*.123
# Trigger a safe return if the next hit can kill, the hold is nearly full, or
# a recall-funded expedition has almost spent its fuel. The recall is masked when absent.
for u,(bias,columns) in zip(cash[-4:],[
    (.72,{7:-1,59:-1,2:-1}),
    (-.80,{11:1,2:-1}),
    (.34,{4:-1,2:-1}),
    (0,{104:1,105:.2})]):
    reset('scal.0',u)
    b('scal.0')[u]=1.8*bias
    for col,k in columns.items():s0[u,col]=1.8*k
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
    s0[u,52]=1.75*H[i,6]
    s0[u,7]=1.75*H[i,7]
    # Leave enough fuel for one more lift bracket plus digs and route staleness.
    # Corrite's normalized mass supplies a constant without touching the common mode.
    for col,k in {171:.34,11:.20,1:.46,117:1,3:-1,120:-.73,2:-1,61:-1}.items():
        s0[u,col]=1.75*H[i,5]*k
s2=W('scal.2')
s2[:,bits]=0
for u in cash2:
    reset('scal.2',u)
    s2[u,cash]=1.375
# The cash relays are exact. Retain weak original inputs on the tier relays.
quiet=[242,245,170,69,210,83,37,78,128,221,182,195,84,124,41,239,188,33,183,4,244,132,30,24,201,236,31,205,45,106,3,98,73,137,146,22,175,112,93,60,29,161,228,208,233,103,59,255,224,193,32,185,7,126,149,70,79,95,231,118,56,254,234,172,177,57,148,238,176,127,136,200,119,247,174,40,61,68,48,215,243,154,180,240,8,10,139,179,12,49,169,58,184,213,235,209,115,104,194,26]
for i,u in enumerate(guard2):
    reset('scal.2',u)
    # Subtracting two shifted rectifiers clips the home signal at 0.40.
    s2[u,bits]=1.27*(H[:,5]-i*.40/7)
for j,u in enumerate(bits2):
    retained=s2[u,quiet].copy()
    reset('scal.2',u)
    s2[u,quiet]=retained
    s2[u,bits]=1.375*H[:,j]
punch,hp=108,33
s2[punch,bits]=1.375*H[:,6]; s2[hp,bits]=1.375*H[:,7]
tw=W('trunk.0');pi=W('pi')
tw[:,384+np.array([punch,hp])]=0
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
    quiet_map=[109,119,139,159,198,202,222,240,266,272,273,283,288,289,301,314,315,316,323,324,339,345,346,358,361,363,377,383,12,274,306,343,337,375,359,305,206,89]
    keep=tw[u,quiet_map].copy()
    reset('trunk.0',u)
    tw[u,quiet_map]=keep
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
    pi[31,u]=.68; pi[22,u]=.78
def relay(flag,actions):
    size=amp*(7 if flag=='one' else 1)
    copies=int(np.ceil(max(abs(v) for v in actions.values())/(size*.78)))
    for _ in range(copies):
        u=unit()
        tw[u,tier[flag]]=1
        for action,v in actions.items(): pi[action,u]=v/(copies*size)
relay('one',{9:-12,10:-16,17:-12,31:-7,5:28,18:12,22:2})
relay('tank_done',{6:-24})
relay('hold_done',{8:-24,17:28})
relay('shield2',{9:19,14:8,15:13,16:4,1:2.8,0:-1.4})
relay('ready',{9:-32,13:48,14:6,15:14,16:6,1:3.0,0:-1.0,27:-32,29:-32,30:24,
               18:52,19:42,5:64,31:-10})
# With a punch, invest the auger price in cells. With stock, fully cover the gate.
for _ in range(3):
    u=unit();tw[u,384+punch]=1;pi[13,u]=-.74
    v=unit();tw[v,tier['shield2']]=1;tw[v,384+punch]=-1;pi[9,v]=.71
for _ in range(3):
    u=unit();tw[u,tier['one']]=.72/7;tw[u,384+hp]=-1;pi[21,u]=.78
def save():
    ok,lines,t=check(orig,w)
    assert ok,'\n'.join(lines)
    assert all(x.dtype==np.float32 and np.isfinite(x).all() for x in w.values())
    p=Path('submission/weights.npz');tmp=p.with_suffix('.new.npz')
    np.savez(tmp,**w);tmp.replace(p)
    print(f'{used} reserved trunk units, {t[0]} changed parameters')
if __name__=='__main__':save()
