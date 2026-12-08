"""Protect the final descent against the lode's surveyed and unsurveyed hazard rings."""
import numpy as np
import capital_guard as p
from adjacent_initial import install

install(p)

# Shift all four neighbor scores by the same amount on unflagged terrain.
# A positive reading removes the shift before the rest of the crop circuit.
p.b('crop.0')[28]=1.35
p.W('crop.0')[28,20:22,1,1]=-1.36

kit,hp=108,33
for i,u in enumerate(p.bits):
    p.s0[u,111]=.36*1.75*p.H[i,6]
    p.s0[u,59]=-1.75*p.H[i,6]
    p.s0[u,7]=1.75*p.H[i,7]
p.s2[kit,p.bits]=1.375*p.H[:,6]
p.s2[hp,p.bits]=1.375*p.H[:,7]
p.tw[:,384+np.array([kit,hp])]=0

ready=[u for u in p.trunk[:p.used] if p.tw[u,p.tier['ready']]==1]
for u in ready:
    p.pi[15,u]+=4/(len(ready)*p.amp)

# Use low-activity map inputs as background to the two small threshold relays.
quiet=[109,119,139,159,198,202,222,240,266,272,273,283,288,289,301,314,315,316,323,324,339,345,346,358,361,363,377,383,12,274,306,343,337,375,359,305,206,89,319,317,322,350,22,295,280,6,262,128,258,348,349,355,332,357,291,329,279,304,369,364,257,296,378,376,341,373,250,352,318,311,303,297,259,380,292,290,362,256,333,340,294,268,261,335,300,299]
def relay():
    u=p.trunk[p.used]
    p.used+=1
    retained=p.tw[u,quiet].copy()
    p.reset('trunk.0',u)
    p.tw[u,quiet]=retained
    p.pi[:,u]=0
    return u

for _ in range(3):
    u=relay()
    p.tw[u,p.tier['one']]=-1/7
    p.tw[u,p.tier['ready']]=1
    p.tw[u,384+kit]=1.05
    p.pi[15,u]=.78
    v=relay()
    p.tw[v,p.tier['one']]=.82/7
    p.tw[v,384+hp]=-1.05
    p.pi[21,v]=.78
if __name__=='__main__':p.save()
