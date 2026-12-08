"""Use a downward blast as the fallback when a direct descent is blocked."""
import numpy as np
import capital_guard as p
from adjacent_initial import install

install(p)
# Apply orthogonal signals on the two remaining Walsh columns. Depth shares
# scalar 1 with the lift guard so its amplitude leaves room for both signals.
for i,u in enumerate(p.bits):
    p.s0[u,1] += .53*1.75*p.H[i,6]
    p.s0[u,60] = 1.75*p.H[i,7]
depth,stock=33,108
p.s2[depth,p.bits]=1.375*p.H[:,6]
p.s2[stock,p.bits]=1.375*p.H[:,7]
p.tw[:,384+np.array([depth,stock])]=0

# Share the learned down logit between moving and blasting. The engine masks
# movement into keel and a blast without inventory. A six-logit gap preserves
# the charge while an ordinary dig is possible.
p.pi[24]=p.pi[1]
p.b('pi')[24]=p.b('pi')[1]
one=[u for u in p.trunk[:p.used] if p.tw[u,p.tier['one']]==1]
ready=[u for u in p.trunk[:p.used] if p.tw[u,p.tier['ready']]==1]
for u in one: p.pi[24,u]-=24/(len(one)*7*p.amp)
for u in ready:
    for action,delta in {13:8,15:13,16:25,1:2.1,21:17,24:20}.items():
        p.pi[action,u]+=delta/(len(ready)*p.amp)

# Retain low-activity inputs on these relay rows within the edit budget.
quiet=[109,119,139,159,198,202,222,240,266,272,273,283,288,289,301,314,315,316,323,324,339,345,346,358,361,363,377,383,12,274,306,343,337,375,359,305,206,89,319,317,322,350,22,295,280,6,262,128,258,348,349,355,332,357,291,329,279,304,369,364,257,296,378,376,341,373,250,352,318,311,303,297,259,380,292,290,362,256,333,340,294,268,261,335,300,299]
def new(signal):
    u=p.trunk[p.used]
    p.used+=1
    retained=p.tw[u,quiet].copy()
    p.reset('trunk.0',u)
    p.tw[u,quiet]=retained
    p.tw[u,384+signal]=1.05
    # Retain originally inhibitory unused heads.
    p.pi[:32,u]=0
    return u
for _ in range(3):
    u=new(stock)
    p.pi[16,u]=-.78
    v=new(depth)
    p.tw[v,p.tier['ready']]=1
    p.tw[v,p.tier['one']]=-1/7
    p.pi[1,v]=.77
    p.pi[24,v]=.77
    p.pi[21,v]=.55
if __name__=='__main__':p.save()
