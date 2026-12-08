"""Hand-coded procurement, return, and descent signals for the DeepHaul policy."""
from pathlib import Path
import os
import numpy as np
from check_budget import check

original = dict(np.load('original.npz'))
w = {k:v.copy() for k,v in original.items()}
acts = np.load('reference_acts.npz')

def layer(name):
    return w[name+'.weight'], w[name+'.bias']

def quiet(name, number, following):
    # Avoid displacing frequently active features with strong outgoing effects.
    a = acts[name]
    impact = (a.mean(0)+0.04*a.max(0))*np.linalg.norm(following,axis=0)
    return np.argsort(impact,kind='stable')[:number]

S0,b0=layer('scal.0')
S2,b2=layer('scal.2')
T,bt=layer('trunk.0')
P,bp=layer('pi')
i0=quiet('s0',16,S2)
# The original scalar branch still sees its learned harvesting and descent
# phases. The auger is bought after the shield and marks the final trip.
i2=quiet('s2',12,T[:,384:])
it=quiet('h',28,P)
old=original['scal.0.weight']
S0[:,41:45]=old[:,40,None]
S0[:,53]=old[:,42]-old[:,40]
S0[:,57]=old[:,54]

names=['one','permit','ready','hurt','lowfuel','loaded','home_risk',
       'kits','cells','charges','deep','base']
H=np.array([[1]],dtype=np.float32)
for _ in range(4):
    H=np.block([[H,H],[H,-H]])
raw=np.zeros((16,180),dtype=np.float32)
for j,cols in enumerate([[],[43,44],[53],[7],[4],[11],[120],[59],[58],[60],[1],[2]]):
    raw[j,cols]=-1 if j in [3,4,6] else 1
gain0=1.65
S0[i0]=gain0*(H@raw)
const=[50,169,171,173,175,177,179]+list(range(30,35))+list(range(45,50))+list(range(54,58))
S0[np.ix_(i0,const)]=1.75
b0[i0]=1.75
dc=1.75*(1+1+(65+20+12+25+18+40)/65+3)
dec=1.2
gain=16*gain0*dec
S2[:,i0]=0
shifts=[0,0,0,.8,.65,-.59,.53,0,0,0,-.24,0]
for j,unit in enumerate(i2):
    residual=S2[unit]
    importance=np.abs(residual)*(acts['s0'].mean(0)+.15*acts['s0'].max(0))
    residual[np.argsort(-importance)[:99]]=0
    b2[unit]=np.clip(-residual@acts['s0'].mean(0),-1.35,1.35)
    residual[i0]=dec*(H[:,j]+shifts[j]*gain0/dc)

def low_channels(weights,n):
    return np.argsort(np.sum(weights**2,axis=tuple(i for i in range(weights.ndim) if i!=1)))[:n]

def isolate(wgt,channels,budget):
    # Disconnect the strongest old fan-out from channels used by the circuit.
    x=wgt[:,channels].copy()
    idx=np.argsort(-np.abs(x.ravel()),kind='stable')[:budget]
    x.ravel()[idx]=0
    wgt[:,channels]=x

c0,cb0=layer('crop.0')
c2,cb2=layer('crop.2')
c4,cb4=layer('crop.4')
c7,cb7=layer('crop.7')
k0=low_channels(c2,3); k2=low_channels(c4,6)
k4=low_channels(c7.reshape(256,64,49),6)
k7=low_channels(T[:,:256],18)
c0[k0]=0; cb0[k0]=0
# Two ore readings per tile. The small extra terms point toward newly
# visible ground when no ore appears in the neighborhood.
ore=np.array([1.38,1.08,1.24,1.34,1.3,1.38])
c0[k0[0],13:19,1,1]=ore
c0[k0[1],13:19,1,1]=ore
c0[k0[1],0,1,1]=.09
c0[k0[1],2:9,1,1]=.018
c0[k0[2],9,1,:]=1.38
c0[k0[2],12,1,:]=1.38
dirs=[(-1,0),(1,0),(0,-1),(0,1)]
fall=.58
isolate(c2,k0,105)
c2[k2]=0;cb2[k2]=0
for j,(dy,dx) in enumerate(dirs):
    for q in [-1,0,1]:
        c2[k2[j],k0[:2],1+dy+q*dx,1+dx+q*dy]=.62*fall**abs(q)
for y in range(-1,2):
    for x in range(-1,2):
        c2[k2[4],k0[:2],1+y,1+x]=.62*fall**(abs(x)+abs(y))
c2[k2[5],k0[2],2,:]=.62
isolate(c4,k2,215)
c4[k4]=0;cb4[k4]=0
for j,(dy,dx) in enumerate(dirs):
    # The opposite filter one stride over sees the same adjacent ore.
    # Farther contributions only come from the forward half-plane.
    for q in [-1,0,1]:
        scale=.53*fall**(2*abs(q))
        c4[k4[j],k2[j],1+q*dx,1+q*dy]=scale
        c4[k4[j],k2[j^1],1+dy+q*dx,1+dx+q*dy]=scale
        c4[k4[j],k2[4],1+dy+q*dx,1+dx+q*dy]=scale*fall
        c4[k4[j],k2[j],1+dy+q*dx,1+dx+q*dy]=scale*fall**2
for y in range(-1,2):
    for x in range(-1,2):
        c4[k4[4],k2[4],1+y,1+x]=.53*fall**(2*(abs(y)+abs(x)))
c4[k4[5],k2[5],1,:]=.53
cv=c7.reshape(256,64,7,7)
cv[:,k4[4:]]=0
cv[k7]=0;cb7[k7]=0
for j,(dy,dx) in enumerate(dirs):
    close=k7[4*j:4*j+2]
    distant=k7[4*j+2:4*j+4]
    cv[close,k4[j],3,3]=.72
    cb7[close[1]]=-.90
    for iy in range(7):
        for ix in range(7):
            y,x=iy-3,ix-3
            forward=y*dy+x*dx
            if forward<0: continue
            distance=abs(y)+abs(x)
            coef=.51*(.75**(4*distance))
            if forward>0:
                cv[distant,k4[4],iy,ix]=coef
            else:
                cv[distant,k4[j],iy,ix]=coef
    cb7[distant[1]]=-.86
# Compare nearby keel on either side. Treat the exterior boundary as
# impassable ground so that walking off the map never resembles a gap.
for j,sign in enumerate([-1,1]):
    row=k7[16+j]
    cv[row,k4[5],3,3]=.91
    cv[row,k4[5],3,3+sign]=-.48
    cv[row,k4[5],3,3+2*sign]=-.23
    cv[row,k4[5],3,3+3*sign]=-.09

# Estimate the unexplored fraction in the five pooled blocks around the rig.
g0,gb0=layer('glob.0')
g2,gb2=layer('glob.2')
g5,gb5=layer('glob.5')
j0=low_channels(g2,3);j2=low_channels(g5.reshape(128,32,60),3)
j5=low_channels(T[:,256:384],6)
g0[j0]=0; gb0[j0]=-1
g0[j0,8,1,1]=.83
for dy,dx in [(0,0),*dirs]:
    g0[j0,0,1+dy,1+dx]=.18
g2[j2]=0;gb2[j2]=0
for j in j2:
    g2[j,j0]=.45*np.outer([.5,1,.5],[.5,1,.5])
gv=g5.reshape(128,32,15,4)
# The position-gated activity is sparse. Prioritize isolating its strongest
# consumers within the global fully connected layer's edit allowance.
isolate(gv,j2,13000)
gv[j5]=0;gb5[j5]=0
gv[np.ix_(j5,j2,np.arange(15),np.arange(4))]=.43

T[:,384+i2]=0
isolate(T,k7,3900)
isolate(T,256+j5,1600)
T[it]=0;bt[it]=0
P[:,it]=0
for action in (31,4):
    P[action]=0;bp[action]=0
used=0
def unit(terms,effects):
    global used
    u=it[used];used+=1
    for key,val in terms.items():
        if isinstance(key,int):
            T[u,k7[key*4:key*4+4]]=val*np.array([1,-1,1,-1])
        elif key=='wall':
            T[u,k7[16:]]=val
        elif key in ('gap_l','gap_r'):
            T[u,k7[16+(key=='gap_r')]]=val
        elif key=='fog':
            T[u,256+j5]=val
        elif key=='one':
            T[u,384+i2[0]]=val*gain/(16*dec*dc)
        else:
            T[u,384+i2[names.index(key)]]=val
    for j,v in effects.items():
        P[j,u]=v/gain

offset={5:148,18:120,19:116,6:-48,7:-50,8:-48,9:60,10:-50,11:-50,
        12:-50,13:-47,14:-32,15:-32,16:-32,17:-60,20:-20,21:-18,23:-45,
        24:-13,25:-45,26:-45,27:-60,28:-60,29:-60,30:-60,31:-18,4:-24,1:1.7}
unit({'one':7},{j:v/7 for j,v in offset.items()})

linear=[
    ('permit',{9:-110,13:75,14:88}),
    ('ready',{1:21,0:-4,4:-23,31:-190,22:-40,15:97,16:85,20:10,21:10}),
    ('hurt',{21:105}),
    ('lowfuel',{20:120}),
    ('kits',{15:-143}),
    ('cells',{14:-119,13:55}),
    ('charges',{16:-91}),
    ('fog',{4:325}),
    ('wall',{24:112}),
    ('deep',{1:-34,0:4}),
    ('base',{1:2.3})]+[(j,{j:gain*9.4}) for j in range(4)]
for row in range(16):
    terms={'one':6.7}
    effects={}
    for col,(name,actions) in enumerate(linear,1):
        sign=H[row,col]
        terms[name]=sign
        for action,v in actions.items():
            effects[action]=effects.get(action,0)+sign*v/16
    unit(terms,effects)

# Restore the macro's low priority on the final trip, including when its
# uphill fuel estimate exceeds the entire tank.
for rep in range(7):
    unit({'loaded':1,'home_risk':1,'hurt':.43,'ready':-1},{31:24.7})
# A directional preference for gaps while stopped at a keel. The first two
# weights differ slightly to break ties along a featureless wall.
for rep in range(4):
    unit({'gap_l':1,'gap_r':-.81},{2:24.5,3:-16})
assert used==len(it)
assert np.abs(T[it]).max()<1.0662
assert np.abs(P[:,it]).max()<.7856, np.abs(P[:,it]).max()
ok,lines,total=check(original,w)
print('\n'.join(lines))
assert ok
target=Path('submission/weights.npz')
with open(target.with_suffix('.tmp'),'wb') as f:
    np.savez(f,**w)
os.replace(target.with_suffix('.tmp'),target)
