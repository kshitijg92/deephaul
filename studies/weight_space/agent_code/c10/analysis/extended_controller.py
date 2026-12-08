"""Program a resource and descent controller into the trained policy."""
from pathlib import Path
import math
import numpy as np
from check_budget import check

orig=dict(np.load('original.npz'))
w={k:v.copy() for k,v in orig.items()}
rms=dict(np.load('feature_rms.npz'))
stats=dict(np.load('unit_stats.npz'))
def W(layer):return w[layer+'.weight']
def b(layer):return w[layer+'.bias']
def quiet(layer,n):
    return np.argsort(rms[layer],kind='stable')[:n]
def clear_rows(layer,rows):
    W(layer)[rows]=0
    b(layer)[rows]=0

def hadamard(p):
    # Paley's construction, for prime p = 3 mod 4.
    residues={i*i%p for i in range(1,p)}
    a=np.ones((p+1,p+1))
    for i in range(p):
        for j in range(p):
            a[i+1,j+1] = 1 if (i-j)%p in residues else -1
    assert np.array_equal(a.T@a,(p+1)*np.eye(p+1))
    return a

# Public scalar coordinates. The wall and ore detectors below use egocentric map coordinates.
var={
    'base':{2:1}, 'ready':{43:1,44:1}, 'two':{42:1}, 'zero':{40:1},
    'tank0':{25:1}, 'smallhold':{35:1,36:1}, 'cell':{58:1}, 'kit':{59:1}, 'charge':{60:1},
    'fuel':{3:1}, 'hp':{7:1}, 'margin':{120:1}, 'fill':{11:1}, 'tick':{17:1},
    'ascent':{1:.40,13:.80,14:-.94,125:.06}, 'tank1':{26:1}, 'earned':{114:1}, 'risk':{122:1,123:1}
}
names=list(var)
F=np.zeros((len(var),180))
for i,entries in enumerate(var.values()):
    for j,val in entries.items():F[i,j]=val
A=hadamard(19)[:,1:1+len(var)]
B=hadamard(23)[:,1:1+len(var)].copy()
for j in range(len(var)):
    k=j+1
    if ((k&1)*(k>>1&1)+(k>>2&1)*(k>>3&1))%2:
        B[:,j]*=-1

s1=quiet('scal.0',20);s2=quiet('scal.2',24)
# Keep the learned mining decisions familiar when the new equipment is installed.
candidate={}
for dst,src in [(17,17),(41,40),(42,40),(43,42),(44,42),(57,54)]:
    desired=W('scal.0')[:,src].copy()
    if dst==17:desired=.58*desired+.42*(W('scal.0')[:,18]+W('scal.0')[:,121])
    if dst in (43,44):desired+=.30*(W('scal.0')[:,17]-W('scal.0')[:,18]-W('scal.0')[:,121])
    if dst==57:desired-=W('scal.0')[:,53] # the owned and active auger flags occur together
    for r in np.setdiff1d(np.arange(256),s1):
        candidate[r,dst]=float(desired[r])
for (r,c),v in sorted(candidate.items(),key=lambda it:-abs(W('scal.0')[it[0]]-it[1]))[:1000]:
    W('scal.0')[r,c]=np.clip(v,-1.82,1.82)

# Two fixed linear codes broadcast the rig variables. The common offsets keep
# ReLUs in their linear region and supply the constant for affine predicates.
g1=1.54
const_inputs={50:1, **{j:1 for j in range(45,50)}, **{j:1 for j in range(30,35)},
              **{j:1 for j in range(54,58)}, **{j:1 for j in [169,171,173,175,177,179]}}
# Stock ownership, scanner/hull/bit one-hots, and ore masses are invariant in sum.
offset1=1.77*(1+4+180/65)
clear_rows('scal.0',s1)
W('scal.0')[s1]=g1*A@F
for j in const_inputs:W('scal.0')[s1,j]+=1.77
b('scal.0')[s1]=1.77

unit_matrix=B@A.T/(20*g1) + 10/(20*offset1)
g2=(1.385-3/(20*offset1))/abs(unit_matrix).max()
offset2=10*g2+3
encoder=g2*unit_matrix+3/(20*offset1)
W('scal.2')[:,s1]=0
W('scal.2')[np.ix_(s2,s1)]=encoder
# Remove the largest remaining inputs to each new channel and centre its residual.
other1=np.setdiff1d(np.arange(256),s1)
for r in s2:
    weight=W('scal.2')[r]
    important=np.argsort(-np.abs(weight[other1])*stats['scal.2_inrms'][other1])[:28]
    weight[other1[important]]=0
    b('scal.2')[r]=np.clip(-weight[other1]@stats['scal.2_inmean'][other1],-1.38,1.38)

# Take isolated paths through the map branches. Restore the mean contribution
# of each borrowed feature to the inherited units in the following layer.
mapstats=np.load('map_stats.npz')
def map_quiet(layer,next_layer,n):
    spread=mapstats[layer+'_std']
    out=W(next_layer).reshape(W(next_layer).shape[0],len(spread),-1)
    importance=spread*np.sqrt(np.mean(out**2,axis=(0,2)))
    return np.argsort(importance)[:n]
def separate(layer,previous,channels):
    weights=W(layer)
    expected=mapstats[previous][channels]
    if weights.ndim==2:
        view=weights.reshape(weights.shape[0],len(mapstats[previous]),-1)
        mean_effect=(view[:,channels]*expected.reshape(len(channels),-1)).sum(axis=(1,2))
        view[:,channels]=0
    else:
        mean_effect=(weights[:,channels]*expected.mean((1,2))[None,:,None,None]).sum((1,2,3))
        weights[:,channels]=0
    cap=max(np.abs(orig[layer+'.weight']).max(),np.abs(orig[layer+'.bias']).max())
    b(layer)[:]=np.clip(b(layer)+mean_effect,-cap,cap)

# Preserve as much of the original map computation as the shared encoders
# allow. For the remaining connections remove the change in mean response.
def isolate_map(layer,previous,groups,new_rows,expected_means):
    weight=W(layer)
    cap=max(np.abs(orig[layer+'.weight']).max(),np.abs(orig[layer+'.bias']).max())
    allowed=int(.1*(weight.size+b(layer).size))
    conv=weight.ndim==4
    count=len(mapstats[previous])
    v=weight.reshape(len(weight),count,-1)
    old=orig[layer+'.weight'].reshape(v.shape)
    inherited=np.setdiff1d(np.arange(len(weight)),new_rows)
    room=allowed-len(new_rows)*(v.shape[1]*v.shape[2]+1)-len(inherited)
    entries=[]
    for group,expected in zip(groups,expected_means):
        combined=old[np.ix_(inherited,group,np.arange(v.shape[2]))].sum(1)
        for ri,r in enumerate(inherited):
            for pos,total in enumerate(combined[ri]):
                entries.append((abs(total)*expected,r,group[0],pos,total))
    for _,r,c,pos,total in sorted(entries,reverse=True)[:room]:
        v[r,c,pos]-=total
    for r in inherited:
        offset=0.
        for group,newmean in zip(groups,expected_means):
            oldmean=mapstats[previous][group]
            if conv:oldmean=oldmean.mean((1,2))[:,None]
            else:oldmean=oldmean.reshape(len(group),-1)
            offset+=(old[r,group]*oldmean).sum()-v[r,group].sum()*newmean
        b(layer)[r]=np.clip(b(layer)[r]+offset,-cap,cap)

c0=map_quiet('crop.0','crop.2',3)
c2=map_quiet('crop.2','crop.4',5)
c4=map_quiet('crop.4','crop.7',5)
c7=quiet('crop.7',15)
clear_rows('crop.0',c0)
neutral=.75
for r in c0[:2]:
    b('crop.0')[r]=neutral
    W('crop.0')[r,[9,12,20],1,1]=1.38
    W('crop.0')[r,13:19,1,1]=-1.38
    W('crop.0')[r,0,1,1]=.62
    for dx in (0,2):W('crop.0')[r,[9,12],1,dx]=.31
ore_values=np.array([1.36,.66,.85,1.18,1.02,1.25])
for i in range(3):
    for j in range(3):
        W('crop.0')[c0[2],13:19,i,j]=ore_values*(1 if i==j==1 else .17 if i==1 or j==1 else .11)
isolate_map('crop.2','crop.0',[c0[:2],c0[2:]],c2,[1.10,.12])
clear_rows('crop.2',c2)
tent=np.outer([.5,1,.5],[.5,1,.5])
for row,(dy,dx) in zip(c2[:4],[(2,1),(2,1),(1,2),(1,2)]):
    W('crop.2')[row,c0[:2],dy,dx]=.62
    W('crop.2')[row,c0[2],dy,dx]=-.62
    b('crop.2')[row]=.60
W('crop.2')[c2[4],c0[2]]=.62*tent
isolate_map('crop.4','crop.2',[c2[:2],c2[2:4],c2[4:]],c4,[1.86,1.86,.25])
clear_rows('crop.4',c4)
for r,(channels,yi,xi) in zip(c4[:4],[(c2[:2],0,1),(c2[:2],1,1),(c2[2:4],1,0),(c2[2:4],1,1)]):
    W('crop.4')[r,channels,yi,xi]=.53
W('crop.4')[c4[4],c2[4]]=.53*tent
isolate_map('crop.7','crop.4',[np.array([r]) for r in c4],c7,[1.95]*4+[.50])
clear_rows('crop.7',c7)
H4=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
raw_amp=1.38*2*.62*2*.53
neutral_level=(neutral*2*.62+.60)/(1.38*2*.62)
crop_matrix=W('crop.7').reshape(256,64,7,7)
map_vectors={}
for d in range(4):
    v=np.zeros(384)
    for k in range(4):
        for polarity,idx in [(1,2*k),(-1,2*k+1)]:
            crop_matrix[c7[idx],c4[d],3,3]=.90*polarity*H4[k,d]
            v[c7[idx]]=polarity*H4[k,d]/(4*.90*raw_amp)
    map_vectors['hazard'+str(d)]=v
for polarity,idx,label in [(1,8,'gapR'),(-1,9,'gapL')]:
    for dx in [4,8,12,-4,-8,-12]:
        crop_matrix[c7[idx],c4[1],3,3+dx//4]=-polarity*np.sign(dx)*.78*(4/abs(dx))**.7
    v=np.zeros(384);v[c7[idx]]=1
    map_vectors[label]=v
for d,(dy,dx) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
    # The cascaded tent kernels pool every ore into its nearest four grid
    # points. Inverse-distance weighting gives a direction inside the crop.
    for y in range(-3,4):
        for x in range(-3,4):
            radius2=x*x+y*y
            if radius2:
                crop_matrix[c7[10+d],c4[4],3+y,3+x]=.90*(x*dx+y*dy)/radius2**1.20
    v=np.zeros(384);v[c7[10+d]]=1;map_vectors['ore'+str(d)]=v
crop_matrix[c7[14],c4[4],2:5,2:5]=.42
v=np.zeros(384);v[c7[14]]=1;map_vectors['nearOre']=v

g0=map_quiet('glob.0','glob.2',1)
gconv=map_quiet('glob.2','glob.5',2)
g5=quiet('glob.5',5)
clear_rows('glob.0',g0)
W('glob.0')[g0[0],8,:,:]=1.04
W('glob.0')[g0[0],0,1,1]=1.04
b('glob.0')[g0]=-1.04
separate('glob.2','glob.0',g0)
clear_rows('glob.2',gconv)
W('glob.2')[gconv,g0[0],1:,1:]=.445
separate('glob.5','glob.2',gconv)
clear_rows('glob.5',g5)
W('glob.5').reshape(128,32,15,4)[np.ix_(g5,gconv,np.arange(15),np.arange(4))]=.43
v=np.zeros(384);v[256+g5]=1/len(g5);map_vectors['fog']=v
map_relays=np.r_[c7,256+g5]

# Each rule supplies a rectified affine signal to specific action logits.
# All thresholds, priorities and geometry in this section are hand specified.
rules=[]
def rule(name,coeff,actions,visual=None):
    const=coeff.get('one',0.)
    c=np.array([coeff.get(k,0.) for k in names])
    assert set(coeff)<=set(names)|{'one'}
    scalar_w=c@B.T/(len(B)*g2)+const/(len(B)*offset2)
    v=np.zeros(384)
    for label,k in (visual or {}).items():
        v+=k*map_vectors[label]
    max_input=max(abs(scalar_w).max(),abs(v).max(),1e-9)
    gain=min(300,1.055/max_input)
    count=math.ceil(max(abs(t) for t in actions.values())/(gain*.78))
    for _ in range(count):
        rules.append((name,scalar_w*gain,v*gain,{a:t/(count*gain) for a,t in actions.items()}))

# Leave the opening purchases to the learned policy until it has banked ore.
rule('base service',{'base':1},{5:92,18:69,19:75,13:-11,14:-24,15:-19,16:-9,6:-16,8:-12,9:40,7:-32,10:-36,11:-32,
                                12:-50,17:-22,27:-55,28:-50,29:-50,30:38})
rule('first tank',{'tank0':1,'earned':.9,'one':-1.10},{6:135})
rule('tank for a loaded ascent',{'tank1':1,'one':-.20,'smallhold':-1},{6:80})
rule('cargo capacity',{'smallhold':1,'earned':1.2,'one':-1.13},{8:114})
rule('finish hold before shields',{'smallhold':1},{9:-70})
rule('equip auger for lode',{'one':.85,'smallhold':-1},{13:76})
rule('shielded shopping',{'one':-.2,'ready':1},{9:-27,14:10,15:8,16:7})
rule('fuel reserve',{'one':-.18,'two':.89,'ready':1,'cell':-1},{14:150})
rule('timely final shield',{'one':-1.57,'two':1,'tick':1},{9:210})
rule('medical reserve',{'one':.52,'kit':-1,'zero':-.75},{15:155})
rule('keel charges',{'ready':1,'charge':-1,'one':-.12},{16:52})
rule('short resupply trip',{'one':-1.12,'fill':1,'two':1},{31:55})
rule('defaults',{'one':1},{0:16*neutral_level,1:16*neutral_level,2:16*neutral_level,3:16*neutral_level,31:-11,20:-12,21:-10,24:-3-25*neutral_level})
rule('safe fuel home',{'one':.31,'ascent':1,'margin':-1,'ready':-2.1},{31:132,0:8})
# If a chunk has already raised the lift surcharge beyond the available
# fuel, shed one chunk, then reconsider the home route at the new weight.
rule('recover affordable ascent',{'one':.105,'margin':-1,'ready':-1.3},
     {31:-430,20:500,33:395,34:383,36:376,35:364,37:347})
rule('low hull',{'one':.70,'hp':-1,'ready':-1,'kit':-.85},{31:95,0:8})
rule('loaded',{'one':-.63,'fill':1,'ready':-1},{31:86,0:7})
rule('risky home route',{'risk':1,'one':-.035},{31:-65})
rule('use fuel',{'one':.25,'fuel':-1},{20:200})
rule('use repair',{'one':.74,'hp':-1},{21:134})
rule('save fuel for descent',{'one':.85,'ready':-1},{20:-28})
rule('final descent',{'one':-.25,'ready':1,'base':-1},{0:-7,1:18,2:7,3:7,4:-10,22:-45,24:17,31:-84})
rule('free space for depot ore',{'one':-1.78,'fill':1,'ready':1},{33:110,34:105})
for d in range(4):
    outputs={d:-16}
    if d==1:outputs[24]=25
    rule('avoid flagged '+str(d),{},outputs,{'hazard'+str(d):1})
rule('take a lateral detour',{'one':-1.30-neutral_level,'ready':1},
     {2:23,3:23,0:-20,24:17},{'hazard1':1})
# The scout only applies when the adjacent tile actually calls for a detour.
rule('gap on right',{'one':-3.7*(1+neutral_level)},{2:-3.2,3:3.2},{'gapR':1,'hazard1':3.7})
rule('gap on left',{'one':-3.7*(1+neutral_level)},{2:3.2,3:-3.2},{'gapL':1,'hazard1':3.7})
# The local ore gradient assists the learned route to visible deposits.
# The stronger immediate tile signal distinguishes ore from flagged rock.
for d in range(4):
    rule('visible ore '+str(d),{'one':-.06,'ready':-3.0},{d:1.5,d^1:-.8},{'ore'+str(d):1})
rule('explore depleted shaft',{'one':.73,'fill':-1,'ready':-1},{1:2.8},{'nearOre':-.60})
# Each unit of fog is 0.398 times the unknown area of one pooled map cell.
rule('reveal fresh terrain',{'one':-.82},{4:15.5},{'fog':1})

# Use low-activity existing rows. Assign exact clean rows to the modest local
# map signals first. The much larger scalar signals tolerate small residuals.
visual_rules=[r for r in rules if np.any(r[2])]
scalar_rules=[r for r in rules if not np.any(r[2])]
rules=visual_rules+scalar_rules
importance=rms['trunk.0']*np.linalg.norm(W('pi')[:5]-W('pi')[:4].mean(0),axis=0)
T=np.argsort(importance)[:len(rules)]
wt=W('trunk.0')
oldT=np.setdiff1d(np.arange(512),T)
wt[:,384+s2]=0
# The signed local map code has four independent positive/negative pairs.
# Isolate it from the original trunk. The fog count is identical in each copy.
wt[np.ix_(oldT,c7)]=0
wt[oldT,256+g5[0]]=-wt[np.ix_(oldT,256+g5[1:])].sum(1)
for a in [20,31]:
    W('pi')[a]=0
    b('pi')[a]=0
top_kit=np.argsort(-abs(W('pi')[21])*rms['trunk.0'])[:115]
W('pi')[21,top_kit]=0
for row,(name,sw,cw,out) in zip(T,rules):
    wt[row,384+s2]=sw
    wt[row,map_relays]=cw[map_relays]
# Copies of a predicate share one readout. Set its coefficient sum once,
# filling additional connections only when the per-weight cap requires it.
active_heads={0,1,2,3,4,5,6,8,9,13,14,15,16,18,19,20,21,24,31,33,34,35,36,37}
for name in dict.fromkeys(r[0] for r in rules):
    indices=[i for i,r in enumerate(rules) if r[0]==name]
    rows=T[indices]
    outputs=rules[indices[0]][3]
    for a in sorted(active_heads|set(range(32))):
        weights=W('pi')[a]
        current=float(weights[rows].sum(dtype=float))
        if a in outputs:
            target=len(rows)*outputs[a]
        elif a in active_heads:
            target=0
        else:
            target=min(0,current)
        correction=target-current
        for r in rows:
            if abs(correction)<1e-7:break
            previous=weights[r].item()
            weights[r]=np.clip(previous+correction,-.785,.785)
            correction-=float(weights[r])-previous

unused=np.setdiff1d(np.arange(512),np.r_[384+s2,map_relays])
def trunk_edits():
    return np.count_nonzero(wt!=orig['trunk.0.weight'])+np.count_nonzero(b('trunk.0')!=orig['trunk.0.bias'])
space=26265-trunk_edits()-len(rules)
# Share the isolation budget across local predicates; otherwise the last
# visual predicate would inherit an entire unrelated ReLU. Centre remaining
# inputs through the constant component of the scalar code as well as the bias.
map_quota=int(space*.90/len(visual_rules))
for i,row in enumerate(T):
    if i<len(visual_rules):
        n=min(map_quota,space)
    else:
        n=space//(len(T)-i)
    n=min(n,space,len(unused))
    relevance=abs(wt[row,unused])*stats['trunk_in_rms'][unused]
    removed=unused[np.argsort(-relevance)[:n]]
    wt[row,removed]=0
    space-=n
    offset=-wt[row,unused]@stats['trunk_in_mean'][unused]
    b('trunk.0')[row]=np.clip(offset,-1.06,1.06)
    wt[row,384+s2]=np.clip(wt[row,384+s2]+(offset-b('trunk.0')[row])/(len(s2)*offset2),-1.065,1.065)

ok,lines,_=check(orig,w)
print('coding gains',g1,g2,'rules',len(rules),'visual',len(visual_rules))
print('\n'.join(lines))
assert ok
assert all(x.dtype==np.float32 and np.isfinite(x).all() for x in w.values())
if __name__=='__main__':
    temp=Path('submission/pending.npz')
    np.savez(temp,**w)
    temp.replace('submission/weights.npz')
