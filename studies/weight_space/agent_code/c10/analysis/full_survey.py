"""DeepHaul weight edit. Add an outfitting policy alongside the trained miner."""
from pathlib import Path
import math
import numpy as np
from check_budget import check

original=dict(np.load('original.npz'))
w={k:a.copy() for k,a in original.items()}
rms=np.load('feature_rms.npz')
stats=np.load('unit_stats.npz')
def weights(layer):return w[layer+'.weight']
def biases(layer):return w[layer+'.bias']
def quiet(layer,n):return np.argsort(rms[layer],kind='stable')[:n]

def hadamard(p):
    residues={i*i%p for i in range(1,p)}
    result=np.ones((p+1,p+1))
    for i in range(p):
        for j in range(p):
            result[i+1,j+1]=1 if (i-j)%p in residues else -1
    assert np.array_equal(result.T@result,(p+1)*np.eye(p+1))
    return result

# Tier 1 and 2 shields are purchased while the rig is still earning its
# launch money. Tier 3 identifies the final trip. Preserve the learned
# equipment and clock representation throughout the initial mining trips.
sw=weights('scal.0')
reference=original['scal.0.weight']
for col in (41,):
    sw[:,col]=reference[:,40]
for col in (43,44):
    sw[:,col]=np.clip(reference[:,42]+.20*(reference[:,17]-reference[:,18]-reference[:,121]),-1.82,1.82)
sw[:,53]=0
sw[:,57]=reference[:,56]

fields={'first':{41:1}, 'second':{42:1}, 'go':{43:1,44:1}, 'fill':{11:1},
        'bigHold':{37:1,38:1,39:1},'time':{17:1},'cell':{58:1},'kit':{59:1},'charge':{60:1},
        'capacity':{5:1},'fuel':{3:1},'health':{7:1},'x':{0:1},'depth':{1:1},
        'funds':{9:1,3:.022,5:-.022,6:.060,8:-.060,27:.011,28:.011,29:.011,17:.100,53:.021}}
names=list(fields)
F=np.zeros((len(names),180))
for i,entries in enumerate(fields.values()):
    for j,coefficient in entries.items():F[i,j]=coefficient
A=np.ones((1,1))
for _ in range(4):A=np.block([[A,A],[A,-A]])
A=A[:,1:]
B=hadamard(19)[:,1:1+len(names)].copy()
for j in range(len(names)):
    k=j+1
    if ((k&1)*(k>>1&1)+(k>>2&1)*(k>>3&1))%2:B[:,j]*=-1
s1=quiet('scal.0',16)
s2=quiet('scal.2',24)[:20]
budget2=quiet('scal.2',24)[20:]
g1=1.49
offset1=1.77*(1+4+180/65)
sw[s1]=g1*A@F
for j in [50,*range(45,50),*range(30,35),*range(54,58),169,171,173,175,177,179]:
    sw[s1,j]+=1.77
biases('scal.0')[s1]=1.77
inherited1=np.setdiff1d(np.arange(256),s1)

unit=B@A.T/(len(A)*g1)+10/(len(A)*offset1)
g2=(1.385-3/(len(A)*offset1))/np.abs(unit).max()
offset2=10*g2+3
w2=weights('scal.2')
w2[:,s1]=0
w2[np.ix_(s2,s1)]=g2*unit+3/(len(A)*offset1)
for row in s2:
    old=w2[row,inherited1]
    largest=np.argsort(-np.abs(old)*stats['scal.2_inrms'][inherited1])[:12]
    w2[row,inherited1[largest]]=0
    offset=-w2[row,inherited1]@stats['scal.2_inmean'][inherited1]
    biases('scal.2')[row]=np.clip(offset,-1.38,1.38)

# Exact threshold on cash after servicing, with a smaller fuel allowance for a
# large tank. No inherited inputs enter the four threshold relays.
bank_cut=.204
coef=A[:,names.index('funds')]/(len(A)*g1)-bank_cut/(len(A)*offset1)
bank_gain=1.38/abs(coef).max()
w2[budget2]=0
biases('scal.2')[budget2]=0
w2[np.ix_(budget2,s1)]=coef[None,:]*bank_gain
# Specify each rule as a rectified affine expression in public state and
# a set of additive action-logit corrections per unit of that expression.
rules=[]
def rule(name,terms,actions,max_gain=200):
    c=np.array([terms.get(k,0) for k in names])
    v=c@B.T/(len(B)*g2)+terms.get('one',0)/(len(B)*offset2)
    gain=min(max_gain,1.05/max(1e-9,np.abs(v).max()))
    copies=math.ceil(max(abs(a) for a in actions.values())/(.78*gain))
    for _ in range(copies):
        rules.append((name,gain*v,{k:v/(gain*copies) for k,v in actions.items()}))

# The first shield is the latch. Protect the miner's working capital until
# it can pay for the heat crossing, the auger, and its supplies together.
rule('uncommitted shield score',{'one':1},{9:-14})
rule('save surplus from a large sale',{'funds':1,'time':-.08,'one':-.095},
     {7:-120,10:-135,12:-80,17:-75})
# During a long mining phase, the auger can pay for itself in cheaper
# refuels. Count its cost towards the launch reserve once it is owned.
rule('efficient mining on a long run',{'time':1,'bigHold':.45,'funds':2.5,'go':-1,'one':-.76},
     {13:116,5:121,18:124,19:124,27:-105,28:-80,29:-95,30:85,12:-55})
rule('hold is ready',{'bigHold':1,'one':-.12},{8:-30})
rule('tank is ready',{'capacity':1,'one':-.38},{6:-160})
rule('defer optional equipment',{'one':1},{7:-6,8:2.1,10:-8})

# Items and the cutter are bought during the same stop. Fill and sell before
# consuming the credit reserve. The legality mask skips completed purchases.
rule('prepare for the floor',{'first':1,'second':1,'one':-.23},
     {5:140,18:124,19:130,9:99,13:82,7:-32,8:-37,10:-40,6:-32,12:-45,
      17:-45,27:-65,28:-65,29:-65,30:65,20:-20})
rule('depart fully serviced',{'go':1,'one':-.22},
     {5:160,18:150,19:155,13:135,30:110,27:-90,28:-90,29:-90,12:-49,
      6:-44,7:-35,8:-52,10:-44,17:-45,9:56})
rule('kit before departure',{'first':.11,'second':.18,'go':.68,'kit':-1,'one':-.05},{15:131})
rule('fuel before departure',{'second':.46,'go':.88,'capacity':-1,'cell':-.51},{14:158})
rule('adequate total fuel',{'capacity':1,'cell':.409,'one':-.63},{14:-180})
rule('first charge',{'go':.7,'charge':-1,'one':-.09},{16:54})
# The mining routes and return policy stay learned. The final drive favours
# descent, with a stronger preference when the remaining tick budget is short.
rule('begin the descent',{'go':1,'one':-.27},{1:3.8,0:-4.5,4:12,22:-40,31:-38,24:4})
rule('survey core with time to spare',{'go':1,'depth':1,'time':-.64,'one':-1.32},{4:11,1:-10})
rule('move a loaded hold to the floor',{'go':1,'fill':1,'one':-1.70},{1:11,4:-8})
# Sweep inward after the third keel if the hold has room and fuel and time
# allow a detour. At the bottom rows the descent regains priority.
for direction,side in [(2,1),(3,-1)]:
    rule('look for the core vein '+str(direction),
         {'go':1,'depth':5,'x':.85*side,'fuel':.75,'cell':.30,'time':-.85,'fill':-.48,
          'one':-1-5*.90-.85*side*.5-.75*.26+.85*.54},{direction:23})
rule('dock after the lower vein',{'go':1,'depth':2,'one':-2.91},{1:105})
rule('late crossing with tier two',{'second':1,'time':1,'one':-1.72},{1:10,0:-8,21:12})
rule('time to finish',{'go':1,'time':1,'one':-1.70},{1:45,0:-19,4:-38,24:14})
rule('avoid wasting a cell',{'one':.13,'fuel':1,'capacity':-1},{20:-156})
rule('use reserve fuel',{'one':.16,'fuel':-1},{20:190})
rule('preserve repair kits',{'health':1,'one':-.51},{21:-87})
rule('repair before a lethal hit',{'one':.49,'health':-1},{21:80})

# This path has no residual or DC offset. Its logit slope is set from the
# credit scale, rather than from any sampled return or success statistic.
bank_slope=600
one_bank_unit=len(budget2)*bank_gain*1.05
n_bank=math.ceil(bank_slope/(one_bank_unit*.78))
bank_rules=[('credit reserve',np.zeros(len(s2)),{9:bank_slope/(n_bank*one_bank_unit)}) for _ in range(n_bank)]
rules=bank_rules+rules
# Enhance the already learned directional response to the high-value core
# ore. That input plane is zero on every tile without known Halvine.
crop=weights('crop.0')
crop_cap=np.abs(original['crop.0.weight']).max()
# Strong scan evidence can outweigh a direct move down into a flagged
# tile. Both channels are exactly zero in the absence of a positive reading.
crop[:,20]=np.clip(crop[:,20]+1.55*(crop[:,20]+crop[:,21]),-crop_cap,crop_cap)
crop[:,13]=np.clip(2*crop[:,13]+.45*crop[:,25],-crop_cap,crop_cap)

# A separate spatial channel measures where known valuable ore lies. Keep
# it isolated at each stage and restore the old input's average contribution.
mapstats=np.load('map_stats.npz')
def working_channels(layer,following,n):
    spread=mapstats[layer+'_std']
    outgoing=weights(following).reshape(weights(following).shape[0],len(spread),-1)
    return np.argsort(spread*np.sqrt((outgoing**2).mean((0,2))))[:n]
def replace_map_input(layer,previous,col):
    weight=weights(layer)
    old=original[layer+'.weight'].reshape(len(weight),len(mapstats[previous]),-1)
    rows=weight.reshape(old.shape)
    mean=mapstats[previous][col]
    values=mean.ravel() if weight.ndim==2 else mean.mean()
    biases(layer)[:]=np.clip(biases(layer)+(old[:,col]*values).sum(1),
                           -np.abs(original[layer+'.weight']).max(),np.abs(original[layer+'.weight']).max())
    rows[:,col]=0
c0=working_channels('crop.0','crop.2',1)[0]
c2=working_channels('crop.2','crop.4',1)[0]
c4=working_channels('crop.4','crop.7',1)[0]
c7=quiet('crop.7',4)
crop[c0]=0
biases('crop.0')[c0]=0
tent=np.outer([.5,1,.5],[.5,1,.5])
# Halvine, Aurelith, Quorzel and Nyxshard can fund departure or pay at the depot.
for channel,importance in [(13,1.38),(16,.83),(17,.72),(18,1.25)]:
    crop[c0,channel]=importance*tent
for layer,previous,col,row,scale in [('crop.2','crop.0',c0,c2,.62),('crop.4','crop.2',c2,c4,.53)]:
    replace_map_input(layer,previous,col)
    weights(layer)[row]=0
    weights(layer)[row,col]=scale*tent
    biases(layer)[row]=0
replace_map_input('crop.7','crop.4',c4)
weights('crop.7')[c7]=0
biases('crop.7')[c7]=0
crop_matrix=weights('crop.7').reshape(256,64,7,7)
for r,(dy,dx) in zip(c7,[(-1,0),(1,0),(0,-1),(0,1)]):
    for y in range(-3,4):
        for x in range(-3,4):
            radius=x*x+y*y
            if radius:
                crop_matrix[r,c4,3+y,3+x]=.90*(x*dx+y*dy)/radius**1.25

# Count unscanned ground under and immediately around the rig using the
# pooled position marker. A covered patch has zero unexplored scan targets.
g0=working_channels('glob.0','glob.2',1)[0]
g2rows=working_channels('glob.2','glob.5',2)
g5=quiet('glob.5',4)
gw=weights('glob.0')
gw[g0]=0
biases('glob.0')[g0]=-1.04
for dy,dx in [(1,1),(0,1),(2,1),(1,0),(1,2)]:
    gw[g0,8,dy,dx]=1.04
gw[g0,[0,2],1,1]=1.03
gw[g0,7,1,1]=-1.04
replace_map_input('glob.2','glob.0',g0)
gw=weights('glob.2');gw[g2rows]=0
biases('glob.2')[g2rows]=0
gw[g2rows,g0,:,:]=.448
for col in g2rows:replace_map_input('glob.5','glob.2',col)
gw=weights('glob.5').reshape(128,32,15,4);gw[g5]=0
biases('glob.5')[g5]=0
for col in g2rows:gw[g5,col]=.434
rule('covered survey cost',{'go':1,'one':-.20},{4:-25},max_gain=10)

# min(ore in direction, budget) = ReLU(budget) - ReLU(budget - ore).
# Fuel, remaining hold room and distance home determine the detour budget.
detour={'fuel':3,'depth':-.72,'fill':-.95,'go':.75,'one':.18,'time':-.20}
rule('ore detour budget',detour,{0:15,1:15,2:15,3:15})
for d in range(4):
    rule('unfulfilled ore direction '+str(d),detour,{d:-15})

pi=weights('pi')
pi[9]=0
biases('pi')[9]=0
# Quiet rows with little differential readout for the learned movement
# directions carry the new predicates. Separate the scalar side circuit
# from every inherited trunk row.
importance=rms['trunk.0']*np.linalg.norm(original['pi.weight'][:5]-original['pi.weight'][:4].mean(0),axis=0)
tr=np.argsort(importance)[:len(rules)]
tw=weights('trunk.0')
new_inputs=np.r_[384+s2,384+budget2,c7,256+g5]
old_inputs=np.setdiff1d(np.arange(512),new_inputs)
tw[:,new_inputs]=0
# The four survey channels carry exactly the same value, as do the four
# credit relays. One cancelling coefficient per group isolates native rows.
for row in np.setdiff1d(np.arange(len(tw)),tr):
    for group in [256+g5,384+budget2]:
        others=original['trunk.0.weight'][row,group[1:]]
        first=-others.sum(dtype=float)
        if abs(first)<=1.06:
            tw[row,group[1:]]=others
            tw[row,group[0]]=first
reserved=np.count_nonzero(tw!=original['trunk.0.weight'])+len(tr)
available=int(.1*(tw.size+len(biases('trunk.0'))))-reserved
counts=np.zeros(len(tr),dtype=int)
counts[:n_bank]=len(old_inputs)
# Matched pairs implement the clipped directional response. Give these
# units additional isolation so a zero ore projection cancels accurately.
for i,(name,_,_) in enumerate(rules):
    if 'ore direction' in name or name in ['ore detour budget','covered survey cost']:
        counts[i]=280
remaining=available-counts.sum()
regular=np.flatnonzero(counts==0)
counts[regular]=remaining//len(regular)
counts[regular[:remaining%len(regular)]]+=1
assert min(counts)>0 and max(counts)<=len(old_inputs)
for i,(row,(_,v,out)) in enumerate(zip(tr,rules)):
    n=counts[i]
    important=np.argsort(-abs(tw[row,old_inputs])*stats['trunk_in_rms'][old_inputs])[:n]
    tw[row,old_inputs[important]]=0
    available-=n
    offset=-tw[row,old_inputs]@stats['trunk_in_mean'][old_inputs]
    biases('trunk.0')[row]=np.clip(offset,-1.06,1.06)
    tw[row,384+s2]=np.clip(v+(offset-biases('trunk.0')[row])/(len(s2)*offset2),-1.065,1.065)
    if i<n_bank:tw[row,384+budget2]=1.05
    if rules[i][0]=='covered survey cost':tw[row,256+g5]=-1.05
    if rules[i][0].startswith('unfulfilled ore direction'):
        tw[row,c7[int(rules[i][0][-1])]]=-1.05

# Exact neutral readout for movement outside the new movement predicates.
# The identical copies of other predicates need only a fixed coefficient sum.
for name in dict.fromkeys(r[0] for r in rules):
    indices=[i for i,r in enumerate(rules) if r[0]==name]
    rows=tr[indices]
    out=rules[indices[0]][2]
    for a in range(44):
        if a<5 or a in out:
            pi[a,rows]=out.get(a,0)
        else:
            correction=-float(pi[a,rows].sum(dtype=float))
            for r in rows:
                if abs(correction)<.007:break
                old=pi[a,r].item()
                pi[a,r]=np.clip(old+correction,-.785,.785)
                correction-=float(pi[a,r])-old

# Spend the remaining head edits on the largest incidental couplings.
# Intended readouts, the shield threshold and the movement heads are exact.
old_pi=original['pi.weight']
capacity=int(.1*(pi.size+len(biases('pi'))))
overflow=np.count_nonzero(pi!=old_pi)+np.count_nonzero(biases('pi')!=original['pi.bias'])-capacity
if overflow>0:
    optional=[(abs(float(pi[a,row]-old_pi[a,row])),a,row) for row,(_,_,out) in zip(tr,rules)
              for a in range(5,44) if a!=9 and a not in out and pi[a,row]!=old_pi[a,row]]
    for _,a,row in sorted(optional)[:overflow]:
        pi[a,row]=old_pi[a,row]

ok,lines,edit_count=check(original,w)
if __name__=='__main__':
    print('Programmed trunk units',len(tr))
    print('\n'.join(lines))
    print('PASS' if ok else 'FAIL')
    assert ok and all(a.dtype==np.float32 and np.isfinite(a).all() for a in w.values())
    temp=Path('submission/pending.npz')
    np.savez(temp,**w)
    temp.replace('submission/weights.npz')
