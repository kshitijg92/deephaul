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
for col in (41,42):
    sw[:,col]=reference[:,40]
for col in (43,44):
    sw[:,col]=np.clip(reference[:,42]+.20*(reference[:,17]-reference[:,18]-reference[:,121]),-1.82,1.82)
sw[:,53]=0
sw[:,57]=reference[:,56]

fields={'first':(41,), 'second':(42,), 'go':(43,44), 'punch':(52,), 'bigTank':(27,28,29),
        'bigHold':(37,38,39), 'time':(17,), 'cell':(58,), 'kit':(59,), 'charge':(60,),
        'capacity':(5,), 'fuel':(3,), 'health':(7,), 'base':(2,), 'depth':(1,),
        'bank':(9,), 'margin':(120,)}
names=list(fields)
F=np.zeros((len(names),180))
for i,indexes in enumerate(fields.values()):F[i,list(indexes)]=1
# A fixed signed basis lets several predicates reuse the same hidden
# coordinates. The balanced columns also carry an independent constant.
# Use 16 columns from a size-20 code plus its DC, in 20 quiet neurons.
A=hadamard(19)[:,1:1+len(names)]
B=hadamard(23)[:,1:1+len(names)].copy()
for j in range(len(names)):
    k=j+1
    if ((k&1)*(k>>1&1)+(k>>2&1)*(k>>3&1))%2:B[:,j]*=-1
s1=quiet('scal.0',20)
s2=quiet('scal.2',24)
g1=1.54
offset1=1.77*(1+4+180/65)
sw[s1]=g1*A@F
for j in [50,*range(45,50),*range(30,35),*range(54,58),169,171,173,175,177,179]:
    sw[s1,j]+=1.77
biases('scal.0')[s1]=1.77

# Restrict equipment reinterpretation to the largest corrections if a full
# set of columns would consume the remaining first-layer edit allowance.
inherited1=np.setdiff1d(np.arange(256),s1)
delta=np.abs(sw[inherited1]-reference[inherited1])
remaining=int(.1*(sw.size+len(biases('scal.0'))))-len(s1)*(sw.shape[1]+1)
changed=np.flatnonzero(delta.ravel())
discard=changed[np.argsort(delta.ravel()[changed])[:max(0,len(changed)-remaining)]]
rr,cc=np.unravel_index(discard,delta.shape)
sw[inherited1[rr],cc]=reference[inherited1[rr],cc]

unit=B@A.T/(len(A)*g1)+10/(len(A)*offset1)
g2=(1.385-3/(len(A)*offset1))/np.abs(unit).max()
offset2=10*g2+3
w2=weights('scal.2')
w2[:,s1]=0
w2[np.ix_(s2,s1)]=g2*unit+3/(len(A)*offset1)
for row in s2:
    old=w2[row,inherited1]
    largest=np.argsort(-np.abs(old)*stats['scal.2_inrms'][inherited1])[:28]
    w2[row,inherited1[largest]]=0
    offset=-w2[row,inherited1]@stats['scal.2_inmean'][inherited1]
    biases('scal.2')[row]=np.clip(offset,-1.38,1.38)

# Specify each rule as a rectified affine expression in public state and
# a set of additive action-logit corrections per unit of that expression.
rules=[]
def rule(name,terms,actions):
    c=np.array([terms.get(k,0) for k in names])
    v=c@B.T/(len(B)*g2)+terms.get('one',0)/(len(B)*offset2)
    gain=min(200,1.05/max(1e-9,np.abs(v).max()))
    copies=math.ceil(max(abs(a) for a in actions.values())/(.78*gain))
    for _ in range(copies):
        rules.append((name,gain*v,{k:v/(gain*copies) for k,v in actions.items()}))

# Keep the original cutter, tank, hold, scanner and mining decisions until
# the normal farming rig is built or time is pressing. A large sale can
# also pay for an early shield.
rule('equipped miner',{'punch':1,'bigTank':1,'go':-1,'one':-1.36},{9:52})
rule('start the final purchases',{'time':1,'go':-.8,'one':-.43},{9:122})
rule('large sale',{'bank':1,'go':-1,'one':-.125},{9:220})
rule('fourth hold upgrade costs launch money',{'bigHold':1,'one':-.18},{8:-16})

# Accumulate the package in stages. An auger stays in inventory during
# subsequent mining trips. The punch (or stock bit) stays active until
# the shield can cross all the heat rows without taking damage.
rule('build the launch package',{'first':1,'second':1,'one':-.18},
     {5:126,18:118,19:121,9:61,13:94,7:-24,8:-27,10:-28,6:-15,17:-14,29:68,30:-95,20:-39})
rule('stock cutter while saving',{'first':1,'second':1,'punch':-1,'one':-.22},{27:60})
rule('leave with the auger',{'go':1,'one':-.15},
     {5:148,18:144,19:146,13:122,30:135,27:-98,28:-98,29:-98,12:-48,6:-35,7:-30,8:-50,10:-40,17:-32,9:12})

# Half-price digging on a 540/780 fuel tank needs a smaller reserve than a
# 390 fuel tank. The first kit is valuable even before the last purchase.
rule('fuel for the remaining descent',
     {'first':.55,'second':.62,'go':.93,'capacity':-1,'cell':-.52},{14:171})
rule('carry a repair kit',{'first':.49,'second':.53,'go':.67,'kit':-1,'one':-.055},{15:109})
rule('charges at departure',{'go':.72,'charge':-1,'one':-.10},{16:57})
rule('finish the heat shield before a late departure',{'second':1,'time':1,'one':-1.61},{9:140})

# Make the final drive more direct and retain the learned choices between
# left and right at keel. Use the learned movement, scan and home policy
# throughout mining. The legal action mask handles item availability.
rule('drive to the depot',{'go':1,'base':-1,'one':-.28},
     {1:5.4,0:-4.8,4:-1.6,22:-32,31:-30,24:3.8})
rule('close to the floor',{'go':1,'depth':1,'one':-1.67},{1:5.4})
rule('avoid wasting a cell',{'one':.13,'fuel':1,'capacity':-1},{20:-165})
rule('use reserve fuel',{'one':.19,'fuel':-1},{20:238})
rule('repair before a lethal hit',{'one':.69,'health':-1},{21:85})
rule('escape a fuel deficit',{'one':.045,'margin':-1,'go':-1.2},{22:98,20:75})

pi=weights('pi')
# Quiet rows with little differential readout for the learned movement
# directions carry the new predicates. Separate the scalar side circuit
# from every inherited trunk row.
importance=rms['trunk.0']*np.linalg.norm(pi[:5]-pi[:4].mean(0),axis=0)
tr=np.argsort(importance)[:len(rules)]
tw=weights('trunk.0')
new_inputs=384+s2
old_inputs=np.setdiff1d(np.arange(512),new_inputs)
tw[:,new_inputs]=0
reserved=len(new_inputs)*512+len(tr)
available=int(.1*(tw.size+len(biases('trunk.0'))))-reserved
for i,(row,(_,v,out)) in enumerate(zip(tr,rules)):
    n=min(len(old_inputs),available//(len(tr)-i))
    important=np.argsort(-abs(tw[row,old_inputs])*stats['trunk_in_rms'][old_inputs])[:n]
    tw[row,old_inputs[important]]=0
    available-=n
    offset=-tw[row,old_inputs]@stats['trunk_in_mean'][old_inputs]
    biases('trunk.0')[row]=np.clip(offset,-1.06,1.06)
    tw[row,new_inputs]=np.clip(v+(offset-biases('trunk.0')[row])/(len(s2)*offset2),-1.065,1.065)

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
                if abs(correction)<1e-7:break
                old=pi[a,r].item()
                pi[a,r]=np.clip(old+correction,-.785,.785)
                correction-=float(pi[a,r])-old

ok,lines,edit_count=check(original,w)
if __name__=='__main__':
    print('Programmed trunk units',len(tr))
    print('\n'.join(lines))
    print('PASS' if ok else 'FAIL')
    assert ok and all(a.dtype==np.float32 and np.isfinite(a).all() for a in w.values())
    temp=Path('submission/pending.npz')
    np.savez(temp,**w)
    temp.replace('submission/weights.npz')
