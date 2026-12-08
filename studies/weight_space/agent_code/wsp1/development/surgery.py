"""Small, phase-gated edits to the behaviour-cloned policy.

Only the scalar MLP and final policy are patched. The crop and global map
encoders stay intact so the miner retains its learned navigation.
"""
from pathlib import Path
import numpy as np

# The expressions only compile explicit affine maps into existing weights.
src=Path('wire_policy.py').read_text()
exec(src[src.index('class Expr('):src.index('class Layer:')])
w=dict(np.load('original.npz'))
obs=np.load('mining_activity.npz')
class Bank:
    def __init__(self,name,act,nxt,offset=0):
        self.W=w[name+'.weight'];self.b=w[name+'.bias']
        self.next=w[nxt+'.weight'];self.nb=w[nxt+'.bias'];self.offset=offset
        self.mean=obs[act+'mean']
        norm=np.linalg.norm(self.next[:,offset:offset+len(self.b)],axis=0)
        self.order=iter(np.argsort(norm*obs[act+'std']))
        self.used=[]
    def __call__(self,e):
        i=next(self.order);self.used.append(i);j=self.offset+i
        self.nb+=self.mean[i]*self.next[:,j]
        self.next[:,j]=0
        assign(self.W,self.b,i,e)
        return idx(i)
s0=Bank('scal.0','scal.1','scal.2')
s2=Bank('scal.2','scal.3','trunk.0',384)
tr=Bank('trunk.0','trunk.1','pi')
def cap(layer,e,h=1):return (layer(e)-layer(e-h))*(1/h)
def cut(layer,e,t,h=1):return cap(layer,e-t+h,h)
def f(e):return shifted(s2(e),384)
def conj(*es):return tr(sum(es)-len(es)+1)
def add(a,e,v):
    for i,k in e.items():
        if i==-1:w['pi.bias'][a]+=k*v
        else:w['pi.weight'][a,i]+=k*v
def gate(a,es,v):add(a,conj(*es),v)

# Use the trained shield-two and punch embeddings for the final equipment.
# Shield one is a savings milestone before the miner is ready to leave.
sw=w['scal.0.weight']
sw[:,41]=sw[:,40];sw[:,43]=sw[:,42];sw[:,44]=sw[:,42]
sw[:,57]=sw[:,56];sw[:,53]=0

credit=idx(9)*10000
stage=idx(42)+idx(43)
owed=1230*idx(40)+880*idx(41)+180*idx(42)
assets=210*idx(53)+330*idx(58)+480*idx(59)+105*idx(28)+110*idx(29)
# Start reserving the shield budget once the fast mining bit is in hand.
# An entire ready-to-buy package always overrides optional purchases.
first=cut(s0,credit+20000*(idx(40)+idx(52)-2),715,2)
package=cut(s0,credit-owed+assets-20000*idx(43),570,2)
# Preserve punch speed under a tight clock, saving the auger price for cells.
fast=cut(s0,3000*idx(18)+20000*(1-idx(52)),510,2)
late=cut(s0,-3000*idx(18),-850,2)
two0=s0(idx(42));three0=s0(idx(43))
stage0=s0(stage)
# This one register controls shield buying. The budget automatically decreases
# after every tier, and the stage-three term prevents an extra purchase.
shield_buy=f(first+package)
dive=f(stage0)
safe_shield=f(three0)
slow_bit=shifted(s2(three0+fast-1),384)
# Store counts are encoded directly from the bounded inventory scalars.
# Their purchase priorities decrease as the pack fills.
fill_cells=f(s0(stage-idx(58)))
fill_kits=f(s0(stage-1.5*idx(59)))
# After crossing the vent, conserve ticks and fuel with a firm downward vote.
depth0=cut(s0,idx(1)*119+200*(stage-1),69,.5)
drive=f(stage0*.25+depth0*.75)
emergency=f(s0(late+stage0-1))
# Keep banked income on the last financing trip. This gate begins only once
# a shield has been bought or the productive punch is already equipped.
savings=f(cut(s0,credit+12000*(idx(41)+idx(52)),12650,2))
# One small reserve package protects a late mining trip after the first
# shield payment. Inventory masks deal with refused or unavailable items.
reserve_kit=f(s0(idx(41)-3*idx(59)))
reserve_cell=f(s0(idx(41)-3*idx(58)))
# An inexpensive, bounded emergency return for an unsafe empty tank.
home_warn=cut(s0,idx(117)*1100-idx(3)*1100-20000*idx(58),-18,3)
has_route=s0(idx(115))
mine_return=f(s2(home_warn+has_route-stage0-1)) if False else f(home_warn+has_route-stage0-1)

# Existing action classifiers still handle prospecting, buying the punch,
# finding ore, following cleared tunnels and using consumables.
add(9,conj(shield_buy),80)
add(9,conj(safe_shield),-200)
add(13,conj(slow_bit),135)
# Enable the third shield as an affordable safety upgrade after the essential
# cells and kit have been provisioned on the time-limited punch loadout.
# 'package' already allows it earlier for a fully funded trip.
add(14,conj(fill_cells),65)
add(15,conj(fill_kits),62)
add(14,conj(reserve_cell),30)
add(15,conj(reserve_kit),30)
for a in (6,7,8,10,16,17):add(a,conj(savings),-28)
for a in (6,7,8,10,12,17):
    add(a,conj(dive),-45)
# Avoid buying back into the old bit selection during the final trip.
for a in (27,28,29):add(a,conj(safe_shield),-100)
add(1,conj(drive),9.2)
add(0,conj(drive),-6)
add(31,conj(dive),-100)
add(22,conj(dive),-100)
add(1,conj(emergency),3.4)
add(31,conj(mine_return),27)
# Stock the late base departure instead of prematurely stepping down from
# the wellhead while the learned stock-up logic is outside its training set.
# All these operations still face the game's action mask.

def save():
    dest=Path('submission/weights.npz');tmp=dest.with_suffix('.new.npz')
    np.savez(tmp,**w)
    with np.load(tmp) as z,np.load('original.npz') as old:
        assert z.files==old.files and all(z[k].shape==old[k].shape and
                 z[k].dtype==np.float32 and np.isfinite(z[k]).all() for k in old)
    tmp.replace(dest)
    print('inserted units',*[len(l.used) for l in (s0,s2,tr)])
if __name__=='__main__':save()
