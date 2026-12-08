"""Patch the trained navigator with analytical map, inventory and service circuits."""
from pathlib import Path
from functools import lru_cache
import numpy as np

original=Path('original.npz')
w=dict(np.load(original))
actmeans=np.load('baseline_activations.npz')
# Minimal affine expression builder shared with the spatial policy draft.
src=Path('wire_policy.py').read_text()
exec(src[src.index('class Expr('):src.index('class Layer:')])

class Insert:
    def __init__(self,name,actname,nextname,stride=1,offset=0):
        self.w=w[name+'.weight'];self.b=w[name+'.bias']
        self.out=w[nextname+'.weight'];self.ob=w[nextname+'.bias']
        self.mean=actmeans[actname]
        self.units=iter(np.argsort(self.mean))
        self.stride=stride;self.offset=offset;self.used=[]
    def __call__(self,e):
        i=next(self.units);self.used.append(i)
        sl=slice(self.offset+i*self.stride,self.offset+(i+1)*self.stride)
        old=self.out[:,sl]
        # Preserve the mean incoming contribution of the replaced feature.
        self.ob+=self.mean[i]*old.reshape(len(self.ob),-1).sum(1)
        self.out[:,sl]=0
        assign(self.w,self.b,i,e)
        return idx(i)

def ramp(layer,e,width=1):
    return (layer(e)-layer(e-width))*(1/width)
def step(layer,e,n,width=1):
    return ramp(layer,e-n+width,width)
def both(layer,*flags):return layer(sum(flags)-len(flags)+1)
def conv(e,dy=0,dx=0):
    return Expr({9*k+(dy+1)*3+dx+1:v for k,v in e.items() if k>=0})+e.get(-1,0)

# The teacher used the stock and punch bits, and stopped upgrading the shield
# at tier two. Present the corresponding familiar equipment embeddings to
# the retained branch when the new loadout takes over.
sw=w['scal.0.weight']
sw[:,57]=sw[:,56];sw[:,53]=sw[:,52]
sw[:,43]=sw[:,42];sw[:,44]=sw[:,42]

c0=Insert('crop.0','crop.1','crop.2')
c2=Insert('crop.2','crop.3','crop.4')
c4=Insert('crop.4','crop.5','crop.7',49)
c7=Insert('crop.7','crop.8','trunk.0')
s0=Insert('scal.0','scal.1','scal.2')
s2=Insert('scal.2','scal.3','trunk.0',offset=384)
tr=Insert('trunk.0','trunk.1','pi')

# Encode several disjoint tile properties in one routed map. The downstream
# thresholds decode mass, blocking rock and flagged hazards.
ore=sum(idx(j) for j in range(13,19))
haz=c0(conv(idx(20)-ore))
tile=c0(conv(idx(26)*65+125*(idx(9)+idx(12))+90*idx(0)))
pass_ch=c0(conv(sum(idx(j) for j in range(1,9))+idx(10)+idx(11)+.012*idx(0)))
survey_ch=c0(sum(conv(idx(0)+sum(idx(j) for j in range(2,8))-idx(19),dy,dx)
                 for dy in (-1,0,1) for dx in (-1,0,1)))
h_ch=c0(conv(idx(13)))
sensors={'code':tile+haz*100,'pass':pass_ch,'survey':survey_ch}
@lru_cache(None)
def p2(name,y,x):return c2(conv(sensors[name],y,x))
@lru_cache(None)
def p4(name,y,x):return c4(conv(p2(name,y%2,x%2),y//2,x//2))
def pixel(name,y,x):
    y+=12;x+=12
    return idx(next(iter(p4(name,y%4,x%4)))*49+(y//4)*7+x//4)
directions=[(-1,0),(1,0),(0,-1),(0,1)]
codes=[pixel('code',*q) for q in directions]
risk=[step(c7,c,99,.5) for c in codes]
near_ore=[step(c7,c,5,1)-step(c7,c,85,1) for c in codes]
# The one-hot encoding and mineral masses identify precious tiles locally.
precious=[step(c7,c,24,1)-step(c7,c,85,1) for c in codes]
near_h=[step(c7,c,62,1)-step(c7,c,85,1) for c in codes]
down_mass=c7(codes[1])
survey=step(c7,pixel('survey',0,0),1)

# Pool Halvine over four-by-four cells and retain its direction in the crop.
hp2=c2(sum(conv(h_ch,dy,dx) for dy in (0,1) for dx in (0,1)))
hp4=c4(sum(conv(hp2,dy,dx) for dy in (0,1) for dx in (0,1)))
def hgrid(y,x):return idx(next(iter(hp4))*49+y*7+x)
hclose=step(c7,sum(hgrid(y,x) for y in range(1,6) for x in range(1,6)),1)
h_dir=[]
for dy,dx in directions:
    e=constant(0)
    for y in range(7):
        for x in range(7):
            offy=4*y-12+1.5;offx=4*x-12+1.5
            e+=hgrid(y,x)*((dy*offy+dx*offx)/((abs(offy)+abs(offx)+2)**1.6))
    h_dir.append(ramp(c7,e,.14))
down_open=c7(pixel('pass',1,0))
# The openings are two columns wide. A sample every second column always
# hits a visible gap and costs two routed feature channels.
gapdir=sum((pixel('pass',1,d)-pixel('pass',1,-d))*(1/(1+.27*d)) for d in range(1,13,2))
right_gap=ramp(c7,gapdir+.0003,.001)

def sc(e):return shifted(s2(e),384)
def direct(i):return sc(s0(idx(i)))
def flag(e,n,width=1):return sc(step(s0,e,n,width))
credits=idx(9)*10000
fuel=idx(3)*1100
hp=idx(6)*300
mass=idx(13)*680
cap=idx(12)*680
y=idx(1)*119
base=direct(2)
go=flag(idx(43)+idx(44),1,.5)
auger=direct(53)
shield0=direct(40);shield1=direct(41);shield2=direct(42)
hold0=direct(35);hold1=direct(36)
big=flag(idx(37)+idx(38)+idx(39),1,.5)
tank0=direct(25);tank1=direct(26)
hull0=direct(30)
recall=direct(61)
used=flag(idx(109),.25,.1)
kit0=step(s0,idx(59)*3,1,.5);kit=sc(kit0)
k2=flag(idx(59)*3,2,.5)
cell0=step(s0,idx(58)*3,1,.5);cell=sc(cell0)
cell20=step(s0,idx(58)*3,2,.5);cell2=sc(cell20)
cell30=step(s0,idx(58)*3,3,.5);cell3=sc(cell30)
full=flag(mass-cap,-17)
nearfull=flag(mass-cap,-38)
hurt=flag(-hp,-50,2)
fuel_alert=flag(idx(117)*1100+.5*y-fuel-idx(58)*450,-20,3)
emergency=flag(-fuel,-18,2)
lowfuel=flag(-fuel,-90,5)
safe_home=flag(fuel-idx(117)*1100,8,3)
home_clear=flag(-idx(122)-idx(123),0,.025)
reserve_gas=flag(idx(5)*1100-fuel,7,1)
deep=flag(y,44,.5)
below_shelf=flag(y,18,.5)
deepest=flag(idx(112)*119,38,.5)
past_gate=flag(y,70,.5)
core=flag(y,82,.5)
been_deep=flag(idx(112)*119,45,.5)
wealth=flag(credits,340)
some_cash=flag(credits,200)
sale_made=flag(idx(113)*10000,1,.5)
loaded=flag(mass,65,1)
worth_recall=flag(mass,220,4)
room=sc(s0(cap-mass))
roomh=flag(cap-idx(19)*1300,65,.5)
spaceh=flag(cap-mass,65,.5)
good_hull=flag(hp+idx(59)*180,53,2)
good_fuel=flag(fuel+idx(58)*450+8*y,119*8+85,5)
good_ticks=flag(idx(18)*3000+6*y,119*6+90,5)
late=flag(-idx(18)*3000,-1050,5)
# A launch budget with fresh fuel, the auger and medical supplies. A 390 fu
# tank needs two reserve cells. A stock tank gets a third.
owed=1230*idx(40)+880*idx(41)+180*idx(42)
balance=s0(credits+2000-owed)+210*s0(idx(53))+160*kit0+110*(cell0+cell20)
# Budget 1230+210+160+220 when no items have yet been purchased.
fund=balance-2590-110*s0(idx(25))+110*cell30
ready=shifted(step(s2,fund,0,.5),384)
close=shifted(step(s2,fund,-320,5),384)
approx=20*(15*idx(20)+26*idx(21)+64*idx(22)+50*idx(23)+175*idx(24))
finish=shifted(step(s2,fund+s0(approx+hp*2)-290,0,5),384)

pi=w['pi.weight'];pb=w['pi.bias']
# Preserve the teacher's opening shopping and movement decisions. Route the
# intended punch purchase to the auger, then cap its subsequent spending.
pi[13]=pi[12];pb[13]=pb[12]
for a in [5,7,9,10,11,12,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,*range(32,44)]:
    pi[a]=0;pb[a]=-90
pb[5]=175;pb[19]=170
def gate(*cs):return both(tr,*cs)
def add(a,e,g):
    for j,v in e.items():
        if j<0:pb[a]+=v*g
        else:pi[a,j]+=v*g
def pr(a,value,*cs):add(a,gate(*cs),value+90)
pr(18,172,reserve_gas)
add(6,gate(1-tank0),-120)
add(8,gate(big),-120)
# Protect accumulated cash in the final few sales.
for a in (6,8):add(a,gate(close),-90)
add(13,gate(big,some_cash),50)
pr(15,146,big,1-kit,some_cash,1-ready)
pr(17,144,big,auger,1-used,wealth,1-close)
pr(14,142,big,auger,1-cell,1-recall,wealth,1-close)
pr(9,162,ready,1-go)
add(13,gate(go,1-auger),175)
pr(14,159,go,1-cell2)
pr(14,158,go,cell2,1-cell3,tank0)
pr(15,160,go,1-kit)
pr(15,156,go,kit,1-k2)
pr(14,155,go,cell2,1-cell3,1-tank0)
pr(7,149,go,hull0,wealth)
pr(21,1500,hurt)
pr(20,1500,emergency)
pr(20,1500,go,lowfuel)
# Recover the full cargo, or interrupt a dangerous trip when recovery is
# still possible. The estimated route must fit the fuel before committing.
for reason in [full,finish,fuel_alert]:
    add(31,gate(1-go,1-base,reason,safe_home,home_clear,1-hurt),80)
pr(22,1800,1-go,deep,recall,worth_recall)
pr(22,1800,1-go,recall,below_shelf,hurt,1-kit)
pr(22,1800,1-go,deep,recall,finish,loaded)
pr(22,1800,1-go,recall,emergency,1-cell)
add(31,gate(go),-150)
add(31,gate(1-go,1-safe_home,recall),-100)
# Encourage an actual ore pickup whenever the miner is still prospecting.
for a in range(4):
    add(a,gate(1-go,1-full,1-fuel_alert,near_ore[a]),5)
    add(a,gate(1-go,1-full,1-fuel_alert,precious[a]),4)
    add(a,tr(risk[a]),-4.3)
    add(a,gate(go,past_gate,roomh,good_hull,good_fuel,good_ticks,hclose,h_dir[a]),7)
    add(a,gate(go,past_gate,roomh,good_hull,good_fuel,good_ticks,near_h[a]),27)
add(4,gate(survey,below_shelf),35)
# A launched rig follows its learned shaft route in the upper bands. Down
# wins decisively below the heat gate unless a funded Halvine detour is near.
add(1,gate(go),5)
add(0,gate(go),-10)
add(1,gate(go,past_gate),14)
add(1,gate(go,past_gate,roomh,good_hull,good_fuel,good_ticks,hclose),-19)
add(0,gate(go,past_gate,roomh,good_hull,good_fuel,good_ticks,hclose),9)
# Only decode the blocked keel when D is actually keel, not just full cargo.
for a,side in ((2,1-right_gap),(3,right_gap)):
    add(a,gate(go,1-down_open,side),52)
# A low-risk side exit past a flagged downward tile.
for a in (2,3):add(a,gate(go,risk[1],down_open,1-risk[a]),7)
blocked=ramp(tr,down_mass-room-(1-go)*250-(1-down_open)*250-risk[1]*150,.8)
for a,value in [(33,135),(34,134),(36,133),(35,132),(37,131),(32,129)]:
    add(a,blocked,90+value)
    if a!=32:pr(a,value,go,past_gate,hclose,roomh,1-spaceh,good_fuel,good_ticks)
# When there is little time left the miner must spend its remaining moves
# on its current launch, regardless of the value of ore on a side branch.
add(1,gate(go,late,1-good_ticks),17)
def save():
    dest=Path('submission/weights.npz');tmp=dest.with_suffix('.new.npz')
    np.savez(tmp,**w)
    with np.load(tmp) as z,np.load(original) as base_npz:
        assert z.files==base_npz.files
        assert all(z[k].dtype==np.float32 and z[k].shape==base_npz[k].shape
                   and np.isfinite(z[k]).all() for k in z)
    tmp.replace(dest)
    print('repurposed units',[(len(l.used),len(l.b)) for l in (c0,c2,c4,c7,s0,s2,tr)])
if __name__=='__main__':save()
