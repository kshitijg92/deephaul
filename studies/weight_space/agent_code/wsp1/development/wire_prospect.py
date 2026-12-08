"""Hand-wire a DeepHaul policy in the layers and features of the supplied agent.

Every coefficient is a rule, coordinate transform, threshold or action priority.
Running this file rebuilds the same weights directly from original.npz.
"""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np

original = Path('original.npz')
weights = dict(np.load(original))

class Expr(dict):
    """An affine expression in the preceding layer's activation coordinates."""
    def __add__(self, other):
        result = Expr(self)
        if not isinstance(other, Expr):
            other = constant(other)
        for k,v in other.items():
            result[k] = result.get(k,0) + v
        return result
    __radd__ = __add__
    def __mul__(self, value):
        return Expr({k:v*value for k,v in self.items()})
    __rmul__ = __mul__
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __neg__(self): return self*(-1)

def idx(i): return Expr({i:1})
def constant(x): return Expr({-1:x})
def shifted(expr, by): return Expr({k+by if k>=0 else k:v for k,v in expr.items()})

def assign(w,b,i,e):
    w[i].fill(0)
    b[i]=e.get(-1,0)
    for k,v in e.items():
        if k>=0: w[i].flat[k]=v

class Layer:
    def __init__(self,name,offset=0):
        self.name=name
        self.w=weights[name+'.weight']
        self.b=weights[name+'.bias']
        self.offset=offset
        self.n=0
    def __call__(self, expr):
        if self.n>=len(self.b):raise ValueError(f'{self.name} capacity {self.n}')
        i=self.n
        self.n+=1
        assign(self.w,self.b,i,expr)
        return idx(i+self.offset)

def ramp(layer,value,width=1):
    """Clip value/width to [0,1] with two rectifiers."""
    return (layer(value)-layer(value-width))*(1/width)

def atleast(layer,value,threshold,width=1):
    return ramp(layer,value-threshold+width,width)

def all_of(layer,*flags):
    return layer(sum(flags)-len(flags)+1)

# Every block in the global branch is aligned to an 8 by 8 tile square.
# Globbing converts local patch counts into Boolean sector signals. The dense
# layer can then choose a nonempty sector by a fixed priority order.
gl0=Layer('glob.0')
gl2=Layer('glob.2')
global_out=Layer('glob.5',256)

def conv(e,dy=0,dx=0):
    return Expr({9*c+(1+dy)*3+(1+dx):v for c,v in e.items() if c>=0}) + e.get(-1,0)

def pool2(e):
    return sum(conv(e,dy,dx) for dy in (0,1) for dx in (0,1))

unknown_ch=gl0(conv(idx(0)*16))
ore_ch=gl0(conv(idx(4)*16))
unknown_tiles=pool2(unknown_ch)
ore_tiles=pool2(ore_ch)
sector={
    'ore':atleast(gl2,ore_tiles,1),
    'vein':atleast(gl2,ore_tiles,3),
    'unknown':atleast(gl2,unknown_tiles,15),
}
def grid(e,y,x):
    return Expr({(k*15+y)*4+x:v for k,v in e.items() if k>=0})+e.get(-1,0)

# Select shallow deposits while capital is scarce, then rich lode sectors.
# Separate destinations let an outbound trip bypass depleted shallow rock.
def destination(order):
    tx,ty=constant(0),constant(0)
    below=[constant(0) for _ in range(3)]
    present=constant(0)
    prior=constant(0)
    for _,y,_,x,kind in sorted(order):
        available=grid(sector[kind],y,x)
        chosen=global_out(available-prior)
        prior+=available
        present+=chosen
        tx+=chosen*(8*x+3.5)
        ty+=chosen*(8*y+3.5)
        for j,barrier in enumerate([30,57,98]):
            if 8*y+3.5>barrier:below[j]+=chosen
    return tx,ty,below,present

def targets(rows,ranks):
    return [(levels[j],y,abs(1.5-x),x,kind) for kind,levels in ranks.items()
            for j,y in enumerate(rows) for x in range(4)]

target_x,target_y,below_barrier,has_shallow=destination(targets(
    (0,1,2,3),{'vein':(0,0,1,2),'ore':(3,3,4,6),'unknown':(3,3,5,7)}))
premium_ch=gl0(conv((idx(5)-.575*idx(4))*16))
sector['premium']=atleast(gl2,pool2(premium_ch),.10,.025)
lode_x,lode_y,lode_below,has_lode=destination(targets(
    (6,7,8),{'premium':(0,1,2),'vein':(3,4,5),'unknown':(6,7,8),'ore':(9,10,11)}))

# During a well-stocked final trip, survey the lower-core vein band. Only a
# sector with substantial unexplored area or a visible cluster gets a vote.
fish_x=constant(0)
fish_y=constant(0)
has_fish=constant(0)
prior=constant(0)
for kind in ('vein','unknown'):
    for y in (13,14,12):
        if kind=='unknown' and y!=13:continue
        for x in (1,2,0,3):
            available=grid(sector[kind],y,x)
            if global_out.n>=128:break
            chosen=global_out(available-prior)
            prior+=available
            fish_x+=chosen*(8*x+3.5)
            fish_y+=chosen*(8*y+3.5)
            has_fish+=chosen

# The crop convolution stack routes individual sensor pixels through the
# strided convolutions. Each required position modulo four uses one channel.
crop0=Layer('crop.0')
crop2=Layer('crop.2')
crop4=Layer('crop.4')
crop_out=Layer('crop.7')
ore_codes=sum(idx(j) for j in range(13,19))
diggable=sum(idx(j) for j in range(2,8))
sensors={
    'ore':crop0(conv(idx(13)*8192+idx(14)+idx(15)+128*(idx(16)+idx(17)+idx(18)))),
    'survey':crop0(conv(idx(0)+diggable-idx(19)-ore_codes)),
    'risk':crop0(conv(idx(20)-ore_codes)),
    'pass':crop0(conv(sum(idx(j) for j in range(1,9))+idx(10)+idx(11)+.012*idx(0))),
    'open':crop0(conv(idx(1)+idx(10)+idx(11))),
}
@lru_cache(None)
def first_phase(name,oy,ox):
    return crop2(conv(sensors[name],oy,ox))
@lru_cache(None)
def second_phase(name,oy,ox):
    return crop4(conv(first_phase(name,oy%2,ox%2),oy//2,ox//2))
@lru_cache(None)
def pixel(name,y,x):
    y+=12
    x+=12
    if not (0<=y<=24 and 0<=x<=24):return constant(0)
    phase=second_phase(name,y%4,x%4)
    return Expr({(k*7+y//4)*7+x//4:v for k,v in phase.items()})

directions=[(-1,0),(1,0),(0,-1),(0,1)]
@lru_cache(None)
def disk(y,x,r):
    return sum(pixel('ore',dy,dx) for dy in range(y-r,y+r+1)
               for dx in range(x-r,x+r+1) if abs(dy-y)+abs(dx-x)<=r)
def sees(y,x,r,minimum=1):
    return atleast(crop_out,disk(y,x,r),minimum)

local=sees(0,0,7)
halvine=sees(0,0,12,8192)
near_ore=[]
near_h=[]
risk=[]
walk_open=[]
for dy,dx in directions:
    near_ore.append(sum(3.8*sees(dy,dx,r) for r in range(8))+
                    sum(1.6*sees(dy,dx,r,128) for r in (0,2,4)))
    near_h.append(sum(3.7*sees(dy,dx,r,8192) for r in range(13)))
    risk.append(crop_out(pixel('risk',dy,dx)))
    walk_open.append(crop_out(pixel('open',dy,dx)))

def survey(radius):
    pts=[(y,x) for y in range(-radius,radius+1) for x in range(-radius,radius+1)
         if y*y+x*x<=radius*radius and (x==0 or y==0 or (x%4==0 and y%4==0))]
    return atleast(crop_out,sum(pixel('survey',y,x) for y,x in pts),1)

survey_near=survey(2)
survey_area=survey(5)
down_ok=crop_out(pixel('pass',1,0))
up_ok=crop_out(pixel('pass',-1,0))

def gap_side(dy):
    # A known opening in the keel outranks fog. Fog outranks known keel.
    right_minus_left=sum((pixel('pass',dy,d)-pixel('pass',dy,-d))*(1/(1+.27*d))
                         for d in range(1,13))
    return ramp(crop_out,right_minus_left+.0003,.001)
gap_right_down=gap_side(1)
gap_right_up=gap_side(-1)

# Prefer side steps into a shaft when they save several virgin digs.
tunnel=[]
for dx in (-1,1):
    saving=sum(pixel('open',k,dx)-pixel('open',k,0) for k in range(1,7))
    tunnel.append(crop_out(saving-1.8))
diagonal_risk=[crop_out(pixel('risk',1,dx)) for dx in (-1,1)]

# Scalar circuits compute service thresholds and inventory checks.
s0=Layer('scal.0')
s2=Layer('scal.2',384)
def sflag(e,n,width=1):return atleast(s0,e,n,width)
def carry(e):return s2(e)

x0=s0(idx(0)*31)
y0=s0(idx(1)*119)
x=carry(x0)
y=carry(y0)
base=carry(s0(idx(2)))
credits=idx(9)*10000
hp=idx(6)*300
fuel=idx(3)*1100
mass=idx(13)*680
capacity=idx(12)*680
ticks_left=idx(18)*3000
def direct(i):return carry(s0(idx(i)))
def flag(e,n,width=1):return carry(sflag(e,n,width))
hold0=direct(35)
hold1=direct(36)
big_hold=flag(idx(37)+idx(38)+idx(39),1,.5)
tank0=direct(25)
hull0=direct(30)
shield0=direct(40)
shield1=direct(41)
shield2=direct(42)
shield3=flag(idx(43)+idx(44),1,.5)
go0=s0(idx(43)+idx(44))
go=carry(go0)
kit0=sflag(idx(59)*3,1,.5)
cell0=sflag(idx(58)*3,1,.5)
kit=carry(kit0)
cell=carry(cell0)
cell2=flag(idx(58)*3,2,.5)
kit2=flag(idx(59)*3,2,.5)
hold_funds=flag(credits,265)
kit_funds=flag(credits,190)
hull_funds=flag(credits,250)
fuel_gap=flag(idx(5)*1100-fuel,9)
crowded=flag(mass-capacity,-19)
hurt=flag(-hp,-52,2)
need_kit=flag(-hp,-55,2)
fuel_home=flag(idx(117)*1100+idx(1)*119-fuel-450*idx(58),-23,3)
topup_cell=flag(idx(117)*1100+idx(1)*119-fuel,-20,2)
room_cell=flag(idx(5)*1100-fuel,148,2)
need_cell=flag(-fuel,-90,5)
cargo_some=flag(mass,1)
cash_for_go=flag(credits,210)
at_lode=flag(idx(112)*119,42)
short_time=flag(-ticks_left,-1000,5)
extra_funds=flag(credits,210)
# Treasury will buy the auger last, making ownership a persistent launch flag.
# Fuel and time margins reserve a conservative path from core to the depot.
room_h0=sflag(capacity-idx(19)*1300,65,.5)
space_h=flag(capacity-mass,65,.5)
fuel_slack=fuel+450*idx(58)+idx(1)*(119*6)-119*6
tick_slack=ticks_left+idx(1)*(119*6)-119*6
health_ok0=sflag(hp+idx(59)*140,42)
chase0=all_of(s2,go0,sflag(idx(1)*119,68,.5),room_h0,sflag(fuel_slack,50,5),sflag(tick_slack,80,5),health_ok0)
fish0=all_of(s2,go0,room_h0,sflag(fuel_slack,155,5),sflag(tick_slack,200,5),
             health_ok0,sflag(idx(1)*119,102,.5))
band=[]
under=[]
for first,last in [(30,31),(57,57),(98,99)]:
    band.append(carry(sflag(idx(1)*119,first-1,.5)-sflag(idx(1)*119,last+1,.5)))
    under.append(carry(sflag(idx(1)*119,first,.5)-sflag(idx(1)*119,last+2,.5)))
# More than half a hold is worth banking when there is no nearby ore and the
# current coins plus a conservative cargo estimate cover the remaining kit.
approx_value=20*(12*idx(20)+20*idx(21)+45*idx(22)+35*idx(23)+130*idx(24))
funded=flag(credits+approx_value-350*idx(40)-700*(idx(40)+idx(41))
            -180*(idx(40)+idx(41)+idx(42))-160*idx(25),620,10)
bankable=flag(mass,65)
# A large hold can fail admission for a 40 kg chunk while still below the
# nominal full threshold.
limited=flag(mass-capacity,-39)

# Switch prospecting regions after the first shallow sales or once the easy
# seams have consumed their time allowance. The deep branch uses a dedicated
# navigation field outside the selected lode section.
shallow_sold=sum(idx(k) for k in (99,100))*50
early0=all_of(s2,1-sflag(shallow_sold,23,.5),
              1-sflag(idx(17)*3000,700,2),1-sflag(idx(112)*119,43,.5))
early=early0
above_lode=flag(-idx(1)*119,-42,.5)
lode_upper=flag(-idx(1)*119,-56,.5)
lode_lower=flag(idx(1)*119,58,.5)
enough_hold_cash=flag(credits,405,1)
enough_tank_cash=flag(credits,210,1)
enough_cell_cash=flag(credits,135,1)
reserve_shield=flag(credits,380,1)
one_shield=flag(idx(41)+idx(42)+idx(43)+idx(44),1,.5)
tr=Layer('trunk.0')
A=[constant(-90) for _ in range(44)]
for a in range(4):A[a]=constant(0)
def boost(a,e,coefficient=1):
    A[a]=A[a]+e*coefficient
def gate(*conditions):return all_of(tr,*conditions)
def priority(a,score,*conditions):
    boost(a,gate(*conditions),score+90)
def clipped_move(a,e,width,gain,disable=0):
    boost(a,ramp(tr,e-disable,width),gain)

# Masked services get ordered logits. Each service is atomic under the rules.
A[5]=constant(180)
A[19]=constant(173)
priority(18,171,fuel_gap)
A[13]=constant(165)  # the auger extends both prospecting and final trips
priority(14,157,1-cell,enough_cell_cash)
priority(8,154,hold0,enough_hold_cash)
priority(8,154,hold1,hold_funds)
priority(15,151,1-kit,kit_funds)
priority(6,149,tank0,enough_tank_cash)
priority(9,145,shield0,reserve_shield)
priority(9,145,shield1)
priority(14,151,shield2,1-cell2)
priority(9,145,shield2,kit,cell2)
priority(9,145,shield2,kit,cell,1-cell2,short_time)
priority(15,143,go,1-kit2)
priority(14,142,go)
priority(7,140,go,hull0,hull_funds)
priority(21,2000,need_kit)
priority(20,2000,need_cell)
priority(20,2000,1-go,topup_cell,room_cell)
for reason in [crowded,fuel_home]:
    priority(31,141,1-go,1-base,reason)
priority(31,144,1-go,1-base,hurt,1-kit)
priority(31,135,1-go,1-base,funded,bankable)
priority(31,128,1-go,1-base,limited,1-local)
priority(4,95,1-go,survey_area)
priority(4,95,go,survey_near)
priority(4,94,chase0,survey_area)

# A nearby ore makes the difference of the four distance scores a local
# direction field. Otherwise the compass follows the selected global sector.
for a,(dy,dx) in enumerate(directions):
    # Deep ore across the middle keel is visible in the crop but cannot
    # be reached straight through the wall. Use the sector compass until
    # the rig is inside the target section.
    for is_early,tx,ty,section in [(early,target_x,target_y,constant(1)),
                                  (1-early,lode_x,lode_y,constant(1)-lode_below[1]),
                                  (1-early,lode_x,lode_y,lode_below[1])]:
        upper=section is not lode_below[1]
        if is_early is early:
            away=constant(0)
        else:
            away=above_lode+(1-lode_upper if upper else 1-lode_lower)
        delta=(ty-y)*dy+(tx-x)*dx
        enabled=1-is_early+1-section+go
        # Keep some compass guidance when the local field is active. Open
        # passages decide between two equally short moves.
        clipped_move(a,delta,1,3.4,enabled*180)
        clipped_move(a,delta,14,1.8,enabled*180)
        boost(a,tr(near_ore[a]-(enabled+away)*100))
    boost(a,tr(walk_open[a]),1.05)
    boost(a,tr(risk[a]),-6.2)

    # Halvine is worth a detour when reserves cover the onward trip.
    boost(a,tr(near_h[a]-(2-chase0-halvine)*100))
    angled=(fish_y-y)*dy+(fish_x-x)*dx
    # fish0 AND has_fish AND no local Halvine.
    inhibit=(2-fish0-has_fish+halvine)*180
    clipped_move(a,angled,1,5,inhibit)
    clipped_move(a,angled,12,1.8,inhibit)

treasure=gate(chase0,halvine)
fish=gate(fish0,has_fish)
boost(1,tr(go),9.5)
boost(1,treasure,-9.5)
boost(1,fish,-9.5)
boost(1,gate(fish0,has_fish,halvine),9.5)
for j,a in enumerate((2,3)):
    boost(a,tr(tunnel[j]-(1-go+halvine+fish0)*10),2.8)
    # Avoid a flagged dig by stepping toward a safe column with a safe entry.
    boost(a,gate(go,risk[1],1-diagonal_risk[j],1-risk[a]),5.2)

# While crossing a band, head through the closest known gap. In a newly
# surveyed passage, lateral movement carries on toward unrevealed columns.
for j in range(3):
    for intent in [(go,), (early,below_barrier[j],1-go),
                   (1-early,lode_below[j],1-go)]:
        boost(1,gate(band[j],*intent,down_ok),90)
        boost(2,gate(band[j],*intent,1-down_ok,1-gap_right_down),95)
        boost(3,gate(band[j],*intent,1-down_ok,gap_right_down),95)
    for intent in [(early,1-below_barrier[j]), (1-early,1-lode_below[j])]:
        boost(0,gate(under[j],*intent,1-go,up_ok),90)
        boost(2,gate(under[j],*intent,1-go,1-up_ok,1-gap_right_up),95)
        boost(3,gate(under[j],*intent,1-go,1-up_ok,gap_right_up),95)

# If an ore would overflow the hold, shed cheaper chunks first and resume
# harvesting. Once the hold contains its full complement of Halvine, descend.
for a,score in [(33,124),(34,123),(36,122),(35,121),(37,120)]:
    priority(a,score,chase0,halvine,1-space_h)
# A full final cargo can block an otherwise valid opening. Only release a
# chunk in the keel bands, where there may be no side exit.
for j in range(3):
    for a,score in [(33,119),(34,118),(36,117),(35,116),(37,115)]:
        priority(a,score,go,band[j],down_ok,crowded)

def write():
    for i,e in enumerate(A):assign(weights['pi.weight'],weights['pi.bias'],i,e)
    print('wired units', {l.name:l.n for l in (gl0,gl2,global_out,crop0,crop2,crop4,crop_out,s0,s2,tr)})
    dest=Path('submission/weights.npz')
    tmp=dest.with_suffix('.new.npz')
    np.savez(tmp,**weights)
    with np.load(tmp) as z,np.load(original) as old:
        assert z.files==old.files
        assert all(z[k].dtype==np.float32 and z[k].shape==old[k].shape
                   and np.isfinite(z[k]).all() for k in old)
    tmp.replace(dest)

if __name__=='__main__': write()
