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
    (0,1,2,3,4,5),{'vein':(0,0,1,2,3,4),'ore':(3,3,4,6,8,9),'unknown':(3,3,5,7,8,9)}))
premium_ch=gl0(conv((idx(5)-.515*idx(4))*16))
sector['premium']=atleast(gl2,pool2(premium_ch),.045,.0008)
valuable_ch=gl0(conv((idx(5)-.675*idx(4))*16))
sector['valuable']=atleast(gl2,pool2(valuable_ch),.045,.0008)
lode_x,lode_y,lode_below,has_lode=destination(targets(
    (6,7,8),{'valuable':(0,0,0),'premium':(1,2,3),'unknown':(4,5,6),'ore':(7,8,9)}))

# During a well-stocked final trip, survey the lower-core vein band. Only a
# sector with substantial unexplored area or a visible cluster gets a vote.
fish_x=constant(0)
fish_y=constant(0)
has_fish=constant(0)
prior=constant(0)
for kind in ('vein','unknown'):
    for y in (13,14):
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
# The travel map represents the cost of entering each cell. Keel and the
# edge rule out a candidate route. Scanned hazards impose a detour cost.
ore_any=crop0(conv(ore_codes))
high=atleast(crop0,conv(idx(25)),.517,.00035)
rare=crop0(conv(idx(16)+idx(17)))
nyx=crop0(conv(idx(18)))
h=crop0(conv(idx(13)))
haz=crop0(conv(idx(20)-ore_codes))
wall=crop0(conv(idx(9)+idx(12)))
dig=crop0(conv(diggable+idx(8)))
def deeper(row):
    return atleast(crop0,conv(idx(29)*119),row-.25,.5)
halo=crop0(sum(conv(ore_codes,dy,dx) for dy,dx in [(-1,0),(0,1),(1,0),(0,-1)])
           -conv(6*(idx(20)+idx(9)+idx(12))))
sensors={
    'shallow':ore_any-12*deeper(48),
    'deep': high+1.0*rare+3.0*nyx
            -15*(1-deeper(46)+deeper(70))+32*h,
    'cost':12+5*haz+35*wall+.14*dig,
    'survey':crop0(sum(conv(idx(0)+diggable-idx(19),dy,dx)
                       for dy in (-1,0,1) for dx in (-1,0,1))),
    'pass':crop0(conv(sum(idx(j) for j in range(1,9))+idx(10)+idx(11)+.012*idx(0))),
    'mass':crop0(conv(idx(26)*65)),
    'shaft_open':crop0(sum(conv(idx(1),dy,0) for dy in (-1,0,1))),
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
def sensor_patch(name,offsets):
    return sum(pixel(name,y,x) for y,x in offsets)

# Each endpoint gets an approximate log of a distance-weighted sum of ore.
# For an isolated chunk, a step toward it raises the potential by one. A
# group of profitable chunks attracts the rig from farther away.
def potential(name,cy,cx,breaks):
    density=sum(pixel(name,y,x)*(.5**(abs(y-cy)+abs(x-cx)))
                for y in range(-12,13) for x in range(-12,13))
    density+=pixel(name,cy,cx)*12
    out=constant(0)
    previous=0
    for i,t in enumerate(breaks):
        slope=2/(3*t)
        if i==len(breaks)-1:slope*=.65
        out+=crop_out(density-t)*(slope-previous)
        previous=slope
    return out

def endpoints(radius):
    return [(y,x) for y in range(-radius,radius+1) for x in range(-radius,radius+1)
            if abs(y)+abs(x)<=radius]
nearest={}
for name in ('shallow','deep'):
    moves=[]
    for dy,dx in directions:
        move=constant(0)
        for r in range(8):
            target=sensor_patch(name,[(dy+y,dx+x) for y,x in endpoints(r)])
            move+=atleast(crop_out,target,.50,.28)*(9 if r==0 else 4)
        moves.append(move)
    nearest[name]=moves
# For close targets, calculate whether an actual short route reaches ore.
# This selects safe entries into veins and collects an adjacent chunk now.
deep_end={q:crop_out(pixel('deep',*q)) for q in endpoints(3) if q!=(0,0)}
cost={q:crop_out(pixel('cost',*q))-12 for q in endpoints(3) if q!=(0,0)}
risk=[atleast(crop_out,pixel('cost',*q),16,.5) for q in directions]
walk_open=[crop_out(1-(pixel('cost',*q)-12)*(1/.14)) for q in directions]
diagonal_risk=[atleast(crop_out,pixel('cost',1,dx),16,.5) for dx in (-1,1)]
up_diagonal=[atleast(crop_out,pixel('cost',-1,dx),16,.5) for dx in (-1,1)]

# Cover every cell in a nine by nine square, wholly inside the scan disk.
small=crop2(sum(conv(sensors['survey'],dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)))
wide=crop4(sum(conv(small,dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)))
survey_area=atleast(crop_out,idx(next(iter(wide))*49+24),1)
survey_near=atleast(crop_out,pixel('survey',0,0),1)
# H is sensed over the entire known crop. H's deep-field score dominates
# lode ore when those bands overlap in the window.
hpool=crop2(sum(conv(h,dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)))
hout=crop4(sum(conv(hpool,dy,dx) for dy in (-1,0,1) for dx in (-1,0,1)))
halvine=atleast(crop_out,sum(idx(next(iter(hout))*49+j) for j in range(49)),1)
local=atleast(crop_out,sensor_patch('shallow',endpoints(7)),.6,.2)
deep_local=atleast(crop_out,sensor_patch('deep',endpoints(8)),.5,.2)
below_mass=crop_out(pixel('mass',1,0))
down_ok=crop_out(pixel('pass',1,0))
up_ok=crop_out(pixel('pass',-1,0))
down2_ok=crop_out(pixel('pass',2,0))
def gap_side(dy):
    right_minus_left=sum((pixel('pass',dy,d)-pixel('pass',dy,-d))*(1/(1+.27*d))
                         for d in range(1,13,2))
    return ramp(crop_out,right_minus_left+.0003,.001)
gap_right_down=gap_side(1)
gap_right_early=gap_side(2)
gap_right_up=gap_side(-1)

tunnels=[crop_out(pixel('shaft_open',2,dx)-pixel('shaft_open',2,0)-.65) for dx in (-1,1)]
gap_near=atleast(crop_out,sum(pixel('pass',1,d) for d in (-2,-1,1,2)),.8,.2)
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
kit_funds=flag(credits,190)
hull_funds=flag(credits,250)
fuel_gap=flag(idx(5)*1100-fuel,9)
crowded=flag(mass-capacity,-19)
hurt=flag(-hp,-52,2)
need_kit=flag(-hp,-55,2)
fuel_home=flag(idx(117)*1100+.35*idx(1)*119-fuel-450*idx(58),-20,3)
topup_cell=flag(idx(117)*1100-fuel,-2,2)
room_cell=flag(idx(5)*1100-fuel,148,2)
need_cell=flag(-fuel,-90,5)
cargo_some=flag(mass,1)
# Treasury will buy the auger last, making ownership a persistent launch flag.
# Fuel and time margins reserve a conservative path from core to the depot.
room_h0=sflag(capacity-idx(19)*1300,65,.5)
space_h=flag(capacity-mass,65,.5)
fuel_slack=fuel+450*idx(58)+idx(1)*(119*8)-119*8
tick_slack=ticks_left+idx(1)*(119*6)-119*6
health_ok0=sflag(hp+idx(59)*140,42)
chase0=all_of(s2,go0,sflag(idx(1)*119,68,.5),room_h0,sflag(fuel_slack,100,5),sflag(tick_slack,80,5),health_ok0)
fish0=all_of(s2,go0,room_h0,sflag(fuel_slack,155,5),sflag(tick_slack,200,5),
             health_ok0,sflag(idx(1)*119,102,.5))
band=[]
approach=[]
under=[]
for first,last in [(30,31),(57,57),(98,99)]:
    approach.append(carry(sflag(idx(1)*119,first-2,.5)-sflag(idx(1)*119,first-1,.5)))
    band.append(carry(sflag(idx(1)*119,first-1,.5)-sflag(idx(1)*119,last+1,.5)))
    under.append(carry(sflag(idx(1)*119,first,.5)-sflag(idx(1)*119,last+2,.5)))
# More than half a hold is worth banking when there is no nearby ore and the
# current coins plus a conservative cargo estimate cover the remaining kit.
# Approximate the current sale by counting groups of chunks at their measured
# or midpoint price. Smaller groups preserve detail for rare valuable ores.
sale=constant(0)
for ore_index,(low,span,group,limit) in enumerate([(10,30,4,20),(12,60,4,32),
                                                   (30,150,2,16),(20,120,2,22),(80,400,1,10)],1):
    price=(idx(62+3*ore_index)+idx(63+3*ore_index))*(span*.5)+low
    count=idx(19+ore_index)*20
    for count_at in range(group,limit+1,group if ore_index>=3 else group*2):
        excess=(count-count_at)*(span+low+10)
        sale+=(s0(excess+price)-s0(excess))*((group if ore_index>=3 else group*2)*.72)
owed=350*idx(40)+700*(idx(40)+idx(41))+180*(idx(40)+idx(41)+idx(42))
balance=s0(credits+3000-owed)
second_cell0=sflag(idx(58)*3,2,.5)
third_cell0=sflag(idx(58)*3,3,.5)
remaining=160*(1-kit0)+110*(2-cell0-second_cell0)+210*(1-s0(idx(53)))
treasury=balance-3000-remaining
launch_cash=atleast(s2,treasury,0,.5)
funded=atleast(s2,treasury+sale+s0(hp*2)-200-65,0,5)
close_cash=atleast(s2,treasury,-390,5)
emergency_cash=atleast(s2,treasury+160*(1-kit0)+110*(1-second_cell0),0,.5)
bankable=flag(mass,65)
# A large hold can fail admission for a 40 kg chunk while still below the
# nominal full threshold.
limited=flag(mass-capacity,-39)

# Switch prospecting regions after the first shallow sales or once the easy
# seams have consumed their time allowance. The deep branch uses a dedicated
# navigation field outside the selected lode section.
shallow_sold=sum(idx(k) for k in (99,100))*50
# Leaving the Wellhead with a large hold and the auger pays for the long
# approach to the lode. Before then stay in the quick, safe crust.
# Keep the first lode trip insured. One recall takes a full hold past both
# the cargo lift surcharge and the ring hazards on the return route.
recall0=s0(idx(61))
used0=sflag(idx(109),.25,.1)
# Stock is faster in crust and blue ice. Keep the initial credits liquid
# through shallow mining. Equip the auger for a lode run only if the easy
# ore left a meaningful shortfall, or when equipping for the final trip.
deep_later=carry(used0)
early=1-atleast(s2,recall0+used0+sflag(idx(112)*119,46,.5),1,.5)
mature=flag(idx(17)*3000,820,5)
critical_clock=flag(-idx(18)*3000,-740,10)
bundle=flag(credits,505,1)
lean_bundle=flag(credits,340,1)
auger_funds=flag(credits,400,1)
hold_funds=flag(credits,251,1)
in_upper=flag(idx(1)*119,39,.5)-flag(idx(1)*119,57,.5)
in_lower=flag(idx(1)*119,58,.5)
in_keel=flag(idx(1)*119,57,.5)-in_lower
shaft=flag(-idx(1)*119,-45,.5)
surface=flag(-idx(1)*119,0,.5)
chasm=flag(idx(1)*119,30,.5)
kit3=flag(idx(59)*3,3,.5)
solvent_hp=flag(credits+5*mass,110,5)
auger=direct(53)
free_space=carry(s0(capacity-mass))
recall=direct(61)
danger_fuel=flag(-fuel,-22,2)
cheap_load=flag(idx(22)+idx(23)+idx(24),.045,.02)
lode_entry=flag(idx(1)*119,19,.5)-flag(idx(1)*119,46,.5)
cell3=carry(third_cell0)
has_expensive=flag(idx(22)+idx(23)+idx(24),.045,.02)
late_small=flag(mass,52)
enough_tank_cash=flag(credits,210,1)
enough_cell_cash=flag(credits,135,1)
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
priority(18,176,fuel_gap)
# A small hold is enough to finance the trip with a few high-priced lode
# sales. Buy the fuel-efficient bit and a reserve cell before setting out.
# Finance the first lode expedition with shallow ore. The recall is bought
# only when the remaining credits also cover fuel or the economic auger.
priority(8,169,hold0)
priority(8,167,hold1,hold_funds)
priority(17,165,big_hold,1-deep_later,1-go,1-launch_cash,bundle)
priority(17,165,big_hold,1-deep_later,1-go,1-launch_cash,mature,lean_bundle)
priority(13,166,big_hold,recall,auger_funds)
priority(14,162,big_hold,recall,1-cell,1-auger)
priority(15,161,big_hold,recall,1-kit)
priority(13,157,big_hold,recall)
priority(14,156,big_hold,recall,1-cell,enough_cell_cash)
priority(13,166,big_hold,deep_later)
priority(6,154,big_hold,deep_later,tank0,enough_tank_cash,1-close_cash)
priority(14,155,big_hold,deep_later,1-cell,enough_cell_cash,1-close_cash)
priority(15,156,big_hold,deep_later,1-kit,kit_funds,1-close_cash)
priority(13,167,launch_cash)
priority(13,167,go)
priority(13,167,critical_clock,emergency_cash)
priority(9,166,launch_cash,1-go)
priority(9,166,critical_clock,emergency_cash,1-go)
priority(14,162,go,1-cell2)
priority(15,161,go,1-kit)
priority(14,159,go,cell2,1-cell3)
priority(15,158,go,kit,1-kit2)
priority(7,157,go,hull0,hull_funds)
priority(15,155,go,kit2,1-kit3)
priority(6,154,go,tank0,enough_tank_cash)
priority(16,150,go)
priority(21,2000,need_kit)
priority(20,2000,need_cell,go)
priority(20,2000,danger_fuel,1-go)
priority(20,2000,recall,need_cell)
priority(20,2000,1-go,topup_cell,room_cell,cargo_some)
for reason in [crowded,fuel_home]:
    priority(31,141,1-go,1-base,reason,1-recall)
priority(31,141,1-go,1-base,crowded,recall,1-chasm)
priority(31,141,1-go,1-base,fuel_home,recall,1-chasm)
priority(31,144,1-go,1-base,hurt,1-kit,solvent_hp)
priority(31,135,1-go,1-base,funded,bankable)
priority(31,128,1-go,1-base,limited,1-deep_local,1-recall,1-early)
for reason in [crowded]:
    priority(22,3000,1-go,recall,chasm,reason)
priority(22,3000,1-go,recall,chasm,hurt,1-kit)
priority(22,3000,1-go,recall,chasm,danger_fuel,1-cell)
priority(22,3000,1-go,recall,chasm,funded,bankable)
# On a deep outbound trip, incidental cheap ore should not send an
# under-equipped rig back before it reaches the high-value rocks.
for a in (39,40):
    priority(a,3100,1-early,1-go,lode_entry,crowded,1-fuel_home)
    priority(a,3100,1-early,1-go,chasm,crowded,1-has_expensive,deep_local,1-fuel_home)
priority(4,95,1-go,survey_area)
priority(4,95,go,survey_near)
priority(4,94,chase0,survey_area)

# Look ahead along short, non-backtracking paths. Each route receives the
# potential gain at its endpoint minus the costs of all traversed cells.
# Positive routes vote for their first primitive. Impassable paths contribute
# nothing, and a safe approach around a hazard can beat a direct flagged dig.
for a,q in enumerate(directions):
    boost(a,tr(nearest['shallow'][a]-(go+1-early)*100))
    deep_off=go+early+1-in_upper-in_lower-in_keel
    boost(a,tr(nearest['deep'][a]-deep_off*100))
    boost(a,tr(nearest['deep'][a]-(2-chase0-halvine)*100))
    boost(a,tr(deep_end[q]-deep_off*100),14)
    boost(a,tr(deep_end[q]-(2-chase0-halvine)*100),5)
    # Grant a small bonus for each distinct safe two- or three-step
    # approach to a valuable tile. Immediate pickups have precedence.
    for step,(dy,dx) in enumerate(directions):
        if step==(a^1):continue
        q2=(q[0]+dy,q[1]+dx)
        penalty=cost[q]+cost[q2]
        boost(a,tr(deep_end[q2]-penalty-deep_off*100),2.4)
        for last,(ly,lx) in enumerate(directions):
            if last==(step^1):continue
            q3=(q2[0]+ly,q2[1]+lx)
            boost(a,tr(deep_end[q3]-penalty-cost[q3]-deep_off*100),1)
for a,(dy,dx) in enumerate(directions):
    for conditions,tx,ty in [
        ((early,),target_x,target_y),
        ((1-early,1-shaft),lode_x,lode_y),
    ]:
        disabled=(go+sum(1-v for v in conditions))*180
        delta=(ty-y)*dy+(tx-x)*dx
        # A small global vote breaks local ties and leads to the next sector
        # as soon as the nearby ore has been exhausted.
        clipped_move(a,delta,1,.6,disabled)
        local_flag=local if tx is target_x else deep_local
        clipped_move(a,delta,1,3.8,disabled+local_flag*180)
        clipped_move(a,delta,14,1.1,disabled+local_flag*180)
    boost(a,ramp(tr,walk_open[a],1),.85)
    boost(a,tr(risk[a]),-4.)
    boost(a,gate(go,risk[a]),-4)
    if dx:
        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)
        clipped_move(a,(6-x)*dx,1,22,(1-go+1-surface)*180)

    angled=(fish_y-y)*dy+(fish_x-x)*dx
    inhibit=(2-fish0-has_fish+halvine)*180
    clipped_move(a,angled,1,5,inhibit)
    clipped_move(a,angled,12,1.8,inhibit)

for j,a in enumerate((2,3)):
    boost(a,tr(tunnels[j]-(go+early+1-shaft)*10),4.4)
    boost(a,tr(tunnels[j]-(1-go+halvine)*10),4.4)
boost(1,gate(1-go,1-early,shaft,1-in_upper),9)
boost(1,gate(1-go,1-early,shaft,in_upper,1-deep_local),9)
for j,a in enumerate((2,3)):
    boost(a,gate(1-go,1-early,shaft,risk[1],1-diagonal_risk[j],1-risk[a]),9.5)
treasure=gate(chase0,halvine)
fish=gate(fish0,has_fish)
boost(1,tr(go),9.5)
boost(1,treasure,-9.5)
boost(1,fish,-9.5)
boost(1,gate(fish0,has_fish,halvine),9.5)
for j,a in enumerate((2,3)):
    boost(a,gate(go,risk[1],1-diagonal_risk[j],1-risk[a]),6.6)

# While crossing a band, head through the closest known gap. In a newly
# surveyed passage, lateral movement carries on toward unrevealed columns.
for j in range(3):
    down_intents=[(go,), (early,below_barrier[j],1-go)]
    up_intents=[(early,1-below_barrier[j])]
    down_intents.append((1-early,lode_below[j],1-go))
    up_intents.append((1-early,1-lode_below[j]))
    for intent in down_intents:
        boost(1,gate(band[j],*intent,down_ok),90)
        boost(2,gate(band[j],*intent,1-down_ok,1-gap_right_down),95)
        boost(3,gate(band[j],*intent,1-down_ok,gap_right_down),95)
        # Align one row earlier if the actual barrier is already visible.
        for side,turn in [(2,1-gap_right_early),(3,gap_right_early)]:
            boost(side,gate(approach[j],*intent,1-down2_ok,turn),92)
        # A flagged lateral neighbour can be bypassed from the row above.
        for side,turn in [(2,1-gap_right_down),(3,gap_right_down)]:
            boost(0,gate(band[j],*intent,1-down_ok,turn,risk[side],1-risk[0],1-up_diagonal[side-2]),108)
    for intent in up_intents:
        boost(0,gate(under[j],*intent,1-go,up_ok),90)
        boost(2,gate(under[j],*intent,1-go,1-up_ok,1-gap_right_up),95)
        boost(3,gate(under[j],*intent,1-go,1-up_ok,gap_right_up),95)

priority(24,135,go,1-down_ok,1-gap_near)
# If an ore would overflow the hold, shed cheaper chunks first and resume
# harvesting. Once the hold contains its full complement of Halvine, descend.
for a,score in [(33,124),(34,123),(36,122),(35,121),(37,120)]:
    priority(a,score,chase0,halvine,1-space_h)
# Admission tests the ore mass of the next tile. Release the cheapest
# available chunk whenever that test blocks the downward route.
for a,score in [(33,132),(34,131),(36,130),(35,129),(37,128),(32,126)]:
    blocked=atleast(tr,below_mass-free_space-(1-go)*100,1,.5)
    boost(a,blocked,90+score)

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
