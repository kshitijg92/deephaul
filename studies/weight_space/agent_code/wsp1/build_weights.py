"""Hand-wire a DeepHaul policy in the layers and features of the supplied agent.

Every coefficient is a rule, coordinate transform, threshold or action priority.
Running this file rebuilds the same weights directly from original.npz.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np

original = Path(__file__).resolve().with_name('original.npz')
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
        self.scalar_registers={}
    def __call__(self, expr):
        if self.name=='scal.0':
            key=tuple(sorted(expr.items()))
            if key in self.scalar_registers:
                return self.scalar_registers[key]
            self.scalar_registers[key]=idx(self.n+self.offset)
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
# Pooling turns local patch counts into sector occupancy flags. The dense
# layer selects a nonempty sector in a fixed priority order.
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
    (0,1,2,3),{'vein':(0,0,1,2),'ore':(3,3,4,6),'unknown':(3,3,5,7)})+targets(
    (4,5),{'ore':(8,9),'unknown':(10,11)}))
# Continue below the shelf if all 24 upper sectors are worked out.
target_x+=6*(1-has_shallow)
target_y+=49*(1-has_shallow)
below_barrier[0]+=1-has_shallow
premium_ch=gl0(conv((idx(5)-.515*idx(4))*16))
sector['premium']=atleast(gl2,pool2(premium_ch),.10,.025)
lode_x,lode_y,lode_below,has_lode=destination(targets(
    (6,7,8),{'premium':(0,1,2),'vein':(6,7,8),'unknown':(3,4,5),'ore':(9,10,11)}))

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
    'column':crop0(sum(conv(idx(1),dy,0) for dy in (-1,0,1))),
}
# Ores beyond a keel wall have a very different travel distance. Construct
# separate maps of reachable ore on its two sides. Prices use the supplied
# per-tile logarithmic valuation. Common shallow ore still counts at any price.
def deeper(row):
    return atleast(crop0,conv(idx(29)*119),row-.25,.5)
shallow=1-deeper(30)
upper=deeper(46)-deeper(57)
lower=deeper(58)-deeper(70)
valuable=atleast(crop0,conv(idx(25)),.527,.012)
has_ore=crop0(conv(ore_codes))
sensors['ore']=has_ore+valuable+shallow-1-2*(1-shallow-upper)+10000*crop0(conv(idx(13)))
shelf=deeper(32)-deeper(46)
sensors['lower']=has_ore+valuable+shelf-1-2*(1-shelf-lower)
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
def disk(y,x,r,name):
    return sum(pixel(name,dy,dx) for dy in range(y-r,y+r+1)
               for dx in range(x-r,x+r+1) if abs(dy-y)+abs(dx-x)<=r)
def sees(y,x,r,minimum=1,name="ore"):
    return atleast(crop_out,disk(y,x,r,name),minimum)

local=sees(0,0,7)
halvine=sees(0,0,12,8192)
lower_local=sees(0,0,7,name="lower")
near_lower=[]
near_ore=[]
near_h=[]
risk=[]
walk_open=[]
for dy,dx in directions:
    near_ore.append(sum(4*sees(dy,dx,r) for r in range(8)))
    near_lower.append(sum(4*sees(dy,dx,r,name="lower") for r in range(8)))
    near_h.append(sum((7 if r==12 else 3.7)*sees(dy,dx,r,8192) for r in [*range(6),7,9,12]))
    risk.append(crop_out(pixel('risk',dy,dx)))
    if dy==1:
        walk_open.append(atleast(crop_out,pixel('column',2,0),2))
    elif dx:
        walk_open.append(crop_out(pixel('open',dy,dx)))
    else:
        walk_open.append(constant(0))

def survey(radius):
    pts=[(y,x) for y in range(-radius,radius+1) for x in range(-radius,radius+1)
         if y*y+x*x<=radius*radius and y%2==0 and x%2==0]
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
# Known gap bearings several rows ahead let the rig approach through safe
# rock before a hazard ring pins it against the lode keel.
align={}
for offset in (2,3,5):
    align[offset]=(gap_side(offset),crop_out(pixel('pass',offset,0)))
up_corner=[crop_out(pixel('risk',-1,dx)) for dx in (-1,1)]

# Prefer side steps into a shaft when they save several virgin digs.
tunnel=[]
for dx in (-1,1):
    saving=sum(pixel('column',k,dx)-pixel('column',k,0) for k in (2,5))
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
base0=s0(idx(2))
base=carry(base0)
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
go0=s0(idx(43)+idx(44))
# With fewer than 680 ticks left, another lode round trip cannot pay for
# itself. A tier-two rig spends its remaining fuel and kits on the heat gate.
last_trip=sflag(4000*idx(42)-ticks_left,3320,2)
go=carry(go0)+all_of(s2,last_trip,1-base0)
kit0=sflag(idx(59)*3,1,.5)
cell0=sflag(idx(58)*3,1,.5)
kit=carry(kit0)
cell=carry(cell0)
cell2=flag(idx(58)*3,2,.5)
kit2=flag(idx(59)*3,2,.5)
hold_funds=flag(credits,265)
hull_funds=flag(credits,250)
fuel_gap=flag(idx(5)*1100-fuel,9)
crowded=flag(mass-capacity,-19)
hurt=flag(-hp,-52,2)
need_kit=flag(-hp,-55,2)
# Reserve another lift increment only near the next 80 kg boundary.
home_gap=idx(117)*1100-fuel-450*idx(58)
basic_return=sflag(home_gap+idx(1)*24,-22,3)
next_lift=sflag(mass-800*idx(14),42,2)
heavy_return=sflag(home_gap+idx(1)*119,-22,3)
fuel_home=carry(basic_return)+all_of(s2,next_lift,heavy_return,1-basic_return)
topup_cell=flag(idx(117)*1100-fuel,-2,2)
room_cell=flag(idx(5)*1100-fuel,148,2)
need_cell=flag(-fuel,-90,5)
short_time=flag(-ticks_left,-1000,5)
# Once shield tier three is installed, fuel, time and hull margins determine
# whether the rig can afford a Halvine detour on its way to the depot.
room_h0=sflag(capacity-idx(19)*1300,65,.5)
worth_detour=sflag(-idx(19)*20,-3,.5)
down_halvine=atleast(crop_out,pixel('ore',1,0),8192)
space_h=flag(capacity-mass,65,.5)
fuel_slack=fuel+450*idx(58)+idx(1)*(119*6)-119*6
tick_slack=ticks_left+idx(1)*(119*6)-119*6
health_ok0=sflag(hp+idx(59)*140,42)
chase0=all_of(s2,go0,worth_detour,sflag(idx(1)*119,68,.5),room_h0,sflag(fuel_slack,90,5),sflag(tick_slack,145,5),health_ok0)
fish0=all_of(s2,go0,worth_detour,room_h0,sflag(fuel_slack,185,5),sflag(tick_slack,235,5),
             health_ok0,sflag(idx(1)*119,102,.5))
band=[]
under=[]
for first,last in [(30,31),(57,57),(98,99)]:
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
    for count_at in range(group,limit+1,group):
        excess=(count-count_at)*(span+low+10)
        sale+=(s0(excess+price)-s0(excess))*(group*.72)
owed=350*idx(40)+700*(idx(40)+idx(41))+180*(idx(40)+idx(41)+idx(42))
balance=s0(credits+3000-owed-2*(100-hp))
remaining=330-110*cell0-160*kit0
funded=atleast(s2,balance+sale-3000-remaining-90,0,5)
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
late_clock=sflag(idx(17)*3000,500,2)
sold_enough=sflag(shallow_sold,18,.5)
# De Morgan's law lets the immutable equipment flag gate either trigger.
large_auger=s0(idx(53)+idx(37)+idx(38)+idx(39)-1)
original_departure=large_auger*3+late_clock+sold_enough
above_keel=flag(-idx(1)*119,-31,.5)
in_upper=flag(idx(1)*119,39,.5)-flag(idx(1)*119,57,.5)
in_lower=flag(idx(1)*119,58,.5)
in_keel=flag(idx(1)*119,57,.5)-in_lower
shaft=flag(-idx(1)*119,-45,.5)
surface=flag(-idx(1)*119,0,.5)
chasm=flag(idx(1)*119,30,.5)
auger=direct(53)
recall=direct(61)
danger_fuel=flag(-fuel,-22,2)
cheap_load=flag(idx(22)+idx(23)+idx(24),.045,.02)
lode_entry=flag(idx(1)*119,19,.5)-flag(idx(1)*119,46,.5)
recall_cash=flag(credits,245,1)
can_repair=flag(credits+5*mass,100)
spare_launch=flag(credits,1600)
one_kit_cash=flag(credits,165)
enough_final=flag(credits,180)
has_charge=flag(idx(60)*3,1,.5)
two_kits_cash=flag(credits,380)
seen_lode=sflag(idx(112)*119,43,.5)
late_out=sflag(idx(17)*3000,940,2)
# If an auger purchase emptied the treasury, take a shallow trip for supplies.
# A partial cap is enough here since all the inputs are integral flags.
prepared=sflag((idx(58)+idx(59))*3+idx(61)+idx(109)*4,1,.5)
# Once the lode has been reached the shaft remains available on later trips.
# The additional condition must stay active when the rig spends its last kit.
starting=atleast(s2,original_departure,4,1)
defer=all_of(s2,large_auger,1-prepared,1-seen_lode,1-late_out,late_clock)
early=1-starting+defer


enough_tank_cash=flag(credits,210,1)
enough_cell_cash=flag(credits,135,1)
reserve_shield=flag(credits,380,1)
@lru_cache(None)
def depth_threshold(row):
    return sflag(idx(1)*119,row,.5)
def row_is(row):
    return carry(depth_threshold(row)-depth_threshold(row+1))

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
# Financing and essential services must precede every combination of gear
# priorities. One credit buys five fuel, even at a cash-poor stop.
A[5]=constant(30000)
A[19]=constant(10000)
priority(18,20000,fuel_gap)
priority(8,165,hold0)
priority(8,160,hold1,hold_funds)
priority(13,159,big_hold)
# On a slow opening the half-burn auger pays its way before the big hold.
slow_open=carry(late_clock)
priority(13,164,hold1,slow_open)
priority(15,156,auger,1-go,1-kit,one_kit_cash)
priority(17,157,auger,1-go,1-shield2,recall_cash,1-spare_launch)
priority(6,154,auger,tank0,enough_tank_cash)

priority(14,151,auger,1-go,1-cell,enough_cell_cash,1-recall)
priority(9,145,auger,shield0,reserve_shield)
priority(9,145,auger,shield1)
ready_package=flag(credits-owed+330*idx(58)+480*idx(59),380)
priority(9,169,1-go,auger,ready_package)
priority(9,159,shield2,kit,cell,enough_final)
priority(14,151,shield2,1-cell2)
priority(9,145,shield2,kit,cell2)
priority(9,145,shield2,kit,cell,1-cell2,short_time)
# A rig which already has two cells can cross safely even when its kit
# was spent on the prior trip. Don’t require a third prospecting round.
priority(9,147,shield2,1-kit,cell2,enough_final)
priority(9,147,shield2,short_time,enough_final)
priority(15,144,shield2,kit,1-kit2,two_kits_cash,cell2)
priority(15,148,go,1-kit)
priority(14,147,go,1-cell2)
priority(15,146,go,kit,1-kit2)
priority(14,142,go,cell2)
priority(7,140,go,hull0,hull_funds)
priority(15,139,go,kit2)
priority(16,138,go,1-has_charge)
# Use the charge on the deep barrier or on a detected hazard when heading down.
priority(24,210,go,has_charge,band[2],1-down_ok)
priority(24,207,go,has_charge,risk[1],1-hurt)
priority(21,2000,need_kit,1-base)
# A repair kit needs three ticks to take effect in the hot rows. Allow
# enough hull for both the next deep dig and the subsequent repair.
hot_kit=flag(300*idx(104)-hp,25,2)
priority(21,2500,go,shield2,hot_kit,1-base)
priority(20,2000,need_cell,1-recall,1-base)
priority(20,2000,need_cell,go,recall,1-base)
priority(20,2000,1-go,topup_cell,room_cell,1-recall,1-base)
for reason in [crowded,fuel_home]:
    priority(31,141,1-go,1-base,reason,1-recall)
priority(31,141,1-go,1-base,crowded,recall,1-chasm)
priority(31,141,1-go,1-base,fuel_home,recall,1-chasm)
priority(31,144,1-go,1-base,hurt,1-kit,can_repair)
priority(31,135,1-go,1-base,funded,bankable)
priority(31,128,1-go,1-base,limited,1-local,1-recall,1-in_lower)
for reason in [crowded,danger_fuel]:
    priority(22,3000,1-go,recall,chasm,reason)
priority(22,3000,1-go,recall,chasm,hurt,1-kit)
priority(22,3000,1-go,recall,chasm,funded,bankable)
# On a deep outbound trip, incidental cheap ore should not send an
# under-equipped rig back before it reaches the high-value rocks.
for a in (39,40):
    priority(a,3100,1-early,1-go,lode_entry,crowded,1-cheap_load,1-fuel_home)
priority(4,95,1-go,survey_area)
priority(4,95,go,survey_near)
priority(4,94,chase0,survey_area)

# A nearby ore makes the difference of the four distance scores a local
# direction field. Otherwise the compass follows the selected global sector.
for a,(dy,dx) in enumerate(directions):
    # The first outbound trip cuts a shaft. Later trips take the same shaft,
    # spending a single tick per cleared tile to reach the lode.
    for conditions,tx,ty in [
        ((early,above_keel,1-local),target_x,target_y),
        ((early,1-above_keel,1-lower_local),target_x,target_y),
        ((1-early,1-shaft,in_upper,1-local),lode_x,lode_y),
        ((1-early,in_lower,1-lower_local),lode_x,lode_y),
        ((1-early,in_keel),lode_x,lode_y),
    ]:
        disabled=(go+sum(1-v for v in conditions))*180
        delta=(ty-y)*dy+(tx-x)*dx
        clipped_move(a,delta,1,4.8,disabled)
        clipped_move(a,delta,14,1.8,disabled)
    for conditions,field in [((early,above_keel),near_ore),((early,1-above_keel),near_lower),((1-early,in_upper),near_ore),
                             ((1-early,in_lower),near_lower)]:
        disabled=(go+sum(1-v for v in conditions))*90
        boost(a,tr(field[a]-disabled))
    # Clear or use the shaft. Move along the surface to its collar first.
    boost(a,tr(walk_open[a]),1.4)
    boost(a,tr(risk[a]),-3.4)
    boost(a,gate(go,risk[a]),-2.8)
    if dx:
        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)
        clipped_move(a,(6-x)*dx,1,22,(1-go+1-surface)*180)

    # Halvine is worth a detour when reserves cover the onward trip.
    boost(a,tr(near_h[a]-(2-chase0-halvine)*100))
    angled=(fish_y-y)*dy+(fish_x-x)*dx
    # fish0 AND has_fish AND no local Halvine.
    inhibit=(2-fish0-has_fish+halvine)*180
    clipped_move(a,angled,1,5,inhibit)
    clipped_move(a,angled,12,1.8,inhibit)

boost(1,gate(1-go,1-early,shaft,1-in_upper),9)
boost(1,gate(1-go,1-early,shaft,in_upper,1-local),9)
for j,a in enumerate((2,3)):
    boost(a,tr(tunnel[j]-(go+early+1-shaft)*10),2.8)
    boost(a,gate(1-go,1-early,shaft,risk[1],1-diagonal_risk[j],1-risk[a]),8.1)
treasure=gate(chase0,halvine)
fish=gate(fish0,has_fish)
boost(1,tr(go),9.5)
boost(1,treasure,-9.5)
boost(1,fish,-9.5)
boost(1,gate(fish0,has_fish,halvine),9.5)
for j,a in enumerate((2,3)):
    boost(a,tr(tunnel[j]-(1-go+halvine+fish0)*10),4.1)
    # Avoid a flagged dig by stepping toward a safe column with a safe entry.
    boost(a,gate(go,risk[1],1-diagonal_risk[j],1-risk[a]),8)

# While crossing a band, head through the closest known gap. In a newly
# surveyed passage, lateral movement carries on toward unrevealed columns.
for j in range(3):
    down_intents=[(go,), (early,below_barrier[j],1-go)]
    up_intents=[(early,1-below_barrier[j])]
    if j==1:
        down_intents.extend([(1-early,lode_below[j],1-go,1-in_upper),
                             (1-early,lode_below[j],1-go,in_upper,1-local)])
        up_intents.extend([(1-early,1-lode_below[j],1-in_lower),
                           (1-early,1-lode_below[j],in_lower,1-lower_local)])
    else:
        down_intents.append((1-early,lode_below[j],1-go))
        up_intents.append((1-early,1-lode_below[j]))
    for intent in down_intents:
        boost(1,gate(band[j],*intent,down_ok),90)
        boost(2,gate(band[j],*intent,1-down_ok,1-gap_right_down),95)
        boost(3,gate(band[j],*intent,1-down_ok,gap_right_down),95)
    for intent in up_intents:
        boost(0,gate(under[j],*intent,1-go,up_ok),90)
        boost(2,gate(under[j],*intent,1-go,1-up_ok,1-gap_right_up),95)
        boost(3,gate(under[j],*intent,1-go,1-up_ok,gap_right_up),95)

# Steer toward the visible lode gap while there is still room to turn. When
# a lateral rock is flagged the rig can approach one more row before turning.
for keel,offsets in [(57,(2,3,5)),(98,(2,))]:
    for offset in offsets:
        right,passage=align[offset]
        row=row_is(keel-offset)
        for a,turn in [(2,1-right),(3,right)]:
            boost(a,gate(go,row,1-passage,turn,1-risk[a]),24)
            if offset==2:
                # Both candidates are flagged. Continuing toward the gap
                # avoids committing to several flagged digs along the wall.
                boost(a,gate(go,row,1-passage,turn,risk[a],risk[1]),29)
                boost(a^1,gate(go,row,1-passage,turn),-8)
                boost(0,gate(go,row,1-passage,turn,risk[a],risk[1],
                             1-risk[0],1-up_corner[a-2]),33)
# If the direct route along row 56 runs through a detected hazard, sidestep
# one row higher. The two-row alignment circuit brings the rig back to the gap.
for a,turn in [(2,1-gap_right_down),(3,gap_right_down)]:
    boost(0,gate(go,band[1],1-down_ok,turn,risk[a],1-risk[0],1-up_corner[a-2]),130)

# If an ore would overflow the hold, shed cheaper chunks first and resume
# harvesting. Once the hold contains its full complement of Halvine, descend.
for a,score in [(33,124),(34,123),(36,122),(35,121),(37,120)]:
    priority(a,score,chase0,halvine,1-space_h)
# A full final cargo can block an otherwise valid opening. Only release a
# chunk in the keel bands, where there may be no side exit.
for j in range(3):
    for a,score in [(33,119),(34,118),(36,117),(35,116),(37,115)]:
        priority(a,score,go,band[j],down_ok,crowded)

for a,score in [(33,116),(34,115),(36,114),(35,113),(37,112)]:
    priority(a,score,go,limited,1-halvine)
    priority(a,score,go,limited,halvine,1-space_h,1-chase0)

# With only Halvine left to release, exchanging a chunk for the one below
# preserves both the sale value and progress toward row 119.
for a,score in [(33,119),(34,118),(36,117),(35,116),(37,115)]:
    priority(a,score,go,down_halvine,1-space_h)
priority(32,109,go,down_halvine,1-space_h)
def write():
    for i,e in enumerate(A):assign(weights['pi.weight'],weights['pi.bias'],i,e)
    print('wired units', {l.name:l.n for l in (gl0,gl2,global_out,crop0,crop2,crop4,crop_out,s0,s2,tr)})
    dest=original.parent / 'submission' / 'weights.npz'
    tmp=dest.with_suffix('.new.npz')
    np.savez(tmp,**weights)
    with np.load(tmp) as z,np.load(original) as old:
        assert z.files==old.files
        assert all(z[k].dtype==np.float32 and z[k].shape==old[k].shape
                   and np.isfinite(z[k]).all() for k in old)
    tmp.replace(dest)

if __name__=='__main__': write()
