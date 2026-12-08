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
sensors={
    'ore':crop0(conv(idx(13)*8192+idx(14)+idx(15)+128*(idx(16)+idx(17)+idx(18)))),
    'survey':crop0(sum(conv(idx(0)+diggable-idx(19),dy,dx) for dy in (-1,0,1) for dx in (-1,0,1))),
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
    near_h.append(sum((7 if r==12 else 3.7)*sees(dy,dx,r,8192) for r in [0,1,2,3,4,5,6,8,10,12]))
    risk.append(crop_out(pixel('risk',dy,dx)))
    walk_open.append(crop_out(pixel('open',dy,dx)))

def survey(radius):
    pts=[(0,0)] if radius<4 else [(0,0),(0,-4),(0,4),(-4,0),(4,0)]
    return atleast(crop_out,sum(pixel('survey',y,x) for y,x in pts),1)

survey_near=survey(1)
survey_area=survey(5)
down_ok=crop_out(pixel('pass',1,0))
up_ok=crop_out(pixel('pass',-1,0))
down2_ok=crop_out(pixel('pass',2,0))

def gap_side(dy):
    # A known opening in the keel outranks fog. Fog outranks known keel.
    right_minus_left=sum((pixel('pass',dy,d)-pixel('pass',dy,-d))*(1/(1+.27*d))
                         for d in range(1,13))
    return ramp(crop_out,right_minus_left+.0003,.001)
gap_right_down=gap_side(1)
gap_right_early=gap_side(2)
gap_right_up=gap_side(-1)

# Prefer side steps into a shaft when they save several virgin digs.
tunnel=[]
for dx in (-1,1):
    saving=pixel('column',2,dx)-pixel('column',2,0)
    tunnel.append(crop_out(saving-.8))
diagonal_risk=[crop_out(pixel('risk',1,dx)) for dx in (-1,1)]
up_diagonal=[crop_out(pixel('risk',-1,dx)) for dx in (-1,1)]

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
topup_cell=flag(idx(117)*1100-fuel,-2,2)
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
remaining=160*(1-kit0)+110*(2-cell0-second_cell0)+210*(1-s0(idx(53)))
treasury=balance-3000-remaining
launch_cash=atleast(s2,treasury,0,.5)
funded=atleast(s2,treasury+sale+s0(hp*2)-200-85,0,5)
close_cash=atleast(s2,treasury,-325,5)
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
kit_hist=s0(idx(53))+kit0
deep_ready=atleast(s2,(recall0+used0)*3+s0(idx(53)),4,1)
# A used recall stays recorded even after a repair kit has been spent.
deep_later=carry(used0)
early=1-deep_ready
above_lode=flag(-idx(1)*119,-38,.5)
in_upper=flag(idx(1)*119,39,.5)-flag(idx(1)*119,57,.5)
in_lower=flag(idx(1)*119,58,.5)
in_keel=flag(idx(1)*119,57,.5)-in_lower
shaft=flag(-idx(1)*119,-45,.5)
surface=flag(-idx(1)*119,0,.5)
chasm=flag(idx(1)*119,30,.5)
above_keel=flag(-idx(1)*119,-30,.5)
nonempty_till=flag(credits,100)
kit3=flag(idx(59)*3,3,.5)
solvent_hp=flag(credits+5*mass,110,5)
auger=direct(53)
recall=direct(61)
danger_fuel=flag(-fuel,-22,2)
cheap_load=flag(idx(22)+idx(23)+idx(24),.045,.02)
lode_entry=flag(idx(1)*119,19,.5)-flag(idx(1)*119,46,.5)
recall_cash=flag(credits,245,1)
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
priority(18,176,fuel_gap)
priority(8,165,hold0)
priority(8,160,hold1,hold_funds)
# The first recall is part of the lode expedition. Save it until the auger
# is equipped. The opening purchases keep enough credits for base services.
priority(13,159,big_hold)
priority(15,155,auger,1-kit,kit_funds,1-launch_cash)
priority(17,154,auger,1-go,1-launch_cash,recall_cash)
priority(6,151,auger,tank0,enough_tank_cash,deep_later,1-close_cash)
priority(14,150,auger,1-cell,enough_cell_cash,deep_later,1-close_cash)
# Bank the complete expedition price before buying the shield line. This
# keeps working capital available for repairs and refuelling between sales.
priority(9,162,launch_cash,1-go)
priority(15,159,go,1-kit)
priority(14,158,go,1-cell2)
priority(15,157,go,1-kit2)
priority(14,156,go,cell2)
priority(7,154,go,hull0,hull_funds)
priority(15,152,go,1-kit3)
priority(6,151,go,tank0,enough_tank_cash)
priority(21,2000,need_kit)
priority(20,2000,need_cell,go)
priority(20,2000,need_cell,1-recall)
priority(20,2000,1-go,topup_cell,room_cell,1-recall)
for reason in [crowded,fuel_home]:
    priority(31,141,1-go,1-base,reason,1-recall)
priority(31,141,1-go,1-base,crowded,recall,1-chasm)
priority(31,141,1-go,1-base,fuel_home,recall,1-chasm)
priority(31,144,1-go,1-base,hurt,1-kit,solvent_hp)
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
    boost(a,tr(risk[a]),-5.7)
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
    boost(a,tr(tunnel[j]-(go+early+1-shaft)*10),5.1)
    boost(a,gate(1-go,1-early,shaft,risk[1],1-diagonal_risk[j],1-risk[a]),8.1)
for field,conditions in [(near_ore,(early,above_keel)),(near_lower,(early,1-above_keel)),
                         (near_ore,(1-early,in_upper)),(near_lower,(1-early,in_lower))]:
    for forward in range(4):
        opposite=forward^1
        for side in ((2,3) if forward<2 else (0,1)):
            v=forward if forward<2 else side
            h=side if forward<2 else forward
            diag=(up_diagonal if v==0 else diagonal_risk)[h-2]
            disabled=go+sum(1-c for c in conditions)+1-risk[forward]+risk[side]+diag
            boost(side,tr(field[forward]-field[opposite]-disabled*100),.85)
treasure=gate(chase0,halvine)
fish=gate(fish0,has_fish)
boost(1,tr(go),9.5)
boost(1,treasure,-9.5)
boost(1,fish,-9.5)
boost(1,gate(fish0,has_fish,halvine),9.5)
for j,a in enumerate((2,3)):
    boost(a,tr(tunnel[j]-(1-go+halvine+fish0)*10),5.1)
    # Avoid a flagged dig by stepping toward a safe column with a safe entry.
    boost(a,gate(go,risk[1],1-diagonal_risk[j],1-risk[a]),5.2)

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
