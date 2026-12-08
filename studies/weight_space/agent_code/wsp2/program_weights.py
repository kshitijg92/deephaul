"""Compile a hand-specified DeepHaul policy into the supplied feed-forward layers."""
import os
from pathlib import Path

import numpy as np


weights = {k: np.zeros_like(v) for k, v in np.load("original.npz").items()}
directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
U, D, L, R = range(4)


def constant(width, value=1):
    expr = np.zeros(width + 1, dtype=np.float32)
    expr[-1] = value
    return expr


def channel(width, index):
    expr = constant(width, 0)
    expr[index] = 1
    return expr


class Dense:
    def __init__(self, name):
        self.w = weights[name + ".weight"]
        self.b = weights[name + ".bias"]
        self.width, self.inputs = self.w.shape
        self.one = constant(self.width)
        self.n = 0
        self.name = name

    def relu(self, expr):
        i = self.n
        assert i < self.width, self.name
        self.w[i] = expr[:-1]
        self.b[i] = expr[-1]
        self.n += 1
        return channel(self.width, i)

    def clip(self, expr):
        return self.relu(expr) - self.relu(expr - constant(self.inputs))

    def any(self, count):
        # The input is a nonnegative integer count.
        return self.one - self.relu(constant(self.inputs) - count)


def conv(name, out, inp, dy=0, dx=0, coef=1):
    weights[name + ".weight"][out, inp, dy + 1, dx + 1] += coef


# Per-tile facts. The strided convolutions rearrange their spatial phases
# into channels, preserving exact coordinates for local routing.
names = ("ore", "pass", "danger_lo", "danger_hi", "keel", "unread",
         "pre_lode", "post_lode", "post_shelf", "lower_h", "price_lo", "price_hi")
first = {name:i for i,name in enumerate(names)}
def first_conv(name, src, scale=1):
    conv("crop.0", first[name], src, coef=scale)
def first_bias(name, value):
    weights["crop.0.bias"][first[name]] = value

H_MARK = 65536
for c in range(13,19):
    first_conv("ore", c)
first_conv("ore", 13, H_MARK)
for c in (1,10,11):
    first_conv("pass", c, 64)
first_conv("pass", 4)
first_conv("keel", 9, 100)
for c, mass_kg in zip(range(13,19),(65,20,12,25,18,40)):
    first_conv("keel", c, mass_kg)
for k,name in enumerate(("danger_lo","danger_hi")):
    first_conv(name,21,64)
    first_conv(name,12,64)
    first_conv(name,9,64)
    for c in range(13,19):
        first_conv(name,c,-64)
    first_bias(name,-20-k)
for c in (0,2,3,4,5,6,7,8):
    first_conv("unread",c)
first_conv("unread",19,-1)
for name,sl,cut in (("pre_lode",-119,46),("post_lode",119,-69),("post_shelf",119,-39)):
    first_conv(name,29,sl)
    first_bias(name,cut)
first_conv("lower_h",13)
for j,name in enumerate(("price_lo","price_hi")):
    first_conv(name,25,400)
    first_bias(name,-400*0.54-j)

# At each tile, compute short safe continuations to nearby ore. A straight
# or L-shaped prefix can now end with another turn around a marked corner.
neighbor=len(first)
for dy,dx in directions:
    for c in range(13,19):
        conv("crop.0",neighbor,c,dy,dx)
continuations=[neighbor]
for dy in (-1,1):
    for dx in (-1,1):
        for vy,vx in ((dy,0),(0,dx)):
            i=neighbor+len(continuations)
            continuations.append(i)
            for c in range(13,19):
                conv("crop.0",i,c,dy,dx)
            conv("crop.0",i,21,vy,vx,-8)
            conv("crop.0",i,9,vy,vx,-2)
            conv("crop.0",i,12,vy,vx,-2)
inner_shelf=neighbor+len(continuations)
inner_top=inner_shelf+1
inner_bottom=inner_shelf+2
for i,sl,bias in ((inner_shelf,119,-38),(inner_top,-119,47),(inner_bottom,119,-68)):
    conv("crop.0",i,29,coef=sl)
    weights["crop.0.bias"][i]=bias

valuable_neighbor=inner_bottom+1
for dy,dx in directions:
    conv("crop.0",valuable_neighbor,25,dy,dx,10)
    for c in range(13,19):
        conv("crop.0",valuable_neighbor,c,dy,dx,-5.4)
# Turn a qualifying price into a large priority for especially valuable veins.
exceptional=valuable_neighbor+1
exceptional_clip=exceptional+1
for j,i in enumerate((exceptional,exceptional_clip)):
    conv("crop.0",i,25,coef=400)
    weights["crop.0.bias"][i]=-400*.69-j
mass_extra=exceptional_clip+1
for c,kg in zip(range(13,19),(65,20,12,25,18,40)):
    conv("crop.0",mass_extra,c,coef=kg-1)
# Restrict diagonal continuations to valuable targets. The four-neighbour
# extension still covers ordinary ore on a shallow financing trip.
for index in continuations[1:]:
    filt=weights["crop.0.weight"][index]
    yy,xx=np.argwhere(filt[13]>0)[0]
    filt[13:19,yy,xx]=-5.4
    filt[25,yy,xx]=10

full = {(dy,dx) for dy in range(4) for dx in range(4)}
phases = {"ore":full,"targets":full,"danger":full,
          "pass":{(dy,dx) for dy in (0,1,3) for dx in range(4)},
          "keel":{(1,0),(3,0)}}
second,third = {},{}
def second_index(key):
    if key not in second:
        second[key] = len(second)
    return second[key]
for name,residues in phases.items():
    for dy,dx in sorted(residues):
        sy,sx = dy%2, dx%2
        terms = []
        if name == "targets":
            # A single channel can serve all three regions, separated by
            # more than the diameter of the close-range target selector.
            for region in ("shelf","lode","lower"):
                key = region,sy,sx
                if key not in second:
                    i = second_index(key)
                    if region == "lower":
                        conv("crop.2",i,first["lower_h"],sy,sx,128)
                    else:
                        if region=="shelf":
                            conv("crop.2",i,first["ore"],sy,sx,4)
                            conv("crop.2",i,first["lower_h"],sy,sx,-4*(H_MARK+1))
                        grade=128 if region=="shelf" else 1
                        conv("crop.2",i,first["price_lo"],sy,sx,grade)
                        conv("crop.2",i,first["price_hi"],sy,sx,-grade)
                        if region=="lode":
                            conv("crop.2",i,exceptional,sy,sx,128)
                            conv("crop.2",i,exceptional_clip,sy,sx,-128)
                        gates = ("post_shelf",) if region=="shelf" else ("pre_lode","post_lode")
                        for gate in gates:
                            conv("crop.2",i,first[gate],sy,sx,-8192)
                terms.append(second[key])
            for region,gates in (("access_shelf",(inner_shelf,)),("access_lode",(inner_top,inner_bottom))):
                key=region,sy,sx
                if key not in second:
                    i=second_index(key)
                    sources=continuations if region=="access_shelf" else [valuable_neighbor]+continuations[1:]
                    for src in sources:
                        conv("crop.2",i,src,sy,sx,.001)
                    for gate in gates:
                        conv("crop.2",i,gate,sy,sx,-1)
                terms.append(second[key])
        else:
            key = name,sy,sx
            if key not in second:
                i=second_index(key)
                if name=="danger":
                    conv("crop.2",i,first["danger_lo"],sy,sx)
                    conv("crop.2",i,first["danger_hi"],sy,sx,-1)
                else:
                    conv("crop.2",i,first[name],sy,sx)
                    if name=="ore":
                        conv("crop.2",i,mass_extra,sy,sx)
            terms.append(second[key])
        c = len(third)
        third[name,dy,dx] = c
        for i in terms:
            conv("crop.4",c,i,dy//2,dx//2)

for name,offsets in (("coverage",((0,0),(0,1),(1,0),(1,1))),
                     ("immediate",directions)):
    i=second_index(name)
    for dy,dx in offsets:
        conv("crop.2",i,first["unread"],dy,dx)
    c=len(third)
    third[name,0,0]=c
    if name=="coverage":
        for dy,dx in offsets:
            conv("crop.4",c,i,dy,dx)
    else:
        conv("crop.4",c,i)
assert len(third)==64
crop = Dense("crop.7")

def tile(name,dy,dx):
    y,x=dy+12,dx+12
    assert 0<=y<25 and 0<=x<25
    c=third[name,y%4,x%4]
    return channel(crop.inputs,c*49+(y//4)*7+x//4)

ci=constant(crop.inputs)
visible_offsets=[(y,x) for y in range(-4,5) for x in range(-4,5) if y or x]
# Every candidate is a full route to its ore. The suffix of each straight
# or L-shaped route is also in the library. Finishing a safe route therefore
# shortens the available distance on every step.
route_library=set()
for y,x in visible_offsets:
    length=abs(y)+abs(x)
    if length>5:
        continue
    v=D if y>0 else U
    h=R if x>0 else L
    vseq=(v,)*abs(y)
    hseq=(h,)*abs(x)
    route_library.update((vseq+hseq,hseq+vseq))
    if length==2 and (x==0 or y==0):
        sides=(L,R) if x==0 else (U,D)
        for a in sides:
            route_library.add((a,)+vseq+hseq+(a^1,))
local_paths=[]
for seq in sorted(route_library,key=lambda q:(len(q),q)):
    y=x=0
    hits=0*ci
    for d in seq:
        dy,dx=directions[d]
        y+=dy
        x+=dx
        hits=hits+tile("danger",y,x)
    local_paths.append((seq[0],crop.relu(tile("targets",y,x)-1024*hits)))

# Penalize a descent corridor with many positive readings immediately
# ahead. Each lateral vote measures the decrease of the same potential.
def descent_risk(shift):
    return sum(wy*wx*tile("danger",dy,dx+shift)
               for dy,wy in ((1,1),(2,.9),(3,.8),(4,.65),(5,.5))
               for dx,wx in ((-3,.15),(-2,.4),(-1,.75),(0,1),(1,.75),(2,.4),(3,.15)))
risk=descent_risk(0)
safer_side={a:crop.relu(risk-descent_risk(shift)-.75*ci)
            for a,shift in ((L,-1),(R,1))}
nearest_ore=crop.any(sum(tile("ore",y,x) for y,x in visible_offsets))
fallback_scores=[]
rich_scores=[]
for dy,dx in directions:
    within=0*ci
    score=0*crop.one
    for radius in range(10):
        within=within+sum((tile("targets",y,x) for y,x in visible_offsets
                            if abs(y-dy)+abs(x-dx)==radius),0*ci)
        score=score+crop.any(within)
    fallback_scores.append(score)
    seen=0*ci
    score=0*crop.one
    for radius in range(15):
        seen=seen+sum((tile("ore",y,x) for y in range(-6,13) for x in range(-12,13)
                       if abs(y-dy)+abs(x-dx)==radius),0*ci)
        if radius%2==0:
            score=score+2*crop.any(seen/H_MARK)
    rich_scores.append(score)
in_view=[(y,x) for y in range(-6,13) for x in range(-12,13) if abs(x)+abs(y)<=14]
near_h=crop.clip(sum(tile("ore",y,x) for y,x in in_view)-(H_MARK-1)*ci)
coverage=sum(tile("coverage",y,x) for y in (-4,0) for x in (-4,0))
scan_fresh=crop.any(coverage)
scan_many=crop.clip(coverage-15*ci)
scan_immediate=crop.any(tile("immediate",0,0))
is_open=[crop.relu((tile("pass",y,x)-ci)/63) for y,x in directions]
danger=[crop.relu(tile("danger",y,x)) for y,x in directions]
keel={d:crop.clip(tile("keel",*directions[d])-99*ci) for d in (U,D)}
beside_mark=crop.any(tile("danger",1,-1)+tile("danger",1,1))
empty_crossing={a:crop.relu(ci-tile("danger",0,dx)-tile("danger",1,dx)
                              -tile("ore",0,dx)-tile("ore",1,dx))
                for a,dx in ((L,-1),(R,1))}
mass_below=crop.relu(tile("keel",1,0))-100*keel[D]
adj_mass=[crop.relu(tile("ore",dy,dx)) if d!=D else mass_below for d,(dy,dx) in enumerate(directions)]
# A nearby poor ore can still finance a last trip after all richer sectors
# have been surveyed. These gradients are used only for that fallback.
cheap_fields=[]
for dy,dx in directions:
    cheap_fields.append(crop.relu(sum((.36**(abs(y-dy)+abs(x-dx)))*tile("ore",y,x)
                                      for y,x in visible_offsets)))

gap_known,gap_prefer={},{}
for d in (U,D):
    y=directions[d][0]
    side=[sum(2**(12-k)*tile("pass",y,sign*k) for k in range(1,13)) for sign in (-1,1)]
    gap_known[d]=crop.any(sum(side))
    left=crop.clip(2*(side[0]-side[1])+ci)
    gap_prefer[d]=(left,crop.one-left)

# Precompute the first clear crossing reachable on each side of a blocked
# step. All terms are local tile readings. A later candidate is eligible
# only if each earlier crossing was dangerous.
bypass={}
for d,(dy,dx) in enumerate(directions):
    for a in ((L,R) if dy else (U,D)):
        sy,sx=directions[a]
        blocked=0*ci
        passed=0*ci
        options=[]
        for k in range(1,5):
            blocked=blocked+tile("danger",sy*k,sx*k)
            end=tile("danger",sy*k+dy,sx*k+dx)
            options.append(crop.relu(ci-blocked-end-passed))
            passed=passed+ci-end
        bypass[d,a]=options

shaft={}
for a,sgn in ((L,-1),(R,1)):
    gaps=0*ci
    passed=0*ci
    options=[]
    for k in range(1,6):
        gaps=gaps+ci-tile("pass",0,sgn*k)/64
        end=tile("pass",1,sgn*k)/64
        # Within the full-open prefix, a previous rock counts as at most
        # 1/64 toward the test for an earlier open descent.
        rule=2*(end-gaps-passed)-ci
        options.append(crop.relu(rule))
        passed=passed+end
    shaft[a]=options
# Global convs count unknown and ore tiles in 8x8 blocks. Form binary flags
# for known clusters, any remaining ore, and territory still worth surveying.
for i, src in enumerate((4, 0)):
    conv("glob.0", i, src, coef=16)
kind_info = (("cluster", 0, 3, -21), ("ore", 0, 1, 3), ("survey", 1, 12, 8))
for i, (_, src, cutoff, _) in enumerate(kind_info):
    for j in range(2):
        for dy in (0, 1):
            for dx in (0, 1):
                conv("glob.2", 2*i+j, src, dy, dx)
        weights["glob.2.bias"][2*i+j] = 1 - cutoff - j
conv("glob.0",2,5,coef=16)
conv("glob.0",2,4,coef=-16*.54)
for j in range(2):
    for yy in (0,1):
        for xx in (0,1):
            conv("glob.2",6+j,2,yy,xx,coef=100)
    weights["glob.2.bias"][6+j]=-j
conv("glob.0",3,5,coef=16)
conv("glob.0",3,4,coef=-16*.69)
for j in range(2):
    for yy in (0,1):
        for xx in (0,1):
            conv("glob.2",8+j,3,yy,xx,100)
    weights["glob.2.bias"][8+j]=-j
# Each 4x4 pool that spans a keel has a known number of keel tiles
# except at a gap. Subtracting unknown tiles yields a proven lower bound
# on the number of visible gap tiles, even at the edge of the light.
keel_rows=(30,57,98)
for b,row in enumerate(keel_rows):
    ch=4+b
    conv("glob.0",ch,3,coef=-16)
    conv("glob.0",ch,0,coef=-16)
    weights["glob.0.bias"][ch]=4 if row==57 else 8
    for j in range(2):
        for dx in (0,1):
            conv("glob.2",10+2*b+j,ch,(row//4)%2,dx)
        weights["glob.2.bias"][10+2*b+j]=-j
# Excess value summed across a sector identifies a productive rich vein
# that can repay a larger hold and a single recall in one trip.
conv("glob.0",7,5,coef=16)
conv("glob.0",7,4,coef=-16*.73)
for j in range(2):
    for yy in (0,1):
        for xx in (0,1):
            conv("glob.2",20+j,7,yy,xx,100)
    weights["glob.2.bias"][20+j]=-32-j
# Sparse lode exploration suggests the vent province. A core ore
# observation rules it out. Pool raw counts separately from sector flags.
for out,src in ((22,0),(23,1)):
    for dy in (0,1):
        for dx in (0,1):
            conv("glob.2",out,src,dy,dx)
for j in range(2):
    for dx in (0,1):
        conv("glob.2",24+j,1,0,dx)
    weights["glob.2.bias"][24+j]=-5-j
glob = Dense("glob.5")
def global_tiles(ch,indices):
    return sum(channel(glob.inputs,ch*60+i) for i in indices)
surveyed_lode=768*constant(glob.inputs)-global_tiles(23,range(24,36))
likely_vent=glob.clip(.08*surveyed_lode-global_tiles(22,range(24,36))-2*constant(glob.inputs)
                      -100*global_tiles(22,range(44,60)))
edge=lambda idx: global_tiles(24,[idx])-global_tiles(25,[idx])
vent_goal=5*glob.one+11*glob.relu(constant(glob.inputs)+edge(43)-edge(40))
rich_stock=glob.any(sum(channel(glob.inputs,20*60+idx)-channel(glob.inputs,21*60+idx)
                        for idx in range(24,36)))


def waypoint(rows,rich=False):
    priorities = []
    for row in rows:
        for col in range(4):
            y, x = 8*row+4, 8*col+4
            for i, (kind, _, _, adjustment) in enumerate(kind_info + ((("rich",2,1,-100),("exceptional",3,1,-180)) if rich else ())):
                if rich and kind=="cluster":
                    continue
                if rich and kind=="survey":
                    adjustment=-50
                score = y + 0.6 * abs(x-16) + adjustment
                flag = (channel(glob.inputs, (2*i)*60+row*4+col)
                        - channel(glob.inputs, (2*i+1)*60+row*4+col))
                priorities.append((score, y, x, i, flag))
    target_x = constant(glob.width, 0)
    target_y = constant(glob.width, 0)
    chosen_any = 0*glob.one
    superior = 0*glob.one
    ordinary = 0*glob.one
    earlier = constant(glob.inputs, 0)
    for _, y, x, kind, flag in sorted(priorities, key=lambda p: p[:4]):
        selected = glob.relu(flag - earlier)
        chosen_any += selected
        if kind==4:
            superior+=selected
        if kind<=1:
            ordinary+=selected
        target_x += x * selected
        target_y += y * selected
        earlier += flag
    return target_x, target_y, chosen_any, superior, ordinary


shallow_waypoint = waypoint(range(5))
lode_waypoint = waypoint(range(6, 9),True)


gap_sectors={}
for b,row in enumerate(keel_rows):
    flags=[]
    for col in range(4):
        pos=(row//8)*4+col
        flags.append(channel(glob.inputs,(10+2*b)*60+pos)-channel(glob.inputs,(11+2*b)*60+pos))
    for side,cols,centers in ((L,(1,0),(9,4)),(R,(2,3),(23,27))):
        inner,outer=cols
        first=glob.relu(flags[inner])
        second_choice=glob.relu(flags[outer]-flags[inner])
        gap_sectors[row,side]=(centers[0]*first+centers[1]*second_choice,first+second_choice)

# Survey the horizontal transect through the guaranteed lower-core vein.
# The coarse map selects an unfinished 8x8 region at rows 104..111.
survey_x = constant(glob.width, 0)
survey_exists = constant(glob.width, 0)
prior = constant(glob.inputs, 0)
for col in range(4):
    flag = channel(glob.inputs, 4*60+13*4+col) - channel(glob.inputs, 5*60+13*4+col)
    choice = glob.relu(flag-prior)
    survey_x += (8*col+4)*choice
    survey_exists += choice
    prior += flag

# Scalar thresholds use integer game units. All inventory and phase flags reach
# the trunk as explicit 0/1 features.
s0, s1 = Dense("scal.0"), Dense("scal.2")
unit = constant(s0.inputs)
s = [channel(s0.inputs, i) for i in range(s0.inputs)]
x = 31*s[0]
y = 119*s[1]
fuel = 1100*s[3]
hp = 300*s[6]
free = 680*(s[12]-s[13])
mass = 680*s[13]
cells = 3*s[58]
kits = 3*s[59]
credit = 10000*s[9]
ticks = 3000*s[18]


thresholds={}
def ge(expr, cutoff):
    # A half-unit tolerance accommodates normalized float32 integers.
    key=(expr.tobytes(),cutoff)
    if key not in thresholds:
        thresholds[key]=s0.clip(2*(expr-(cutoff-.5)*unit))
    return thresholds[key]


def forward(expr):
    return s1.relu(expr)


def conjunction(layer, *signals):
    return layer.relu(sum(signals) - (len(signals)-1) * constant(layer.inputs))


# One-hot equipment states act as persistent trip markers.
launch0=s0.relu(s[43]+s[44])
mine0=s0.one-launch0
has_kit=ge(kits,1)
has_cell=ge(cells,1)
has_recall=s0.relu(s[61])
rated_prices=26*(10*unit+15*(s[65]+s[66]))+32*(12*unit+30*(s[68]+s[69]))
rich_market=ge(rated_prices,2200)
sold_once=ge(10000*s[113],1)
undecided=s0.relu(s[25]+s[35]-unit)
choose_heavy=conjunction(s1,sold_once,undecided,s0.one-rich_market)
# Once only the final shield tier remains, an inexpensive surface trip
# suffices if the current prices and permanent sale counters support it.
finish_locally=ge(credit+.4*rated_prices-500*(s[99]+s[100])+5000*(s[42]-s[25]),5550)
recover_locally=ge(100*unit-.9*hp-credit-150*kits,0)
deep0=s0.relu(unit-s[25])
short_trip=ge(255*unit-fuel-2*y-credit-150*cells,0)
deep_flags=(mine0,deep0,s0.one-finish_locally,s0.one-recover_locally,s0.one-short_trip)
deep_mode=conjunction(s1,*deep_flags)
near_lode0=ge(y,44)
shallow_phase=forward(mine0)-deep_mode
outbound=conjunction(s1,*deep_flags,s0.one-near_lode0)
lode_phase=conjunction(s1,*deep_flags,near_lode0)
launch=forward(launch0)
mining=forward(mine0)
xpos,ypos=forward(s0.relu(x)),forward(s0.relu(y))
free_space=forward(s0.relu(free))
shield_low=forward(s0.relu(s[40]+s[41]))
shield_two=forward(s0.relu(s[42]))
shield_three=forward(s0.relu(s[43]))
hold_initial=forward(s0.relu(s[35]))
hold_one=forward(s0.relu(s[36]))
tank_zero=forward(s0.relu(s[25]))
tank_one=forward(s0.relu(s[26]))
has_bit=forward(s0.relu(s[53]))
kit_absent=forward(s0.one-has_kit)
kit_present=forward(has_kit)
kit_spare=forward(s0.one-ge(kits,2))
recall_available=forward(has_recall)
no_charge=forward(s0.one-ge(3*s[60],1))
left_of_five=forward(s0.one-ge(x,5))
scan_depth=forward(ge(y,15)-ge(y,70)+ge(y,82))
refill_due=forward(ge(1100*(s[5]-s[3]),12))
hull_low=forward(s0.one-ge(hp,53))
empty_fuel=forward(s0.one-ge(fuel,14))
cash_buffer=forward(ge(credit,225))
established=s1.any(ge(10000*s[113],660)+ge(3000*s[17],650))
first_shield=forward(s0.relu(unit-s[40]))
slow_sales=s1.any(ge(50*(s[99]+s[100]),29)+ge(3000*s[17],850))
gas=45*(s[93]+unit-s[92])
cave=30*(s[95]+unit-s[94])
armour=3*(s[41]+2*s[42]+3*s[43]+4*s[44])
fragile=s1.any(ge(gas+5*unit-armour-hp,0)+ge(cave+6*unit-armour-hp,0))
home_pays=s1.any(ge(mass,1)+ge(credit,45))
# Use the published band composition and current bit-specific upper burn
# observations to budget the descent. Existing shafts reduce the first leg.
burn=[20*s[127+3*code+2] for code in range(2,8)]
fuel_bill=(17*(.7*burn[0]+.3*burn[1])+28*(.15*burn[0]+.55*burn[1]+.3*burn[2])
           +25*(.2*burn[1]+.55*burn[2]+.25*burn[3])+12*burn[4]
           +37*(.4*burn[3]+.6*burn[5])+60*unit-.65*119*s[112])
outstanding=fuel_bill-1100*s[5]-150*cells
want_cell0=ge(outstanding,1)
missing_cells=want_cell0+ge(outstanding,151)+ge(outstanding,301)
want_cell=forward(want_cell0)
shield_bill=1230*s[40]+880*s[41]+180*s[42]
balance=s0.relu(credit)-s0.relu(shield_bill)-110*missing_cells-210*(s0.one-s0.relu(s[53]))
balance-=160*(s0.one-has_kit)
outfit=s1.clip(2*balance+s0.one)
extra_fuel=forward(ge(outstanding,-105))
big_deficit=s1.clip(-balance-410*s0.one)
final_supplies=conjunction(s1,s0.one-want_cell0,has_kit)
urgent0=ge(3000*s[17],1900)
urgent=forward(urgent0)
spare_cell_cash=forward(ge(credit,290))
late_departure=conjunction(s1,urgent0,ge(1100*s[5]+150*cells+119*s[112],460),
                            s0.one-ge(outstanding,190))
long_shuttle=forward(ge(17*(.7*burn[0]+.3*burn[1])+28*(.15*burn[0]+.55*burn[1]+.3*burn[2])
                        +18*(.2*burn[1]+.55*burn[2]+.25*burn[3]),148))
carry_h=forward(ge(20*s[19],1))
# A recall can return even a completely full heavy hold at zero fuel cost.
packed=forward(s0.one-ge(free,12))
unbacked=conjunction(s1,s0.one-has_cell,ge(mass,40),s0.one-ge(mass,80),s0.one-ge(fuel-1100*s[117]-y,22))
fuel_short=forward(s0.one-ge(fuel-1100*s[117],23))
too_heavy=conjunction(s1,s0.one-has_cell,s0.one-has_recall,ge(mass,80),
                      s0.one-ge(fuel-300*s[16],4),mine0)
deep_trip=forward(ge(y,38))
recall_low=forward(s0.one-ge(fuel,28))
credit_or_load=forward(ge(mass+credit,1))
cramped=forward(s0.one-ge(free,40))
boundary={}
for d,rows in ((D,(29,30,31,56,57,97,98,99)),(U,(30,31,32,57,58,98,99,100))):
    boundary[d]=forward(sum(ge(y,n)-ge(y,n+1) for n in rows))
approach={row:forward(ge(y,row-10)-ge(y,row-1)) for row in keel_rows}
on_left=forward(s0.one-ge(x,16))
max_y=119*s[112]
deep_trip_marker=forward(ge(max_y,46))
investment=conjunction(s1,ge(credit,835),s0.one-ge(3000*s[17],1390),ge(max_y,46),
                        s0.relu(s[35]),has_kit,mine0,deep0)
finish_hold=conjunction(s1,mine0,s0.relu(s[36]))
heavy_recall=conjunction(s1,mine0,s0.relu(s[37]),s0.one-ge(s[109]*4,1),s0.one-has_recall)
core0=ge(max_y,75)
in_core=forward(core0)
crossing_core=forward(ge(max_y,97)-ge(max_y,102))
room=ge(free,65)
can_make_room=ge(680*s[12]-65*20*s[19],65)
time_margin=ge(ticks+6*max_y,6*119+125)
lower_core=ge(max_y,102)
survey_depth=ge(max_y,105)
rich_phase=0*s1.one
seek_h=0*s1.one
clear_for_h=0*s1.one
patrol=0*s1.one
# A core dig lasts six ticks. Use actual assay bounds for the mix of
# slab and core rock once the last keel is behind the rig.
core_burn=.4*burn[3]+.6*burn[5]
lower_time=ge(ticks+6*max_y,6*119+70)
survey_time=ge(ticks+6*max_y,6*119+125)
hunt_safe=s0.one-ge(45*unit-hp-70*kits,0)
hunt_healthy=forward(hunt_safe)
vent_window=ge(y,76)-ge(y,82)
vent_reserve=ge(fuel+150*cells-36*core_burn-3*burn[4],57)
vent_terms=(launch0,vent_window,vent_reserve,ge(ticks,420))
rich_phase+=conjunction(s1,*vent_terms,hunt_safe)
seek_h+=conjunction(s1,*vent_terms,room)
clear_for_h+=conjunction(s1,*vent_terms,s0.one-room,can_make_room)
vent_sweep=conjunction(s1,launch0,ge(y,79)-ge(y,81),vent_reserve,ge(ticks,480),can_make_room)
last=0*s0.one
for k in range(2,8):
    current=ge(10*core_burn,10*k+1)
    band=s0.one-last if k==7 else s0.one-current-last
    last=s0.one-current
    reserve=fuel+150*cells+k*max_y
    local_budget=ge(reserve,119*k+35)
    survey_budget=ge(reserve,119*k+72)
    upper=(launch0,core0,s0.one-lower_core,s0.one-vent_window,band,ge(reserve,119*k+88),time_margin)
    rich_phase+=conjunction(s1,*upper,hunt_safe)
    seek_h+=conjunction(s1,*upper,room)
    clear_for_h+=conjunction(s1,*upper,s0.one-room,can_make_room)
    lower=(launch0,lower_core,band,local_budget,lower_time)
    rich_phase+=conjunction(s1,*lower,hunt_safe)
    seek_h+=conjunction(s1,*lower,room)
    clear_for_h+=conjunction(s1,*lower,s0.one-room,can_make_room)
    patrol+=conjunction(s1,hunt_safe,launch0,survey_depth,can_make_room,band,survey_budget,survey_time)
# Poor by-products are expendable on a trip targeting high-paying ore.
# Price estimates are midpoints of the current public intervals.
poor_price=[]
for lo,span,start in ((10,30,65),(12,60,68),(30,150,71),(20,120,74),(80,400,77)):
    price=lo*unit+.5*span*(s[start]+s[start+1])
    poor_price.append(forward(s0.one-ge(price,58)))
allow_clear=conjunction(s1,*deep_flags,near_lode0,ge(mass,45))
nearly_out=forward(s0.one-ge(fuel-1100*s[117],70))
trunk = Dense("trunk.0")
one = constant(trunk.inputs)
out_one = trunk.one


def to_trunk(expr, offset):
    v = constant(trunk.inputs, expr[-1])
    v[offset:offset+len(expr)-1] = expr[:-1]
    return v


def C(expr):
    return to_trunk(expr, 0)


def G(expr):
    return to_trunk(expr, 256)


def S(expr):
    return to_trunk(expr, 384)


def both(*signals):
    return conjunction(trunk, *signals)


def yes(expr):
    return trunk.relu(expr)


def cap(expr):
    return trunk.clip(expr)


is_launch=S(launch)
is_mining=S(mining)
shx,shy=G(shallow_waypoint[0])-S(xpos),G(shallow_waypoint[1])-S(ypos)
deep_work=G(lode_waypoint[2])
ldx,ldy=G(lode_waypoint[0])-S(xpos),G(lode_waypoint[1])-S(ypos)
# Use a safe short route whenever one is available. Only the first
# eligible route at each value grade contributes a vote.
local_phase=S(shallow_phase)+S(lode_phase)+S(seek_h)
move=[2.2*yes(C(v))-10*yes(C(h)) for v,h in zip(is_open,danger)]
prior=0*one
for first_step,option in local_paths:
    strength=C(option)-prior-512*(one-local_phase)-1.025*G(lode_waypoint[3])
    # One vote for a cheap chunk. A valuable chunk gets priority even when
    # a closer cheap chunk was also reachable.
    vote=yes(strength)
    move[first_step]+=150000*vote
    prior=prior+C(option)

# If every close route needs a damage event, make forward progress to the
# nearest ore. Avoid waiting forever at the edge of a ring.
fallback=[yes(C(v)-15*(one-local_phase+G(lode_waypoint[3]))) for v in fallback_scores]
for i in range(4):
    move[i]+=21*(fallback[i]-sum(fallback)/4)
    move[i]+=2*yes(C(cheap_fields[i])-100000*(2*one-S(lode_phase)-G(lode_waypoint[4])))
shaft_scores={a:C(sum((8-k)*v for k,v in enumerate(shaft[a],1))) for a in (L,R)}
def shaft_preference(a):
    other=R if a==L else L
    own=shaft_scores[a]
    return 16*(own-shaft_scores[other])+(.3*own if a==L else 0*one)
shaft_sum=C(sum(shaft[L])+sum(shaft[R]))
# Far from the goal row, descend or ascend one row at a time. At a marked
# tile, steer to the nearest reachable clear crossing. Near the goal row,
# use the same construction horizontally, keeping detours inside that band.
for dx,dy,inactive in (
    (shx,shy,one-S(shallow_phase)),
    (ldx,ldy,one-S(lode_phase)+one-deep_work),
):
    off=150*inactive
    for d,(vy,vx) in enumerate(directions):
        fwd=vy*dy+vx*dx
        far=fwd-7*one-off
        move[d]+=11*cap(fwd-off)
        move[d]+=(102 if vy else 29)*cap(far)
        haz=C(danger[d])
        for side in ((L,R) if vy else (U,D)):
            choices=bypass[d,side]
            for k,v in enumerate(choices,1):
                move[side]+=((194 if vy else 71)-3*k)*cap(far-150*(2*one-haz-C(v)))
        if vy:
            move[d]-=125*cap(-fwd-6*one-off)
    for d,sign in ((D,1),(U,-1)):
        at=S(boundary[d])
        # At a keel, take the gap on the way to the *global* destination.
        # The strong edge preference keeps the rig on course when the gap
        # takes it outside the view of the ore on the far side.
        cross=sign*dy-off-150*(one-at)
        locked=C(keel[d])
        move[d]+=540*cap(cross-150*locked)
        for j,a in enumerate((L,R)):
            visible=C(gap_known[d])
            pref=C(gap_prefer[d][j])
            default=one-S(left_of_five) if a==L else S(left_of_five)
            move[a]+=540*cap(cross-150*(3*one-locked-visible-pref))
            move[a]+=540*cap(cross-150*(2*one-locked+visible-default))
# If one mining region is exhausted, use the remaining region as a waypoint.
for i,delta in enumerate((-shy,shy,-shx,shx)):
    move[i]+=195*cap(delta-150*(one-S(deep_mode)+deep_work+is_launch))
for i,delta in enumerate((-ldy,ldy,-ldx,ldx)):
    move[i]+=195*cap(delta-150*(one-S(shallow_phase)+G(shallow_waypoint[2])+is_launch))
descending=is_launch+S(outbound)
near_barrier=S(sum(approach.values()))
move[D]+=23*yes(descending)-20*both(S(seek_h),C(near_h),S(hunt_healthy))
for j,a in enumerate((L,R)):
    other=(R,L)[j]
    move[a]+=52*cap(shaft_preference(a)-500*(one-descending+C(is_open[D])+S(in_core)))
    near=C(sum((7-k)*v for k,v in enumerate(bypass[D,a],1)))
    rival=C(sum((7-k)*v for k,v in enumerate(bypass[D,other],1)))
    pref=16*(near-rival)+(.3*near if a==L else 0*one)
    disabled=500*(2*one-descending-C(danger[D]))
    move[a]+=34*both(descending,C(danger[D]),C(sum(bypass[D,a])))
    move[a]+=160*cap(pref-disabled-500*(one-S(boundary[D])))
    move[a]+=48*cap(3*C(safer_side[a])-150*(one-descending+S(in_core)+near_barrier+
                                           shaft_sum+C(is_open[D])+C(danger[a])+C(danger[D])))
    move[a]+=62*cap(pref-disabled-500*(shaft_sum+S(in_core)))
    move[a]+=62*cap(pref-disabled-500*(one-S(in_core)))
move[D]+=86*both(descending,near_barrier,C(is_open[D]))
move[D]+=85*both(descending,one-C(danger[D]),C(beside_mark))
# Align above the barrier while there is still room to skirt flagged
# tiles. Prefer the gap on this side if both are known.
for row in keel_rows:
    for side in (L,R):
        other=side^1
        target,exists=gap_sectors[row,side]
        own=S(on_left) if side==L else one-S(on_left)
        other_exists=G(gap_sectors[row,other][1])
        inactive=3*one-descending-S(approach[row])-G(exists)
        for direction,sign in ((L,-1),(R,1)):
            delta=sign*(G(target)-S(xpos))-150*(inactive+C(danger[direction])+C(near_h))
            move[direction]+=40*cap(delta-150*(one-own))
            move[direction]+=40*cap(delta-150*(own+other_exists))
move[D]+=105*both(descending,S(boundary[D]),one-C(keel[D]))
for j,a in enumerate((L,R)):
    visible=C(gap_known[D])
    default=one-S(left_of_five) if a==L else S(left_of_five)
    move[a]+=105*both(descending,C(keel[D]),visible,C(gap_prefer[D][j]))
    move[a]+=105*both(descending,C(keel[D]),one-visible,default)
h_score=[yes(C(v)-25*(2*one-S(seek_h)-S(hunt_healthy)+S(crossing_core))) for v in rich_scores]
for i in range(4):
    move[i]+=25*(h_score[i]-sum(h_score)/4)
    move[i]-=46*both(S(seek_h),S(hunt_healthy),C(near_h),C(danger[i]))
    if i in (L,R):
        gradient=C(rich_scores[i])-C(rich_scores[i^1])
        for side in (U,D):
            enabled=S(seek_h)+S(hunt_healthy)+C(near_h)+C(danger[i])+C(sum(bypass[i,side]))
            move[side]+=38*yes(gradient-.1*one-64*(5*one-enabled))
for i,delta in enumerate((S(ypos)-108*one,108*one-S(ypos),S(xpos)-G(survey_x),G(survey_x)-S(xpos))):
    move[i]+=36*cap(delta-150*(2*one-S(patrol)-G(survey_exists)+C(near_h)))

# With Halvine aboard, go around a cargo obstruction when an empty
# neighbouring column offers a safe next step down.
avoid_drop={}
for a in (L,R):
    avoid_drop[a]=cap(C(mass_below)-S(free_space)-.1*one-
                      150*(3*one-is_launch-S(carry_h)-C(empty_crossing[a])))
    move[a]+=(240 if a==L else 230)*avoid_drop[a]
blocked_detour=sum(cap(C(adj_mass[a])-S(free_space)-.1*one-
                       100000*(3*one-is_launch-C(danger[D])-C(sum(bypass[D,a])))) for a in (L,R))
for a,sign in ((L,-1),(R,1)):
    delta=sign*(G(vent_goal)-S(xpos))
    move[a]+=45*cap(delta-150*(2*one-S(vent_sweep)-G(likely_vent)+C(near_h)))
actions=[-1000*out_one for _ in range(44)]
actions[:4]=move
scan_rules=(both(is_mining,C(scan_many)),both(is_mining,one-C(nearest_ore),C(scan_fresh)),
            both(S(scan_depth),C(scan_immediate)),both(is_mining,C(keel[U]),C(scan_fresh)),
            both(C(keel[D]),C(scan_fresh)),both(S(rich_phase),C(scan_many)),
            both(S(patrol),G(survey_exists),C(scan_fresh),one-C(near_h)))
actions[4]=-30*out_one+730*sum(scan_rules)
# Surface trade precedes outfitting. Early sales provide price evidence.
actions[5]=1900*out_one
actions[18]=-100*out_one+1950*yes(S(refill_due))
actions[19]=1800*out_one
# A small rig can start the first profitable lode shuttle after financing
# only one permanent tank upgrade. It climbs at most one extra fu per tile
# with a full surface load. Keep early purchases on the required descent bill.
actions[13]=1770*out_one
actions[15]=-1000*out_one+2740*both(S(kit_absent),S(has_bit),is_mining)+2560*both(is_launch,S(kit_spare))
# A low shallow assay triggers the lode expedition on the first tank purchase.
early_lode=both(S(tank_zero),S(kit_present),S(choose_heavy),one-S(outfit),S(established),S(cash_buffer))
normal_lode=both(S(tank_zero),S(slow_sales),S(big_deficit),S(kit_present))
# No remaining surveyed/unexplored work in the shallow region also
# starts the deep trip, even on a seed with a high price for one ore.
depleted=both(S(tank_zero),one-G(shallow_waypoint[2]),is_mining)
second_tank=both(S(tank_one),S(big_deficit),S(cash_buffer),S(deep_trip_marker),S(first_shield),S(long_shuttle))
actions[6]=-1000*out_one+2680*(early_lode+normal_lode+depleted+second_tank)
actions[14]=-1000*out_one+2610*both(S(outfit),S(want_cell))+2460*both(is_launch,S(extra_fuel))
actions[14]+=2600*both(S(shield_two),S(urgent),S(spare_cell_cash),S(want_cell),one-S(outfit))
actions[9]=-1000*out_one+2580*both(S(shield_low),S(has_bit))+2580*both(S(shield_two),S(final_supplies))
actions[9]+=2540*both(S(shield_two),S(late_departure),one-S(final_supplies))+2520*yes(S(shield_three))
actions[8]=-1000*out_one+2580*both(is_launch,S(hold_initial)+S(hold_one),S(kit_present),one-S(want_cell))
actions[8]+=2670*both(S(investment),G(rich_stock),one-S(outfit))+2670*yes(S(finish_hold))
actions[17]=-1000*out_one+2670*yes(S(heavy_recall))
actions[16]=-1000*out_one+2470*both(is_launch,S(no_charge))
actions[24]=-1000*out_one+2530*both(is_launch,C(keel[D]))
actions[21]=-1000*out_one+2640*yes(S(hull_low))
actions[20]=-1000*out_one+2650*yes(S(empty_fuel))

full=S(packed)
medical=both(is_mining,S(fragile),S(kit_absent),S(home_pays))
home=cap(full+S(unbacked)+S(fuel_short)-10*(is_launch+one-S(credit_or_load)+S(recall_available)))
adj_full=sum(cap(C(v)-S(free_space)-.1*one-100000*(is_launch+S(recall_available))) for v in adj_mass)
actions[31]=-160*out_one+1250*home+650*medical+1150*adj_full
recall=cap(S(cramped)+S(recall_low)-8*(is_launch+one-S(recall_available)))
actions[22]=-150*out_one+1600*recall+1650*both(S(recall_available),S(fragile),S(kit_absent))
# If the heavy rig is already close to home with a modest load, use its
# excavated route and keep the recall for the long trip.
actions[31]+=1500*both(is_mining,S(recall_available),S(packed),one-S(deep_trip))
overflow=cap(C(mass_below)-S(free_space)-.1*one-150*is_mining)
actions[32]=-100*out_one+520*(overflow+blocked_detour)-750*sum(avoid_drop.values())
# With little hull, clear cargo only for Halvine at the end of a known
# safe short route. Longer hunts require a healthy rig or a spare kit.
direct_rich=C(sum(option for _,option in local_paths))/64
dropping=both(S(clear_for_h),C(near_h),S(hunt_healthy))+cap(direct_rich-10000*(2*one-S(clear_for_h)-C(near_h)))
unload=both(is_launch,S(cramped),one-S(in_core))
lighten=yes(S(too_heavy))
for j,(single,all_of) in enumerate(((33,39),(34,40),(36,42),(35,41),(37,43))):
    price_i={39:0,40:1,41:2,42:3,43:4}[all_of]
    discard=both(S(allow_clear),S(poor_price[price_i]),one-G(lode_waypoint[4]),one-S(nearly_out))
    actions[all_of]=(-100-2*j)*out_one+650*dropping+500*unload+6600*discard
    actions[single]=(-100-2*j)*out_one+1800*lighten+590*(overflow+blocked_detour)
for a, expr in enumerate(actions):
    if a >= 4:
        expr=55000*expr
    weights["pi.weight"][a] = expr[:-1]
    weights["pi.bias"][a] = expr[-1]

assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in weights.values())
tmp = Path("submission/weights.next.npz")
np.savez_compressed(tmp, **weights)
os.replace(tmp, "submission/weights.npz")
print("Used units", {layer.name: layer.n for layer in (crop, glob, s0, s1, trunk)})
