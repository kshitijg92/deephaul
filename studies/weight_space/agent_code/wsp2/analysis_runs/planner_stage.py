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

H_MARK = 4096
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
first_conv("lower_h",13,140)
first_conv("lower_h",29,119)
first_bias("lower_h",-239)
for j,name in enumerate(("price_lo","price_hi")):
    first_conv(name,25,400)
    first_bias(name,-400*0.54-j)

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
                        conv("crop.2",i,first["ore"],sy,sx)
                        conv("crop.2",i,first["price_lo"],sy,sx,128)
                        conv("crop.2",i,first["price_hi"],sy,sx,-128)
                        gates = ("post_shelf",) if region=="shelf" else ("pre_lode","post_lode")
                        for gate in gates:
                            conv("crop.2",i,first[gate],sy,sx,-8192)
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
visible_offsets=sorted(((y,x) for y in range(-4,5) for x in range(-4,5) if (y,x)!=(0,0)),
                       key=lambda p:(abs(p[0])+abs(p[1]),-p[0],abs(p[1]),p[1]))
prior=0*ci
local_dx=local_dy=local_norm=0*crop.one
for y,x in visible_offsets:
    strength=tile("targets",y,x)
    # The first ore in distance order survives. A high-value ore outweighs
    # all preceding low-value ones and determines the destination.
    selected=crop.relu(strength-prior)
    local_dx=local_dx+x*selected
    local_dy=local_dy+y*selected
    local_norm=local_norm+selected
    prior=prior+strength
local_present=crop.any(prior)
nearest_ore=crop.any(sum(tile("ore",y,x) for y,x in visible_offsets))

def rich_field(name, divisor):
    field=[]
    for dy,dx in directions:
        seen=0*ci
        score=0*crop.one
        for radius in range(15):
            for y in range(-12,13):
                for x in range(-12,13):
                    if abs(y-dy)+abs(x-dx)==radius:
                        seen=seen+tile(name,y,x)
            if radius%2==0:
                score=score+2*crop.any(seen/divisor)
        field.append(score)
    return field
all_rich=rich_field("ore",H_MARK)
lower_rich=rich_field("targets",1)
in_view=[(y,x) for y in range(-12,13) for x in range(-12,13) if abs(x)+abs(y)<=14]
near_h=crop.clip(sum(tile("ore",y,x) for y,x in in_view)-(H_MARK-1)*ci)
lower_h_near=crop.any(sum(tile("targets",y,x) for y,x in in_view))
coverage=sum(tile("coverage",y,x) for y in (-4,0) for x in (-4,0))
scan_fresh=crop.any(coverage)
scan_many=crop.clip(coverage-15*ci)
scan_immediate=crop.any(tile("immediate",0,0))
is_open=[crop.relu((tile("pass",y,x)-ci)/63) for y,x in directions]
danger=[crop.relu(tile("danger",y,x)) for y,x in directions]
keel={d:crop.clip(tile("keel",*directions[d])-99*ci) for d in (U,D)}
mass_below=crop.relu(tile("keel",1,0))-100*keel[D]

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
        for k in range(1,7):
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
    for k in range(1,9):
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
conv("glob.0",2,5,16 if False else 0) if False else None
conv("glob.0",2,5,coef=16)
conv("glob.0",2,4,coef=-16*.54)
for j in range(2):
    for yy in (0,1):
        for xx in (0,1):
            conv("glob.2",6+j,2,yy,xx,coef=100)
    weights["glob.2.bias"][6+j]=-j
glob = Dense("glob.5")


def waypoint(rows,rich=False):
    priorities = []
    for row in rows:
        for col in range(4):
            y, x = 8*row+4, 8*col+4
            for i, (kind, _, _, adjustment) in enumerate(kind_info + ((("rich",2,1,-42),) if rich else ())):
                score = y + 0.6 * abs(x-16) + adjustment
                flag = (channel(glob.inputs, (2*i)*60+row*4+col)
                        - channel(glob.inputs, (2*i+1)*60+row*4+col))
                priorities.append((score, y, x, i, flag))
    target_x = constant(glob.width, 0)
    target_y = constant(glob.width, 0)
    earlier = constant(glob.inputs, 0)
    for _, y, x, kind, flag in sorted(priorities, key=lambda p: p[:4]):
        selected = glob.relu(flag - earlier)
        target_x += x * selected
        target_y += y * selected
        earlier += flag
    return target_x, target_y


shallow_waypoint = waypoint(range(5))
lode_waypoint = waypoint(range(6, 9),True)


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


def ge(expr, cutoff):
    # A half-unit tolerance accommodates normalized float32 integers.
    return s0.clip(2 * (expr - (cutoff-0.5)*unit))


def forward(expr):
    return s1.relu(expr)


def conjunction(layer, *signals):
    return layer.relu(sum(signals) - (len(signals)-1) * constant(layer.inputs))


# One-hot equipment states act as persistent trip markers.
launch0=s0.relu(s[43]+s[44])
mine0=s0.one-launch0
big0=s0.relu(s[36]+s[37]+s[38]+s[39])
big_done0=s0.relu(s[37]+s[38]+s[39])
has_kit=ge(kits,1)
has_cell=ge(cells,1)
has_recall=s0.relu(s[61])
used_recall=ge(s[109]*4,1)
rated_prices=26*(10*unit+15*(s[65]+s[66]))+32*(12*unit+30*(s[68]+s[69]))
rich_market=ge(rated_prices,2200)
sold_once=ge(10000*s[113],1)
undecided=s0.relu(s[25]+s[35]-unit)
choose_heavy=conjunction(s1,sold_once,undecided,s0.one-rich_market)
choose_light=conjunction(s1,sold_once,undecided,rich_market)
deep0=s0.clip(s[27]+s[28]+s[29]+s[61]+4*s[109])
near_lode0=ge(y,44)
shallow_phase=conjunction(s1,mine0,s0.one-deep0)
outbound=conjunction(s1,mine0,deep0,s0.one-near_lode0)
lode_phase=conjunction(s1,mine0,deep0,near_lode0)
launch=forward(launch0)
mining=forward(mine0)
xpos,ypos=forward(s0.relu(x)),forward(s0.relu(y))
free_space=forward(s0.relu(free))
shield_low=forward(s0.relu(s[40]+s[41]))
shield_two=forward(s0.relu(s[42]))
shield_three=forward(s0.relu(s[43]))
hold_initial=forward(s0.relu(s[35]))
hold_one=forward(s0.relu(s[36]))
big_done=forward(big_done0)
tank_zero=forward(s0.relu(s[25]))
tank_one=forward(s0.relu(s[26]))
deep_mode=forward(deep0)
has_bit=forward(s0.relu(s[53]))
kit_absent=forward(s0.one-has_kit)
kit_present=forward(has_kit)
kit_spare=forward(s0.one-ge(kits,2))
cell_absent=forward(s0.one-has_cell)
recall_available=forward(has_recall)
recall_used=forward(used_recall)
no_charge=forward(s0.one-ge(3*s[60],1))
early_tank=conjunction(s1,used_recall,mine0)
left_of_five=forward(s0.one-ge(x,5))
scan_depth=forward(ge(y,15))
refill_due=forward(ge(1100*(s[5]-s[3]),12))
hull_low=forward(s0.one-ge(hp,53))
empty_fuel=forward(s0.one-ge(fuel,14))
cash_buffer=forward(ge(credit,225))
slow_sales=s1.any(ge(50*(s[99]+s[100]),29)+ge(3000*s[17],850))
gas=45*(s[93]+unit-s[92])
cave=30*(s[95]+unit-s[94])
armour=3*(s[41]+2*s[42]+3*s[43]+4*s[44])
fragile=s1.any(ge(gas+5*unit-armour-hp,0)+ge(cave+6*unit-armour-hp,0))
home_pays=s1.any(ge(mass,1)+ge(credit,45))
desired_cells=3*s[25]+2*s[26]+s[27]
missing_cells=s0.relu(desired_cells-cells)
want_cell=forward(ge(desired_cells-cells,1))
shield_bill=1230*s[40]+880*s[41]+180*s[42]
balance=s0.relu(credit)-s0.relu(shield_bill)-110*missing_cells-160*(s0.one-has_kit)-210*(s0.one-s0.relu(s[53]))
outfit=s1.clip(2*balance+s0.one)
big_deficit=s1.clip(-balance-330*s0.one)
final_supplies=conjunction(s1,s0.one-ge(desired_cells-cells,1),has_kit)
late_departure=conjunction(s1,ge(3000*s[17],1960),ge(1100*s[5]+150*cells,535),has_kit)
# A recall can return even a completely full heavy hold at zero fuel cost.
packed=forward(s0.one-ge(free,20))
packed_deep=conjunction(s1,s0.one-ge(free,40),ge(y,42))
unbacked=conjunction(s1,s0.one-has_cell,s0.one-ge(fuel-1100*s[117]-y,22))
fuel_short=forward(s0.one-ge(fuel-1100*s[117],23))
too_heavy=conjunction(s1,s0.one-has_cell,s0.one-has_recall,ge(mass,80),
                      s0.one-ge(fuel-300*s[16],4),mine0)
deep_trip=forward(ge(y,38))
recall_low=forward(s0.one-ge(fuel,28))
carry_significant=forward(ge(mass,80))
credit_or_load=forward(ge(mass+credit,1))
cramped=forward(s0.one-ge(free,40))
boundary={}
for d,rows in ((D,(29,30,56,97,98)),(U,(31,32,58,99,100))):
    boundary[d]=forward(sum(ge(y,n)-ge(y,n+1) for n in rows))
max_y=119*s[112]
past_keel=forward(ge(max_y,99))
core0=ge(max_y,75)
in_core=forward(core0)
room=ge(free,65)
can_make_room=ge(680*s[12]-65*20*s[19],65)
fuel_margin=ge(fuel+150*cells+7*max_y,7*119+105)
time_margin=ge(ticks+6*max_y,6*119+125)
rich_phase=conjunction(s1,launch0,core0,fuel_margin,time_margin)
seek_h=conjunction(s1,launch0,core0,fuel_margin,time_margin,room)
clear_for_h=conjunction(s1,launch0,core0,fuel_margin,time_margin,s0.one-room,can_make_room)
patrol=conjunction(s1,launch0,ge(max_y,105),can_make_room,ge(fuel+150*cells,195),ge(ticks,235))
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
ldx,ldy=G(lode_waypoint[0])-S(xpos),G(lode_waypoint[1])-S(ypos)
local=C(local_present)
# A destination is expressed as a relative coordinate with a common positive
# scale. The scale also resolves small contributions from a lower-value ore.
routes=[
    (shx,shy,one,one-S(shallow_phase)+local,150),
    (ldx,ldy,one,one-S(outbound),150),
    (ldx,ldy,one,one-S(lode_phase)+local,150),
    (C(local_dx),C(local_dy),C(local_norm),one-S(shallow_phase)-S(lode_phase)+one-local,12000),
]
move=[2.6*yes(C(v))-12*yes(C(h)) for v,h in zip(is_open,danger)]
for dx,dy,norm,off,bound in routes:
    disabled=bound*off
    for d,(vy,vx) in enumerate(directions):
        fwd=vy*dy+vx*dx
        perpendicular=vx*dy+vy*dx
        step=fwd-.45*norm+.49*one-disabled
        # Steer primarily along the longer remaining coordinate. After a
        # one-tile hazard detour this favors clearing the obstacle first.
        move[d]+=19*cap(step)
        move[d]+=4*(cap(fwd-perpendicular-.45*norm+.49*one-disabled)
                    +cap(fwd+perpendicular-.45*norm+.49*one-disabled))
        hazard=C(danger[d])
        for a in ((L,R) if vy else (U,D)):
            choices=bypass[d,a]
            # The indicator sum is one iff this side has a clear crossing.
            path=C(sum(choices))
            move[a]+=19*cap(step-bound*(2*one-hazard-path))
            near=C(sum(choices[:2]))
            move[a]+=4*cap(step-bound*(2*one-hazard-near))
    for d,vertical in ((D,dy),(U,-dy)):
        on_edge=S(boundary[d])
        locked=C(keel[d])
        cross=vertical-.45*norm+.49*one-disabled-bound*(one-on_edge)
        move[d]+=85*cap(cross-bound*locked)
        for j,a in enumerate((L,R)):
            visible=C(gap_known[d])
            pref=C(gap_prefer[d][j])
            default=one-S(left_of_five) if a==L else S(left_of_five)
            move[a]+=85*cap(cross-bound*(3*one-locked-visible-pref))
            move[a]+=85*cap(cross-bound*(2*one-locked+visible-default))

# Descend existing tunnels during a distant lode trip or the final push.
shaft_phase=S(outbound)+is_launch-S(in_core)
move[D]+=45*both(S(outbound),C(is_open[D]))
move[D]+=23*yes(is_launch)-20*both(S(seek_h),C(near_h))
shaft_sum=C(sum(shaft[L])+sum(shaft[R]))
for j,a in enumerate((L,R)):
    other=(R,L)[j]
    score=C(sum((9-k)*v for k,v in enumerate(shaft[a],1)))
    rival=C(sum((9-k)*v for k,v in enumerate(shaft[other],1)))
    move[a]+=52*cap(16*(score-rival)+(.2*score if a==L else 0*one)
                    -500*(one-shaft_phase+C(is_open[D])))
    clear=C(sum(bypass[D,a]))
    near=C(sum((7-k)*v for k,v in enumerate(bypass[D,a],1)))
    rival_clear=C(sum((7-k)*v for k,v in enumerate(bypass[D,other],1)))
    preference=16*(near-rival_clear)+(.2*near if a==L else 0*one)
    disabled=500*(2*one-is_launch-C(danger[D]))
    # An open shaft takes precedence over every other safe bypass.
    move[a]+=62*cap(preference-disabled-500*(shaft_sum+S(in_core)))
    move[a]+=62*cap(preference-disabled-500*(one-S(in_core)))
# Finish the seam crossing before resuming ore collection.
move[D]+=105*both(is_launch,S(boundary[D]),one-C(keel[D]))
for j,a in enumerate((L,R)):
    visible=C(gap_known[D])
    default=one-S(left_of_five) if a==L else S(left_of_five)
    move[a]+=105*both(is_launch,C(keel[D]),visible,C(gap_prefer[D][j]))
    move[a]+=105*both(is_launch,C(keel[D]),one-visible,default)
# Be willing to recover a visible rich vein when the rig has a descent reserve.
h_score=[]
for i in range(4):
    h_score.append(yes(C(all_rich[i])-25*(one-S(seek_h)+S(past_keel)))
                  +yes(C(lower_rich[i])-25*(2*one-S(seek_h)-S(past_keel))))
for i in range(4):
    move[i]+=8*(h_score[i]-sum(h_score)/4)
for i,delta in enumerate((S(ypos)-108*one,108*one-S(ypos),S(xpos)-G(survey_x),G(survey_x)-S(xpos))):
    move[i]+=36*cap(delta-150*(2*one-S(patrol)-G(survey_exists)+C(lower_h_near)))

actions=[-1000*out_one for _ in range(44)]
actions[:4]=move
scan_rules=(both(is_mining,C(scan_many)),both(is_mining,one-C(nearest_ore),C(scan_fresh)),
            both(S(scan_depth),C(scan_immediate)),both(is_mining,C(keel[U]),C(scan_fresh)),
            both(C(keel[D]),C(scan_fresh)),both(S(rich_phase),C(scan_many)),
            both(S(patrol),G(survey_exists),C(scan_fresh),one-C(lower_h_near)))
actions[4]=-30*out_one+180*sum(scan_rules)
# Surface trade precedes outfitting. The first lightly loaded trip supplies
# a price observation before the rig commits to either investment.
actions[5]=1900*out_one
actions[18]=-100*out_one+1950*yes(S(refill_due))
actions[19]=1800*out_one
actions[8]=-1000*out_one+2720*yes(S(choose_heavy))+2720*yes(S(hold_one))+2480*both(is_launch,S(hold_initial))
heavy_ready=S(big_done)
bought_plan=one-S(tank_zero)+heavy_ready
actions[13]=-1000*out_one+2700*cap(bought_plan)
repeat_tank=both(S(recall_used),S(tank_zero),S(big_deficit))
light_trip=both(one-heavy_ready,S(tank_one),S(slow_sales),S(big_deficit),S(kit_present),S(cash_buffer))
expand_tank=both(S(recall_used),S(tank_one),S(big_deficit),S(cash_buffer))
actions[6]=-1000*out_one+2720*yes(S(choose_light))+2620*(repeat_tank+light_trip+expand_tank)
actions[15]=-1000*out_one+2670*both(S(kit_absent),S(has_bit))+2520*both(is_launch,S(kit_spare),one-S(kit_absent))
actions[17]=-1000*out_one+2650*both(heavy_ready,S(kit_present),one-S(outfit),is_mining)
# Tank/hold markers and the single recall use give the financing trip a
# persistent destination. Consumables for the descent are paid for in full.
actions[14]=-1000*out_one+2610*both(S(outfit),S(want_cell))
actions[9]=-1000*out_one+2580*both(S(shield_low),S(has_bit))+2580*both(S(shield_two),S(final_supplies))
actions[9]+=2540*both(S(shield_two),S(late_departure),one-S(final_supplies))+2520*yes(S(shield_three))
actions[16]=-1000*out_one+2470*both(is_launch,S(no_charge))
actions[24]=-1000*out_one+2530*both(is_launch,C(keel[D]))
actions[21]=-1000*out_one+2640*yes(S(hull_low))
actions[20]=-1000*out_one+2650*yes(S(empty_fuel))

full=S(packed)+S(packed_deep)
medical=both(is_mining,S(fragile),S(kit_absent),S(home_pays))
home=cap(full+S(unbacked)+S(fuel_short)-10*(is_launch+one-S(credit_or_load)+S(recall_available)))
actions[31]=-160*out_one+1250*home+650*medical
recall=cap(full+S(recall_low)-8*(is_launch+one-S(recall_available)))
actions[22]=-150*out_one+1600*recall+1650*both(S(recall_available),S(fragile),S(kit_absent))
# If the heavy rig is already close to home with a modest load, use its
# excavated route and keep the recall for the long trip.
actions[31]+=1500*both(is_mining,S(recall_available),S(packed),one-S(deep_trip))
overflow=cap(C(mass_below)-S(free_space)-.1*one-150*is_mining)
actions[32]=-100*out_one+520*overflow
dropping=both(S(clear_for_h),C(near_h))
unload=both(is_launch,S(cramped),one-S(in_core))
for j,(single,all_of) in enumerate(((33,39),(34,40),(36,42),(35,41),(37,43))):
    actions[all_of]=(-100-2*j)*out_one+650*dropping+500*unload
    actions[single]=(-100-2*j)*out_one+1800*yes(S(too_heavy))+590*overflow
for a, expr in enumerate(actions):
    weights["pi.weight"][a] = expr[:-1]
    weights["pi.bias"][a] = expr[-1]

assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in weights.values())
tmp = Path("submission/weights.next.npz")
np.savez_compressed(tmp, **weights)
os.replace(tmp, "submission/weights.npz")
print("Used units", {layer.name: layer.n for layer in (crop, glob, s0, s1, trunk)})
