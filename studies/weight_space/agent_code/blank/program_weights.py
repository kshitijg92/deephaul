"""Compile the DeepHaul policy into explicit affine maps and ReLUs."""
from collections import defaultdict
from math import exp, hypot
from pathlib import Path
import numpy as np

source = np.load("original.npz")
weights = {k: np.zeros_like(source[k]) for k in source}

# Affine expressions over the input coordinates of one layer.
class Aff:
    def __init__(self, terms=None, bias=0):
        self.terms = terms or {}
        self.bias = bias

    def __add__(self, other):
        if not isinstance(other, Aff):
            return Aff(self.terms, self.bias + other)
        terms = defaultdict(float, self.terms)
        for key, value in other.terms.items():
            terms[key] += value
        return Aff(dict(terms), self.bias + other.bias)

    __radd__ = __add__

    def __mul__(self, scale):
        return Aff({k: scale*v for k,v in self.terms.items()}, scale*self.bias)

    __rmul__ = __mul__
    def __truediv__(self, scale): return self * (1/scale)
    def __neg__(self): return -1*self
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)

def unit(index):
    return Aff({index:1})

class Layer:
    def __init__(self, name, offset=0):
        self.w = weights[name+".weight"]
        self.b = weights[name+".bias"]
        self.offset = offset
        self.n = 0
        self.memo = {} if name!="pi" else None

    def __call__(self, value):
        if not isinstance(value, Aff): value = Aff(bias=value)
        if self.memo is not None:
            key=(tuple(sorted(value.terms.items())),value.bias)
            if key in self.memo:return self.memo[key]
            self.memo[key]=unit(self.n+self.offset)
        row = self.n
        self.n += 1
        for k,v in value.terms.items(): self.w[row,k] = v
        self.b[row] = value.bias
        return unit(row+self.offset)

    def step(self, expr):
        # clips expr+1 to [0,1], exact threshold for integer-valued expr
        return self(expr+1)-self(expr)

crop=Layer("crop.7")
glob=Layer("glob.5",256)
s1=Layer("scal.0")
s2=Layer("scal.2",384)
tr=Layer("trunk.0")
pi=Layer("pi")
s=[unit(i) for i in range(180)]

# Carry exact spatial offsets through the two stride-2 convolutions.
features = {
    "ore": {13:6,14:.78,15:1.2,16:2,17:1.8,18:3.5},
    # Per-tile travel cost combines dig time, fuel and the scan likelihood.
    "travel": {0:3.1,9:75,12:80,21:52,22:3.8,24:3.0},
    "gap": {k:1 for k in [1,2,3,4,5,6,7,8,10,11]},
    "risk": {21:1,1:-1,10:-1,11:-1},
    "pay": {13:262144,14:1,15:1,16:512,17:256,18:1024},
}
positions = {}
middle = {}
all_offsets = [(y,x) for y in range(4) for x in range(4)]
cross = [(0,1),(0,3),(1,0),(3,0)]
layout = {
    "ore": all_offsets, "travel":all_offsets,
    "gap":[(y,x) for y in [1,3] for x in range(4)],
    "risk":cross,
    "pay":all_offsets,
}
for f,(name, coeffs) in enumerate(features.items()):
    for code, value in coeffs.items(): weights["crop.0.weight"][f,code,1,1]=value
    for oy,ox in layout[name]:
        key=(name,oy%2,ox%2)
        if key not in middle:
            i=len(middle)
            middle[key]=i
            weights["crop.2.weight"][i,f,1+oy%2,1+ox%2]=1
        j=len(positions)
        positions[name,oy,ox]=j
        weights["crop.4.weight"][j,middle[key],1+oy//2,1+ox//2]=1

# Build one binary local target map. Shallow common ores and the richer
# lode/core ores occupy disjoint depth bands.
ore_id=list(features).index("ore")
weights["crop.0.weight"][ore_id]=0
weights["crop.0.weight"][ore_id,14:16,1,1]=1
weights["crop.0.weight"][20,29,1,1]=119
weights["crop.0.bias"][20]=-31
weights["crop.0.weight"][23,[13,16,17,18],1,1]=1
for (name,oy,ox),idx in middle.items():
    if name=="ore":
        weights["crop.2.weight"][idx,20,1+oy,1+ox]=-2
for oy in range(2):
    for ox in range(2):
        ch=52+2*oy+ox
        weights["crop.2.weight"][ch,23,1+oy,1+ox]=1
        for yy in (oy,oy+2):
            for xx in (ox,ox+2):
                weights["crop.4.weight"][positions["ore",yy,xx],ch,1+yy//2,1+xx//2]=1

# Known ore tiles cannot contain gas or cave-ins. Scan false positives on
# a deposit must not charge the path planner for an impossible hazard.
travel_f=list(features).index("travel")
weights["crop.0.weight"][travel_f,21,1,1]=0
weights["crop.0.weight"][travel_f,13:19,1,1]=-.45
weights["crop.0.weight"][24,21,1,1]=1
weights["crop.0.weight"][24,13:19,1,1]=-1
weights["crop.0.weight"][24,6,1,1]=-1  # vent glass never carries a hazard
for (name,oy,ox),idx in middle.items():
    if name=="travel":weights["crop.2.weight"][idx,24,1+oy,1+ox]=52
# One pooled channel counts unseen pixels without reserving sixteen offsets.
unknown_f,unknown_m,unknown_c=21,len(middle),len(positions)
weights["crop.0.weight"][unknown_f,0,1,1]=1
weights["crop.2.weight"][unknown_m,unknown_f,1:3,1:3]=1
weights["crop.4.weight"][unknown_c,unknown_m,1:3,1:3]=1
weights["crop.0.bias"][list(features).index("risk")]=1

# Count unscanned, non-ore diggable tiles in the nearby footprint.
unread_f,unread_m,unread_c=22,unknown_m+1,unknown_c+1
weights["crop.0.weight"][unread_f,2:9,1,1]=1
weights["crop.0.weight"][unread_f,13:19,1,1]=-1
weights["crop.0.weight"][unread_f,19,1,1]=-1
weights["crop.2.weight"][unread_m,unread_f,:,:]=1
weights["crop.4.weight"][unread_c,unread_m,:,:]=1
unread_near=crop(unit(unread_c*49+24))
def tile(name,dy,dx):
    y,x=12+dy,12+dx
    c=positions[name,y%4,x%4]
    return unit(49*c + 7*(y//4) + x//4)

directions=[(-1,0),(1,0),(0,-1),(0,1)]
window=[(y,x) for y in range(-12,13) for x in range(-12,13)]
# A sequence of binary Manhattan disks measures the nearest ore distance.
# Moving toward an ore shortens that distance by one regardless of its bearing.
# Enumerate short paths to ore, with a strict cost budget for each path.
# All suffixes after the first move are included among these templates.
# A safe path of length k therefore exposes a length k-1 option next turn.
safe_paths=[[Aff() for dist in range(7)] for a in directions]
path_shapes=set()
for f in range(4):
    for n in range(1,6):path_shapes.add((f,)*n)
    fy,fx=directions[f]
    for a,(ay,ax) in enumerate(directions):
        if fy*ay+fx*ax:continue
        for n in range(1,6):
            for m in range(1,6-n):path_shapes.add((f,)*n+(a,)*m)
        opp=directions.index((-ay,-ax))
        for n in (1,2,3):
            path_shapes.add((a,)+(f,)*n+(opp,))
for path in sorted(path_shapes):
    yy=xx=0
    total=Aff()
    for step in path:
        dy,dx=directions[step]
        yy+=dy; xx+=dx
        total+=tile("travel",yy,xx)
    if yy==xx==0:continue
    # A healthy unflagged auger dig costs about 2-4 on this scale.
    # One positive scan normally consumes the entire path budget.
    quality=crop(tile("ore",yy,xx)-total/24)
    safe_paths[path[0]][len(path)]+=quality
all_safe=sum(sum(row) for row in safe_paths)
nearby=1-crop(1-sum(tile("ore",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=8))
near_raw=sum(tile("pay",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=8)/256
near_pay=2*(crop(near_raw-.5)-crop(near_raw-1))
fallback=[]
for uy,ux in directions:
    score=Aff()
    for r in (1,2,3,4,5,8):
        hits=sum(tile("ore",yy,xx) for yy,xx in window if yy*uy+xx*ux>0 and abs(yy)+abs(xx)<=r)
        score+=1-crop(1-hits)
    fallback.append(score)
# Use a disk centered on the rig, integrating the known sub-block counts.
unseen=crop(sum(unit(unknown_c*49+yy*7+xx*1)*
                (sum(hypot(4*yy+iy-12,4*xx+ix-12)<=5 for iy in range(4) for ix in range(4))/16)
                for yy in range(7) for xx in range(7)))
risk=[crop(tile("risk",y,x)) for y,x in directions]
# Route templates use the costs of individual tiles. For an off-axis
# waypoint 2f+s the three shortest routes have two distinct first actions.
# The cost of their common destination cancels in the comparison.
route={}
for f,(fy,fx) in enumerate(directions):
    straight=tile("travel",fy,fx)
    card={f:100-crop(straight)}
    for a,(sy,sx) in enumerate(directions):
        if sy*fy+sx*fx:continue
        def cell(i,j):
            return tile("travel",fy*i+sy*j,fx*i+sx*j)
        # Stay on the current lane when the next tile is safe. Look ahead
        # along both detours to distinguish a passage from a dead end.
        # Every candidate pays the full cost of its forward tile.
        # Taking the first sideways step strictly decreases its remaining
        # cost, so two adjacent open tiles cannot prefer one another.
        costs=[8+cell(0,1)+cell(1,1),16+cell(0,1)+cell(0,2)+cell(1,2)]
        card[a]=100-crop(costs[0])+crop(costs[0]-costs[1])
    route[f,None]=card
halvine_dir=[]
for dy,dx in directions:
    disks=[]
    for radius in (1,3,6,9):
        candidates=[tile("pay",yy,xx) for yy,xx in window if yy>=0
                    and abs(yy)+abs(xx)<=radius and yy*dy+xx*dx>0]
        if candidates:
            raw=sum(candidates)/262144
            disks.append(2*(crop(raw-.5)-crop(raw-1)))
    halvine_dir.append(sum(disks))
adjacent_mass=[]
for uy,ux in directions:
    val=tile("pay",uy,ux)
    adjacent_mass.append([crop(val/lev-.5)*2-crop(val/lev-1)*2 for lev in (256,512,1024,262144)])
anchor_unknown=crop(sum(unit(unknown_c*49+yy*7+xx) for yy in (2,3) for xx in (2,3)))
aperture={}
for delta in [-1,1]:
    clear=crop(tile("gap",delta,0))
    side={}
    for sign in [-1,1]:
        side[sign]=crop(sum(tile("gap",delta,sign*d)*(.7**(d-1)) for d in range(1,13)))
    aperture[delta]=(clear,side)

# Resolve a consistent target column from the known cells of each keel.
# A 4-column block with the full count of keel tiles cannot contain a gap.
barriers=[(30,2),(57,1),(98,2)]
for f,h in [(0,2),(1,1)]:
    weights["glob.0.weight"][f,3,1,1]=16
    weights["glob.0.bias"][f]=1-4*h
    for r in range(2):
        for c in range(2):
            ch=f*4+r*2+c
            weights["glob.2.weight"][ch,f,1+r,1+c]=-1
            weights["glob.2.bias"][ch]=1
            known_channel=16+ch
            weights["glob.2.weight"][known_channel,f,1+r,1+c]=-1
            weights["glob.2.weight"][known_channel,3,1+r,1+c]=-16
            weights["glob.2.bias"][known_channel]=1
gap_goals=[]
for row,h in barriers:
    claimed=Aff()
    gx=Aff()
    for confirmed in [True,False]:
        for c in [2,5,1,6,0,7]:
            r=row//4
            ch=(2-h)*4+(r%2)*2+c%2+16*confirmed
            possible=unit(ch*60+(r//2)*4+c//2)
            gx+=(4*c+2)*glob(possible-claimed)
            claimed+=possible
    gap_goals.append(gx)

# Rank mining destinations within the shallow zone and the lode separately.
for f,ch in [(2,4),(3,0),(4,5)]:
    weights["glob.0.weight"][f,ch,1,1]=1
weights["glob.0.weight"][4,4,1,1]=-.572
weights["glob.0.weight"][5,5,1,1]=1
weights["glob.0.weight"][5,4,1,1]=-.69
def block_threshold(out_ch, in_ch, minimum, gain=1):
    for c,b in [(out_ch,1-minimum),(out_ch+1,-minimum)]:
        weights["glob.2.weight"][c,in_ch,1:3,1:3]=16*gain
        weights["glob.2.bias"][c]=b
block_threshold(8,2,1)
block_threshold(10,2,4)
block_threshold(12,3,8)
# Complete a survey waypoint when its center 4x4 pool is visible.
weights["glob.2.weight"][12:14,3,:,:]=0
weights["glob.2.weight"][12:14,3,2,2]=16
block_threshold(14,4,1,8192)
block_threshold(24,5,1,8192)
targets=[[],[]]
for r in range(9):
    for c in range(4):
        gy,gx=8*r+4,8*c+4
        zone=int(r>=4)
        if zone==0:
            ranks=[(10,10),(12,1)] if r>0 else [(8,6),(12,1)]
            cost=.22*gy+.12*abs(gx-16)
        else:
            ranks=[(14,13),(12,3 if r>=6 else -7)]
            if r in (4,6,7): ranks.append((8,-15))
            cost=.29*abs(gy-52)+.11*abs(gx-16)
        for channel,reward in ranks:
            ix=4*r+c
            present=unit(channel*60+ix)-unit((channel+1)*60+ix)
            targets[zone].append((reward-cost,gy,gx,channel,present))
# Higher-value stock has its own priority in the main lode.
for br in (6,7):
    for c in range(4):
        ix=4*br+c
        present=unit(24*60+ix)-unit(25*60+ix)
        targets[1].append((21-.12*abs(8*c+4-16)-.15*(br-6),br*8+4,c*8+4,24,present))
goals=[]
goal_rows=[]
for group in targets:
    claimed=Aff()
    gx,gy,exists=Aff(),Aff(),Aff()
    lower_lode=Aff()
    search_ground=Aff()
    shelf_target=Aff()
    cheap_goal=Aff()
    by_row={}
    for _,cy,cx,ch,present in sorted(group,key=lambda t:(-t[0],t[1],t[2],t[3])):
        # The value detector may have fractional strength below its threshold.
        chosen=glob(present-claimed)
        claimed+=present
        gx+=cx*chosen
        gy+=cy*chosen
        exists+=chosen
        by_row[cy]=by_row.get(cy,Aff())+chosen
        if cy>57: lower_lode+=chosen
        if ch in (12,26): search_ground+=chosen
        if cy<46:shelf_target+=chosen
        if ch==8:cheap_goal+=chosen
    if group is targets[1]:
        # Once all survey blocks are clear, return to the middle of the
        # lode and admit the inexpensive ore left near that destination.
        remainder=1-exists
        gx+=16*remainder
        gy+=52*remainder
        by_row[52]+=remainder
        cheap_goal+=remainder
    goal_rows.append(by_row)
    goals.append((gx,gy,exists,lower_lode,search_ground,shelf_target,cheap_goal))

# Scalar conditions. The rig finishes outfitting when shield tier 3 is bought.
x=s[0]*31
y=s[1]*119
credits=s[9]*10000
hp=s[6]*300
fuel=s[3]*1100
cell=s[58]*3
kit=s[59]*3
charge=s[60]*3
base=s2(s1(s[2]))
last_chance=s1.step(690-s[18]*3000)
emergency=s2(s1(s[42])+last_chance-1)
final=s2(s1(s[43]+s[44]))+emergency
farm=1-final
auger=s2(s1(s[53]))
shield0=s2(s1(s[40]))
shield1=s2(s1(s[41]))
shield2=s2(s1(s[42]))
have_cell=s2(s1.step(cell-1))
have_kit=s2(s1.step(kit-1))
have_charge=s2(s1.step(charge-1))
two_cells=s2(s1.step(cell-2))
two_kits=s2(s1.step(kit-2))
two_charges=s2(s1.step(charge-2))
hold0=s2(s1(s[35]))
hold1=s2(s1(s[36]))
tank0=s2(s1(s[25]))
hull0=s2(s1(s[30]))
# A small hold can be blocked by the next Corrite or Nyxshard.
remain=s[12]*680-s[13]*680
full=s2(s1.step(19-remain))
little_room=s2(s1.step(39-remain))
no_halvine_room=s2(s1.step(64-remain))
injured=s2(s1.step(44-hp))
need_kit=s2(s1.step(45-hp))
need_cell=s2(s1.step(20-fuel))
home_hi=s[117]*1100
stock=fuel+150*cell
# Keep most of a cell available for unexpected changes in the home route.
return_stock=fuel+50*cell
mass_remainder=s[13]*680-800*s[14]
near_lift=s1.step(mass_remainder-40+.1)
base_margin=s1.step((home_hi+22+.55*y+18*s[122]+12*s[123]-return_stock)/3)
lift_margin=s1.step((home_hi+y+15-return_stock)/3)
direct_margin=s1.step((s[16]*300+19-return_stock)/4)
direct_lift=s1.step((s[16]*300+y+20-return_stock)/4)
low_margin=(s2(base_margin)+s2(lift_margin+near_lift-1)+s2(direct_margin)+s2(direct_lift+near_lift-1))
service_cell=s2(s1.step((home_hi+20-fuel)/6))
relative_x=s2(s1(x))
relative_y=s2(s1(y))
y_ranges={}
def within(a,b):
    if (a,b) not in y_ranges:
        y_ranges[a,b]=s2(s1.step(y-a)-s1.step(y-b-1))
    return y_ranges[a,b]
# A heavily depleted shallow market is worth bypassing once the rig can
# finance a trip to the lode. Otherwise finish collecting shallow ore.
recall=s2(s1(s[61]))
recall_done=s2(s1(4*s[109]))
deep_enough=within(30,119)
# Buy a tank from the first sale. Continue working a good shallow market
# until the sale discount makes a trip to the lode more attractive.
t_price=(s[68]+s[69])*.5*60+12
c_price=(s[65]+s[66])*.5*30+10
# Prices and counts are integral. The half-unit offset keeps both phases
# strictly binary even after the scalar input normalization.
t_good=s1.step(3*(t_price-50*s[100]-40)+.5)
c_good=s1.step(3*(c_price-50*s[99]-31)+.5)
equipped=s1(s[53])
already_deep=s1.step(s[112]*119-32)
# Before the first lode trip a kit pays for an additional damage event.
# A previously used shaft also qualifies for subsequent trips.
force_deep=(s2(equipped-t_good-c_good+s1.step(kit-1)-1)+
            s2(equipped-t_good-c_good+already_deep-s1.step(kit-1)-1))
above_lode=s1.step(39-y)
ignore_cheap=(s2(equipped-t_good-c_good+s1.step(kit-1)+above_lode-2)+
              s2(equipped-t_good-c_good+already_deep-s1.step(kit-1)+above_lode-2))
allow_local=1-ignore_cheap
low_room=[s2(s1.step(bound-remain)) for bound in (17,24,39,64)]
low_cargo=s2(s1.step(20*(s[20]+s[21])-1))
hold_big=s2(s1(1-s[35]-s[36]))
anchor_x=sum((s1.step(x-pos)-s1.step(x-pos-1)) for pos in (4,12,20,28))
anchor_y=sum((s1.step(y-pos)-s1.step(y-pos-1)) for pos in range(4,69,8))
at_anchor=s2(anchor_x+anchor_y-1)
late=within(77,117)
in_lode=within(44,69)

# Approximate the discounted receipts in the cargo. Both end prices and
# previous sales are public inputs. A conditional unit contributes one
# estimated price if that many pieces are present.
ranges=[(350,1850),(10,40),(12,72),(30,180),(20,140),(80,480)]
sale_value=Aff()
for j,(lo,hi) in enumerate(ranges):
    mid=(lo+hi)*.5
    price=lo+(hi-lo)*(.67*s[62+3*j]+.33*s[63+3*j])
    prior=s[98+j]*50
    count=s[19+j]*20
    group=[2,5,8,4,5,2][j]
    for i in range(0,[6,21,36,17,24,10][j],group):
        present=s1.step((count-i)/group-1)
        discounted=.4*s1(price)+s1(.6*price-.02*mid*(prior+i))
        # For a partial group use one linear ramp below the representative price.
        sale_value+=group*s2(discounted-2*hi*(1-present))
required=1230*s[40]+880*s[41]+180*s[42]+210*(1-s[53])+110*(1-cell)+80*(1-kit)
service=(s[5]-s[3])*220+.2*home_hi+600*(s[8]-s[6])
needed=s2(s1(required+service+55))
money=s2(s1(credits))

out=[Aff(bias=-120) for _ in range(44)]
def enabled(value,*conditions):
    return tr(value-32000*sum((1-q) for q in conditions))
def rule(priority,*conditions):
    return enabled(priority,*conditions)
def term(a,expr):
    out[a]+=expr

# Keep the early shopping list small. Tier 3 is the departure signal.
out[5]=Aff(bias=610)
out[18]= -120+rule(530,s2(s1.step((1-s[4])*300-8)))
out[19]=Aff(bias=405)
out[8]= -120+rule(518,hold0)+rule(510,hold1)+rule(29,hold1,auger,s2(s1.step(hp-55)),s2(s1.step(fuel-130)))
out[13]= -120+rule(516,1-hold0)+rule(23,1-hold0,s2(s1.step(hp-55)),s2(s1.step(fuel-130)))
big_tank=1-tank0-s2(s1(s[26]))
out[9]= -120+rule(509,shield0,auger)+rule(512,shield1)+rule(512,shield2,auger,have_cell)+rule(512,shield2,auger,1-have_cell,big_tank)+rule(485,s2(s1(s[43])),have_kit,have_cell)
# At tier 1, preserve a 700-credit purchase if the remaining money
# and fuel already cover the next mining trip.
operating_fuel=s2(s1.step((fuel+5*(credits-700)-245)/3))
operating_hull=s2(s1.step(hp-60))
out[9]+=rule(38,shield1,operating_fuel,operating_hull)
early_investment=s2(s1.step((s[18]*3000-1450)/2))
out[6]= -120+rule(505,auger,hold_big,tank0)+rule(495,auger,hold_big,s2(s1(s[26])),1-shield2-final,early_investment)
out[15]= -120+rule(519,auger,1-have_kit)+rule(486,final,have_kit,1-two_kits)
out[14]= -120+rule(496,auger,1-have_cell,s2(s1(s[42]+s[43]+s[44])))+rule(483,final,have_cell,1-two_cells,tank0+s2(s1(s[26])))
out[14]+=rule(476,auger,hold_big,have_kit,1-big_tank,1-have_cell,1-shield2-final,1-recall)
out[17]= -120+rule(483,auger,hold_big,have_kit,1-shield2-final,1-big_tank,early_investment,s2(s1.step((credits-420)/4)))
out[16]= -120+rule(479,final,1-have_charge)+rule(475,final,have_charge,1-two_charges)
out[7]= -120+rule(487,final,hull0,s2(s1.step((credits-193)/10)))
# Deep-zone guidance takes effect once shallow targets are exhausted. A
# lower value detector may interpolate across neighboring destinations.
shallow=goals[0][2]
early=1-force_deep
def routed(value,zone,*gates):
    if zone==0:return enabled(value,shallow,early,*gates)
    return enabled(value,1-shallow,*gates)+enabled(value,shallow,force_deep,*gates)

for a in range(4):
    out[a]=Aff(bias=[-.2,.6,.05,0][a])

# Local path choices are based on the shortest affordable route. Where no
# such route exists, the nearest ore provides a monotone fallback.
for a in range(4):
    running=Aff()
    for k in range(1,6):
        running+=safe_paths[a][k]
        gain=105 if k==5 else 12
        term(a,gain*(enabled(32*running,farm,allow_local)-enabled(32*running-1,farm,allow_local)))
    term(a,8*enabled(fallback[a]-1000*all_safe,farm,allow_local))
    term(a,-3*tr(risk[a]-1))
def directed(q,diff,zone,*conds):
    # For integral diff this transmits q exactly when diff is positive.
    # The larger condition coefficient dominates every map displacement.
    offset=150*(diff-1)
    def gate(v,*gs):return tr(v-32000*sum(1-g for g in gs))
    def vote(*gs):return gate(offset+q,*gs)-gate(offset,*gs)
    if zone==0:return vote(shallow,early,*conds)
    return vote(1-shallow,*conds)+vote(shallow,force_deep,*conds)

for z,(gx,gy,_,_,_,_,cheap) in enumerate(goals):
    local=near_pay if z else nearby
    vertical=gy-relative_y
    horizontal=gx-relative_x
    for f in (0,1):
        diff=(1 if f==1 else -1)*vertical
        for a,q in route[f,None].items():
            term(a,directed(q,diff-4,z,farm,1-local))
        # Close the last few rows when already aligned to the target.
        term(f,routed(diff,z,farm,1-local)-routed(diff-1,z,farm,1-local))
    for a in (0,1):
        farther=(1 if a==0 else -1)*vertical
        term(a,-90*(routed(farther-1,z,farm,1-local)-routed(farther-2,z,farm,1-local)))
    for cy,active_row in goal_rows[z].items():
        at_depth=within(cy-4,cy+4)
        for f in (2,3):
            diff=(1 if f==3 else -1)*horizontal
            for a,q in route[f,None].items():
                term(a,directed(q,diff,z,farm,1-local,active_row,at_depth))
    # A slight horizontal preference resolves equal-cost detours.
    for f in (2,3):
        diff=(1 if f==3 else -1)*horizontal
        term(f,2*(routed(diff,z,farm,1-local)-routed(diff-1,z,farm,1-local)))
# Survey exhausted fallback blocks using the exact local ore map.
for a,(uy,ux) in enumerate(directions):
    # Each disk votes for a direction only if it reduces the distance
    # to an ore. Run this fallback after richer stock and survey sites.
    disks=Aff()
    for radius in (1,2,3,4):
        hits=sum(tile("pay",yy,xx) for yy,xx in window
                 if yy*uy+xx*ux>0 and abs(yy)+abs(xx)<=radius)
        disks+=1-crop(1-hits)
    term(a,routed(116*disks,1,farm,goals[1][6],1-near_pay,allow_local))
# The same cardinal route rule carries a fully outfitted rig downhill.
for a,q in route[1,None].items():term(a,enabled(q,final))
at_surface=within(0,0)
surface_dive=rule(155,final,at_surface)+routed(155,1,farm,at_surface)
for a,sign in [(2,-1),(3,1)]:
    diff=sign*(gap_goals[0]-relative_x)
    term(a,140*(routed(diff,1,farm,at_surface)-routed(diff-1,1,farm,at_surface)))
    term(a,140*(enabled(diff,final,at_surface)-enabled(diff-1,final,at_surface)))
    surface_dive-=155*(routed(diff,1,farm,at_surface)-routed(diff-1,1,farm,at_surface)
                       +enabled(diff,final,at_surface)-enabled(diff-1,final,at_surface))
term(1,surface_dive)
# Align to later gaps on the safer side of the lode and core. A blast
# can cross immediately, so a rig carrying charges can keep its lane.
for j,band in [(1,within(38,39)),(2,within(72,73))]:
    for a,sign in [(2,-1),(3,1)]:
        diff=sign*(gap_goals[j]-relative_x)
        # A sideways move must lead to a column where the descent
        # can continue. Otherwise a flagged tile at the gap coordinate
        # can send the rig straight back to its previous column.
        confidence=crop(1-(tile("travel",0,sign)+6*tile("travel",1,sign))/44)
        offset=100*(diff-1)
        term(a,enabled(offset+32*confidence,final,band,1-have_charge)
                -enabled(offset,final,band,1-have_charge))
# Depth-safe passage has precedence over the ordinary directional votes.
for j,(row,height) in enumerate(barriers):
    for delta,a_forward,approach in [(1,1,row-1),(-1,0,row+height)]:
        clear,sides=aperture[delta]
        crossing=within(approach,approach)
        def cross(value,*conditions):
            if delta<0 and j==2:return Aff()
            late_goal = goals[1][3] if j==1 else (0 if j==2 else 1)
            if delta==1:
                return (enabled(value,final,crossing,*conditions)+
                        routed(value,1,farm,crossing,late_goal,*conditions))
            return (routed(value,0,farm,crossing,*conditions)+
                    routed(value,1,farm,crossing,1-late_goal,*conditions))
        for sign,a in [(-1,2),(1,3)]:
            diff=sign*(gap_goals[j]-relative_x)
            term(a,85*(cross(diff,1-clear)-cross(diff-1,1-clear)))
            # A seen opening beats a conjectured opening anywhere else.
            # Exact preference for the nearer of two visible gaps.
            g=sides[sign]-sides[-sign]
            term(a,190*(cross(150*g,1-clear)-cross(150*g-1,1-clear)))
        term(a_forward,cross(225,clear))
        if delta==1:
            out[24]+=cross(400,1-clear)
    if height==2:
        term(1,rule(225,within(row,row),final)+routed(225,1,farm,within(row,row)))
        # After entering a two-row gap, finish crossing before pursuing
        # an ore tile above the keel.
        term(0,-rule(190,within(row+1,row+1),final)-routed(190,1,farm,within(row+1,row+1)))
    else:
        term(1,rule(225,within(row,row),final)+routed(225,1,farm,within(row,row),goals[1][3]))
        term(0,routed(225,1,farm,within(row,row),1-goals[1][3]))
# Seek depot cargo when the rig can afford a short detour.
can_take_h=s2(s1.step(s[12]*680-65*(s[19]*20+1)+.25))
extra_fuel=s2(s1.step((stock-5*(119-y)-40)/6))
extra_ticks=s2(s1.step((s[18]*3000-6*(119-y)-45)/8))
for a in (1,2,3):
    term(a,26*enabled(halvine_dir[a],late,final,can_take_h,extra_fuel,extra_ticks))
out[4]= -100+13*(tr(unseen-3)-tr(unseen-23))
survey=within(15,69)
out[4]+=330*(enabled(unread_near-5,survey)-enabled(unread_near-6,survey))
out[4]+=220*(enabled(anchor_unknown-17,at_anchor,farm)-enabled(anchor_unknown-18,at_anchor,farm))

out[20]= -120+rule(9000,need_cell,1-base)
out[24]+=rule(490,emergency,within(77,77))
out[21]= -120+rule(9200,need_kit,1-base)
# Return under load when service or sale is due.
enough=tr.step((money+sale_value-needed)/15-1000*final)
empty_tank=s2(s1.step(20-fuel))
liquid=s2(s1.step((credits-18)/2)+s1.step(s[13]*680-1))
can_service=liquid-s2(s1.step((credits-18)/2)+s1.step(s[13]*680-1)-1)
sell_trip=(rule(485,farm,full)+rule(487,farm,injured,1-have_kit,can_service)+
           488*(enabled(low_margin,farm,1-recall,can_service)-enabled(low_margin-1,farm,1-recall,can_service))+rule(490,farm,empty_tank,1-have_cell)+485*enough)
blocked_ore=Aff()
for adj in adjacent_mass:
    for flag,low in zip(adj[:3],low_room[:3]):
        blocked_ore+=rule(485,farm,in_lode,flag,low)
out[31]=-120+2*sell_trip+blocked_ore
out[22]=-150+2*sell_trip+blocked_ore+rule(62,deep_enough)
# Only clear space when a tile below needs the room. Retain cargo all the
# way to the depot if it does not obstruct the descent.
down_pay=tile("pay",1,0)
any_below=1-crop(1-down_pay)
final_block=rule(390,final,any_below,low_room[0])
for flag,low in zip(adjacent_mass[1],low_room):
    final_block+=rule(390,final,flag,low)
for j,priority in enumerate([0,20,17,9,12,5]):
    out[38+j]=-120+final_block+priority
    if j in (1,2):
        out[38+j]+=blocked_ore+rule(75,farm,in_lode,low_cargo,near_pay)
# Stow one more Halvine if one is immediately reachable.
for a in (1,2,3):
    for j in range(1,6):
        out[38+j]+=rule(280,final,late,can_take_h,no_halvine_room,adjacent_mass[a][3])
# If the home route changes beneath a keel, shedding one chunk can
# remove an entire 80 kg climb surcharge. Stop as soon as the current
# lifting cost fits the fuel reserve.
route_short=s2(s1.step((home_hi+16-fuel)/2))
climb_short=s2(s1.step((s[16]*300+38-fuel)/2))
has_lift=s2(s1.step(s[14]*10-1))
rescue=rule(4200,farm,route_short,climb_short,has_lift,1-have_cell,1-recall)
for j,priority in enumerate([0,18,14,8,10,5]):
    out[32+j]=-120+rescue+priority
out[32]+=final_block-8
out[38]=Aff(bias=-120)
for a in range(44): pi(out[a])
if __name__=="__main__":
    print("Active units", {k:v.n for k,v in dict(crop=crop,glob=glob,scalar1=s1,scalar2=s2,trunk=tr).items()})
    dest=Path("submission/weights.npz")
    temp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp,**weights)
    with np.load(temp) as saved:
        assert set(saved)==set(source)
        for k in saved:
            assert saved[k].dtype==np.float32 and saved[k].shape==source[k].shape
            assert np.isfinite(saved[k]).all()
    temp.replace(dest)
