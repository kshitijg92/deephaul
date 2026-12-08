p='program_weights.py'
s=open(p).read()
s=s.replace('"halvine": {13:1}', '"pay": {13:8,16:1,17:1,18:1}')
s=s.replace('"gap":[(1,x) for x in range(4)],','"gap":[(y,x) for y in [1,3] for x in range(4)],')
s=s.replace('"open":all_offsets, "danger":cross,\n    "halvine":cross,','"open":cross, "danger":cross,\n    "pay":all_offsets,')
i=s.index('local_radius='); e=s.index('# Scalar conditions.',i)
s=s[:i]+'''local_radius=9
def resource_distance(name):
    values=[]
    for dy,dx in directions:
        disks=[]
        for radius in range(1,local_radius+1):
            cells=[tile(name,yy,xx) for yy,xx in window
                   if abs(yy)+abs(xx)<=radius and yy*dy+xx*dx>0]
            disks.append(1-crop(1-2*sum(cells)))
        values.append(sum(disks))
    any_local=1-crop(1-2*sum(tile(name,yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=local_radius))
    return values,any_local
ore_dist,nearby=resource_distance("ore")
pay_dist,near_pay=resource_distance("pay")
unseen=crop(sum(tile("unknown",yy,xx) for yy,xx in window if hypot(yy,xx)<=6.5))
flagged=[crop(tile("danger",y,x)) for y,x in directions]
open_next=[crop(tile("open",y,x)) for y,x in directions]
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
gap_goals=[]
for row,h in barriers:
    claimed=Aff()
    gx=Aff()
    for c in [2,5,1,6,0,7]:
        r=row//4
        ch=(2-h)*4+(r%2)*2+c%2
        possible=unit(ch*60+(r//2)*4+c//2)
        gx+=(4*c+2)*glob(possible-claimed)
        claimed+=possible
    gap_goals.append(gx)

# Rank mining destinations within the shallow zone and the lode separately.
for f,ch in [(2,4),(3,0),(4,5)]:
    weights["glob.0.weight"][f,ch,1,1]=1
weights["glob.0.weight"][4,4,1,1]=-.55
def block_threshold(out_ch, in_ch, minimum, gain=1):
    for c,b in [(out_ch,1-minimum),(out_ch+1,-minimum)]:
        weights["glob.2.weight"][c,in_ch,1:3,1:3]=16*gain
        weights["glob.2.bias"][c]=b
block_threshold(8,2,1)
block_threshold(10,2,4)
block_threshold(12,3,20)
block_threshold(14,4,1,45)
targets=[[],[]]
for r in range(9):
    for c in range(4):
        gy,gx=8*r+4,8*c+4
        zone=int(r>=4)
        if zone==0:
            ranks=[(8,6),(10,10),(12,1)]
            cost=.22*gy+.12*abs(gx-16)
        else:
            ranks=[(14,16),(10,4),(12,1)]
            if r==8:ranks=ranks[:2]
            cost=.29*abs(gy-52)+.11*abs(gx-16)
        for channel,reward in ranks:
            ix=4*r+c
            present=unit(channel*60+ix)-unit((channel+1)*60+ix)
            targets[zone].append((reward-cost,gy,gx,channel,present))
goals=[]
for group in targets:
    claimed=Aff()
    gx,gy,exists=Aff(),Aff(),Aff()
    for _,cy,cx,ch,present in sorted(group,key=lambda t:(-t[0],t[1],t[2],t[3])):
        # The value detector may have fractional strength below its threshold.
        chosen=glob(present-claimed)
        claimed+=present
        gx+=cx*chosen
        gy+=cy*chosen
        exists+=chosen
    goals.append((gx,gy,exists))

'''+s[e:]
i=s.index('young=s2(');e=s.index('for a in range(44): pi',i)
s=s[:i]+'''auger=s2(s1(s[53]))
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
need_kit=s2(s1.step(55-hp))
need_cell=s2(s1.step(20-fuel))
home_hi=s[117]*1100
margin1=s1.step((home_hi+y+16-fuel-150*cell)/5)
margin2=s1.step((s[16]*300+1.1*y+20-fuel-150*cell)/5)
low_margin=s2(margin1+margin2)-s2(margin1+margin2-1)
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
much_sold=s1.step((s[99]+s[100])*50-45)
paid_enough=s1.step(1000*s[9]-14)
force_deep=s2(much_sold+s[53]+1-s[25]-2)
late=within(77,117)
in_lode=within(44,69)

# Approximate the discounted receipts in the cargo. Both end prices and
# previous sales are public inputs. A conditional unit contributes one
# estimated price if that many pieces are present.
ranges=[(350,1850),(10,40),(12,72),(30,180),(20,140),(80,480)]
sale_value=Aff()
for j,(lo,hi) in enumerate(ranges):
    mid=(lo+hi)*.5
    price=lo+(hi-lo)*(s[62+3*j]+s[63+3*j+1])*.5
    prior=s[98+j]*50
    count=s[19+j]*20
    for i in range([2,7,9,5,6,3][j]):
        present=s1.step(count-i-1)
        discounted=.4*s1(price)+s1(.6*price-.02*mid*(prior+i))
        sale_value+=s2(discounted-2000*(1-present))
required=1230*s[40]+880*s[41]+180*s[42]+210*(1-s[53])+160*s[25]+110*(2-cell)+160*(1-kit)
service=(s[5]-s[3])*220+.2*home_hi+600*(s[8]-s[6])
needed=s2(s1(required+service+30))
money=s2(s1(credits))

out=[Aff(bias=-120) for _ in range(44)]
def enabled(value,*conditions):
    return tr(value-1000*sum((1-q) for q in conditions))
def rule(priority,*conditions):
    return enabled(priority,*conditions)
def term(a,expr):
    out[a]+=expr

# Keep the early shopping list small. Tier 3 is the departure signal.
out[5]=Aff(bias=420)
out[18]= -120+rule(530,s2(s1.step((1-s[4])*300-8)))
out[19]=Aff(bias=405)
out[13]=Aff(bias=371)
out[9]= -120+rule(515,shield0)+rule(505,shield1)+rule(505,shield2,auger,1-tank0,have_cell,have_kit)
out[6]= -120+rule(489,auger,tank0)
out[14]= -120+rule(486,auger,1-have_cell)+rule(476,shield2+final,have_cell,1-two_cells)
out[15]= -120+rule(487,auger,1-have_kit)+rule(475,final,have_kit,1-two_kits)
out[16]= -120+rule(468,final,1-have_charge)+rule(460,final,have_charge,1-two_charges)
out[7]= -120+rule(472,final,hull0,s2(s1.step((credits-192)/10)))
out[8]= -120+rule(454,final,hold0+hold1)

# Deep-zone guidance takes effect once shallow targets are exhausted. A
# lower value detector may interpolate across neighboring destinations.
shallow=goals[0][2]
early=1-force_deep
def routed(value,zone,*gates):
    if zone==0:return enabled(value,shallow,early,*gates)
    return enabled(value,1-shallow,*gates)+enabled(value,shallow,force_deep,*gates)

for a,(uy,ux) in enumerate(directions):
    out[a]=Aff(bias=[-.4,.8,0,.1][a])
    for zone,(gx,gy,_) in enumerate(goals):
        diff=uy*(gy-relative_y)+ux*(gx-relative_x)
        local=near_pay if zone else nearby
        # Sign of the displacement to the selected block.
        term(a,13*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))
    term(a,5*routed(ore_dist[a],0,farm)+5*routed(pay_dist[a],1,farm))
    term(a,-2*tr(flagged[a])+.8*tr(open_next[a]))
term(1,rule(13,final))
# Depth-safe passage has precedence over the ordinary directional votes.
for j,(row,height) in enumerate(barriers):
    for delta,a_forward,approach in [(1,1,row-1),(-1,0,row+height)]:
        clear,sides=aperture[delta]
        # Only ascend a barrier when the mining destination is above it.
        if delta==1:
            crossing=within(approach,approach)
        else:
            if j==2:continue
            crossing=within(approach,approach)
        if delta==1:
            go=tr(crossing)
        for sign,a in [(-1,2),(1,3)]:
            diff=sign*(gap_goals[j]-relative_x)
            def cross(value,*conditions):
                if delta==1:return enabled(value,crossing,*conditions)
                # A miner in the deep zone only needs to climb the second
                # keel to get to an upper-lode destination.
                if j==0:return enabled(value,crossing,farm,shallow,early,*conditions)
                above=(row-goals[1][1])/2
                return tr(value-1000*(1-crossing+final+sum((1-q) for q in conditions))-1000*(1 if j==2 else 0)
                          -0*above)
            term(a,85*(cross(diff,1-clear)-cross(diff-1,1-clear)))
            # A seen opening beats a conjectured opening anywhere else.
            # Exact preference for the nearer of two visible gaps.
            g=sides[sign]-sides[-sign]
            term(a,190*(cross(150*g,1-clear)-cross(150*g-1,1-clear)))
        term(a_forward,cross(225,clear))
        if delta==1:
            out[24]+=cross(400,1-clear)
    if height==2:term(1,rule(225,within(row,row+1)))
out[4]= -100+8*(enabled(unseen-5,farm)-enabled(unseen-27,farm))
out[20]= -120+rule(495,need_cell)+rule(495,service_cell,farm)
out[21]= -120+rule(505,need_kit)
# Return under load when service or sale is due.
enough=tr.step((money+sale_value-needed)/15-1000*final)
out[31]= -120+rule(485,farm,full)+rule(482,farm,little_room,in_lode)+rule(487,farm,injured,1-have_kit)+rule(488,farm,low_margin)+485*enough
for j,priority in enumerate([0,8,7,4,5,3]):
    out[38+j]= -120+rule(270,final,no_halvine_room,late)+priority
# Hold on to Halvine for the depot.
out[38]=Aff(bias=-119)
''' +s[e:]
open(p,'w').write(s)
