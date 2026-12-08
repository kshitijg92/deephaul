p='program_weights.py'
code=open(p).read()
i=code.index('ore=[]')
e=code.index('flagged=',i)
code=code[:i]+'''# A sequence of binary Manhattan disks measures the nearest ore distance.
# Moving toward an ore shortens that distance by one regardless of its bearing.
local_radius=9
ore_dist=[]
for dy,dx in directions:
    disks=[]
    for radius in range(1,local_radius+1):
        cells=[tile("ore",yy,xx) for yy,xx in window
               if abs(yy)+abs(xx)<=radius and yy*dy+xx*dx>0]
        disks.append(1-crop(1-2*sum(cells)))
    ore_dist.append(sum(disks))
nearby=1-crop(1-2*sum(tile("ore",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=local_radius))
unseen=crop(sum(tile("unknown",yy,xx) for yy,xx in window if hypot(yy,xx)<=6.5))
'''+code[e:]
i=code.index('# Scalar conditions.')
code=code[:i]+'''# Assign potential destinations to 8x8 map blocks. A block can qualify as a
# known vein, a lone visible chunk, or unexplored ground. The linear layer
# picks the first available destination in a fixed cost order.
for f,ch in [(1,4),(2,0)]:
    weights["glob.0.weight"][f,ch,1,1]=1
def count_test(out_ch, in_ch, minimum):
    for c,b in [(out_ch,1-minimum),(out_ch+1,-minimum)]:
        weights["glob.2.weight"][c,in_ch,1:3,1:3]=16
        weights["glob.2.bias"][c]=b
count_test(4,1,1)
count_test(6,1,4)
count_test(8,2,20)
targets=[]
for r in range(9):
    for c in range(4):
        gy,gx=8*r+4,8*c+4
        travel=gy*.25+abs(gx-16)*.14
        for kind,channel,bonus in [("chunk",4,6),("vein",6,11),("explore",8,2)]:
            if r==8 and kind=="explore": continue
            score=bonus-travel
            index=4*r+c
            present=unit(channel*60+index)-unit((channel+1)*60+index)
            targets.append((score,gy,gx,kind,present))
claimed=Aff()
goal_x,goal_y=Aff(),Aff()
goal_below=[Aff() for _ in barriers]
for _,gy,gx,kind,present in sorted(targets,key=lambda t:(-t[0],t[1],t[2],t[3])):
    chosen=glob(present-claimed)
    claimed+=present
    goal_x+=gx*chosen
    goal_y+=gy*chosen
    for j,(r,h) in enumerate(barriers):
        if gy>=r:goal_below[j]+=chosen

'''+code[i:]
code=code.replace('low_margin=s2(s1.step((17-s[120]*300)/5))','''# Reserve another climb surcharge before picking up the chunk which crosses
# an 80 kg boundary. Cached route margins can predate a sale or a refuel.
home_hi=s[117]*1100
margin1=s1.step((home_hi+y+18-fuel-150*cell)/5)
margin2=s1.step((s[16]*300+1.15*y+26-fuel-150*cell)/5)
low_margin=s2(margin1+margin2)-s2(margin1+margin2-1)
service_cell=s2(s1.step((home_hi+16-fuel)/6))
recall=s2(s1(s[61]))
tank0=s2(s1(s[25]))
tank1=s2(s1(s[26]))
hull0=s2(s1(s[30]))
relative_x=s2(s1(x))
relative_y=s2(s1(y))''')
i=code.index('# Sell when the load')
e=code.index('# Logit rules',i)
code=code[:i]+'''# Estimate load receipts at the midpoint of the public price range.
ranges=[(350,1850),(10,40),(12,72),(30,180),(20,140),(80,480)]
cash_est=s1(credits)
for j,(lo,hi) in enumerate(ranges):
    cash_est+=s1(s[19+j]*20)*((hi+lo)/2)
required=1230*s[40]+880*s[41]+180*s[42]+210*(1-s[53])+110*(1-cell)+160*(1-kit)
enough_cash=s2.step((cash_est-s1(required)-250)/40)

'''+code[e:]
i=code.index('out[9]=')
e=code.index('for j,(row,h) in enumerate(barriers):',i)
code=code[:i]+'''out[9]= -100+rule(249,shield0)+rule(256,shield1)+rule(255,shield2,auger,1-tank0)
out[14]= -100+rule(240,auger,hold2,1-have_cell,shield2+final)+rule(235,final,have_cell,1-two_cells,tank1)
out[15]= -100+rule(248,auger,hold2,1-have_kit)+rule(234,final,have_kit,1-two_kits)
out[16]= -100+rule(238,final,1-have_charge)+rule(232,final,have_charge,1-two_charges)
out[7]= -100+rule(239,auger,hold2,hull0)
out[6]= -100+rule(254,auger,hold2,tank0)+rule(242,auger,hold2,tank1)

# Navigate toward the chosen block until a nearby ore is in view.
dx=goal_x-relative_x
dy=goal_y-relative_y
for a,diff in enumerate([-dy,dy,-dx,dx]):
    out[a]=Aff(bias=[-.5,.8,0,.1][a])
    step_toward=tr.step(diff-1-1000*(final+nearby))
    term(a,13*step_toward+5*enabled(ore_dist[a],farm))
    term(a,-2*tr(flagged[a])+.8*tr(open_next[a]))
    term(a,21*enabled(adj_h[a],late,final))
term(1,rule(13,final))
blocked=1-pass_below
'''+code[e:]
i=code.index('out[4]= -80')
e=code.index('for j in range(6):',i)
code=code[:i]+'''out[4]= -100+8*(enabled(unseen-5,farm)-enabled(unseen-27,farm))
out[20]= -100+rule(281,need_cell)+rule(275,service_cell,farm)
out[21]= -100+rule(282,need_kit)
out[31]= -100+rule(262,farm,full)+rule(257,farm,injured,1-have_kit)+rule(266,farm,low_margin)+rule(264,farm,low_fuel)+rule(260,farm,enough_cash,hold2)
'''+code[e:]
open(p,'w').write(code)
