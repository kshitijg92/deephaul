from pathlib import Path
p=Path('wire_policy.py')
s=p.read_text()
s=s.replace("lode_x,lode_y,lode_below,has_lode=destination",'''valuable_ch=gl0(conv((idx(5)-.675*idx(4))*16))
sector['valuable']=atleast(gl2,pool2(valuable_ch),.04,.012)
lode_x,lode_y,lode_below,has_lode=destination''')
s=s.replace("{'premium':(0,1,2),'vein':(6,7,8),'unknown':(3,4,5),'ore':(9,10,11)}","{'valuable':(0,0,0),'premium':(1,2,3),'unknown':(4,5,6),'ore':(7,8,9)}")
a=s.index("sensors={");b=s.index('@lru_cache(None)\ndef first_phase',a)
s=s[:a]+'''# The travel map represents the cost of entering each cell. Keel and the
# edge rule out a candidate route. Scanned hazards impose a detour cost.
ore_any=crop0(conv(ore_codes))
high=atleast(crop0,conv(idx(25)),.55,.045)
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
    'shallow':ore_any+.65*high+.35*crop0(conv(idx(15)))+.22*halo-12*deeper(48),
    'deep': .55*ore_any+2*high+2*rare+5*nyx+.3*halo
            -15*(1-deeper(46)+deeper(70))+32*h,
    'cost':5*haz+35*wall+.14*dig,
    'survey':crop0(sum(conv(idx(0)+diggable-idx(19),dy,dx)
                       for dy in (-1,0,1) for dx in (-1,0,1))),
    'pass':crop0(conv(sum(idx(j) for j in range(1,9))+idx(10)+idx(11)+.012*idx(0))),
    'mass':crop0(conv(idx(26)*65)),
}
''' +s[b:]
a=s.index('@lru_cache(None)\ndef disk');b=s.index('# Scalar circuits',a)
s=s[:a]+'''def sensor_patch(name,offsets):
    return sum(pixel(name,y,x) for y,x in offsets)

# Each endpoint gets an approximate log of a distance-weighted sum of ore.
# For an isolated chunk, a step toward it raises the potential by one. A
# group of profitable chunks attracts the rig from farther away.
def potential(name,cy,cx,breaks):
    density=sum(pixel(name,y,x)*(.5**(abs(y-cy)+abs(x-cx)))
                for y in range(-12,13) for x in range(-12,13))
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
fields={}
for name,radius,breaks in [('shallow',2,(.02,.08,.32,1.28,5.12)),
                           ('deep',3,(.012,.048,.192,.768,3.072,12.288))]:
    fields[name]={q:potential(name,*q,breaks) for q in endpoints(radius)}
cost={q:crop_out(pixel('cost',*q)) for q in endpoints(3) if q!=(0,0)}
risk=[atleast(crop_out,pixel('cost',*q),4,.5) for q in directions]
walk_open=[1-ramp(crop_out,pixel('cost',*q),.14) for q in directions]
diagonal_risk=[atleast(crop_out,pixel('cost',1,dx),4,.5) for dx in (-1,1)]
up_diagonal=[atleast(crop_out,pixel('cost',-1,dx),4,.5) for dx in (-1,1)]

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
                         for d in range(1,13))
    return ramp(crop_out,right_minus_left+.0003,.001)
gap_right_down=gap_side(1)
gap_right_early=gap_side(2)
gap_right_up=gap_side(-1)

''' +s[b:]
s=s.replace("fuel_slack=fuel+450*idx(58)+idx(1)*(119*6)-119*6","fuel_slack=fuel+450*idx(58)+idx(1)*(119*8)-119*8")
s=s.replace("sflag(fuel_slack,50,5)","sflag(fuel_slack,100,5)")
s=s.replace("remaining=160*(1-kit0)+110*(2-cell0-second_cell0)+210*(1-s0(idx(53)))","third_cell0=sflag(idx(58)*3,3,.5)\nremaining=160*(1-kit0)+110*(3-cell0-second_cell0-third_cell0)+210*(1-s0(idx(53)))")
s=s.replace('deep_ready=atleast(s2,(recall0+used0)*3+s0(idx(53)),4,1)','deep_ready=atleast(s2,(recall0+used0)*3+s0(idx(53))+sflag(idx(17)*3000,710,2),4,1)')
s=s.replace('auger=direct(53)','auger=direct(53)\nfree_space=carry(s0(capacity-mass))')
s=s.replace('priority(13,159,big_hold)','priority(13,159,big_hold,recall0 if False else recall)\npriority(13,159,big_hold,deep_later)\npriority(13,159,big_hold,launch_cash)')
s=s.replace('priority(17,154,auger,1-go,1-launch_cash,recall_cash)','priority(17,162,big_hold,1-go,1-launch_cash,recall_cash)')
s=s.replace('priority(15,155,auger,1-kit,kit_funds,1-launch_cash)','priority(15,155,big_hold,1-kit,kit_funds,1-launch_cash,recall)\npriority(15,155,big_hold,1-kit,kit_funds,1-launch_cash,deep_later)')
s=s.replace('priority(13,159,big_hold,recall0 if False else recall)','priority(13,159,big_hold,recall)')
s=s.replace('priority(31,128,1-go,1-base,limited,1-local,1-recall,1-in_lower)','priority(31,128,1-go,1-base,limited,1-deep_local,1-recall,1-early)')
a=s.index('# A nearby ore');b=s.index('# While crossing',a)
s=s[:a]+'''# Look ahead along short, non-backtracking paths. Each route receives the
# potential gain at its endpoint minus the costs of all traversed cells.
# Positive routes vote for their first primitive. Impassable paths contribute
# nothing, and a safe approach around a hazard can beat a direct flagged dig.
def route_votes(name,max_steps,disabled):
    V=fields[name]
    def visit(first,last,pos,paid,depth):
        gain=V[pos]-V[0,0]
        advantage=gain-paid
        boost(first,tr(advantage-disabled*180),[0,2.3,1.5,1.25][depth])
        if depth==max_steps:return
        for step,(dy,dx) in enumerate(directions):
            if step==(last^1):continue
            q=(pos[0]+dy,pos[1]+dx)
            visit(first,step,q,paid+cost[q]+.105,depth+1)
    for a,q in enumerate(directions):
        visit(a,a,q,cost[q]+.105,1)

route_votes('shallow',2,go+1-early)
# Deep goals start at row 46. The same field contains only Halvine in the
# core, so it serves both the financed lode trip and a well-reserved detour.
route_votes('deep',3,go+early+1-in_upper-in_lower-in_keel)
route_votes('deep',3,2-chase0-halvine)

for a,(dy,dx) in enumerate(directions):
    for conditions,tx,ty in [
        ((early,),target_x,target_y),
        ((1-early,1-shaft),lode_x,lode_y),
    ]:
        disabled=(go+sum(1-v for v in conditions))*180
        delta=(ty-y)*dy+(tx-x)*dx
        # A small global vote breaks local ties and leads to the next sector
        # as soon as the nearby ore has been exhausted.
        clipped_move(a,delta,1,1.4,disabled)
        local_flag=local if tx is target_x else deep_local
        clipped_move(a,delta,1,3.8,disabled+local_flag*180)
        clipped_move(a,delta,14,1.1,disabled+local_flag*180)
    boost(a,tr(walk_open[a]),.85)
    boost(a,tr(risk[a]),-1.9)
    boost(a,gate(go,risk[a]),-4)
    if dx:
        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)
        clipped_move(a,(6-x)*dx,1,22,(1-go+1-surface)*180)

    angled=(fish_y-y)*dy+(fish_x-x)*dx
    inhibit=(2-fish0-has_fish+halvine)*180
    clipped_move(a,angled,1,5,inhibit)
    clipped_move(a,angled,12,1.8,inhibit)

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

''' +s[b:]
a=s.index('    if j==1:\n        down_intents.extend');b=s.index('    for intent in down_intents:',a)
s=s[:a]+'''    down_intents.append((1-early,lode_below[j],1-go))
    up_intents.append((1-early,1-lode_below[j]))
''' +s[b:]
a=s.index('# A full final cargo');b=s.index('def write():',a)
s=s[:a]+'''# Admission tests the ore mass of the next tile. Release the cheapest
# available chunk whenever that test blocks the downward route.
for a,score in [(33,132),(34,131),(36,130),(35,129),(37,128),(32,126)]:
    blocked=atleast(tr,below_mass-free_space-(1-go)*100,1,.5)
    boost(a,blocked,90+score)

''' +s[b:]
p.write_text(s)
