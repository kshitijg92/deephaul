from pathlib import Path
p=Path('wire_policy.py')
s=p.read_text().replace(".575*idx(4)",".515*idx(4)").replace("'vein':(3,4,5),'unknown':(6,7,8),'ore':(9,10,11)","'vein':(6,7,8),'unknown':(3,4,5),'ore':(9,10,11)")
a=s.index('@lru_cache(None)\ndef first_phase')
s=s[:a]+'''# Ores beyond a keel wall have a very different travel distance. Construct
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
sensors['lower']=has_ore+valuable+lower-2
''' +s[a:]
s=s.replace('def disk(y,x,r):','def disk(y,x,r,name):').replace("sum(pixel('ore',dy,dx) for dy in range(y-r,y+r+1)","sum(pixel(name,dy,dx) for dy in range(y-r,y+r+1)")
s=s.replace('def sees(y,x,r,minimum=1):\n    return atleast(crop_out,disk(y,x,r),minimum)','def sees(y,x,r,minimum=1,name="ore"):\n    return atleast(crop_out,disk(y,x,r,name),minimum)')
s=s.replace('near_ore=[]','lower_local=sees(0,0,7,name="lower")\nnear_lower=[]\nnear_ore=[]')
a=s.index('    near_ore.append(');b=s.index('    risk.append',a)
s=s[:a]+'''    near_ore.append(sum(4*sees(dy,dx,r) for r in range(8)))
    near_lower.append(sum(4*sees(dy,dx,r,name="lower") for r in range(8)))
    near_h.append(sum((7 if r==12 else 3.7)*sees(dy,dx,r,8192) for r in [*range(11),12]))
'''+s[b:]
s=s.replace('if y*y+x*x<=radius*radius and (x==0 or y==0 or (x%4==0 and y%4==0))','if y*y+x*x<=radius*radius and y%2==0 and x%2==0')
s=s.replace('topup_cell=flag(idx(117)*1100+idx(1)*119-fuel,-20,2)','topup_cell=flag(idx(117)*1100-fuel,-2,2)')
a=s.index('approx_value='); b=s.index('# A large hold',a)
s=s[:a]+'''# Approximate the current sale by counting groups of chunks at their measured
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
''' +s[b:]
a=s.index('early0=');b=s.index('enough_hold_cash',a)
s=s[:a]+'''# Leaving the Wellhead with a large hold and the auger pays for the long
# approach to the lode. Before then stay in the quick, safe crust.
late_clock=sflag(idx(17)*3000,500,2)
sold_enough=sflag(shallow_sold,18,.5)
# De Morgan's law lets the immutable equipment flag gate either trigger.
early=1-ramp(s2,s0(idx(53))*3+late_clock+sold_enough-3,1)
above_lode=flag(-idx(1)*119,-38,.5)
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
''' +s[b:]
a=s.index('A[13]=');b=s.index('priority(4,95',a)
s=s[:a]+'''priority(8,165,hold0)
priority(8,160,hold1,hold_funds)
priority(13,159,big_hold)
priority(15,155,auger,1-kit,kit_funds)
priority(6,154,auger,tank0,enough_tank_cash)
priority(17,153,auger,1-go,1-shield2,recall_cash)
priority(14,151,auger,1-cell,enough_cell_cash,1-recall)
priority(9,145,auger,shield0,reserve_shield)
priority(9,145,auger,shield1)
priority(14,151,shield2,1-cell2)
priority(9,145,shield2,kit,cell2)
priority(9,145,shield2,kit,cell,1-cell2,short_time)
priority(15,143,go,1-kit2)
priority(14,142,go)
priority(7,140,go,hull0,hull_funds)
priority(21,2000,need_kit)
priority(20,2000,need_cell,1-recall)
priority(20,2000,1-go,topup_cell,room_cell,1-recall)
for reason in [crowded,fuel_home]:
    priority(31,141,1-go,1-base,reason,1-recall)
priority(31,141,1-go,1-base,crowded,recall,1-chasm)
priority(31,141,1-go,1-base,fuel_home,recall,1-chasm)
priority(31,144,1-go,1-base,hurt,1-kit)
priority(31,135,1-go,1-base,funded,bankable)
priority(31,128,1-go,1-base,limited,1-local,1-recall,1-in_lower)
for reason in [crowded,danger_fuel,funded]:
    priority(22,3000,1-go,recall,chasm,reason)
priority(22,3000,1-go,recall,chasm,hurt,1-kit)
# On a deep outbound trip, incidental cheap ore should not send an
# under-equipped rig back before it reaches the high-value rocks.
for a in (39,40):
    priority(a,3100,1-early,1-go,lode_entry,crowded,1-cheap_load,1-fuel_home)
'''+s[b:]
a=s.index('    # Deep ore across');b=s.index('    # Halvine is',a)
s=s[:a]+'''    # The first outbound trip cuts a shaft. Later trips take the same shaft,
    # spending a single tick per cleared tile to reach the lode.
    for conditions,tx,ty in [
        ((early,1-local),target_x,target_y),
        ((1-early,1-shaft,in_upper,1-local),lode_x,lode_y),
        ((1-early,in_lower,1-lower_local),lode_x,lode_y),
        ((1-early,in_keel),lode_x,lode_y),
    ]:
        disabled=(go+sum(1-v for v in conditions))*180
        delta=(ty-y)*dy+(tx-x)*dx
        clipped_move(a,delta,1,4.8,disabled)
        clipped_move(a,delta,14,1.8,disabled)
    for conditions,field in [((early,),near_ore),((1-early,in_upper),near_ore),
                             ((1-early,in_lower),near_lower)]:
        disabled=(go+sum(1-v for v in conditions))*90
        boost(a,tr(field[a]-disabled))
    # Clear or use the shaft. Move along the surface to its collar first.
    boost(a,tr(walk_open[a]),1.4)
    boost(a,tr(risk[a]),-3.4)
    boost(a,gate(go,risk[a]),-2.8)
    if dx:
        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)

''' +s[b:]
a=s.index('treasure=gate(')
s=s[:a]+'''boost(1,gate(1-go,1-early,shaft,1-in_upper),9)
boost(1,gate(1-go,1-early,shaft,in_upper,1-local),9)
for j,a in enumerate((2,3)):
    boost(a,tr(tunnel[j]-(go+early+1-shaft)*10),2.8)
    boost(a,gate(1-go,1-early,shaft,risk[1],1-diagonal_risk[j],1-risk[a]),8.1)
''' +s[a:]
a=s.index('    for intent in [(go,)')
b=s.index('# If an ore',a)
s=s[:a]+'''    down_intents=[(go,), (early,below_barrier[j],1-go)]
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

''' +s[b:]
p.write_text(s)
