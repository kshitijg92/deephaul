p='program_weights.py';s=open(p).read()
s=s.replace('weights["glob.0.weight"][4,4,1,1]=-.55','weights["glob.0.weight"][4,4,1,1]=-.572')
i=s.index('# A dense group');e=s.index('targets=[',i)
s=s[:i]+s[e:]
s=s.replace('            ranks=[(8,6),(10,10),(12,1)]','            ranks=[(8,6),(10,10),(12,1)] if r>0 else [(8,6),(12,1)]')
i=s.index('goals=[]')
s=s[:i]+'''# After the lode is surveyed, remaining cheap ore can still pay for a
# final shortfall. These broad fallback regions follow every rich target.
for br in (4,7):
    for c in range(4):
        # 'present' can be a count here. Clip to one in the global conv at
        # the representative block instead, preserving one exact winner.
        ix=4*br+c
        present=unit(8*60+ix)-unit(9*60+ix)
        targets[1].append((-100-br,br*8+4,c*8+4,8,present))
''' +s[i:]
s=s.replace('    shelf_target=Aff()','    shelf_target=Aff()\n    cheap_goal=Aff()').replace('        if cy<46:shelf_target+=chosen','        if cy<46:shelf_target+=chosen\n        if ch==8:cheap_goal+=chosen')
s=s.replace('search_ground,shelf_target))','search_ground,shelf_target,cheap_goal))')
s=s.replace('for zone,(gx,gy,_,_,searching,_) in enumerate(goals):','for zone,(gx,gy,_,_,searching,_,cheap) in enumerate(goals):')
s=s.replace('equipped=s1(1-s[35]-s[36])','equipped=s1(s[53])')
s=s.replace('    term(a,15*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))','''    term(a,15*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))
        if zone==1:
            # Once a fallback chunk is within local range, its direction
            # supersedes that of the center of the coarse destination.
            term(a,-15*(routed(diff,1,farm,cheap,near_any,1-local)-routed(diff-1,1,farm,cheap,near_any,1-local)))''')
i=s.index('    term(a,7*routed(ore_dist');e=s.index('    term(a,3*tr(1-risk',i)
s=s[:i]+'''    term(a,10*routed(ore_dist[a],0,farm)+10*routed(pay_dist[a],1,farm))
    term(a,10*routed(any_dist[a],1,farm,1-near_pay,goals[1][6]))
''' +s[e:]
s=s.replace('within(1,44),1-near_pay','within(1,28),1-near_pay')
s=s.replace('need_kit=s2(s1.step(55-hp))','need_kit=s2(s1.step(45-hp))')
i=s.index('margin1=');e=s.index('service_cell=',i)
s=s[:i]+'''stock=fuel+150*cell
mass_remainder=s[13]*680-800*s[14]
near_lift=s1.step(mass_remainder-40+.1)
base_margin=s1.step((home_hi+16-stock)/3)
lift_margin=s1.step((home_hi+y+15-stock)/3)
direct_margin=s1.step((s[16]*300+19-stock)/4)
direct_lift=s1.step((s[16]*300+y+20-stock)/4)
low_margin=(s2(base_margin)+s2(lift_margin+near_lift-1)+s2(direct_margin)+s2(direct_lift+near_lift-1))
''' +s[e:]
# Multiple true margins can sum to more than 1; cap before using in a gate.
# It is enough for the return rule to use their sum as OR, but keep the
# affordable-services gate multiplicative via the trunk instead.
s=s.replace('rule(488,farm,low_margin,1-recall)','488*(enabled(low_margin,farm,1-recall,can_service)-enabled(low_margin-1,farm,1-recall,can_service))')
s=s.replace('out[8]= -120+rule(518,hold0)+rule(510,hold1)','''out[8]= -120+rule(518,hold0)+rule(510,hold1)+rule(29,hold1,auger,s2(s1.step(hp-55)),s2(s1.step(fuel-130)))''')
# Use emergency descent only with enough shield to legally clear the gate.
s=s.replace('final=s2(s1(s[43]+s[44]))','''last_chance=s1.step(535-s[18]*3000)
emergency=s2(s[42] if False else s1(s[42])+last_chance-1)
final=s2(s1(s[43]+s[44]))+emergency''')
# Build Halvine fields directed at deposits ahead. No upward backtracking.
i=s.index('near_n=crop(');e=s.index('adjacent_mass=[]',i)
s=s[:i]+'''halvine_dir=[]
for dy,dx in directions:
    disks=[]
    for radius in (1,3,6,9):
        candidates=[tile("pay",yy,xx) for yy,xx in window if yy>=0
                    and abs(yy)+abs(xx)<=radius and yy*dy+xx*dx>0]
        if candidates:
            raw=sum(candidates)/262144
            disks.append(2*(crop(raw-.5)-crop(raw-1)))
    halvine_dir.append(sum(disks))
''' + s[e:]
i=s.index('out[4]= -100')
s=s[:i]+'''# Seek depot cargo when the rig can afford a short detour.
can_take_h=s2(s1.step(s[12]*680-65*(s[19]*20+1)+.25))
extra_fuel=s2(s1.step((stock-5*(119-y)-40)/6))
extra_ticks=s2(s1.step((s[18]*3000-6*(119-y)-45)/8))
for a in (1,2,3):
    term(a,20*enabled(halvine_dir[a],late,final,can_take_h,extra_fuel,extra_ticks))
''' +s[i:]
s=s.replace('out[32]=-120+final_block-8','''# Stow one more Halvine if one is immediately reachable.
for a in (1,2,3):
    for j in range(1,6):
        out[38+j]+=rule(280,final,late,can_take_h,no_halvine_room,adjacent_mass[a][3])
out[32]=-120+final_block-8''')
open(p,'w').write(s)
