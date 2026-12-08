p='program_weights.py';s=open(p).read()
s=s.replace('"deepore": {k:1 for k in range(13,19)},','''# Per-tile travel cost combines dig time, fuel and the scan likelihood.
    "travel": {0:2.8,9:22,12:24,21:15,22:3.8,24:3.0},''')
s=s.replace('"pay": {13:8,16:1,17:1,18:1}','"pay": {13:262144,14:1,15:1,16:512,17:256,18:1024}')
s=s.replace('"deepore":all_offsets','"travel":all_offsets')
s=s.replace('def resource_distance(name):','def resource_distance(name,cutoff=0):\n    def exists(cells):\n        v=sum(cells)\n        if cutoff:return crop(v/cutoff-.5)*2-crop(v/cutoff-1)*2\n        return 1-crop(1-2*v)')
s=s.replace('disks.append(1-crop(1-2*sum(cells)))','disks.append(exists(cells))').replace('any_local=1-crop(1-2*sum(tile(name,yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=local_radius))','any_local=exists([tile(name,yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=local_radius])')
s=s.replace('resource_distance("deepore")','resource_distance("pay")').replace('pay_dist,near_pay=resource_distance("pay")','pay_dist,near_pay=resource_distance("pay",256)')
i=s.index('aperture={}')
s=s[:i]+'''# Compare a straight lane with one- and two-column detours. At any
# particular row each alternative pays the cost of its horizontal moves.
# The same construction is rotated to support travel along either axis.
lane_saving={}
for forward,(uy,ux) in enumerate(directions):
    def lane_step(k,d):
        return tile("travel",uy*k+ux*d,ux*k-uy*d)
    for side in [-1,1]:
        alternatives=[]
        horizon=6
        for width in [1,2]:
            lateral=side*width
            saving=sum((lane_step(k,0)-lane_step(k,lateral))*(1-.10*(k-1)) for k in range(1,horizon+1))
            saving-=sum(lane_step(0,side*j)+1.7 for j in range(1,width+1))
            alternatives.append(saving)
        z,w=alternatives
        # Exact max over the two widths.
        lateral_action=directions.index((ux*side,-uy*side))
        lane_saving[forward,lateral_action]=crop(z)-crop(-z)+crop(w-z)
near_n=crop(sum(tile("pay",uy,ux) for uy,ux in directions)/1024)
adjacent_mass=[]
for uy,ux in directions:
    val=tile("pay",uy,ux)
    adjacent_mass.append([crop(val/lev-.5)*2-crop(val/lev-1)*2 for lev in (256,512,1024,262144)])
anchor_unknown=crop(sum(unit(unknown_c*49+yy*7+xx) for yy in (2,3) for xx in (2,3)))
'''+s[i:]
i=s.index('recall=s2(');e=s.index('late=within',i)
s=s[:i]+'''recall=s2(s1(s[61]))
recall_done=s2(s1(4*s[109]))
deep_enough=within(30,119)
# Buy a tank from the first sale. Continue working a good shallow market
# until the sale discount makes a trip to the lode more attractive.
t_price=(s[68]+s[69])*.5*60+12
c_price=(s[65]+s[66])*.5*30+10
t_good=s1.step((t_price-.72*(50*s[100])-39)/2)
c_good=s1.step((c_price-.56*(50*s[99])-30)/2)
poor=s2(1-t_good-c_good)
paid=s1.step((s[113]*10000-300)/10)
equipped=s1(1-s[25])
force_deep=s2(equipped-paid*0-t_good-c_good)
# A tank is a lasting phase marker in poor markets, including when the
# rig has spent the credits it previously earned.
low_room=[s2(s1.step(bound-remain)) for bound in (17,24,39,64)]
low_cargo=s2(s1.step(20*(s[20]+s[21])-1))
hold_big=s2(s1(1-s[35]-s[36]))
anchor_x=sum((s1.step(x-pos)-s1.step(x-pos-1)) for pos in (4,12,20,28))
anchor_y=sum((s1.step(y-pos)-s1.step(y-pos-1)) for pos in range(4,69,8))
at_anchor=s2(anchor_x+anchor_y-1)
''' +s[e:]
s=s.replace('110*(2-cell)','110*(1-cell)').replace('required=1230','required=1230')
i=s.index('out[8]=');e=s.index('# Deep-zone guidance',i)
s=s[:i]+'''out[13]=Aff(bias=399)
out[15]= -120+rule(516,auger,1-have_kit)+rule(489,final,have_kit,1-two_kits)
out[9]= -120+rule(505,shield0,auger)+rule(508,shield1)+rule(510,shield2,auger,have_cell,have_kit)
out[6]= -120+rule(512,auger,tank0)
out[14]= -120+rule(496,auger,1-have_cell,1-tank0)+rule(484,final,have_cell,1-two_cells)
out[16]= -120+rule(480,final,1-have_charge)+rule(475,final,have_charge,1-two_charges)
out[7]= -120+rule(488,final,hull0,s2(s1.step((credits-193)/10)))
out[8]= -120+rule(470,final,hold0+hold1)
''' +s[e:]
s=s.replace('term(1,rule(13,final))','''# Follow a cheaper, safer shaft when its savings repay the lateral dig.
# A clipped score keeps known barrier crossings and supplies in control.
for a in (2,3):
    gain=lane_saving[1,a]-1
    term(a,3*(enabled(gain,final)-enabled(gain-22,final)))
term(1,rule(8,final))''')
s=s.replace('out[4]= -100+8*(enabled(unseen-5,farm)-enabled(unseen-27,farm))','''out[4]= -100+8*(tr(unseen-5)-tr(unseen-27))
out[4]+=220*(enabled(anchor_unknown-17,at_anchor,farm)-enabled(anchor_unknown-18,at_anchor,farm))
''')
i=s.index('sell_trip=');e=s.index('for j,priority',i)
s=s[:i]+'''sell_trip=(rule(485,farm,full)+rule(487,farm,injured,1-have_kit)+
           rule(488,farm,low_margin)+rule(490,farm,empty_tank,1-have_cell)+485*enough)
# Return when a valuable chunk by the rig is too heavy for the remaining
# space. Cheap cargo can be cleared to take the nearby high-value ore.
blocked_ore=Aff()
for adj in adjacent_mass:
    for flag,low in zip(adj[:3],low_room[:3]):
        blocked_ore+=rule(485,farm,in_lode,flag,low)
out[31]=-120+sell_trip+blocked_ore
for j in (1,2):
    out[38+j]=-120+blocked_ore+rule(65,farm,in_lode,low_cargo,near_pay)
''' +s[e:]
s=s.replace('    out[38+j]= -120+rule(270,final,no_halvine_room,late)+priority','    out[38+j]+=rule(270,final,no_halvine_room,late)+priority')
open(p,'w').write(s)
