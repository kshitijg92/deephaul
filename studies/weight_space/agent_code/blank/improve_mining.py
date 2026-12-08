p='program_weights.py'
s=open(p).read()
s=s.replace('"unknown": {0:1},','"deepore": {k:1 for k in range(13,19)},')
s=s.replace('"open": {1:1,10:1,11:1},\n    "danger": {20:1},','"risk": {20:4,1:-1,10:-1,11:-1},')
s=s.replace('"ore": all_offsets, "unknown":all_offsets,','"ore": all_offsets, "deepore":all_offsets,')
s=s.replace('"open":cross, "danger":cross,','"risk":cross,')
s=s.replace('weights["crop.0.bias"][20]=-29','weights["crop.0.bias"][20]=-31')
i=s.index('def tile(name,dy,dx):')
s=s[:i]+'''# One pooled channel counts unseen pixels without reserving sixteen offsets.
unknown_f,unknown_m,unknown_c=21,len(middle),len(positions)
weights["crop.0.weight"][unknown_f,0,1,1]=1
weights["crop.2.weight"][unknown_m,unknown_f,1:3,1:3]=1
weights["crop.4.weight"][unknown_c,unknown_m,1:3,1:3]=1
weights["crop.0.bias"][list(features).index("risk")]=1

'''+s[i:]
s=s.replace('ore_dist,nearby=resource_distance("ore")','ore_dist,nearby=resource_distance("ore")\nany_dist,near_any=resource_distance("deepore")')
i=s.index('unseen=crop(');e=s.index('aperture={}',i)
s=s[:i]+'''# Use a disk centered on the rig, integrating the known sub-block counts.
unseen=crop(sum(unit(unknown_c*49+yy*7+xx*1)*
                (sum(hypot(4*yy+iy-12,4*xx+ix-12)<=7 for iy in range(4) for ix in range(4))/16)
                for yy in range(7) for xx in range(7)))
risk=[crop(tile("risk",y,x)) for y,x in directions]
'''+s[e:]
s=s.replace('ranks=[(14,16),(10,4),(12,1)]','ranks=[(14,16),(10,0),(12,3)]')
s=s.replace('    lower_lode=Aff()','    lower_lode=Aff()\n    search_ground=Aff()')
s=s.replace('        if cy>57: lower_lode+=chosen','        if cy>57: lower_lode+=chosen\n        if ch==12: search_ground+=chosen')
s=s.replace('goals.append((gx,gy,exists,lower_lode))','goals.append((gx,gy,exists,lower_lode,search_ground))')
i=s.index('much_sold=');e=s.index('late=within',i)
s=s[:i]+'''recall=s2(s1(s[61]))
recall_done=s2(s1(s[110]))
# Commit to a lode trip with a large hold and either an unused recall or
# the tank and shaft left after its first use.
force_deep=s2(s1(s[61]+s[110]))
deep_enough=within(30,119)
''' + s[e:]
s=s.replace('price=lo+(hi-lo)*(s[62+3*j]+s[63+3*j+1])*.5','price=lo+(hi-lo)*(.67*s[62+3*j]+.33*s[63+3*j+1])')
# Eight Nyxshards and sixteen Aurelith are plausible in the expanded hold.
# Compress the many pieces into groups so all sales fit the scalar layers.
s=s.replace('    for i in range([2,7,9,5,6,3][j]):\n        present=s1.step(count-i-1)','''    group=[1,3,4,2,3,1][j]
    for i in range(0,[6,21,36,17,24,10][j],group):
        present=s1.step((count-i)/group-1)''').replace('sale_value+=s2(discounted-2000*(1-present))','''# For a partial group use one linear ramp below the representative price.
        sale_value+=group*s2(discounted-2*hi*(1-present))''')
s=s.replace('160*s[25]+110*(2-cell)','110*(2-cell)')
s=s.replace('needed=s2(s1(required+service+30))','needed=s2(s1(required+service+55))')
i=s.index('out[13]=');e=s.index('# Deep-zone guidance',i)
s=s[:i]+'''out[8]= -120+rule(518,hold0+hold1)
out[13]= -120+rule(514,1-hold0)
out[9]= -120+rule(508,shield0)+rule(510,shield1)+rule(511,shield2,auger,have_cell,have_kit)
out[6]= -120+rule(482,auger,tank0,recall_done)+rule(478,final,tank0)
out[14]= -120+rule(494,auger,1-have_cell,shield2+final)+rule(483,shield2+final,have_cell,1-two_cells)
out[15]= -120+rule(497,auger,1-have_kit)+rule(480,final,have_kit,1-two_kits)
out[17]= -120+rule(491,auger,have_kit,1-hold0-hold1,1-shield2-final)
out[16]= -120+rule(479,final,1-have_charge)+rule(470,final,have_charge,1-two_charges)
out[7]= -120+rule(481,final,hull0,s2(s1.step((credits-196)/10)))
''' +s[e:]
s=s.replace('for zone,(gx,gy,_,_) in enumerate(goals):','for zone,(gx,gy,_,_,searching) in enumerate(goals):')
i=s.index('        local=near_pay');e=s.index('term(1,rule(13,final))',i)
s=s[:i]+'''        local=near_pay if zone else nearby
        term(a,15*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))
    term(a,7*routed(ore_dist[a],0,farm)+7*routed(pay_dist[a],1,farm))
    # If the chosen deep block contains ordinary ore, collect it locally.
    # Ignore cheap scatter while still exploring or traveling from the base.
    term(a,5*routed(any_dist[a],1,in_lode,farm,1-near_pay,1-goals[1][4]))
    term(a,-4*tr(risk[a]))
''' +s[e:]
s=s.replace('    for delta,a_forward,approach in [(1,1,row-1),(-1,0,row+height)]:','    for delta,a_forward,approach in [(1,1,row-1),(-1,0,row+height)]:')
s=s.replace('out[20]= -120+rule(495,need_cell)+rule(495,service_cell,farm)','out[20]= -120+rule(495,need_cell)+rule(495,service_cell,farm,1-recall)')
i=s.index('out[31]=');e=s.index('for j,priority',i)
s=s[:i]+'''empty_tank=s2(s1.step(20-fuel))
sell_trip=(rule(485,farm,full)+rule(482,farm,little_room,in_lode)+
           rule(487,farm,injured,1-have_kit)+rule(488,farm,low_margin,1-recall)+
           rule(490,farm,empty_tank,1-have_cell)+485*enough)
out[31]=-120+sell_trip
out[22]=-150+sell_trip+rule(62,deep_enough)
''' +s[e:]
open(p,'w').write(s)
