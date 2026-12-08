p='program_weights.py';s=open(p).read()
s=s.replace('weights["glob.2.bias"][ch]=1','''weights["glob.2.bias"][ch]=1
            known_channel=16+ch
            weights["glob.2.weight"][known_channel,f,1+r,1+c]=-1
            weights["glob.2.weight"][known_channel,3,1+r,1+c]=-16
            weights["glob.2.bias"][known_channel]=1''')
i=s.index('    for c in [2,5,1,6,0,7]:');e=s.index('    gap_goals.append',i)
s=s[:i]+'''    for confirmed in [True,False]:
        for c in [2,5,1,6,0,7]:
            r=row//4
            ch=(2-h)*4+(r%2)*2+c%2+16*confirmed
            possible=unit(ch*60+(r//2)*4+c//2)
            gx+=(4*c+2)*glob(possible-claimed)
            claimed+=possible
''' + s[e:]
s=s.replace('block_threshold(14,4,1,8192)','''block_threshold(14,4,1,8192)
# A dense group can still be worth visiting at a low unit price.
weights["glob.2.weight"][14:16,2,1:3,1:3]=16/4''')
# Use a sharp integer test for the count bonus (avoid fractional winner).
s=s.replace('weights["glob.2.weight"][14:16,2,1:3,1:3]=16/4','''weights["glob.2.weight"][14:16,2,1:3,1:3]=16
weights["glob.2.bias"][14:16]=[-3,-4]''')
s=s.replace('ranks=[(14,16),(10,0),(12,3)]\n            if r==8:ranks=ranks[:2]','ranks=[(14,13),(12,3)]')
s=s.replace('    search_ground=Aff()','    search_ground=Aff()\n    shelf_target=Aff()')
s=s.replace('        if ch==12: search_ground+=chosen','        if ch==12: search_ground+=chosen\n        if cy<46:shelf_target+=chosen')
s=s.replace('lower_lode,search_ground))','lower_lode,search_ground,shelf_target))').replace('for zone,(gx,gy,_,_,searching) in enumerate(goals):','for zone,(gx,gy,_,_,searching,_) in enumerate(goals):')
i=s.index('t_good=');e=s.index('low_room=',i)
s=s[:i]+'''# Prices and counts are integral. The half-unit offset keeps both phases
# strictly binary even after the scalar input normalization.
t_good=s1.step(3*(t_price-50*s[100]-40)+.5)
c_good=s1.step(3*(c_price-50*s[99]-31)+.5)
equipped=s1(1-s[35]-s[36])
deep_market=s2(equipped-t_good-c_good)
force_deep=deep_market
''' +s[e:]
i=s.index('out[13]=');e=s.index('# Deep-zone guidance',i)
s=s[:i]+'''out[8]= -120+rule(518,hold0)+rule(510,hold1)
out[13]= -120+rule(516,1-hold0)
out[9]= -120+rule(503,shield0,auger,hold_big)+rule(507,shield1)+rule(510,shield2,auger,have_cell,have_kit)
out[6]= -120+rule(495,auger,hold_big,tank0)+rule(480,auger,hold_big,s2(s1(s[26])),recall_done)
out[15]= -120+rule(500,auger,hold_big,1-have_kit)+rule(486,final,have_kit,1-two_kits)
out[14]= -120+rule(491,auger,hold_big,1-have_cell)+rule(482,final,have_cell,1-two_cells)
out[17]= -120+rule(504,auger,hold_big,1-have_cell,tank0,1-shield2-final)
out[16]= -120+rule(479,final,1-have_charge)+rule(475,final,have_charge,1-two_charges)
out[7]= -120+rule(487,final,hull0,s2(s1.step((credits-193)/10)))
''' +s[e:]
s=s.replace('    term(a,5*routed(any_dist[a],1,in_lode,farm,1-near_pay,1-goals[1][4]))','''    term(a,7*routed(any_dist[a],1,in_lode,farm,1-near_pay,1-goals[1][4]))
    term(a,7*routed(any_dist[a],1,within(32,43),farm,goals[1][5],1-near_pay,1-goals[1][4]))''')
s=s.replace('term(1,rule(8,final))','''    term(a,2*(routed(gain-2,1,farm,within(1,44),1-near_pay)-routed(gain-21,1,farm,within(1,44),1-near_pay)))
term(1,rule(8,final))''')
i=s.index('sell_trip=');e=s.index('for a in range(44):',i)
s=s[:i]+'''liquid=s2(s1.step((credits-18)/2)+s1.step(s[13]*680-1))
can_service=liquid-s2(s1.step((credits-18)/2)+s1.step(s[13]*680-1)-1)
sell_trip=(rule(485,farm,full)+rule(487,farm,injured,1-have_kit,can_service)+
           rule(488,farm,low_margin,1-recall)+rule(490,farm,empty_tank,1-have_cell)+485*enough)
blocked_ore=Aff()
for adj in adjacent_mass:
    for flag,low in zip(adj[:3],low_room[:3]):
        blocked_ore+=rule(485,farm,in_lode,flag,low)
out[31]=-120+sell_trip+blocked_ore
out[22]=-150+sell_trip+blocked_ore+rule(62,deep_enough)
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
out[32]=-120+final_block-8
out[38]=Aff(bias=-120)
''' +s[e:]
open(p,'w').write(s)
