from pathlib import Path
p=Path('wire_policy.py')
s=p.read_text()
s=s.replace("(0,1,2,3),{'vein':(0,0,1,2),'ore':(3,3,4,6),'unknown':(3,3,5,7)}","(0,1,2,3,4,5),{'vein':(0,0,1,2,3,4),'ore':(3,3,4,6,8,9),'unknown':(3,3,5,7,8,9)}")
# 24 new global slots: free 8 by surveying only the main lower core band.
s=s.replace('for y in (13,14,12):','for y in (13,14):')
s=s.replace("if global_out.n>=128:break","if global_out.n>=128:break")
s=s.replace("'survey':crop0(conv(idx(0)+diggable-idx(19)-ore_codes)),","'survey':crop0(sum(conv(idx(0)+diggable-idx(19),dy,dx) for dy in (-1,0,1) for dx in (-1,0,1))),")
s=s.replace("'open':crop0(conv(idx(1)+idx(10)+idx(11))),","'open':crop0(conv(idx(1)+idx(10)+idx(11))),\n    'column':crop0(sum(conv(idx(1),dy,0) for dy in (-1,0,1))),")
s=s.replace("sensors['lower']=has_ore+valuable+lower-2","shelf=deeper(32)-deeper(46)\nsensors['lower']=has_ore+valuable+shelf-1-2*(1-shelf-lower)")
s=s.replace('for r in [*range(11),12]','for r in [0,1,2,3,4,5,6,8,10,12]')
i=s.index('    pts=[(y,x)');j=s.index('down_ok=',i)
s=s[:i]+'''    pts=[(0,0)] if radius<4 else [(0,0),(0,-4),(0,4),(-4,0),(4,0)]
    return atleast(crop_out,sum(pixel('survey',y,x) for y,x in pts),1)

survey_near=survey(1)
survey_area=survey(5)
''' +s[j:]
s=s.replace("up_ok=crop_out(pixel('pass',-1,0))","up_ok=crop_out(pixel('pass',-1,0))\ndown2_ok=crop_out(pixel('pass',2,0))")
s=s.replace('gap_right_down=gap_side(1)','gap_right_down=gap_side(1)\ngap_right_early=gap_side(2)')
s=s.replace("saving=sum(pixel('open',k,dx)-pixel('open',k,0) for k in range(1,7))\n    tunnel.append(crop_out(saving-1.8))","saving=pixel('column',2,dx)-pixel('column',2,0)\n    tunnel.append(crop_out(saving-.8))")
s=s.replace("diagonal_risk=[crop_out(pixel('risk',1,dx)) for dx in (-1,1)]","diagonal_risk=[crop_out(pixel('risk',1,dx)) for dx in (-1,1)]\nup_diagonal=[crop_out(pixel('risk',-1,dx)) for dx in (-1,1)]")
s=s.replace('band=[]','band=[]\napproach=[]')
s=s.replace('    band.append(carry(', '    approach.append(carry(sflag(idx(1)*119,first-2,.5)-sflag(idx(1)*119,first-1,.5)))\n    band.append(carry(')
s=s.replace('for count_at in range(group,limit+1,group):','for count_at in range(group,limit+1,group if ore_index>=3 else group*2):')
s=s.replace('*(group*.72)','*((group if ore_index>=3 else group*2)*.72)')
i=s.index('balance=s0(');j=s.index('bankable=',i)
s=s[:i]+'''balance=s0(credits+3000-owed)
second_cell0=sflag(idx(58)*3,2,.5)
remaining=160*(1-kit0)+110*(2-cell0-second_cell0)+210*(1-s0(idx(53)))
treasury=balance-3000-remaining
launch_cash=atleast(s2,treasury,0,.5)
funded=atleast(s2,treasury+sale+s0(hp*2)-200-85,0,5)
close_cash=atleast(s2,treasury,-325,5)
''' +s[j:]
i=s.index('late_clock=');j=s.index('above_lode=',i)
s=s[:i]+'''# Keep the first lode trip insured. One recall takes a full hold past both
# the cargo lift surcharge and the ring hazards on the return route.
recall0=s0(idx(61))
used0=sflag(idx(109),.25,.1)
kit_hist=s0(idx(53))+kit0
deep_ready=atleast(s2,(recall0+used0)*3+kit_hist,5,1)
# A used recall stays recorded even after a repair kit has been spent.
deep_later=carry(used0)
early=1-deep_ready
''' +s[j:]
# 'early' must stay stable on an expedition after using its kit.
s=s.replace("deep_ready=atleast(s2,(recall0+used0)*3+kit_hist,5,1)","deep_ready=atleast(s2,(recall0+used0)*3+s0(idx(53)),4,1)")
s=s.replace('chasm=flag(idx(1)*119,30,.5)','chasm=flag(idx(1)*119,30,.5)\nabove_keel=flag(-idx(1)*119,-30,.5)\nnonempty_till=flag(credits,100)\nkit3=flag(idx(59)*3,3,.5)\nsolvent_hp=flag(credits+5*mass,110,5)')
a=s.index('priority(18,171');b=s.index('for reason in [crowded,fuel_home]',a)
s=s[:a]+'''priority(18,176,fuel_gap)
priority(8,165,hold0)
priority(8,160,hold1,hold_funds)
# The first recall is part of the lode expedition. Save it until the auger
# is equipped. The opening purchases keep enough credits for base services.
priority(13,159,big_hold)
priority(15,155,auger,1-kit,kit_funds,1-launch_cash)
priority(17,154,auger,1-go,1-launch_cash,recall_cash)
priority(6,151,auger,tank0,enough_tank_cash,deep_later,1-close_cash)
priority(14,150,auger,1-cell,enough_cell_cash,deep_later,1-close_cash)
# Bank the complete expedition price before buying the shield line. This
# keeps working capital available for repairs and refuelling between sales.
priority(9,162,launch_cash,1-go)
priority(15,159,go,1-kit)
priority(14,158,go,1-cell2)
priority(15,157,go,1-kit2)
priority(14,156,go,cell2)
priority(7,154,go,hull0,hull_funds)
priority(15,152,go,1-kit3)
priority(6,151,go,tank0,enough_tank_cash)
priority(21,2000,need_kit)
priority(20,2000,need_cell,go)
priority(20,2000,need_cell,1-recall)
priority(20,2000,1-go,topup_cell,room_cell,1-recall)
''' +s[b:]
s=s.replace('priority(31,144,1-go,1-base,hurt,1-kit)','priority(31,144,1-go,1-base,hurt,1-kit,solvent_hp)')
s=s.replace('for reason in [crowded,danger_fuel,funded]:','for reason in [crowded,danger_fuel]:')
s=s.replace('priority(22,3000,1-go,recall,chasm,hurt,1-kit)','priority(22,3000,1-go,recall,chasm,hurt,1-kit)\npriority(22,3000,1-go,recall,chasm,funded,bankable)')
a=s.index('        ((early,1-local)');b=s.index('        ((1-early,1-shaft',a)
s=s[:a]+'''        ((early,above_keel,1-local),target_x,target_y),
        ((early,1-above_keel,1-lower_local),target_x,target_y),
''' +s[b:]
s=s.replace("for conditions,field in [((early,),near_ore),((1-early,in_upper),near_ore),","for conditions,field in [((early,above_keel),near_ore),((early,1-above_keel),near_lower),((1-early,in_upper),near_ore),")
s=s.replace("    boost(a,tr(risk[a]),-3.4)\n    boost(a,gate(go,risk[a]),-2.8)","    boost(a,tr(risk[a]),-5.7)")
s=s.replace('        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)','        clipped_move(a,(6-x)*dx,1,22,(go+early+1-surface)*180)\n        clipped_move(a,(6-x)*dx,1,22,(1-go+1-surface)*180)')
s=s.replace('),2.8)', '),5.1)')
# Per-direction safety detours for clearly desired but flagged digs.
a=s.index('treasure=gate(')
s=s[:a]+'''for field,conditions in [(near_ore,(early,above_keel)),(near_lower,(early,1-above_keel)),
                         (near_ore,(1-early,in_upper)),(near_lower,(1-early,in_lower))]:
    for forward in range(4):
        opposite=forward^1
        for side in ((2,3) if forward<2 else (0,1)):
            v=forward if forward<2 else side
            h=side if forward<2 else forward
            diag=(up_diagonal if v==0 else diagonal_risk)[h-2]
            disabled=go+sum(1-c for c in conditions)+1-risk[forward]+risk[side]+diag
            boost(side,tr(field[forward]-field[opposite]-disabled*100),.85)
''' +s[a:]
a=s.index('    for intent in up_intents:')
s=s[:a]+'''        # Align one row earlier if the actual barrier is already visible.
        for side,turn in [(2,1-gap_right_early),(3,gap_right_early)]:
            boost(side,gate(approach[j],*intent,1-down2_ok,turn),92)
        # A flagged lateral neighbour can be bypassed from the row above.
        for side,turn in [(2,1-gap_right_down),(3,gap_right_down)]:
            boost(0,gate(band[j],*intent,1-down_ok,turn,risk[side],1-risk[0],1-up_diagonal[side-2]),108)
''' +s[a:]
p.write_text(s)
