from pathlib import Path
p=Path('wire_policy.py');s=p.read_text()
# Finite-distance ore recognition is exact even in a dense cluster.
a=s.index("fields={}");b=s.index("cost={",a)
s=s[:a]+'''nearest={}
for name in ('shallow','deep'):
    moves=[]
    for dy,dx in directions:
        move=constant(0)
        for r in range(8):
            target=sensor_patch(name,[(dy+y,dx+x) for y,x in endpoints(r)])
            move+=atleast(crop_out,target,.50,.28)*(9 if r==0 else 4)
        moves.append(move)
    nearest[name]=moves
# For close targets, calculate whether an actual short route reaches ore.
# This selects safe entries into veins and collects an adjacent chunk now.
deep_end={q:crop_out(pixel('deep',*q)) for q in endpoints(3) if q!=(0,0)}
''' +s[b:]
# Allow low-priced Aurelith or Quorzel to be mined, but also give a strong
# immediate priority to Nyxshard and any mineral with high revealed value.
s=s.replace(".05*ore_any+2*high+2*rare+5*nyx",".10*ore_any+1.25*high+1.0*rare+2.0*nyx")
s=s.replace("12+5*haz+35*wall+.14*dig-3*rare-6*nyx-9*h-1.5*high","12+5*haz+35*wall+.14*dig")
a=s.index('def route_votes(');b=s.index('for a,(dy,dx) in enumerate(directions):',a)
s=s[:a]+'''for a,q in enumerate(directions):
    boost(a,tr(nearest['shallow'][a]-(go+1-early)*100))
    deep_off=go+early+1-in_upper-in_lower-in_keel
    boost(a,tr(nearest['deep'][a]-deep_off*100))
    boost(a,tr(nearest['deep'][a]-(2-chase0-halvine)*100))
    boost(a,tr(deep_end[q]-deep_off*100),14)
    boost(a,tr(deep_end[q]-(2-chase0-halvine)*100),5)
    # Grant a small bonus for each distinct safe two- or three-step
    # approach to a valuable tile. Immediate pickups have precedence.
    for step,(dy,dx) in enumerate(directions):
        if step==(a^1):continue
        q2=(q[0]+dy,q[1]+dx)
        penalty=cost[q]+cost[q2]
        boost(a,tr(deep_end[q2]-penalty-deep_off*100),2.4)
        for last,(ly,lx) in enumerate(directions):
            if last==(step^1):continue
            q3=(q2[0]+ly,q2[1]+lx)
            boost(a,tr(deep_end[q3]-penalty-cost[q3]-deep_off*100),1)
''' +s[b:]
s=s.replace("boost(a,tr(risk[a]),-1.9)","boost(a,tr(risk[a]),-4.)")
# Remove unused feature allocations to make room for the banking logic.
for line in ['hold_funds=flag(credits,265)','cash_for_go=flag(credits,210)','at_lode=flag(idx(112)*119,42)','extra_funds=flag(credits,210)','recall_cash=flag(credits,220,1)','enough_hold_cash=flag(credits,405,1)','one_shield=flag(idx(41)+idx(42)+idx(43)+idx(44),1,.5)','solvent_hp=flag(credits+5*mass,110,5)','kit_hist=s0(idx(53))+kit0']:
 if line.startswith('solvent_hp'):continue
 s=s.replace(line+'\n','')
a=s.index('remaining=');b=s.index('bankable=',a)
s=s[:a]+'''remaining=160*(1-kit0)+110*(2-cell0-second_cell0)+210*(1-s0(idx(53)))
treasury=balance-3000-remaining
launch_cash=atleast(s2,treasury,0,.5)
funded=atleast(s2,treasury+sale+s0(hp*2)-200-65,0,5)
close_cash=atleast(s2,treasury,-390,5)
emergency_cash=atleast(s2,treasury+160*(1-kit0)+110*(1-second_cell0),0,.5)
''' +s[b:]
a=s.index('enough_sales=');b=s.index('above_lode=',a)
s=s[:a]+'''# Stock is faster in crust and blue ice. Keep the initial credits liquid
# through shallow mining. Equip the auger for a lode run only if the easy
# ore left a meaningful shortfall, or when equipping for the final trip.
deep_later=carry(used0)
early=1-carry(s0(idx(53)))
mature=flag(idx(17)*3000,880,5)
very_late=flag(idx(17)*3000,1580,5)
far_shelf=flag(idx(112)*119,37,.5)
critical_clock=flag(-idx(18)*3000,-740,10)
''' +s[b:]
a=s.index('A[13]=constant(164)');b=s.index('priority(21,2000',a)
s=s[:a]+'''priority(13,165,launch_cash)
priority(13,164,mature,1-close_cash)
priority(13,164,far_shelf,1-close_cash)
priority(13,164,very_late)
priority(13,165,critical_clock,emergency_cash)
priority(14,159,auger,1-go,1-cell,enough_cell_cash)
priority(15,157,auger,1-go,1-kit,kit_funds)
priority(9,163,launch_cash,1-go)
priority(9,163,critical_clock,emergency_cash,1-go)
priority(14,161,go,1-cell2)
priority(15,160,go,1-kit)
priority(14,158,go,cell2,1-cell3)
priority(15,155,go,kit,1-kit2)
priority(7,154,go,hull0,hull_funds)
priority(8,153,go,hold0,extra_hold_cash)
priority(8,153,go,hold1)
priority(15,151,go,kit2,1-kit3)
priority(6,150,go,tank0,enough_tank_cash)
''' +s[b:]
# Never launch to prospect further if the shield has already been purchased.
s=s.replace('priority(13,165,launch_cash)','priority(13,165,launch_cash)\npriority(13,165,go)')
p.write_text(s)
