from pathlib import Path
p=Path('wire_policy.py');s=p.read_text()
s=s.replace("'deep': .55*ore_any+2*high+2*rare+5*nyx","'deep': .05*ore_any+2*high+2*rare+5*nyx")
s=s.replace("'cost':5*haz+35*wall+.14*dig","'cost':12+5*haz+35*wall+.14*dig-3*rare-6*nyx-9*h-1.5*high")
s=s.replace("cost={q:crop_out(pixel('cost',*q))","cost={q:crop_out(pixel('cost',*q))-12")
s=s.replace("pixel('cost',*q),4,.5","pixel('cost',*q),16,.5").replace("pixel('cost',1,dx),4,.5","pixel('cost',1,dx),16,.5").replace("pixel('cost',-1,dx),4,.5","pixel('cost',-1,dx),16,.5")
s=s.replace("crop_out(1-pixel('cost',*q)*(1/.14))","crop_out(1-(pixel('cost',*q)-12)*(1/.14))")
# The open indicator also sees valuable adjacent ore. Bound it in the trunk.
s=s.replace("boost(a,tr(walk_open[a]),.85)","boost(a,ramp(tr,walk_open[a],1),.85)")
s=s.replace("fuel_home=flag(idx(117)*1100+idx(1)*119-fuel-450*idx(58),-23,3)","fuel_home=flag(idx(117)*1100+.35*idx(1)*119-fuel-450*idx(58),-20,3)")
a=s.index('deep_ready=');b=s.index('above_lode=',a)
s=s[:a]+'''enough_sales=sflag(shallow_sold,16,.5)
later_trip=sflag(idx(17)*3000,490,2)
deep_ready=atleast(s2,enough_sales+later_trip+2*sflag(idx(112)*119,43,.5),1,.5)
deep_later=carry(used0)
early=1-deep_ready
''' +s[b:]
s=s.replace("recall_cash=flag(credits,220,1)","recall_cash=flag(credits,220,1)\ncell3=carry(third_cell0)\nextra_hold_cash=flag(credits,605,1)\nhas_expensive=flag(idx(22)+idx(23)+idx(24),.045,.02)\nlate_small=flag(mass,52)")
a=s.index('priority(8,165');b=s.index('for reason in [crowded,fuel_home]',a)
s=s[:a]+'''# A small hold is enough to finance the trip with a few high-priced lode
# sales. Buy the fuel-efficient bit and a reserve cell before setting out.
A[13]=constant(164)
priority(14,159,1-go,1-cell,enough_cell_cash)
priority(15,157,1-go,1-kit,kit_funds)
priority(9,162,launch_cash,1-go)
priority(14,161,go,1-cell3)
priority(15,160,go,1-kit)
priority(15,155,go,kit,1-kit2)
priority(7,154,go,hull0,hull_funds)
priority(8,153,go,hold0,extra_hold_cash)
priority(8,153,go,hold1)
priority(15,151,go,kit2,1-kit3)
priority(6,150,go,tank0,enough_tank_cash)
priority(21,2000,need_kit)
priority(20,2000,need_cell,go)
priority(20,2000,danger_fuel,1-go)
priority(20,2000,1-go,topup_cell,room_cell,cargo_some)
''' +s[b:]
a=s.index('for a in (39,40):');b=s.index('priority(4,95',a)
s=s[:a]+'''for a in (39,40):
    priority(a,3100,1-early,1-go,lode_entry,late_small,1-fuel_home)
    priority(a,3100,1-early,1-go,chasm,crowded,1-has_expensive,deep_local,1-fuel_home)
''' +s[b:]
# Prevent selling a small, mostly cheap load when an adjacent lode ore can
# replace common chunks with a much better depot/surface payout.
s=s.replace("route_votes('deep',3,go+early+1-in_upper-in_lower-in_keel)","route_votes('deep',3,go+early+1-in_upper-in_lower-in_keel)\nfor a,q in enumerate(directions):\n    boost(a,tr(-cost[q]-(go+early+1-in_upper-in_lower-in_keel)*100),7)")
p.write_text(s)
