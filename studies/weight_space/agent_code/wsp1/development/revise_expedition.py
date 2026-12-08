from pathlib import Path
p=Path('wire_policy.py');s=p.read_text()
s=s.replace("high=atleast(crop0,conv(idx(25)),.55,.045)","high=atleast(crop0,conv(idx(25)),.517,.00035)")
s=s.replace("'deep': .10*ore_any+1.25*high+1.0*rare+2.0*nyx","'deep': high+1.0*rare+3.0*nyx")
s=s.replace("sector['premium']=atleast(gl2,pool2(premium_ch),.10,.025)","sector['premium']=atleast(gl2,pool2(premium_ch),.045,.0008)")
s=s.replace("sector['valuable']=atleast(gl2,pool2(valuable_ch),.04,.012)","sector['valuable']=atleast(gl2,pool2(valuable_ch),.045,.0008)")
s=s.replace("for d in range(1,13))","for d in range(1,13,2))")
s=s.replace("'mass':crop0(conv(idx(26)*65)),","'mass':crop0(conv(idx(26)*65)),\n    'shaft_open':crop0(sum(conv(idx(1),dy,0) for dy in (-1,0,1))),")
a=s.index('# Scalar circuits')
s=s[:a]+'''tunnels=[crop_out(pixel('shaft_open',2,dx)-pixel('shaft_open',2,0)-.65) for dx in (-1,1)]
gap_near=atleast(crop_out,sum(pixel('pass',1,d) for d in (-2,-1,1,2)),.8,.2)
''' +s[a:]
# Delete unused scalar flags from earlier designs.
for key in ['short_time','above_lode','above_keel','nonempty_till','cheap_load','late_small',
            'extra_hold_cash','cargo_some','one_shield','extra_funds','at_lode','cash_for_go',
            's0_unused','very_late','far_shelf','reserve_shield','late_clock','sold_enough']:
 if key in ['cheap_load','cargo_some','late_small']:continue
 s='\n'.join(l for l in s.split('\n') if not l.startswith(key+'='))
a=s.index('early=1-carry(');b=s.index('in_upper=',a)
s=s[:a]+'''early=1-atleast(s2,recall0+used0+sflag(idx(112)*119,46,.5),1,.5)
mature=flag(idx(17)*3000,820,5)
critical_clock=flag(-idx(18)*3000,-740,10)
bundle=flag(credits,505,1)
lean_bundle=flag(credits,340,1)
auger_funds=flag(credits,400,1)
hold_funds=flag(credits,251,1)
''' +s[b:]
a=s.index('priority(13,165,launch_cash)');b=s.index('priority(21,2000',a)
s=s[:a]+'''# Finance the first lode expedition with shallow ore. The recall is bought
# only when the remaining credits also cover fuel or the economic auger.
priority(8,169,hold0)
priority(8,167,hold1,hold_funds)
priority(17,165,big_hold,1-used,1-go,1-launch_cash,bundle)
priority(17,165,big_hold,1-used,1-go,1-launch_cash,mature,lean_bundle)
priority(13,166,big_hold,recall,auger_funds)
priority(14,162,big_hold,recall,1-cell,1-auger)
priority(15,161,big_hold,recall,1-kit)
priority(13,157,big_hold,recall)
priority(14,156,big_hold,recall,1-cell,enough_cell_cash)
priority(13,166,big_hold,deep_later)
priority(6,154,big_hold,deep_later,tank0,enough_tank_cash,1-close_cash)
priority(14,155,big_hold,deep_later,1-cell,enough_cell_cash,1-close_cash)
priority(15,156,big_hold,deep_later,1-kit,kit_funds,1-close_cash)
priority(13,167,launch_cash)
priority(13,167,go)
priority(13,167,critical_clock,emergency_cash)
priority(9,166,launch_cash,1-go)
priority(9,166,critical_clock,emergency_cash,1-go)
priority(14,162,go,1-cell2)
priority(15,161,go,1-kit)
priority(14,159,go,cell2,1-cell3)
priority(15,158,go,kit,1-kit2)
priority(7,157,go,hull0,hull_funds)
priority(15,155,go,kit2,1-kit3)
priority(6,154,go,tank0,enough_tank_cash)
priority(16,150,go)
''' +s[b:]
s=s.replace("for reason in [crowded,danger_fuel]:","for reason in [crowded]:")
s=s.replace("priority(22,3000,1-go,recall,chasm,hurt,1-kit)","priority(22,3000,1-go,recall,chasm,hurt,1-kit)\npriority(22,3000,1-go,recall,chasm,danger_fuel,1-cell)")
s=s.replace("priority(20,2000,danger_fuel,1-go)","priority(20,2000,danger_fuel,1-go)\npriority(20,2000,recall,need_cell)")
s=s.replace("    priority(a,3100,1-early,1-go,lode_entry,late_small,1-fuel_home)","    priority(a,3100,1-early,1-go,lode_entry,crowded,1-fuel_home)")
s=s.replace("boost(1,gate(1-go,1-early,shaft,1-in_upper),9)","for j,a in enumerate((2,3)):\n    boost(a,tr(tunnels[j]-(go+early+1-shaft)*10),4.4)\n    boost(a,tr(tunnels[j]-(1-go+halvine)*10),4.4)\nboost(1,gate(1-go,1-early,shaft,1-in_upper),9)")
s=s.replace("# If an ore would overflow","priority(24,135,go,1-down_ok,1-gap_near)\n# If an ore would overflow")
p.write_text(s)
