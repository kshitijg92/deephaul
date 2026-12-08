p='program_weights.py'
s=open(p).read()
i=s.index('# One pooled channel')
s=s[:i]+'''# Known ore tiles cannot contain gas or cave-ins. Scan false positives on
# a deposit must not charge the path planner for an impossible hazard.
travel_f=list(features).index("travel")
weights["crop.0.weight"][travel_f,21,1,1]=0
weights["crop.0.weight"][travel_f,13:19,1,1]=-.45
weights["crop.0.weight"][24,21,1,1]=1
weights["crop.0.weight"][24,13:19,1,1]=-1
for (name,oy,ox),idx in middle.items():
    if name=="travel":weights["crop.2.weight"][idx,24,1+oy,1+ox]=52
''' +s[i:]
s=s.replace('total/(5.0*len(path)+4)','total/24').replace('12*running','32*running').replace('fallback[a]-100*all_safe','fallback[a]-1000*all_safe')
s=s.replace('(home_hi+24-stock)','(home_hi+22+.55*y-stock)')
# Put critical resource actions above simultaneous scan signals.
s=s.replace('rule(495,need_cell)','rule(1195,need_cell)').replace('rule(505,need_kit)','rule(1205,need_kit)')
# Use larger gate coefficient to retain the magnitude of high priorities.
s=s.replace('return tr(value-1000*sum((1-q) for q in conditions))','return tr(value-32000*sum((1-q) for q in conditions))')
i=s.index('out[31]=-120');e=s.index('# Only clear space',i)
s=s[:i]+'''out[31]=-120+2*sell_trip+blocked_ore
out[22]=-150+2*sell_trip+blocked_ore+rule(62,deep_enough)
''' +s[e:]
i=s.index('out[32]=-120')
s=s[:i]+'''# If the home route changes beneath a keel, shedding one chunk can
# remove an entire 80 kg climb surcharge. Stop as soon as the current
# lifting cost fits the fuel reserve.
route_short=s2(s1.step((home_hi+3-fuel)/2))
climb_short=s2(s1.step((s[16]*300+26-fuel)/2))
has_lift=s2(s1.step(s[14]*10-1))
rescue=rule(4200,farm,route_short,climb_short,has_lift,1-have_cell,1-recall)
for j,priority in enumerate([0,18,14,8,10,5]):
    out[32+j]=-120+rescue+priority
''' +s[i:]
s=s.replace('out[32]=-120+final_block-8','out[32]+=final_block-8')
open(p,'w').write(s)
