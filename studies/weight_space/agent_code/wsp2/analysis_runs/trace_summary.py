import collections
import json
import sys

for f in sys.argv[1:]:
    p=list(map(json.loads,open(f)))
    if not p:
        continue
    print(p[0])
    print('sales (tick, kg, credits)',[(v['tick'],v['cargo_kg'],v['credits']) for v in p[1:] if v['action']=='sell_all'])
    print('gear',[(v['tick'],v['action']) for v in p[1:] if v['action'].startswith('buy_') and v['action'] not in ('buy_refuel_max','buy_repair_max')])
    print('end',[(v['x'],v['y'],v['action']) for v in p[-8:]])
