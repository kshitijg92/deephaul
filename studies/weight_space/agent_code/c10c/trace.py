import sys,json
for file in sys.argv[1:]:
    for s in map(json.loads,open(file)):
        if not 'action' in s: print(s);continue
        if not s['action'].startswith('move_') or s['step']%200==0:
            print('{step:4d} t{tick:4d} ({x:2d},{y:3d})  fuel{fuel:4d} hp{hull:3d} cr{credits:5d} kg{cargo_kg:3d} {action}'.format(**s))
