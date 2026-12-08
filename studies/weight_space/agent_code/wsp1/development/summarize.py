import sys,json
for f in sys.argv[1:]:
 rows=[json.loads(l) for l in open(f)]
 if not rows:continue
 first=rows[0]
 print(f,first['outcome'],first['max_row'],first['haul'],first['tiers_end'])
 print(' services',[(r['tick'],r['credits'],r['cargo_kg'],r['action'][4:]) for r in rows[1:] if (r['action'].startswith('buy') and r['action'] not in ('buy_repair_max','buy_refuel_max')) or r['action']=='sell_all'][-36:])
 print(' last',[(k,rows[-1][k]) for k in ['step','tick','x','y','hull','fuel','credits','cargo_kg','action']])
