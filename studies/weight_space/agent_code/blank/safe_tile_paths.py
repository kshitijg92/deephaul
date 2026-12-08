p='program_weights.py';s=open(p).read()
i=s.index('# Resolve ties once');e=s.index('# Use a disk centered',i)
s=s[:i]+'''# Enumerate short paths to ore, with a strict cost budget for each path.
# All suffixes after the first move are included among these templates.
# A safe path of length k therefore exposes a length k-1 option next turn.
safe_paths=[[Aff() for dist in range(7)] for a in directions]
path_shapes=set()
for f in range(4):
    for n in range(1,7):path_shapes.add((f,)*n)
    fy,fx=directions[f]
    for a,(ay,ax) in enumerate(directions):
        if fy*ay+fx*ax:continue
        for n in range(1,6):
            for m in range(1,7-n):path_shapes.add((f,)*n+(a,)*m)
        opp=directions.index((-ay,-ax))
        for n in (1,2,3,4):
            path_shapes.add((a,)+(f,)*n+(opp,))
for path in sorted(path_shapes):
    yy=xx=0
    total=Aff()
    for step in path:
        dy,dx=directions[step]
        yy+=dy; xx+=dx
        total+=tile("travel",yy,xx)
    if yy==xx==0:continue
    # A healthy unflagged auger dig costs about 2-4 on this scale.
    # One positive scan normally consumes the entire path budget.
    quality=crop(tile("ore",yy,xx)-total/(5.0*len(path)+4))
    safe_paths[path[0]][len(path)]+=quality
all_safe=sum(sum(row) for row in safe_paths)
nearby=1-crop(1-sum(tile("ore",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=8))
near_raw=sum(tile("pay",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=8)/256
near_pay=2*(crop(near_raw-.5)-crop(near_raw-1))
fallback=[]
for uy,ux in directions:
    score=Aff()
    for r in (1,2,3,4,5,6,8):
        hits=sum(tile("ore",yy,xx) for yy,xx in window if yy*uy+xx*ux>0 and abs(yy)+abs(xx)<=r)
        score+=1-crop(1-hits)
    fallback.append(score)
''' +s[e:]
# Only cardinal travel uses general-purpose routing. Local paths go to
# actual ore positions instead of an intermediate heading.
i=s.index('        # For a diagonal target');e=s.index('    route[f,None]=card',i)
s=s[:i]+s[e:]
# Bound the intensity of any ordinary-ore fallback despite the numerical
# code that distinguishes the high-value ores.
i=s.index('for a in range(4):\n    term(a,routed(7*any_dist');e=s.index('# The same cardinal',i)
s=s[:i]+'''# Survey exhausted fallback blocks using the exact local ore map.
for a,(uy,ux) in enumerate(directions):
    cells=[tile("pay",yy,xx)*exp(-.55*(abs(yy)+abs(xx)-1)) for yy,xx in window
           if yy*uy+xx*ux>0 and abs(yy)+abs(xx)<=8]
    raw=sum(cells)
    potential=crop(raw)-crop(raw-7)
    term(a,routed(15*potential,1,farm,goals[1][6],1-near_pay))
''' +s[e:]
i=s.index('# Local routing uses');e=s.index('def directed(',i)
s=s[:i]+'''# Local path choices are based on the shortest affordable route. Where no
# such route exists, the nearest ore provides a monotone fallback.
for a in range(4):
    running=Aff()
    for k in range(1,7):
        running+=safe_paths[a][k]
        gain=105 if k==6 else 12
        term(a,gain*(enabled(12*running,farm,allow_local)-enabled(12*running-1,farm,allow_local)))
    term(a,8*enabled(fallback[a]-100*all_safe,farm,allow_local))
    term(a,-3*tr(risk[a]-1))
''' +s[e:]
i=s.index('low_room=[')
s=s[:i]+'''above_lode=s1.step(39-y)
ignore_cheap=(s2(equipped-t_good-c_good+s1.step(kit-1)+above_lode-2)+
              s2(equipped-t_good-c_good+already_deep-s1.step(kit-1)+above_lode-2))
allow_local=1-ignore_cheap
''' +s[i:]
s=s.replace('out[4]+=240*','out[4]+=330*')
# Keep a known efficient macro as an escape when the generated home estimate
# includes a long lateral around a keel (the route may change during recall).
s=s.replace('base_margin=s1.step((home_hi+16-stock)/3)','base_margin=s1.step((home_hi+24-stock)/3)')
open(p,'w').write(s)
