p='program_weights.py';s=open(p).read()
i=s.index('# In shallow mode');e=s.index('# One pooled',i)
s=s[:i]+'''# Build one binary local target map. Shallow common ores and the richer
# lode/core ores occupy disjoint depth bands.
ore_id=list(features).index("ore")
weights["crop.0.weight"][ore_id]=0
weights["crop.0.weight"][ore_id,14:16,1,1]=1
weights["crop.0.weight"][20,29,1,1]=119
weights["crop.0.bias"][20]=-31
weights["crop.0.weight"][23,[13,16,17,18],1,1]=1
for (name,oy,ox),idx in middle.items():
    if name=="ore":
        weights["crop.2.weight"][idx,20,1+oy,1+ox]=-2
for oy in range(2):
    for ox in range(2):
        ch=52+2*oy+ox
        weights["crop.2.weight"][ch,23,1+oy,1+ox]=1
        for yy in (oy,oy+2):
            for xx in (ox,ox+2):
                weights["crop.4.weight"][positions["ore",yy,xx],ch,1+yy//2,1+xx//2]=1

''' + s[e:]
i=s.index('local_radius=');e=s.index('# Use a disk centered',i)
s=s[:i]+'''# Resolve ties once, yielding a single relative destination. Every selected
# coordinate votes for the appropriate short-route geometry.
headings={}
adj_target=[Aff() for _ in directions]
found=Aff()
claimed=Aff()
for yy,xx in sorted(window,key=lambda t:(abs(t[0])+abs(t[1]),-t[0],abs(t[1]),t[1])):
    dist=abs(yy)+abs(xx)
    if dist==0 or dist>7:continue
    bit=tile("ore",yy,xx)
    chosen=crop(bit-claimed)
    claimed+=bit
    found+=chosen
    if dist==1:
        adj_target[directions.index((yy,xx))]+=chosen
        continue
    vertical=1 if yy>0 else 0
    horizontal=3 if xx>0 else 2
    f,b=(vertical,horizontal) if abs(yy)>=abs(xx) else (horizontal,vertical)
    key=(f,b if yy*xx!=0 else None)
    headings[key]=headings.get(key,Aff())+chosen
nearby=found
v=sum(tile("pay",yy,xx) for yy,xx in window if abs(yy)+abs(xx)<=7)/256
near_pay=2*(crop(v-.5)-crop(v-1))
any_dist=[]
for uy,ux in directions:
    cells=[(yy,xx) for yy,xx in window if yy*uy+xx*ux>0 and abs(yy)+abs(xx)<=9]
    any_dist.append(crop(sum(tile("pay",yy,xx)*exp(-.55*(abs(yy)+abs(xx)-1)) for yy,xx in cells)))
''' +s[e:]
i=s.index('# Compare a straight lane');e=s.index('halvine_dir=[]',i)
s=s[:i]+'''# Route templates use the costs of individual tiles. For an off-axis
# waypoint 2f+s the three shortest routes have two distinct first actions.
# The cost of their common destination cancels in the comparison.
route={}
for f,(fy,fx) in enumerate(directions):
    straight=tile("travel",fy,fx)
    card={f:100-crop(straight)}
    for a,(sy,sx) in enumerate(directions):
        if sy*fy+sx*fx:continue
        def cell(i,j):
            return tile("travel",fy*i+sy*j,fx*i+sx*j)
        # Stay on the current lane when the next tile is safe. Look ahead
        # along both detours to distinguish a passage from a dead end.
        costs=[cell(0,j)+cell(1,j)+.7*cell(2,j)+.4*cell(3,j)+2.4*j+
               (cell(0,1) if j==2 else 0) for j in [1,2]]
        card[a]=90-crop(costs[0])+crop(costs[0]-costs[1])
        # For a diagonal target, moving along the long coordinate first
        # allows a choice of the next tile. A blocked diagonal makes
        # moving back onto the previous lane expensive.
        cff=cell(2,0)
        cfs=cell(1,1)
        forward=100-crop(straight+cff)+crop(cff-cfs)
        side=100-crop(cell(0,1)+cfs)
        away=94-crop(cell(0,-1)+cell(1,-1)+cell(2,-1)+cff)
        opp=directions.index((-sy,-sx))
        route[f,a]={f:forward,a:side,opp:away}
    route[f,None]=card
''' + s[e:]
s=s.replace('goals=[]\nfor group in targets:', 'goals=[]\ngoal_rows=[]\nfor group in targets:')
s=s.replace('    cheap_goal=Aff()','    cheap_goal=Aff()\n    by_row={}')
s=s.replace('        exists+=chosen','        exists+=chosen\n        by_row[cy]=by_row.get(cy,Aff())+chosen')
s=s.replace('    goals.append((gx,gy,exists,','    goal_rows.append(by_row)\n    goals.append((gx,gy,exists,')
s=s.replace('group=[1,3,4,2,3,1][j]','group=[2,4,6,3,4,2][j]')
i=s.index('for a,(uy,ux) in enumerate(directions):',s.index('def routed('));e=s.index('# Depth-safe passage',i)
s=s[:i]+'''for a in range(4):
    out[a]=Aff(bias=[-.2,.6,.05,0][a])

# Local routing uses the single selected chunk. Adjacent ore is hazard-free.
for a in range(4):
    term(a,routed(122,0,farm,adj_target[a])+routed(122,1,farm,adj_target[a],near_pay))
for key,select in headings.items():
    for a,q in route[key].items():
        term(a,routed(q,0,farm,select)+routed(q,1,farm,select,near_pay))

def directed(q,diff,zone,*conds):
    # For integral diff this transmits q exactly when diff is positive.
    # The larger condition coefficient dominates every map displacement.
    offset=150*(diff-1)
    def gate(v,*gs):return tr(v-32000*sum(1-g for g in gs))
    def vote(*gs):return gate(offset+q,*gs)-gate(offset,*gs)
    if zone==0:return vote(shallow,early,*conds)
    return vote(1-shallow,*conds)+vote(shallow,force_deep,*conds)

for z,(gx,gy,_,_,_,_,cheap) in enumerate(goals):
    local=near_pay if z else nearby
    vertical=gy-relative_y
    horizontal=gx-relative_x
    for f in (0,1):
        diff=(1 if f==1 else -1)*vertical
        for a,q in route[f,None].items():
            term(a,directed(q,diff-4,z,farm,1-local))
        # Close the last few rows when already aligned to the target.
        term(f,routed(diff,z,farm,1-local)-routed(diff-1,z,farm,1-local))
    for cy,active_row in goal_rows[z].items():
        at_depth=within(cy-4,cy+4)
        for f in (2,3):
            diff=(1 if f==3 else -1)*horizontal
            for a,q in route[f,None].items():
                term(a,directed(q,diff,z,farm,1-local,active_row,at_depth))
    # A slight horizontal preference resolves equal-cost detours.
    for f in (2,3):
        diff=(1 if f==3 else -1)*horizontal
        term(f,2*(routed(diff,z,farm,1-local)-routed(diff-1,z,farm,1-local)))
for a in range(4):
    term(a,routed(7*any_dist[a],1,farm,goals[1][6],1-near_pay))
# The same cardinal route rule carries a fully outfitted rig downhill.
for a,q in route[1,None].items():term(a,enabled(q,final))
''' +s[e:]
# Scale ore-seeking and scans to compete with route scores on the order of 100.
s=s.replace('term(a,20*enabled(halvine_dir[a]', 'term(a,26*enabled(halvine_dir[a]')
s=s.replace('out[4]= -100+8*(tr(unseen-5)-tr(unseen-27))','out[4]= -100+13*(tr(unseen-3)-tr(unseen-23))')
s=s.replace('out[4]+=180*','out[4]+=240*')
s=s.replace('    for delta,a_forward,approach','    for delta,a_forward,approach')
open(p,'w').write(s)
