p='program_weights.py';s=open(p).read()
i=s.index('def tile(')
s=s[:i]+'''# Count unscanned, non-ore diggable tiles in the nearby footprint.
unread_f,unread_m,unread_c=22,unknown_m+1,unknown_c+1
weights["crop.0.weight"][unread_f,2:9,1,1]=1
weights["crop.0.weight"][unread_f,13:19,1,1]=-1
weights["crop.0.weight"][unread_f,19,1,1]=-1
weights["crop.2.weight"][unread_m,unread_f,:,:]=1
weights["crop.4.weight"][unread_c,unread_m,:,:]=1
unread_near=crop(unit(unread_c*49+24))
''' +s[i:]
# Only the downhill heading uses the long shaft comparisons.
s=s.replace('for forward,(uy,ux) in enumerate(directions):','for forward in [1]:\n    uy,ux=directions[forward]')
i=s.index('halvine_dir=[]')
s=s[:i]+'''# Binary obstruction cues cover the eight neighbors of the rig. The same
# cue handles a rock wall, a map boundary or a strong positive scan.
unsafe={}
for yy in [-1,0,1]:
    for xx in [-1,0,1]:
        if yy==xx==0:continue
        cost=tile("travel",yy,xx)
        unsafe[yy,xx]=crop(cost-8)-crop(cost-9)
# Give the longer coordinate of an approach precedence after a sidestep.
axes=[]
for uy,ux in directions:
    cone=[(y,x) for y,x in window if abs(y)+abs(x)<=8
          and uy*y+ux*x>abs(ux*y-uy*x)]
    count=sum(tile("pay",y,x) for y,x in cone)/256
    axes.append(2*(crop(count-.5)-crop(count-1)))
''' +s[i:]
s=s.replace('        term(a,15*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))','''        term(a,15*(routed(diff,zone,farm,1-local)-routed(diff-1,zone,farm,1-local)))
        term(a,1.5*(routed(diff,zone,farm,1-local)-routed(diff-7,zone,farm,1-local)))''')
s=s.replace('term(a,10*routed(ore_dist[a],0,farm)+10*routed(pay_dist[a],1,farm))','term(a,10*routed(ore_dist[a],0,farm)+10*routed(pay_dist[a],1,farm)+6*routed(axes[a],1,farm,near_pay))')
i=s.index('# Follow a cheaper')
s=s[:i]+'''# A marked tile redirects its approach to a safe side with a clear next
# step in the original direction. This also handles an ore lying directly
# behind a hazard, where either perpendicular step initially increases the
# Manhattan distance. Forward progress resumes on the neighboring lane.
for f,(fy,fx) in enumerate(directions):
    blocked_next=unsafe[fy,fx]
    for a,(sy,sx) in enumerate(directions):
        if fy*sy+fx*sx:continue
        safe_side=1-unsafe[sy,sx]
        safe_diagonal=1-unsafe[fy+sy,fx+sx]
        gates=[blocked_next,safe_side,safe_diagonal]
        for zone,(gx,gy,*_) in enumerate(goals):
            diff=fy*(gy-relative_y)+fx*(gx-relative_x)
            local=near_pay if zone else nearby
            active=[farm,1-local,*gates]
            term(a,20*(routed(diff,zone,*active)-routed(diff-1,zone,*active)))
        term(a,10*routed(ore_dist[f],0,farm,*gates)+10*routed(pay_dist[f],1,farm,*gates))
        if f==1:term(a,rule(17,final,*gates))
    # Other legal directions can now compete with the obstructed direction.
    term(f,-24*tr(blocked_next))
''' +s[i:]
s=s.replace('out[4]+=220*','''survey=within(15,69)
out[4]+=180*(enabled(unread_near-5,survey)-enabled(unread_near-6,survey))
out[4]+=220*''')
# Cash committed to an essential purchase is worthwhile when the rig already
# has sufficient fuel and health to keep working.
s=s.replace('out[13]= -120+rule(516,1-hold0)','out[13]= -120+rule(516,1-hold0)+rule(23,1-hold0,s2(s1.step(hp-65)),s2(s1.step(fuel-150)))')
open(p,'w').write(s)
