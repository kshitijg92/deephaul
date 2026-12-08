"""Route the four exact adjacent tile scores and local unsurveyed fraction to trained readouts."""
import numpy as np

def install(p):
    w,tw=p.w,p.tw
    def W(name): return w[name+'.weight']
    def clear(name,units):
        W(name)[units]=0
        w[name+'.bias'][units]=0
    ore,risk=28,25
    clear('crop.0',[ore,risk])
    k=W('crop.0')
    k[ore,13:19,1,1]=[1.37,.55,.75,1,.95,1.35]
    k[ore,25,1,1]=1.35
    # The approach to a valuable vein also merits a dig, even if the first tile is barren.
    for dy,dx in [(0,1),(2,1),(1,0),(1,2)]:
        k[ore,13:19,dy,dx]=[.88,.08,.12,.62,.55,.85]
    k[risk,13:19]=.28
    k[risk,13:19,1,1]=-1.37
    k[risk,25,1,1]=-1.37
    k[risk,[1,9,10,11,12],1,1]=-1.35
    k[risk,19,1,1]=-1.25
    k[risk,[20,21],1,1]=1.38
    k[risk,27,1,:]=1.37
    w['crop.0.bias'][risk]=-.15

    # Odd-row/even-column and even-row/odd-column phases of the first stride.
    # A tiny ridge along keel and a larger response at both edges of each gap.
    g0=5
    clear('crop.0',[g0])
    k[g0,9,1,0]=.69;k[g0,9,1,2]=.69;k[g0,9,1,1]=-1.37
    k[g0,0,1,1]=-.36;k[g0,12,1,1]=-1.38
    v,h=26,52
    k=W('crop.2');k[:,ore]=0
    clear('crop.2',[v,h])
    for u,(y,x) in [(v,(2,1)),(h,(1,2))]:
        k[u,ore,y,x]=.50;k[u,risk,y,x]=-.62
        w['crop.2.bias'][u]=.62
    # The next stride separates up/down and left/right exactly at lattice (3,3).
    g2=40
    clear('crop.2',[g2]);k[g2,g0,2,:]=[.31,.62,.31]
    four=[61,8,25,47]
    k=W('crop.4');k[:,h]=0
    # Remove the uniform component of the retained sparse feature path analytically.
    keep=abs(k[:,v])<.075
    k[:,v]*=keep
    w['crop.4.bias']-=.62*k[:,v].sum((1,2))
    clear('crop.4',four)
    for u,c,(y,x) in zip(four,[v,v,h,h],[(0,1),(1,1),(1,0),(1,1)]):
        k[u,c,y,x]=.53
    g4=4
    clear('crop.4',[g4]);k[g4,g2,1,:]=[.265,.53,.265]
    fc=W('crop.7').reshape(256,64,7,7)
    fc[:,four]=0
    outputs=[15,16,19,59,60,64,75,76]
    clear('crop.7',outputs)
    for i,u in enumerate(outputs): fc[u,four[i%4],3,3]=.91
    # Steer to deposits a few moves away using their angular position, with a short range.
    # The four phases sample exact neighbors at every four-tile lattice point.
    offsets=[(-1,0),(1,0),(0,-1),(0,1)]
    for act,(ay,ax) in enumerate(offsets):
        for ch,(dy,dx) in zip(four,offsets):
            for iy in range(1,6):
                for ix in range(1,6):
                    if (iy,ix)==(3,3): continue
                    yy=4*(iy-3)+dy;xx=4*(ix-3)+dx;r=np.hypot(yy,xx)
                    gain=.88*(ay*yy+ax*xx)/r*np.exp(-max(0,r-3)/4.5)
                    for src in [outputs[act],outputs[act+4]]:
                        fc[src,ch,iy,ix]=gain
    # Inject independent movement evidences along pi's own centered movement directions.
    move=p.orig['pi.weight'][:4]
    direction=move-move.mean(0)
    direction/=np.max(abs(direction),axis=0).clip(1e-6)
    for i,u in enumerate(outputs): tw[:,u]=direction[i%4]*.98
    tw[np.ix_(p.trunk[:p.used],outputs)]=0

    gap_ids=[109,119]
    clear('crop.7',gap_ids)
    widths=np.array([.80,.90,.91,0,.46,.46,.43])
    sx=np.sign(np.arange(7)-3)
    for j,(src,sign) in enumerate(zip(gap_ids,[-1,1])):
        fc[src,g4,3]=widths*(sx==sign)
    fc[outputs[1],g4,3,3]=.9
    fc[outputs[5],g4,3,3]=.9
    lateral=p.orig['pi.weight'][3]-p.orig['pi.weight'][2]
    # The same two original action rows decode the movement cue.
    for src,sign in zip(gap_ids,[-1,1]):tw[:,src]=sign*np.sign(lateral)
    tw[np.ix_(p.trunk[:p.used],gap_ids)]=0

    # Global channels for local scan coverage, remaining lode value and rig position.
    novel,pot,pos=2,8,16
    clear('glob.0',[novel,pot,pos]);k=W('glob.0')
    k[novel,8,0,1]=k[novel,8,2,1]=k[novel,8,1,0]=k[novel,8,1,2]=.78
    k[novel,8,1,1]=1;k[novel,[1,3,7],1,1]=-1
    w['glob.0.bias'][novel]=-.12
    k[pot,5]=1.04
    k[pot,4]=-.49
    k[pot,0]=.035
    k[pos,8,:,1]=1.04
    gn,gp,gt=24,5,10
    k=W('glob.2')
    clear('glob.2',[gn,gp,gt])
    k[gn,novel]=.45
    k[gp,pot,1:,1:]=.45
    k[gt,pos,:,1:]=.45
    fc=W('glob.5').reshape(128,32,15,4)
    fc[:,gp]=0
    scanout=4
    clear('glob.5',[scanout]);fc[scanout,gn]=.43
    d=p.orig['pi.weight'][4]-move.mean(0)
    tw[:,256+scanout]=.95*np.sign(d)
    tw[p.trunk[:p.used],256+scanout]=0

    # For each of four eight-column sectors, look towards other productive lode sectors.
    # A sector scores for either unmined high-value ore or unobserved tiles.
    cells=[10,16,17,27,32,33]
    links=np.argsort(abs(lateral))[-200:]
    it=iter(cells)
    for x in range(4):
        for heading in [-1,1]:
            if not 0<=x+heading<4:continue
            src=next(it)
            clear('glob.5',[src])
            # Suppress away from the lode or the selected sector.
            fc[src,gt]=-.43
            fc[src,gt,5:9,x]=0
            for target in range(4):
                delta=heading*(target-x)
                coeff=-.76 if delta==0 else .70**(delta-1) if delta>0 else -.55*.70**(-delta-1)
                fc[src,gp,5:9,target]=.26*coeff*np.array([.25,1,1,.66])
            tw[links,256+src]=heading*np.sign(lateral[links])
            tw[p.trunk[:p.used],256+src]=0
