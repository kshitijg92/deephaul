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
    k[risk,13:19]=.28
    k[risk,13:19,1,1]=-1.37
    k[risk,25,1,1]=-1.37
    k[risk,[1,9,10,11,12],1,1]=-1.35
    k[risk,19,1,1]=-1.25
    k[risk,[20,21],1,1]=1.38
    w['crop.0.bias'][risk]=-.15

    # Odd-row/even-column and even-row/odd-column phases of the first stride.
    # A tiny ridge along keel and a larger response at both edges of each gap.
    g0=5
    clear('crop.0',[g0])
    k[g0,9,1,0]=1.38;k[g0,9,1,2]=1.38;k[g0,9,1,1]=-1.38
    k[g0,[1,4],1,1]=1.25;w['crop.0.bias'][g0]=-1.30
    k[g0,0,1,1]=.68;k[g0,12,1,1]=-1.38
    v,h=26,52
    k=W('crop.2');k[:,ore]=0
    clear('crop.2',[v,h])
    for u,(y,x) in [(v,(2,1)),(h,(1,2))]:
        k[u,ore,y,x]=.50;k[u,risk,y,x]=-.62
        w['crop.2.bias'][u]=.62
    # The next stride separates up/down and left/right exactly at lattice (3,3).
    g2=40
    clear('crop.2',[g2]);k[g2,g0,2,:]=.62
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
    clear('crop.4',[g4]);k[g4,g2,1,:]=.53
    fc=W('crop.7').reshape(256,64,7,7)
    fc[:,four]=0
    outputs=[15,16,19,59,60,64,75,76]
    clear('crop.7',outputs)
    for i,u in enumerate(outputs): fc[u,four[i%4],3,3]=.91
    # Inject independent movement evidences along pi's own centered movement directions.
    move=p.orig['pi.weight'][:4]
    direction=move-move.mean(0)
    direction/=np.max(abs(direction),axis=0).clip(1e-6)
    for i,u in enumerate(outputs): tw[:,u]=direction[i%4]*.98
    tw[np.ix_(p.trunk[:p.used],outputs)]=0

    gap_ids=[109,119]
    clear('crop.7',gap_ids)
    widths=np.array([.83,.89,.91,0,.46,.46,.43])
    sx=np.sign(np.arange(7)-3)
    for j,(src,sign) in enumerate(zip(gap_ids,[-1,1])):
        fc[src,g4,3]=widths*(sx==sign)
    fc[gap_ids,g4,3,3]=-.70
    fc[outputs[1],g4,3,3]=.91
    fc[outputs[5],g4,3,3]=.91
    lateral=p.orig['pi.weight'][3]-p.orig['pi.weight'][2]
    # The same two original action rows decode the movement cue.
    for src,sign in zip(gap_ids,[-1,1]):tw[:,src]=sign*np.sign(lateral)
    tw[np.ix_(p.trunk[:p.used],gap_ids)]=0

    # A fresh scan covers the whole 4x4 block containing the rig.
    u=2;clear('glob.0',[u]);k=W('glob.0')
    k[u,8,1,1]=1;k[u,[1,3,7],1,1]=-1
    w['glob.0.bias'][u]=-.12
    gs=[24,5]
    k=W('glob.2');k[:,u]=0
    clear('glob.2',gs)
    k[gs,u,1:,1:]=.45
    gsout=4
    fc=W('glob.5').reshape(128,32,15,4);fc[:,gs]=0
    clear('glob.5',[gsout]);fc[gsout,gs]=.43
    d=p.orig['pi.weight'][4]-move.mean(0)
    tw[:,256+gsout]=.95*np.sign(d)
    tw[p.trunk[:p.used],256+gsout]=0
