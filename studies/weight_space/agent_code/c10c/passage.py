import numpy as np
import torch
from inspect_net import agent

def install(w,quiet):
    n=agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    ix=np.arange(0,len(z['act']),23)
    with torch.no_grad():
        v,g=n._features(torch.from_numpy(z['map'][ix]),torch.from_numpy(z['scal'][ix]))
        c=[]
        for j,count in [(0,2),(2,2),(4,4)]:
            v=n.crop[j:j+2](v)
            c.append(quiet(v.mean((2,3)).numpy(),count))
        c.append(quiet(n.crop[6:](v).numpy(),10))
        gg=[]
        for j in [0,2]:
            g=n.glob[j:j+2](g);gg.append(quiet(g.mean((2,3)).numpy(),1))
        gg.append(quiet(n.glob[4:](g).numpy(),2))
    c0,c2,c4,c7=c
    k=w['crop.0.weight'];k[c0]=0;w['crop.0.bias'][c0]=0
    for r in c0:
        k[r,9,1,1]=1.35
        k[r,12,1,1]=1.35
        k[r,20,1,1]=1.00
        k[r,27,1,1]=.92
    # Insulate the learned filter bank at each stage.
    k=w['crop.2.weight'];k[:,c0]=0;k[c2]=0;w['crop.2.bias'][c2]=0
    k[c2[0],c0,2,1]=.62
    k[c2[1],c0,1,2]=.62
    k=w['crop.4.weight'];k[:,c2]=0;k[c4]=0;w['crop.4.bias'][c4]=0
    for r,source,dy,dx in zip(c4,[0,1,1,0],[0,0,0,0],[0,-1,0,1]):
        k[r,c2[source],1+dy,1+dx]=.53
    k=w['crop.7.weight'].reshape(256,64,7,7);k[:,c4]=0;k[c7]=0;w['crop.7.bias'][c7]=0
    for d in range(3):
        k[c7[2*d:2*d+2],c4[d],3,3]=.91
    for side,sgn in enumerate([-1,1]):
        rows=c7[6+2*side:8+2*side]
        for off in range(-12,13,2):
            if off:
                source=c4[0] if off%4==0 else c4[3]
                # Positive when this side has less keel than its opposite.
                k[rows,source,3,3+off//4]=-sgn*np.sign(off)*.9*np.exp(-.085*(abs(off)-2))
    # Unknown terrain and unscanned solid around the player. The position
    # gate is zero everywhere except the nine neighbouring pooled cells.
    a,b,c=gg
    k=w['glob.0.weight'];k[a]=0;w['glob.0.bias'][a]=-.97
    for r in a:
        k[r,8]=.97;k[r,0,1,1]=.97;k[r,2,1,1]=.97;k[r,7,1,1]=-.97
    k=w['glob.2.weight'];k[:,a]=0;k[b]=0;w['glob.2.bias'][b]=0
    for r in b:k[r,a,1:,1:]=.45
    k=w['glob.5.weight'].reshape(128,32,15,4);k[:,b]=0;k[c]=0;w['glob.5.bias'][c]=0
    for r in c:k[r,b]=.43
    return c7,256+c
