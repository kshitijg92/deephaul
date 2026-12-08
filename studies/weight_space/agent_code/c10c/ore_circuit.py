"""Spatial filters for ore, weighted by distance and direction from the rig."""
import numpy as np
import torch
from inspect_net import agent

def install(original,weights,quiet):
    net = agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    idx=np.arange(0,len(z['act']),27)
    with torch.no_grad():
        v,_=net._features(torch.from_numpy(z['map'][idx]),torch.from_numpy(z['scal'][idx]))
        selected=[]
        for j,count in [(0,2),(2,5),(4,5)]:
            v=net.crop[j:j+2](v)
            selected.append(quiet(v.mean((2,3)).numpy(),count))
        dense = net.crop[6:](v).numpy()
    c0,c2,c4=selected
    w=weights['crop.0.weight']
    w[c0]=0
    weights['crop.0.bias'][c0]=0
    # Relative attractions of Halvine, Corrite, Tessaline, Aurelith,
    # Quorzel and Nyxshard. A single ore type is active on each ore tile.
    w[c0[0],13:19,1,1]=[1.35,.87,1.20,1.30,1.20,1.35]
    w[c0[1],0,:,:]=1/9
    w=weights['crop.2.weight']
    w[c2]=0
    weights['crop.2.bias'][c2]=0
    for y in range(2):
        for x in range(2):
            w[c2[2*y+x],c0[0],1+y,1+x]=.62
    w[c2[4],c0[1],:,:]=1/9
    w=weights['crop.4.weight']
    w[c4]=0
    weights['crop.4.bias'][c4]=0
    directions=[(-1,0),(1,0),(0,-1),(0,1)]
    for d,(uy,ux) in enumerate(directions):
        for y in range(-2,3):
            for x in range(-2,3):
                dist=abs(x)+abs(y)
                k = .14 if not dist else .53*max(0,uy*y+ux*x)/dist*np.exp(-.55*(dist-1))
                w[c4[d],c2[(y%2)*2+x%2],1+y//2,1+x//2]=k
    w[c4[4],c2[4]]=1/9

    # Deposit strength in the central 5x5 is resolved down to one tile.
    # Outside it, accumulate the contribution of each coarser 4x4 region.
    ncopy=3
    ic=quiet(dense,4*ncopy+2)
    w=weights['crop.7.weight'].reshape(256,64,7,7)
    w[ic]=0
    weights['crop.7.bias'][ic]=0
    for d,(uy,ux) in enumerate(directions):
        rows=ic[d*ncopy:(d+1)*ncopy]
        # Output is the complement of the capped attraction. Keeping this
        # bounded prevents a large blob from overruling an emergency return.
        weights['crop.7.bias'][rows]=.9
        w[rows,c4[d],3,3]=-.91
        for y in range(-3,4):
            for x in range(-3,4):
                norm=abs(x)+abs(y)
                if not norm: continue
                toward=max(0,uy*y+ux*x)/norm
                strength=.38*toward*np.exp(-.63*(norm-1))
                for k in c4[:4]:
                    w[rows,k,3+y,3+x]=-strength
    # Amount of unobserved terrain within scan range. A new scan reveals
    # most of this area, so its benefit disappears on the next step.
    for y in range(-1,2):
        for x in range(-1,2):
            w[ic[-2:],c4[4],3+y,3+x]=.75 if abs(y)+abs(x)<2 else .33

    # Insulate existing crop features from the inserted channels, starting
    # with their largest outgoing weights.
    keep=np.setdiff1d(np.arange(256),ic)
    sub=w[np.ix_(keep,c4,np.arange(7),np.arange(7))]
    allowed=int(.1*(w.size+256))-len(ic)*(64*49+1)
    if allowed>=sub.size: sub[:]=0
    else:
        order=np.argpartition(np.abs(sub.ravel()),-allowed)[-allowed:]
        sub.ravel()[order]=0
    w[np.ix_(keep,c4,np.arange(7),np.arange(7))]=sub
    return ic
