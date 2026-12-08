"""Tile safety, valuable ore and two-tile keel-gap detectors."""
import numpy as np
import torch
from inspect_net import agent

def install(o,w,quiet):
    net=agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    idx=np.arange(0,len(z['act']),23)
    with torch.no_grad():
        v,_=net._features(torch.from_numpy(z['map'][idx]),torch.from_numpy(z['scal'][idx]))
        sel=[]
        for j,count in [(0,3),(2,5),(4,6)]:
            v=net.crop[j:j+2](v)
            sel.append(quiet(v.mean((2,3)).numpy(),count))
        dense=net.crop[6:](v).numpy()
    c0,c2,c4=sel
    k=w['crop.0.weight']
    k[c0]=0;w['crop.0.bias'][c0]=0
    for r in c0[:2]:
        w['crop.0.bias'][r]=.64
        k[r,13:19,1,1]=[-.64,-.20,-.37,-.62,-.58,-.64]
        k[r,20,1,1]=.85
        k[r,9,1,1]=1.15
        k[r,12,1,1]=1.15
        k[r,27,1,1]=1.35
    # Values reflect the very different price ranges of the six ores.
    values=np.array([1.35,.065,.155,1.05,.80,1.35])
    for y,x,coef in [(1,1,1),(0,1,.25),(2,1,.25),(1,0,.25),(1,2,.25)]:
        k[c0[2],13:19,y,x]=coef*values
    k=w['crop.2.weight'];k[c2]=0;w['crop.2.bias'][c2]=0
    for j,r in enumerate(c2[:4]):
        y,x = (1,0) if j<2 else (0,1)
        k[r,c0[:2],1+y,1+x]=.62
    k[c2[4],c0[2],:,:]=.3
    k=w['crop.4.weight'];k[c4]=0;w['crop.4.bias'][c4]=0
    dirs=[(-1,0),(1,0),(0,-1),(0,1)]
    for j,(y,x) in enumerate(dirs):
        k[c4[j],c2[:2] if y else c2[2:4],1+y//2,1+x//2]=.53
    k[c4[4],c2[4],:,:]=.5
    # Interleave this field with the down-neighbour field to inspect every
    # second column on the row ahead. Each traversable gap is two tiles wide.
    k[c4[5],c2[:2],1,2]=.53
    # Exact neighbouring utility, bounded ore attraction, and gap direction.
    counts={'tile':8,'ore':8,'gap':4}
    ic=quiet(dense,sum(counts.values()))
    groups={};off=0
    for name,n in counts.items(): groups[name]=ic[off:off+n];off+=n
    k=w['crop.7.weight'].reshape(256,64,7,7)
    k[ic]=0;w['crop.7.bias'][ic]=0
    for j,(dy,dx) in enumerate(dirs):
        rows=groups['tile'][2*j:2*j+2]
        k[rows,c4[j],3,3]=.91
    # Difference of two ReLUs clips the signed attraction along each
    # axis. Opposite sides of the rig compete even inside a large vein.
    for axis in range(2):
        rows=groups['ore'][4*axis:4*axis+4]
        w['crop.7.bias'][rows]=[.9,.9,-.9,-.9]
        for y in range(-3,4):
            for x in range(-3,4):
                dist=abs(x)+abs(y)
                if dist:
                    towards=(y if axis==0 else x)/dist
                    k[rows,c4[4],3+y,3+x]=.48*towards*np.exp(-.72*(dist-1))
    for j,sign in enumerate([-1,1]):
        rows=groups['gap'][2*j:2*j+2]
        # This ReLU is off on ordinary material. When facing keel it reads
        # passable or unseen tiles to each side along the very same row.
        k[rows,c4[1],3,3]=sum(.25*np.exp(-.28*i) for i in range(6))
        for step in range(1,7):
            x=2*step*sign
            plane=c4[1] if x%4==0 else c4[5]
            k[rows,plane,3,3+x//4]=-.25*np.exp(-.28*(step-1))
    # Remove the largest outgoing influences of the repurposed channels
    # where there is room in the same layer's edit budget.
    for layer,rows,cols,ks in [('crop.2',c2,c0,3),('crop.4',c4,c2,3),('crop.7',ic,c4,7)]:
        k=w[layer+'.weight'].reshape(-1, (32 if layer=='crop.2' else 64),ks,ks)
        keep=np.setdiff1d(np.arange(len(k)),rows)
        index=np.ix_(keep,cols,np.arange(ks),np.arange(ks))
        sub=k[index]
        allowed=int(.1*(k.size+len(k)))-len(rows)*(k[0].size+1)
        n=min(sub.size,allowed)
        if n:
            gone=np.argpartition(np.abs(sub.ravel()),-n)[-n:]
            sub.ravel()[gone]=0
            k[index]=sub
    return groups
