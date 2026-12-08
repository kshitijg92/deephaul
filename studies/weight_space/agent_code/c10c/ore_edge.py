"""Detect a mined tile at the left edge of the rig's own row.

Every keel band has a gap on the left. The right-hand set of possible
gap starts is too narrow to contain both gaps eight columns apart.
"""
import numpy as np
import torch
from inspect_net import agent

def install(w,quiet):
    n=agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    ix=np.arange(0,len(z['act']),19)
    with torch.no_grad():
        v,_=n._features(torch.from_numpy(z['map'][ix]),torch.from_numpy(z['scal'][ix]))
        c=[]
        for j,count in [(0,2),(2,4),(4,4)]:
            v=n.crop[j:j+2](v)
            c.append(quiet(v.mean((2,3)).numpy(),count))
        c.append(quiet(n.crop[6:](v).numpy(),8))
    a,b,c,d=c
    k=w['crop.0.weight'];k[a]=0;w['crop.0.bias'][a]=0
    k[a[0],12,1,0]=1.38;k[a[0],1,1,1]=1.38;w['crop.0.bias'][a[0]]=-1.38
    k[a[1],13,1,1]=1.38
    k=w['crop.2.weight'];k[:,a[0]]=0;k[b]=0;w['crop.2.bias'][b]=0
    for r in b[:2]:k[r,a[0],1,1:]=.62
    k[b[2],a[1],1,0]=.62;k[b[3],a[1],1,2]=.62
    k=w['crop.4.weight'];k[:,b[:2]]=0;k[c]=0;w['crop.4.bias'][c]=0
    for r in c[:2]:k[r,b[:2],1,1:]=.53
    k[c[2],b[2],1,1]=.53;k[c[3],b[3],1,1]=.53
    k=w['crop.7.weight'].reshape(256,64,7,7)
    k[:,c[:2]]=0;k[d]=0;w['crop.7.bias'][d]=.48
    for r in d:
        k[r,c[:2],3,:4]=.175
        k[r,c[2],3,3]=-.91;k[r,c[3],3,3]=.91
    return d
