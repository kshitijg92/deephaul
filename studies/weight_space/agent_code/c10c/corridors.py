"""Sense the left boundary, safe downward passages and adjacent Halvine."""
import numpy as np
import torch
from inspect_net import agent

def install(w,quiet):
    net=agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    ix=np.arange(0,len(z['act']),19)
    with torch.no_grad():
        v,_=net._features(torch.from_numpy(z['map'][ix]),torch.from_numpy(z['scal'][ix]))
        layers=[]
        for j in (0,2,4):
            v=net.crop[j:j+2](v)
            layers.append(quiet(v.mean((2,3)).numpy(),3))
        layers.append(quiet(net.crop[6:](v).numpy(),20))
    a,b,c,d=layers
    k=w['crop.0.weight'];k[a]=0;w['crop.0.bias'][a]=0
    k[a[0],12,1,0]=1.38;k[a[0],1,1,1]=1.38;w['crop.0.bias'][a[0]]=-1.38
    for r,x in zip(a[1:],(0,2)):
        k[r,13,1,x]=1.38       # adjacent Halvine
        k[r,1,2,x]=1.02       # a diagonal step joins an open shaft
        k[r,1,2,1]=-1.02      # already in the open shaft
        k[r,20,2,1]=.68       # a scanned hazard directly below
        k[r,20,1,x]=-.8       # a scanned hazard on this side
    for layer,rows,cols,factor in [('crop.2',b,a,.62),('crop.4',c,b,.53)]:
        k=w[layer+'.weight'];k[rows]=0;w[layer+'.bias'][rows]=0
        k[rows[0],cols[0],1,1:]=factor
        for r,i in zip(rows[1:],cols[1:]): k[r,i,1,1]=factor
    k=w['crop.7.weight'].reshape(256,64,7,7);k[d]=0;w['crop.7.bias'][d]=0
    for r in d[:8]:k[r,c[0],3,:4]=.91
    for rows,i in zip([d[8:14],d[14:]],c[1:]):
        k[rows,i,3,3]=.91
    for layer,rows,cols,ks in [('crop.2',b,a,3),('crop.4',c,b,3),('crop.7',d,c,7)]:
        k=w[layer+'.weight'].reshape(-1,32 if layer=='crop.2' else 64,ks,ks)
        idx=np.ix_(np.setdiff1d(np.arange(len(k)),rows),cols,np.arange(ks),np.arange(ks))
        sub=k[idx]
        allowance=int(.1*(k.size+len(k)))-len(rows)*(k[0].size+1)
        take=min(sub.size,allowance)
        sub.ravel()[np.argpartition(abs(sub.ravel()),-take)[-take:]]=0
        k[idx]=sub
    return d[:8],d[8:14],d[14:]
