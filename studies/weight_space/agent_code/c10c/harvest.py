"""Short-range ore potential and a one-bit record for keel traversal."""
import numpy as np
import torch
from inspect_net import agent

def install(w,quiet):
    n=agent('original.npz');z=np.load('baseline_probes/probe_21000005.npz')
    ix=np.arange(0,len(z['act']),19)
    with torch.no_grad():
        v,_=n._features(torch.from_numpy(z['map'][ix]),torch.from_numpy(z['scal'][ix]))
        layers=[]
        for j,count in [(0,2),(2,5),(4,5)]:
            v=n.crop[j:j+2](v);layers.append(quiet(v.mean((2,3)).numpy(),count))
        layers.append(quiet(n.crop[6:](v).numpy(),18))
    a,b,c,d=layers
    k=w['crop.0.weight'];k[a]=0;w['crop.0.bias'][a]=0
    k[a[0],12,1,0]=1.38;k[a[0],1,1,1]=1.38;w['crop.0.bias'][a[0]]=-1.38
    # The code-table value supplies the observed price signal. Tessaline
    # is particularly light; Corrite from the same region fills the hold faster.
    k[a[1],13:19,1,1]=[1.35,.32,.64,1.14,.97,1.31]
    k[a[1],25,1,1]=1.32;w['crop.0.bias'][a[1]]=-.40
    k=w['crop.2.weight'];k[b]=0;w['crop.2.bias'][b]=0
    k[b[0],a[0],1,1:]=.62
    for y in range(2):
        for x in range(2):k[b[1+2*y+x],a[1],1+y,1+x]=.62
    k=w['crop.4.weight'];k[c]=0;w['crop.4.bias'][c]=0
    k[c[0],b[0],1,1:]=.53
    dirs=[(-1,0),(1,0),(0,-1),(0,1)]
    for j,(dy,dx) in enumerate(dirs):
        for y in range(-2,4):
            for x in range(-2,4):
                dist=abs(y)+abs(x)
                if dist:
                    val=.532*max(0,dy*y+dx*x)/dist*np.exp(-.65*(dist-1))
                else:val=.12
                k[c[j+1],b[1+2*(y%2)+x%2],1+y//2,1+x//2]=val
    # Hand-designed axis differences are clipped, so the value of an
    # adjacent vein cannot overwhelm fuel or health decisions.
    k=w['crop.7.weight'].reshape(256,64,7,7)
    k[d]=0;w['crop.7.bias'][d]=0
    edge=d[:6];axes=d[6:]
    for r in edge:k[r,c[0],3,:4]=.91
    for axis in range(2):
        rows=axes[6*axis:6*axis+6]
        w['crop.7.bias'][rows]=[.9]*3+[-.9]*3
        k[rows,c[1+axis*2],3,3]=-.91
        k[rows,c[2+axis*2],3,3]=.91
        for y in range(-3,4):
            for x in range(-3,4):
                dist=abs(x)+abs(y)
                if not dist:continue
                direction=(y if axis==0 else x)/dist
                for p in c[1:]:
                    k[rows,p,3+y,3+x]=.26*direction*np.exp(-.60*(dist-1))
    # There are no connections into the new paths from the learned filters.
    # Minimize their feedback into the old paths within each layer budget.
    for layer,rows,cols,ks in [('crop.2',b,a,3),('crop.4',c,b,3),('crop.7',d,c,7)]:
        k=w[layer+'.weight'].reshape(-1,(32 if layer=='crop.2' else 64),ks,ks)
        idx=np.ix_(np.setdiff1d(np.arange(len(k)),rows),cols,np.arange(ks),np.arange(ks))
        sub=k[idx]
        allowance=int(.1*(k.size+len(k)))-len(rows)*(k[0].size+1)
        take=min(sub.size,allowance)
        sub.ravel()[np.argpartition(abs(sub.ravel()),-take)[-take:]]=0
        k[idx]=sub
    return edge,axes
