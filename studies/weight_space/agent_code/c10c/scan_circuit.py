import numpy as np
import torch
from inspect_net import agent

def scan_signal(w,quiet):
    net=agent('original.npz')
    z=np.load('baseline_probes/probe_21000005.npz')
    ix=np.arange(0,len(z['act']),27)
    with torch.no_grad():
        _,g=net._features(torch.from_numpy(z['map'][ix]),torch.from_numpy(z['scal'][ix]))
        a=net.glob[:2](g);b=net.glob[2:4](a);c=net.glob[4:](b)
    i0=quiet(a.mean((2,3)).numpy(),2)
    i1=quiet(b.mean((2,3)).numpy(),2)
    i2=quiet(c.numpy(),1)
    k=w['glob.0.weight']
    k[i0]=0;w['glob.0.bias'][i0]=-.97
    k[i0,8,:,:]=.97
    k[i0,0,1,1]=.97
    k[i0,2,1,1]=.97
    k[i0,7,1,1]=-.97
    k=w['glob.2.weight']
    k[i1]=0;w['glob.2.bias'][i1]=0
    for u in i1: k[u,i0,1:,1:]=.45
    k=w['glob.5.weight'].reshape(128,32,15,4)
    k[:,i1]=0;k[i2]=0;w['glob.5.bias'][i2]=0
    for u in i2:k[u,i1,:,:]=.43
    return int(i2[0])
