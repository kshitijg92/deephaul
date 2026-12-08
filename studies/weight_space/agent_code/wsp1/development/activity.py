"""Measure constant or low-variance channels used by the original miner."""
import numpy as np, torch
from pathlib import Path
from inspect_net import load_net
torch.set_num_threads(2)
net=load_net('original.npz')
arrs={l:[] for l in ['scal.1','scal.3','trunk.1','glob.1','glob.3','glob.6']}
def hook(name):
 def rec(_,args,x):
    a=x.detach().numpy()
    if a.ndim==4:a=a.mean(axis=(2,3))
    arrs[name].append(a.copy())
 return rec
for l in arrs:net.get_submodule(l).register_forward_hook(hook(l))
with torch.no_grad():
 for path in sorted(Path('probes').glob('*.npz')):
    z=np.load(path);s=z['scal'];i=np.where(s[:,42:45].sum(1)<.5)[0][::20]
    m=z['map'][i];s=s[i]
    for t in range(0,len(s),40):
        net(torch.from_numpy(m[t:t+40]),torch.from_numpy(s[t:t+40]))
out={}
for k,parts in arrs.items():
 a=np.concatenate(parts,axis=0)
 for akey,v in [('mean',a.mean(0)),('std',a.std(0)),('max',a.max(0))]:out[k+akey]=v
 print(k,a.shape, 'std quantiles',np.quantile(a.std(0),[0,.05,.1,.2,.5,1]).round(3))
np.savez('mining_activity.npz',**out)
