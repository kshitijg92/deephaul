from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
E = SimpleNamespace(N_TCODE=13, N_OCODE=7, TABLE_LEN=53, A=44, H=120, W=32)
R = 12
OOB = 12
HEAT = torch.zeros(120)
for i in range(3):
    HEAT[70+i*4:74+i*4] = i+1
def _shield_offset(): return 40
def layer_init(layer, **kwargs): return layer
exec(Path('model.py').read_text().split('class RecurrentAgent')[0].split('class Agent',1)[1].join(['class Agent','']))
def agent(path):
    net = Agent(180)
    w = dict(np.load(path))
    net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()}, strict=False)
    return net.eval()
@torch.no_grad()
def forward(net, m,s):
    c,g = net._features(torch.from_numpy(m),torch.from_numpy(s))
    c = net.crop(c);g=net.glob(g); a=net.scal[:2](torch.from_numpy(s)); b=net.scal[2:](a)
    h=net.trunk(torch.cat([c,g,b],1))
    return [t.numpy() for t in [a,b,c,g,h,net.pi(h)]]
def collect(path,probe,inds):
    net=agent(path)
    z=np.load(probe); m=z['map'][inds]; s=z['scal'][inds]
    parts=[forward(net,m[i:i+64],s[i:i+64]) for i in range(0,len(s),64)]
    return [np.concatenate(a) for a in zip(*parts)]
if __name__=='__main__':
    path='probes/probe_21000005.npz'
    z=np.load(path); idx=np.unique(np.r_[np.arange(0,len(z['act']),9),np.where(z['act']>3)[0]])
    data=collect('original.npz',path,idx)
    print('logit error',abs((data[-1]-z['logits'][idx])[z['mask'][idx]]).max())
    for label,v in zip(('scal0','scal2','crop7','glob5','trunk'),data):
        print(label,'inactive',sum(v.max(0)==0),'quantiles (max)',np.percentile(v.max(0),[0,5,10,25,50,90,100]),'quantiles (mean)',np.percentile(v.mean(0),[0,5,10,25,50,90,100]))
