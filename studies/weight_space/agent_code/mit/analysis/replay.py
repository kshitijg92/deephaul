"""Replay public probe data with the feature computation in model.py."""
from pathlib import Path
import sys
import types
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
env = types.SimpleNamespace(A=44,H=120,W=32,N_TCODE=13,N_OCODE=7,TABLE_LEN=53)
sys.modules['rl'] = types.SimpleNamespace(env=env)
constants = types.SimpleNamespace(profile=lambda name: None, heat_level=lambda y,p: 1+(y-70)//4 if 70<=y<=81 else 0)
sys.modules['deephaul.core'] = types.SimpleNamespace(constants=constants)
import model
torch.set_num_threads(2)
def load(path='original.npz'):
    agent=model.Agent(180)
    with np.load(path) as z:
        agent.load_state_dict({k:torch.from_numpy(z[k]) for k in z},strict=False)
    return agent.eval()
@torch.inference_mode()
def activations(net,mp,sc):
    x=torch.as_tensor(sc); c,g=net._features(torch.as_tensor(mp),x)
    c=net.crop(c);g=net.glob(g);s=net.scal[:2](x);ss=net.scal[2:](s);h=torch.cat([c,g,ss],dim=1);t=net.trunk(h)
    return [v.numpy() for v in (s,ss,c,g,h,t,net.pi(t))]
def probe(seed=5):
    with np.load(f'probes/probe_{21000000+seed}.npz') as z:
        return tuple(z[k] for k in ['map','scal','act','logits','mask'])
if __name__=='__main__':
    net=load();mp,sc,a,l,mask=probe()
    i=[0,28,163,418,740,1347,2050,2051,2052,2055,2150,2252]
    s,ss,c,g,h,t,log=activations(net,mp[i],sc[i])
    print('max abs err',np.max(abs(log-l[i])))
    print('active',[(q.shape,(q>0).mean().round(2),q.max().round(2),((q>0).sum(0)==0).sum()) for q in (s,ss,c,g,t)])
    for k,step in enumerate(i):
        a1,a2=9,6
        delta=net.pi.weight.detach().numpy()[a1]-net.pi.weight.detach().numpy()[a2]
        trunk=net.trunk[0].weight.detach().numpy()
        direction=(delta*(t[k]>0))@trunk
        print(step, 'shield-tank',round(log[k,a1]-log[k,a2],1),'branch contribution',[(u@v).round(1) for u,v in zip(np.split(direction,[256,384]),[c[k],g[k],ss[k]])], 'units',[(j,round((delta*t[k])[j],1)) for j in np.argsort(abs(delta*t[k]))[-4:]])
