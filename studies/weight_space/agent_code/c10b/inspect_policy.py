"""Forward passes on public probe observations, with constants from the game rules."""
import sys
from types import ModuleType, SimpleNamespace as NS
import numpy as np
import torch

torch.set_num_threads(2)
sys.modules['rl'] = NS(env=NS(A=44, N_TCODE=13, N_OCODE=7, TABLE_LEN=53, W=32, H=120))
sys.modules['deephaul.core'] = NS(constants=NS(profile=lambda _: None,
    heat_level=lambda y, _: (1+(y-70)//4 if 70 <= y <= 81 else 0)))
import model
model.layer_init = lambda module, **kwargs: module

def load_agent(weights):
    agent = model.Agent(180)
    agent.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in weights.items()}, strict=False)
    return agent.eval()

@torch.inference_mode()
def activations(agent, mp, sc):
    crop,g = agent._features(torch.from_numpy(mp),torch.from_numpy(sc))
    s0=agent.scal[:2](torch.from_numpy(sc))
    s2=agent.scal[2:](s0)
    h=agent.trunk(torch.cat([agent.crop(crop),agent.glob(g),s2],1))
    return [v.numpy() for v in (s0,s2,h,agent.pi(h))]

def reference_states():
    from pathlib import Path
    mp, sc, logits = [], [], []
    for p in sorted(Path('probes').glob('probe_*.npz')):
        if p.stem not in ('probe_21000002','probe_21000005','probe_21000063'): continue
        d=np.load(p)
        s=d['scal']
        idx=np.union1d(np.arange(0,len(s),7), np.flatnonzero(s[:,2]))
        mp.append(d['map'][idx])
        sc.append(s[idx])
        logits.append(d['logits'][idx])
    return tuple(map(np.concatenate,(mp,sc,logits)))

if __name__ == '__main__':
    agent=load_agent(np.load('original.npz'))
    mp,s,l=reference_states()
    pieces=[activations(agent,mp[i:i+32],s[i:i+32]) for i in range(0,len(s),32)]
    s0,s2,h,p=[np.concatenate(x) for x in zip(*pieces)]
    print('forward logit error',np.max(np.abs((p-l)[l>-1e8])))
    np.savez('reference_acts.npz',s0=s0,s2=s2,h=h)
