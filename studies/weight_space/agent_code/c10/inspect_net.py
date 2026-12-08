"""Forward passes on public probe dumps. Model imports supplied by public constants."""
from pathlib import Path
import types
import numpy as np
import torch

torch.set_num_threads(2)
env = types.SimpleNamespace(N_TCODE=13, N_OCODE=7, H=120, W=32, A=44, TABLE_LEN=53)
src = Path('model.py').read_text()
src = src.replace('from rl import env as E', '').replace('from deephaul.core import constants as C','')
src = src.replace('_PROF = C.profile("default")','')
src = src.replace('C.heat_level(y, _PROF)', 'sum(1 for low in (70,74,78) if low<=y<=81)')
namespace = dict(E=env)
exec(src, namespace)
Agent = namespace['Agent']

def model(path):
    with torch.device('meta'):
        namespace['HEAT'] = namespace['HEAT'].to('meta')
        m = Agent(180)
    weights = np.load(path)
    m.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights},assign=True,strict=False)
    m.heat = torch.tensor([0.]*12+[sum(low<=y<=81 for low in (70,74,78)) for y in range(120)]+[0.]*12)
    m.ar = torch.arange(25)
    return m.eval()

BASELINE_PROBES = [Path('probes') / f'probe_{21000000+i}.npz' for i in (0,1,2,3,5,6)]

def states(files):
    data = {}
    for p in files:
        z = np.load(p)
        s = z['scal']
        indexes=np.flatnonzero((np.arange(len(s))%9==0)|(s[:,2]>.5))
        for k in z:
            data.setdefault(k,[]).append(z[k][indexes])
    return {k:np.concatenate(v) for k,v in data.items()}

@torch.inference_mode()
def run(net, data, capture=False):
    stat = {}
    records = {}
    for n, seq in net.named_children():
        if n not in ('crop','glob','scal','trunk'):continue
        for i,l in enumerate(seq):
            if isinstance(l,torch.nn.ReLU):
                def save(module, inp, out, key=f'{n}.{i-1}'):
                    h=out.flatten(2) if out.ndim==4 else out[:,:,None]
                    stat.setdefault(key,[]).append(h.square().mean(2).numpy())
                    if out.ndim==2:records.setdefault(key,[]).append(out.numpy())
                if capture:l.register_forward_hook(save)
    scores=[]
    for i in range(0,len(data['scal']),32):
        a,v=net(torch.from_numpy(data['map'][i:i+32]),torch.from_numpy(data['scal'][i:i+32]))
        scores.append(a.numpy())
    return np.concatenate(scores),{k:np.sqrt(np.concatenate(v).mean(0)) for k,v in stat.items()},{k:np.concatenate(v) for k,v in records.items()}

if __name__ == '__main__':
    d=states(BASELINE_PROBES)
    scores,rms,_=run(model('original.npz'),d,True)
    print('max logit discrepancy',np.max(abs((scores-d['logits'])[d['mask']])))
    for k,r in rms.items():
        print(k, 'rms percentiles',np.round(np.percentile(r,[0,5,10,25,50,90,100]),3))
    np.savez('feature_rms.npz',**rms)
