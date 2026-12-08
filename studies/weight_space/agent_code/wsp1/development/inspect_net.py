"""Run the public model on the public probe dump with its documented constants."""
import sys
import types
import numpy as np
import torch

def load_net(path):
    env=types.SimpleNamespace(N_TCODE=13,N_OCODE=7,A=44,TABLE_LEN=53,H=120,W=32)
    sys.modules['rl']=types.SimpleNamespace(env=env)
    constants=types.SimpleNamespace(profile=lambda name:None,heat_level=lambda y,prof:0 if y<70 or y>81 else 1+(y-70)//4)
    sys.modules['deephaul.core']=types.SimpleNamespace(constants=constants)
    import model
    model.layer_init=lambda layer,**kwargs:layer
    agent=model.Agent(180)
    weights=np.load(path)
    agent.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights},strict=False)
    return agent.eval()

if __name__=='__main__':
    z=np.load('probes/probe_21000005.npz')
    torch.set_num_threads(2)
    net=load_net('original.npz')
    sums={}
    handles=[]
    for name,module in net.named_modules():
        if isinstance(module,torch.nn.ReLU):
            def record(m,i,out,name=name):
                avg=out.mean(dim=(0,2,3) if out.ndim==4 else 0).detach().numpy()
                sums[name]=sums.get(name,0)+avg
            handles.append(module.register_forward_hook(record))
    sel=np.arange(0,len(z['act']),3);m=z['map'][sel];s=z['scal'][sel];l=z['logits'][sel]
    with torch.no_grad():
        for a in range(0,len(m),32):
            p,_=net(torch.from_numpy(m[a:a+32]),torch.from_numpy(s[a:a+32]))
            if a==0:print('forward max difference',np.abs(p.numpy()-l[:32]).max())
    for k,v in sums.items():
        v/=np.ceil(len(sel)/32)
        print(k,np.quantile(v,[0,.05,.1,.25,.5,.9,1]).round(3))
    np.savez('baseline_activations.npz',**sums)
