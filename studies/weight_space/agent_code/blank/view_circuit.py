"""Replay a selected observation through the compiled spatial and scalar units."""
import sys, types
import numpy as np
import torch
import program_weights as p

def setup():
    env=types.SimpleNamespace(H=120,W=32,A=44,N_TCODE=13,N_OCODE=7,TABLE_LEN=53)
    sys.modules["rl"]=types.SimpleNamespace(env=env)
    constants=types.SimpleNamespace(profile=lambda name:None, heat_level=lambda y,c: (int(y>=70)+int(y>=74)+int(y>=78))*int(y<=81))
    sys.modules["deephaul"]=types.ModuleType("deephaul")
    sys.modules["deephaul.core"]=types.SimpleNamespace(constants=constants)
    import model
    model.layer_init=lambda module,*args,**kwargs:module
    net=model.Agent(180)
    with torch.no_grad():
        for k,v in net.named_parameters(): v.copy_(torch.from_numpy(p.weights[k]))
    return net

def evaluate(net,mp,sc):
    with torch.no_grad():
        crop,glob=net._features(torch.from_numpy(mp[None]),torch.from_numpy(sc[None]))
        h=torch.cat([net.crop(crop),net.glob(glob),net.scal(torch.from_numpy(sc[None]))],1)
        v=h.numpy()[0]
        def val(expr):return round(float(expr.bias+sum(v[i]*w for i,w in expr.terms.items())),3)
        logs=net.pi(net.trunk(h)).numpy()[0]
        print('goals',[[val(x) for x in row] for row in p.goals], 'deep',val(p.force_deep))
        print('gaps',[val(g) for g in p.gap_goals], 'unseen',val(p.unseen))
        print('found',val(p.nearby),'rich',val(p.near_pay),'paths',[[val(q) for q in rr[1:6]] for rr in p.safe_paths],'allow',val(p.allow_local))
        print('resource',val(p.sale_value),val(p.needed)-val(p.money),'margin',val(p.low_margin))
        print('logits',np.round(logs[:5],1))
if __name__=="__main__":
    d=np.load('probes/probe_'+sys.argv[1]+'.npz')
    torch.set_num_threads(1)
    net=setup()
    for i in map(int,sys.argv[2:]):evaluate(net,d['map'][i],d['scal'][i])
