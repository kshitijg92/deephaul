import numpy as np,sys
from collections import Counter
from inspect_net import load_net
import torch
import wire_policy as p
torch.set_num_threads(2)
n=load_net('submission/weights.npz')
layers=['crop.8','glob.6','scal.3','trunk.1']
def inspect(path,start=0,stop=None,stride=10):
    z=np.load(path)
    m=z['map'][start:stop:stride];s=z['scal'][start:stop:stride]; act=z['act'][start:stop:stride]
    server=z['logits'][start:stop:stride]
    vals={}
    def hook(name):
        return lambda m,i,o:vals.update({name:o.detach().numpy()})
    h=[n.get_submodule(l).register_forward_hook(hook(l)) for l in layers]
    with torch.no_grad(): pred,_=n(torch.from_numpy(m),torch.from_numpy(s))
    h0=np.concatenate([vals['crop.8'],vals['glob.6'],vals['scal.3']],axis=1)
    def calc(e):
        return e.get(-1,0)+sum(v*h0[:,j] for j,v in e.items() if j>=0)
    obs={k:calc(getattr(p,k)) for k in ['target_x','target_y','local','go','halvine','fish0','chase0','funded','crowded','fuel_home','lode_x','lode_y','early','lower_local']}
    print('maximum abs error',np.abs(pred.numpy()-server).max(), 'median',np.median(np.abs(pred.numpy()-server)))
    for i in range(len(s)):
        y,x=np.rint(s[i,[1,0]]*[119,31]).astype(int)
        lo=s[i,68]; cr=round(s[i,9]*10000)
        print(start+i*stride,round(3000*(1-s[i,18])),f'@{x:2},{y:2}',f'fu={s[i,3]*1100:.0f}',f'hp={s[i,6]*300:.0f}',f'kg={s[i,13]*680:.0f}',f'cr={cr}',f'goal={obs["target_x"][i]:.1f},{obs["target_y"][i]:.1f}', 'deepgoal', (round(obs['lode_x'][i],1),round(obs['lode_y'][i],1)), 'early',obs['early'][i], 'local',obs['local'][i],'home',obs['fuel_home'][i], 'action',act[i],'UDLR',server[i,:4].round(1), 'ores',np.unique(m[i,1],return_counts=True)[1][1:])
    for v in h:v.remove()
if __name__=='__main__':inspect('probes/probe_'+sys.argv[1]+'.npz',*[int(i) for i in sys.argv[2:]])
