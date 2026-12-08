from inspect_policy import *
from collections import defaultdict
a=load_agent(np.load('original.npz'))
mp,s,_=reference_states();mp=mp[::5];s=s[::5]
sums=defaultdict(list)
for name in ['crop.1','crop.3','crop.5','crop.8','glob.1','glob.3','glob.6']:
 def hook(m,x,v,key=name):
    sums[key].append(v.detach().numpy().reshape(v.shape[0],v.shape[1],-1).mean(2))
 a.get_submodule(name).register_forward_hook(hook)
for i in range(0,len(s),16):activations(a,mp[i:i+16],s[i:i+16])
out={k:np.concatenate(v) for k,v in sums.items()}
for k,v in out.items():print(k,np.round(np.quantile(v.mean(0),[0,.1,.25,.5,.75,1]),4))
np.savez('reference_spatial.npz',**out)
