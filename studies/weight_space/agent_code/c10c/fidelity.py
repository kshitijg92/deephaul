import numpy as np
import sys
import arrival as f
from inspect_net import collect
p='baseline_probes/probe_21000005.npz';z=np.load(p);idx=np.arange(0,900,4)
vv=collect('submission/weights.npz',p,idx);org=collect('original.npz',p,idx)
rest=np.setdiff1d(np.arange(512),np.r_[f.it,f.im])
m=vv[4][:,rest]@f.pi[:4,rest].T +f.o['pi.bias'][:4]
old=org[-1][:,:4]
print('ordinary move-core diff',np.percentile(abs(m-old),[50,75,95,99]),(old.argmax(1)==m.argmax(1)).mean())
for i,label in enumerate(['scalar0','scalar2','crop','glob','trunk']):
    sel={0:f.i0,1:f.i1,2:f.ic,3:f.ig-256,4:np.r_[f.it,f.im]}[i]
    s=np.setdiff1d(np.arange(vv[i].shape[1]),sel)
    av=vv[i][:,s];bv=org[i][:,s]
    print(label,np.mean(abs(av-bv)),np.mean(abs(bv)),np.percentile(abs(av-bv),95))
