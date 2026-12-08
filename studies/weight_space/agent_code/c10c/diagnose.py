import numpy as np
import mining as e
from inspect_net import collect
import sys
file='probes/probe_210000%02d.npz'%int(sys.argv[1]);steps=np.array([int(i) for i in sys.argv[2:]])
orig=collect('original.npz',file,steps)
x=collect('submission/weights.npz',file,steps)
for j,i in enumerate(steps):
 print('step',i)
 for label,k in [('orig',None),('ordinary',np.setdiff1d(np.arange(512),np.r_[e.it,e.im])),('scalar',e.it),('tile',e.im[:8]),('ore',e.im[8:])]:
  val=orig[-1][j,:5] if k is None else e.pi[:5,k]@x[-2][j,k]
  print(label,np.round(val,2))
 print('crop',[(k,np.round(x[2][j,idx],2).tolist()) for k,idx in e.groups.items()])
