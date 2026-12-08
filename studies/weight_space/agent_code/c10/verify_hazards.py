import numpy as np
from pathlib import Path
from inspect_net import model,run
import program_weights as p
for n in [20,21,22]:
    z=np.load(f'probes/probe_{21000000+n}.npz');s=z['scal'];a=z['act'];mp=z['map'];l=z['logits'];m=z['mask']
    i=np.flatnonzero(a<4);x=np.rint(31*s[i,0]).astype(int);y=np.rint(119*s[i,1]).astype(int)
    dx=np.array([0,0,-1,1]);dy=np.array([-1,1,0,0]);flag=mp[i,2,y+dy[a[i]],x+dx[a[i]]]>0
    risk=i[flag];cons=np.flatnonzero(a==20);ids=np.unique(np.r_[risk,cons])
    d={k:z[k][ids].copy() for k in z}
    net=model('submission/weights.npz')
    v,_,h=run(net,d,True)
    f=np.concatenate([h['crop.7'],h['glob.5']],axis=1)
    decoded=np.stack([f@p.map_vectors['hazard'+str(j)] for j in range(4)],1)
    vs=np.where(m[ids],v,-1e9)
    print('seed',n,'max prob of previously chosen flagged moves',np.round([np.exp(vs[j,a[k]]-vs[j].max())/np.exp(vs[j]-vs[j].max()).sum() for j,k in enumerate(ids) if k in risk],4))
    print('decoded hazard values',np.round([decoded[j,a[k]] for j,k in enumerate(ids) if k in risk],4))
    print('cell action gaps on previously premature uses',np.round([vs[j,20]-vs[j,:4].max() for j,k in enumerate(ids) if k in cons],1))
