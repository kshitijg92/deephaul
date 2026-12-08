import numpy as np
from inspect_net import model,run
net=model('submission/weights.npz')
for n in (300,301,302,303):
 z=np.load(f'probes/probe_{21000000+n}.npz'); s=z['scal'];a=z['act'];mp=z['map'];m=z['mask']
 ids=np.flatnonzero((s[:,120]>.34)&(s[:,11]<.65)&(s[:,7]>.55)&(s[:,43:45].sum(1)<.5)&(a<4)&(s[:,1]>.02))
 x=np.rint(s[ids,0]*31).astype(int);y=np.rint(s[ids,1]*119).astype(int)
 X=np.clip(x[:,None]+[0,0,-1,1],0,31);Y=np.clip(y[:,None]+[-1,1,0,0],0,119)
 near=(mp[ids[:,None],1,Y,X]>0)&m[ids,:4]
 wanted=near.any(1);ids=ids[wanted];near=near[wanted]
 data={k:z[k][ids] for k in z}; logits,_,_=run(net,data)
 def prob(l):
    exp=np.exp(np.where(m[ids],l,-1e9)-np.where(m[ids],l,-1e9).max(1)[:,None])
    return (exp[:,:4]*near).sum(1)/exp.sum(1)
 print(n,'adjacent legal samples',len(ids),'previous prob',round(prob(z['logits'][ids]).mean(),2),'programmed prob',round(prob(logits).mean(),2))
