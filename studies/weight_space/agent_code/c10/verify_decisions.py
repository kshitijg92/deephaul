from inspect_net import *
import program_weights as p
d=states([Path('probes')/f'probe_{i}.npz' for i in (21000000,21000005,21000006,21000011,21000014)])
net=model('submission/weights.npz');v,_,h=run(net,d,True)
core=v-h['trunk.0'][:,p.T]@p.W('pi')[:,p.T].T
old=d['logits']
s=d['scal'];base=s[:,2]>.5;stock=(s[:,54]==1)&(s[:,40]==1)
dxy=(core-old)[:,:4];dxy-=dxy.mean(1)[:,None]
print('stock inherited movement discrepancy',np.percentile(dxy[stock&~base],[2,10,25,50,75,90,98]).round(2))
print('initial',v[0,[1,2,3,4,6,8,9,13,14,15,16]].round(1))
for label,g in [('non-emergency',(s[:,11]<.55)&(s[:,120]>.4)&(s[:,7]>.85)),('full',(s[:,11]>.9)&(s[:,7]>.85)),('damaged',s[:,7]<.48)]:
 g&=(s[:,40]>.5)&~base
 vals=v[g,31]-np.where(d['mask'][g,:4],v[g,:4],-1e9).max(1)
 print('return logit above movement when '+label,np.percentile(vals,[5,25,50,75,95]).round(1))
# Actual and counterfactual states across the opening, the shop transition and the final drive.
z=np.load('probes/probe_21000005.npz')
net=model('submission/weights.npz')
for i,shield in [(0,0),(1,0),(28,0),(418,0),(2050,0),(2050,1),(2050,2),(2050,3),(2050,4),(2065,3),(2180,3),(2250,3)]:
 sample={k:z[k][[i]].copy() for k in z}
 sc=sample['scal']
 sc[0,40:45]=0;sc[0,40+shield]=1
 if shield:
    sc[0,53]=sc[0,57]=1;sc[0,52]=sc[0,56]=sc[0,54]=0
    for j in [13,30]:sample['mask'][0,j]=False
 va=run(net,sample)[0][0]
 mask=sample['mask'][0]
 print(i,'shield',shield,'top',[(a,round(float(va[a]),1)) for a in np.argsort(-np.where(mask,va,-1e9))[:5]])
