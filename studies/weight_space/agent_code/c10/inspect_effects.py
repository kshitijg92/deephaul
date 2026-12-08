from inspect_net import *
from program_weights import T,crop_groups,s2,s1,rules,g2,offset2,B,var
from collections import Counter
p=[Path('probes')/f'probe_{i}.npz' for i in [21000005,21000006,21000011,21000012,21000014]]
d=states(p)
m=model('submission/weights.npz')
v,_,h=run(m,d,True)
old,_,h0=run(model('original.npz'),d,True)
heads=m.pi.weight.detach().numpy()
core=v-h['trunk.0'][:,T]@heads[:,T].T
s=d['scal'];f=np.stack([sum(s[:,j]*v for j,v in cond.items()) for cond in var.values()],1)
decoded=(h['scal.2'][:,s2]-offset2)@B/(len(B)*g2)
for k,col in zip(var,(decoded-f).T): print(k,np.percentile(col,[0,10,50,90,100]).round(3))
for phase in ['stock','auger']:
 group=(s[:,54]==1 if phase=='stock' else s[:,57]==1)&(s[:,2]==0)&(s[:,40]==1)
 print(phase,'logit diff',np.percentile((core-old)[group,:5],[2,25,50,75,98],axis=0).round(1))
 print(phase,'rule contribution',np.percentile((v-core)[group,:5],[2,25,50,75,98],axis=0).round(1))
 focus=group&(s[:,11]>.85)
 print('full cargo top',Counter(np.where(d['mask'][focus],v[focus],-1e9).argmax(1)))
 print('marginM',np.percentile(v[focus,31]-v[focus,:4].max(1),[0,25,50,75,100]).round(1))
print('new feature residuals')
for i,(name,sw,cw,out) in enumerate(rules):
 expected=np.maximum((offset2+g2*f@B.T)@sw+h['crop.7']@cw,0)
 residual=h['trunk.0'][:,T[i]]-expected
 print(name, 'residual',np.percentile(residual,[2,50,98]).round(2)) if i==0 or name!=rules[i-1][0] else None
