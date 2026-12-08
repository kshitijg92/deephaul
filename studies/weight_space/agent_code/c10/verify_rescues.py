from inspect_net import *
net=model('submission/weights.npz')
for n,ids in [(304,[727,730,733,734]),(305,[1414,1533]),(306,[903,905,908,910,911,912]),(307,[624,625,626,629,630,700,701,930])]:
 z=np.load(f'probes/probe_{21000000+n}.npz')
 d={k:z[k][ids] for k in z}
 v,_,_=run(net,d)
 for i,act,vi,mi in zip(ids,d['act'],v,d['mask']):
    old=z['logits'][i];print(n,i,'old',act,'new top',[(int(a),round(float(vi[a]),1)) for a in np.argsort(-np.where(mi,vi,-1e9))[:3]])
