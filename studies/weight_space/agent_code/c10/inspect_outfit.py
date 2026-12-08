from inspect_net import *
import program_weights as p
d=states(BASELINE_PROBES);s=d['scal'];net=model('submission/weights.npz')
v,_,h=run(net,d,True); diff=v-d['logits'];delta=diff[:,:4]-diff[:,:4].mean(1)[:,None]
for label,mask in [('ungated mining',(s[:,40]>.5)&(s[:,2]==0)),('first 500 ticks',(s[:,17]<1/6)&(s[:,2]==0))]:
 print(label,'movement discrepancy',np.percentile(delta[mask],[1,5,25,50,75,95,99]).round(3))
z=np.load('probes/probe_21000005.npz')
for i in [0,1,28,163,272,418,740,933,1347,1517,2050,2051,2052]:
    sample={k:z[k][[i]].copy() for k in z}
    va=run(net,sample)[0][0];mask=sample['mask'][0]
    print(i,'t',round(sample['scal'][0,17]*3000),'original',z['act'][i],'top',[(int(a),round(float(va[a]),1)) for a in np.argsort(-np.where(mask,va,-1e9))[:4]])
