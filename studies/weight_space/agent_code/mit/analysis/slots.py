"""Inspect rarely active units for circuit placement; no labels, scores or optimization."""
from replay import *
net=load(); packets=[]
for seed in [0,2,5]:
    mp,sc,a,l,mask=probe(seed)
    idx=np.union1d(np.arange(0,len(a),7),np.where(a>=5)[0])
    for batch in np.array_split(idx,10):
        packets.append(activations(net,mp[batch],sc[batch]))
for layer,n in [(0,20),(1,15),(2,20),(3,12),(5,70)]:
    arr=np.concatenate([p[layer] for p in packets])
    order=np.argsort(arr.max(0),kind='stable')[:n]
    print(layer,'indices',order.tolist(),'max',arr[:,order].max(0).round(2).tolist())
