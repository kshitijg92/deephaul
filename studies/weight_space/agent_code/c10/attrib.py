from inspect_effects import d,old,core,h0,h,group,p as probe_paths
import program_weights as p
import numpy as np
s=d['scal']
group=(s[:,54]==1)&(s[:,40]==1)&(s[:,2]==0)
sc=h['scal.2'].copy();sc[:,p.s2]=h0['scal.2'][:,p.s2]
crop=h['crop.7'].copy();crop[:,p.c7]=h0['crop.7'][:,p.c7]
for ca,sa in [(crop,h0['scal.2']),(h0['crop.7'],sc),(h0['crop.7'],h0['scal.2'])]:
 inp=np.concatenate([ca,h0['glob.5'],sa],1)
 tr=np.maximum(inp@p.orig['trunk.0.weight'].T+p.orig['trunk.0.bias'],0)
 z=tr@p.orig['pi.weight'].T+p.orig['pi.bias']
 print('movement-centred delta percentiles', np.percentile(((z-old)[:,:4]-(z-old)[:,:4].mean(1)[:,None])[group],[5,25,50,75,95]).round(2))
print('core',np.percentile(((core-old)[:,:4]-(core-old)[:,:4].mean(1)[:,None])[group],[5,25,50,75,95]).round(2))
