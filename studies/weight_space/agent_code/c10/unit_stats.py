from pathlib import Path
import numpy as np
from inspect_net import states,run,model,BASELINE_PROBES
data=states(BASELINE_PROBES)
scores,rms,h=run(model('original.npz'),data,True)
z=np.load('original.npz')
x=np.concatenate([h['crop.7'],h['glob.5'],h['scal.2']],axis=1)
base=data['scal'][:,2]==1
stats={'trunk_in_mean':x.mean(0),'trunk_in_rms':np.sqrt((x*x).mean(0))}
for name,inp in [('scal.2',h['scal.0']),('trunk.0',x)]:
    pre=inp@z[name+'.weight'].T+z[name+'.bias']
    stats[name+'_premean']=pre.mean(0)
    stats[name+'_prestd']=pre.std(0)
    stats[name+'_inmean']=inp.mean(0)
    stats[name+'_inrms']=np.sqrt((inp*inp).mean(0))
np.savez('unit_stats.npz',**stats)
