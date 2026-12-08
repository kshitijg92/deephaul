from inspect_net import *
data=states([Path('probes')/f'probe_{21000000+i}.npz' for i in (0,1,2,3,5,6)])
net=model('original.npz')
means={};squares={}
for key in ['crop','glob']:
    for i in [0,2,4] if key=='crop' else [0,2]:
        def store_m(mod,inp,out,name=f'{key}.{i}'):
            sums=out.sum(0).numpy()
            means[name]=means.get(name,0)+sums
            squares[name]=squares.get(name,0)+out.square().sum(0).numpy()
        getattr(net,key)[i+1].register_forward_hook(store_m)
run(net,data)
n=len(data['scal'])
np.savez('map_stats.npz',**{k:v/n for k,v in means.items()},**{k+'_std':np.sqrt(np.maximum(0,squares[k]/n-(v/n)**2).mean((1,2))) for k,v in means.items()})
