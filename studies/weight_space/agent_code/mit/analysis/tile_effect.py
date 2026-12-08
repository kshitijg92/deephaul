from replay import *
@torch.inference_mode()
def evaluate(path):
 net=load(path)
 source=[15,16,19,59,60,64,75,76,260]
 result=[]
 for seed in [0,2,5]:
    mp,s,a,l,mask=probe(seed);n=len(s)
    x=np.rint(s[:,0]*31).astype(int);y=np.rint(s[:,1]*119).astype(int);ii=np.arange(n)
    dirs=[(0,-1),(0,1),(-1,0),(1,0)]
    def tiles(c):return np.stack([mp[ii,c,(y+dy).clip(0,119),(x+dx).clip(0,31)] for dx,dy in dirs],1)
    ore=(tiles(1)>0)&mask[:,:4]; flagged=(tiles(2)>0)&mask[:,:4]
    safe=(s[:,120]>.35)&(s[:,7]>.48)&(s[:,40:42].sum(1)>0)&(s[:,11]<.85)
    select=np.where((ore.any(1)|flagged.any(1))&safe)[0]
    for ids in np.array_split(select,8):
        _,_,_,_,h,t,z=activations(net,mp[ids],s[ids])
        h[:,source]=0
        abl=net.pi(net.trunk(torch.as_tensor(h))).numpy()
        sets=[]
        for logits in (l[ids],abl,z):
            scores=np.where(mask[ids],logits,-1e9);p=np.exp(scores-scores.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            sets.append(np.stack([(p[:,:4]*ore[ids]).sum(1),(p[:,:4]*flagged[ids]).sum(1)],1))
        result.append(np.stack([np.stack([ore[ids].any(1),flagged[ids].any(1)],1),*sets],1))
 r=np.concatenate(result)
 for j,which in enumerate(['ore','flagged']):
    a=r[r[:,0,j]>0,:,j]; print(which,len(a),a[:,1:].mean(0))
if __name__=='__main__':
 import sys
 evaluate(sys.argv[1] if len(sys.argv)>1 else 'submission/weights.npz')
