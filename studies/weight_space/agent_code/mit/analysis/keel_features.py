from replay import *
net=load('analysis/reserve_weights.npz')
mp,s,a,l,mask=probe(5)
at=np.array([np.argmin(abs(s[:,1]*119-y)-(s[:,43:45].sum(1)*.01)) for y in [29,56,97]])
with torch.inference_mode():
 for i in at:
    y=int(round(s[i,1]*119)); raw=mp[i:i+1].copy()
    raw[0,0]=4
    raw[0,1:]=0
    raw[0,0,y+1:y+3]=9
    raw[0,0,y+1:y+3,10:12]=4
    raw[0,0,y:y+1,4:25]=1
    raw=np.repeat(raw,20,axis=0); sc=np.repeat(s[i:i+1],20,axis=0);sc[:,0]=np.arange(3,23)/31
    crop,g=net._features(torch.tensor(raw),torch.tensor(sc))
    c4=net.crop[:6](crop).numpy()[:,:,3,3]
    print('y',y,'x3..22')
    for u in np.argsort(np.max(c4,0)-np.min(c4,0))[-12:]:
        print(u,np.round(c4[:,u],1))
