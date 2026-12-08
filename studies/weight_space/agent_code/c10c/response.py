from inspect_net import agent,forward
import numpy as np
n=agent('original.npz')
z=np.load('baseline_probes/probe_21000005.npz')
s=z['scal']; ids=np.where((s[:,1]>.17)&(s[:,1]<.59)&(s[:,7]>.35)&(s[:,11]<.65))[0][::12]
s=s[ids];maps=z['map'][ids]
xy=np.round(s[:,:2]*[31,119]).astype(int)
for i,(dx,dy) in enumerate([(0,-1),(0,1),(-1,0),(1,0)]):
 x,y=xy.T;x=x+dx;y=y+dy;g=(x>=0)&(x<32);idx=np.arange(len(s))
 x=x.clip(0,31);g&=np.isin(maps[idx,0,y,x],[2,3,4,5,7,8])
 sel=np.where(g)[0];t=maps[sel].copy();j=np.arange(len(sel));xx=x[sel];yy=y[sel]
 t[j,1,yy,xx]=0;t[j,2,yy,xx]=0;t[j,3,yy,xx]=1
 ref=forward(n,t,s[sel])[-1];t[j,2,yy,xx]=1;haz=forward(n,t,s[sel])[-1]
 t[j,2,yy,xx]=0;t[j,1,yy,xx]=4;ore=forward(n,t,s[sel])[-1]
 print(i,len(j),[(np.median((v-ref)[:,i]),np.percentile((v-ref)[:,i],[10,90])) for v in [haz,ore]])
