from replay import *
def analyse(seed):
 mp,s,a,l,mask=probe(seed)
 n=len(s);x=np.rint(s[:,0]*31).astype(int);y=np.rint(s[:,1]*119).astype(int);ii=np.arange(n)
 dirs=[(0,-1),(0,1),(-1,0),(1,0)]
 ore=np.stack([mp[ii,1,(y+dy).clip(0,119),(x+dx).clip(0,31)] for dx,dy in dirs],1)
 hp=np.stack([mp[ii,2,(y+dy).clip(0,119),(x+dx).clip(0,31)] for dx,dy in dirs],1)>0
 scanned=np.stack([mp[ii,3,(y+dy).clip(0,119),(x+dx).clip(0,31)] for dx,dy in dirs],1)>0
 solid=np.stack([mp[ii,0,(y+dy).clip(0,119),(x+dx).clip(0,31)] for dx,dy in dirs],1)
 ore=(ore>0)&mask[:,:4]
 safe=(s[:,120]>.35)&(s[:,7]>.48)&(s[:,40:42].sum(1)>0)&(s[:,11]<.85)
 eligible=ore.any(1)&safe
 ap=np.where(mask,l,-1e9);ap=np.exp(ap-ap.max(1,keepdims=True));ap/=ap.sum(1,keepdims=True)
 mass=(ap[:,:4]*ore).sum(1)
 i=ii[a<4];j=a[i]
 dig=(solid[i,j]>=2)&(solid[i,j]<=8)
 dmg=s[np.minimum(i+1,n-1),6]-s[i,6]<-.001
 print('seed',seed,'ore choice in',sum(eligible),'mean p',mass[eligible].mean(),'p<.1',sum((mass<.1)&eligible),'digs',sum(dig),'flagged digs',sum(dig&hp[i,j]),'injuries',sum(dig&dmg),'unscanned injuries',sum(dig&dmg&~scanned[i,j]),'flagged injuries',sum(dig&dmg&hp[i,j]))
 return ii[(mass<.10)&eligible][:20]
if __name__=='__main__':
 for i in [0,2,5,72,75]: print(analyse(i))
