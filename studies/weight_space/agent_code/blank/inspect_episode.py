"""Summarize one public observation dump and flag repeated navigation states."""
import sys
import numpy as np
from collections import Counter
seed=int(sys.argv[1])
d=np.load(f'probes/probe_{seed}.npz')
s=d["scal"]
a=d["act"]
xy=(s[:,:2]*[31,119]).round().astype(int)
ticks=np.rint(s[:,17]*3000).astype(int)
items=np.rint(s[:,58:62]*[3,3,3,1]).astype(int)
changes=Counter(map(tuple,xy))
def describe(i):
    print(i,ticks[i],xy[i].tolist(),int(a[i]),'fuel/hp/mass/cr',
          np.rint(s[i,[3,6,13,9]]*[1100,300,680,10000]).astype(int).tolist(),
          'pack',items[i].tolist(), 'tier',s[i,40:45].argmax())
if len(sys.argv)>2:
    i=int(sys.argv[2])
    describe(i)
    print(np.round(d['logits'][i,:5],1),np.where(d['mask'][i])[0])
    m=d['map'][i]
    x,y=xy[i]
    for row in range(max(0,y-12),min(120,y+13)):
        print('%3d'%row,''.join('@' if (col,row)==(x,y) else 'hctaqn'[o-1] if o else '!' if hz else '~.:=#%^&;X$_'[t] for col,(t,o,hz) in enumerate(zip(m[0,row],m[1,row],m[2,row]))))
else:
    for i in np.where(np.isin(a,[5,6,7,8,9,13,14,15,16,17,20,21,22,24,31]))[0]:
        if i and a[i]==a[i-1]:continue
        describe(i)
    print('Most visited',[(list(map(int,k)),v) for k,v in changes.most_common(8)])
    describe(len(a)-1)
