from inspect_net import *
data={'map':[],'scal':[]}
pairs=[]
for k in [701,702,315,311]:
    z=np.load(f'probes/probe_{21000000+k}.npz');s=z['scal'];mp=z['map']
    for i in np.flatnonzero((s[:,1]*119>46)&(s[:,43]>.5))[::4]:
        x,y=np.rint(s[i,[0,1]]*[31,119]).astype(int)
        for d,(dy,dx) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
            yy,xx=y+dy,x+dx
            if not(0<=xx<32 and 0<=yy<119) or mp[i,0,yy,xx] not in range(2,9):continue
            if mp[i,1,yy,xx]:continue
            pairs.append((len(data['map']),d))
            for mode in range(6):
                m=mp[i].copy()
                m[2:,yy,xx]=0
                if mode==1:m[3,yy,xx]=1
                if mode==2:m[2:,yy,xx]=1
                if mode==3:m[0,yy,xx]=9
                if mode==4:m[1,yy,xx]=2
                if mode==5:m[0,yy,xx]=1
                data['map'].append(m);data['scal'].append(s[i])
data={k:np.stack(v) for k,v in data.items()};v=run(model('submission/weights.npz'),data)[0]
for d in range(4):
    dif=[]
    for i,j in pairs:
        if d==j:
            score=v[i:i+6,d]-np.delete(v[i:i+6,:4],d,axis=1).mean(axis=1)
            dif.append(score-score[0])
    print(d,len(dif),np.median(dif,axis=0).round(2))
