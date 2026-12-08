import numpy as np

def install(layer,T):
    a=np.load('reference_spatial.npz')
    def quiet(k,n,m):
        activity=a[k].mean(0)+.05*a[k].max(0)
        norm=np.sum(m*m,axis=tuple(i for i in range(m.ndim) if i!=1))**.5
        return np.argsort(activity*norm)[:n]
    c0,b0=layer('crop.0');c2,b2=layer('crop.2');c4,b4=layer('crop.4');c7,b7=layer('crop.7')
    cv=c7.reshape(256,64,7,7)
    i=quiet('crop.1',2,c2);j=quiet('crop.3',2,c4);k=quiet('crop.5',4,cv)
    o=quiet('crop.8',16,T[:,:256])
    c0[i]=0;b0[i]=0;c0[i,21,1,1]=1.38
    c2[:,i]=0;c2[j]=0;b2[j]=0
    c2[j[0],i,2,1]=.62;c2[j[1],i,1,2]=.62
    c4[:,j]=0;c4[k]=0;b4[k]=0
    for d,(dy,dx) in enumerate([(-1,0),(0,0),(0,-1),(0,0)]):
        c4[k[d],j[d//2],1+dy,1+dx]=.53
    # Sparse hazard activations allow the smaller old outgoing weights to
    # stay in place. Select low-activity channels for the replacement.
    u=cv[:,k].copy()
    u.ravel()[np.argsort(-np.abs(u.ravel()))[:30500]]=0
    cv[:,k]=u;cv[o]=0;b7[o]=0
    H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    for r in range(4):
        for p in range(4):
            cv[o[4*r+p],k,3,3]=.91*H[r]*(1 if p<2 else -1)

    g0,b0=layer('glob.0');g2,b2=layer('glob.2');g5,b5=layer('glob.5')
    gv=g5.reshape(128,32,15,4)
    i=quiet('glob.1',2,g2);j=quiet('glob.3',2,gv);g=quiet('glob.6',6,T[:,256:384])
    g0[i]=0;b0[i]=0
    # The rig occupies exactly one pooled cell. Pool its horizontal copies
    # and retain the vertical bin containing each keel.
    g0[i[0],8,1,:]=1.04
    g0[i[1],8,1,1]=.83;b0[i[1]]=-1
    for y,x in [(1,1),(0,1),(2,1),(1,0),(1,2)]:
        for ch,v in [(0,.18),(2,.18),(7,-.18)]:g0[i[1],ch,y,x]=v
    u=g2[:,i].copy();u.ravel()[np.argsort(-np.abs(u.ravel()))[:340]]=0;g2[:,i]=u
    g2[j]=0;b2[j]=0
    g2[j[0],i[0],1:3,:]=.45
    g2[j[1],i[1]]=.45*np.outer([.5,1,.5],[.5,1,.5])
    u=gv[:,j].copy();u.ravel()[np.argsort(-np.abs(u.ravel()))[:13000]]=0;gv[:,j]=u
    gv[g]=0;b5[g]=0
    gv[np.ix_(g[:3],j[:1],[3,7,12],np.arange(4))]=.43
    gv[np.ix_(g[3:],j[1:],np.arange(15),np.arange(4))]=.43
    return o,g,H
