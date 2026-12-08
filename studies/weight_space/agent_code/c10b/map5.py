import numpy as np

def install(layer, T):
    spatial=np.load('reference_spatial.npz')
    def quiet(name,n,f):
        scores=spatial[name].mean(0)+.03*spatial[name].max(0)
        mag=(f**2).sum(axis=tuple(i for i in range(f.ndim) if i!=1))**.5
        return np.argsort(scores*mag)[:n]
    def isolate(weight,cols,budget):
        x=weight[:,cols].copy()
        x.ravel()[np.argsort(-np.abs(x.ravel()))[:budget]]=0
        weight[:,cols]=x
    c0,b0=layer('crop.0');c2,b2=layer('crop.2');c4,b4=layer('crop.4');c7,b7=layer('crop.7')
    cv=c7.reshape(256,64,7,7)
    k0=quiet('crop.1',3,c2);k2=quiet('crop.3',4,c4)
    k4=quiet('crop.5',6,cv);k7=quiet('crop.8',18,T[:,:256])
    c0[k0]=0;b0[k0]=0
    c0[k0[:2],21,1,1]=1.38
    ore=np.array([1.38,.52,.65,.95,.87,1.2],np.float32)
    c0[k0[2],13:19,1,1]=ore
    for y,x in [(0,1),(1,0),(2,1),(1,2)]: c0[k0[2],13:19,y,x]=.16*ore
    isolate(c2,k0,680)
    c2[k2]=0;b2[k2]=0
    for axis,(y,x) in enumerate([(2,1),(1,2)]):
        c2[k2[2*axis],k0[:2],y,x]=.62
        c2[k2[2*axis+1],k0[2],y,x]=.62
    isolate(c4,k2,215)
    c4[k4]=0;b4[k4]=0
    signs=np.array([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    for j,pattern in enumerate(signs):
        for parity,sgn in enumerate([1,-1]):
            row=k4[2*j+parity]
            for d,(dy,dx) in enumerate([(-1,0),(0,0),(0,-1),(0,0)]):
                fac=.53*pattern[d]*sgn
                c4[row,k2[2*(d//2)],1+dy,1+dx]=-fac
                c4[row,k2[2*(d//2)+1],1+dy,1+dx]=fac
    isolate(cv,k4,23500)
    cv[k7]=0;b7[k7]=0
    for j in range(6):cv[k7[3*j:3*j+3],k4[j],3,3]=.91
    g0,b0=layer('glob.0');g2,b2=layer('glob.2');g5,b5=layer('glob.5')
    gv=g5.reshape(128,32,15,4)
    j0=quiet('glob.1',2,g2);j2=quiet('glob.3',2,gv);j5=quiet('glob.6',6,T[:,256:384])
    g0[j0]=0;b0[j0]=-1;g0[j0,8,1,1]=.83
    for y,x in [(1,1),(0,1),(2,1),(1,0),(1,2)]:
        for c,v in [(0,.18),(2,.18),(7,-.18)]:g0[j0,c,y,x]=v
    isolate(g2,j0,340)
    g2[j2]=0;b2[j2]=0
    for j in j2:g2[j,j0]=.45*np.outer([.5,1,.5],[.5,1,.5])
    isolate(gv,j2,13000);gv[j5]=0;b5[j5]=0
    gv[np.ix_(j5,j2,np.arange(15),np.arange(4))]=.43
    return k7,j5,signs
