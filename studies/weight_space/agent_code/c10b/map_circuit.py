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
    k0=quiet('crop.1',3,c2);k2=quiet('crop.3',6,c4)
    k4=quiet('crop.5',6,cv);k7=quiet('crop.8',16,T[:,:256])
    c0[k0]=0;b0[k0]=0
    c0[k0[:2],21,1,1]=1.38
    c0[k0[0],9,1,1]=1.38
    c0[k0[0],12,1,1]=1.38
    ore=np.array([1.38,.88,1.08,1.30,1.15,1.38])
    c0[k0[2],13:19,1,1]=ore
    c0[k0[2],0,1,1]=.035
    c0[k0[2],2:9,1,1]=.006
    for y,x in [(0,1),(1,0),(2,1),(1,2)]:c0[k0[2],13:19,y,x]=.12*ore
    isolate(c2,k0,106)
    c2[k2]=0;b2[k2]=0
    for axis,(y,x) in enumerate([(2,1),(1,2)]):
        c2[k2[2*axis],k0[1],y,x]=.62
        c2[k2[2*axis+1],k0[2],y,x]=.54
    c2[k2[4],k0[:2],2,1]=[.62,-.62]
    c2[k2[5],k0[2]]=.62
    isolate(c4,k2,215)
    c4[k4]=0;b4[k4]=0
    signs=np.array([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    for j,pattern in enumerate(signs):
        row=k4[j];b4[row]=.31
        for d,(dy,dx) in enumerate([(-1,0),(0,0),(0,-1),(0,0)]):
            fac=.53*pattern[d]
            c4[row,k2[2*(d//2)],1+dy,1+dx]=-fac
            c4[row,k2[2*(d//2)+1],1+dy,1+dx]=fac
    c4[k4[3],k2[4],1,1]=.53
    c4[k4[4],k2[4],1,1:3]=.53
    c4[k4[5],k2[5]]=.53
    isolate(cv,k4,28200)
    # Center the three signed comparisons for the preserved crop neurons.
    b7[:]=np.clip(b7-.31*cv[:,k4[:3]].sum(axis=(1,2,3)),-.90,.90)
    cv[k7]=0;b7[k7]=0
    B=np.array([[1.]])
    for _ in range(3):B=np.block([[B,B],[B,-B]])
    # Encode seven spatial quantities in eight signed pairs. Rectified
    # positive and negative parts preserve small differences exactly.
    for i in range(8):
        for parity,sgn in enumerate([1,-1]):
            row=k7[2*i+parity];c=sgn*B[i,1:]
            cv[row,k4[:3],3,3]=.90*c[:3]
            b7[row]=-.31*.90*sum(c[:3])
            cv[row,k4[3],3,3]=.43*c[4]
            # Row samples at offsets of two cells resolve both edges of a
            # width-two keel gap. Unknown cells invite further exploration.
            for delta,coef in [(2,.47),(4,.40),(6,.31),(8,.22),(10,.12)]:
                for side in [-1,1]:
                    x=side*delta;ix=3+x//4;v=c[3]*side*coef
                    if x%4:
                        cv[row,k4[4],3,ix]+=v
                        cv[row,k4[3],3,ix]-=v
                    else:cv[row,k4[3],3,ix]+=v
            # Modest long-range bearing toward a deposit. Adjacent readings
            # and ores carry the stronger, full-resolution contribution.
            for iy in range(7):
                for ix in range(7):
                    y,x=iy-3,ix-3;r=(x*x+y*y)**.5
                    if r:cv[row,k4[5],iy,ix]=.12*(c[5]*y+c[6]*x)/r**2.6
    g0,b0=layer('glob.0');g2,b2=layer('glob.2');g5,b5=layer('glob.5')
    gv=g5.reshape(128,32,15,4)
    j0=quiet('glob.1',3,g2);j2=quiet('glob.3',3,gv);j5=quiet('glob.6',6,T[:,256:384])
    g0[j0]=0;b0[j0]=-1;g0[j0,8,1,1]=.83
    for y,x in [(1,1),(0,1),(2,1),(1,0),(1,2)]:
        for c,v in [(0,.18),(2,.18),(7,-.18)]:g0[j0,c,y,x]=v
    isolate(g2,j0,54)
    g2[j2]=0;b2[j2]=0
    for j in j2:g2[j,j0]=.45*np.outer([.5,1,.5],[.5,1,.5])
    isolate(gv,j2,13000);gv[j5]=0;b5[j5]=0
    gv[np.ix_(j5,j2,np.arange(15),np.arange(4))]=.43
    return k7,j5,signs,B
