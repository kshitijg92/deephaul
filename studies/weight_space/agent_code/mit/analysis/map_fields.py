"""Local ore attraction and scan coverage, expressed as convolutions and spatial sums."""
import numpy as np
def install(w):
    ore0,unknown0=28,25
    ore2,unknown2=26,52
    ore4,unknown4=61,8
    k=w['crop.0.weight']
    k[[ore0,unknown0]]=0
    w['crop.0.bias'][[ore0,unknown0]]=0
    kernel=np.array([[.35,.5,.35],[.5,1,.5],[.35,.5,.35]])
    for code,coef in enumerate([1.35,-.23,-.10,.22,.16,.85],13):
        k[ore0,code]=coef*kernel
    k[ore0,25]=1.35*kernel
    k[unknown0,0,1,1]=1
    k[unknown0,29,1,1]=-1.35
    for layer,out,inp,factor in [('crop.2',[ore2,unknown2],[ore0,unknown0],.62),
                                  ('crop.4',[ore4,unknown4],[ore2,unknown2],.53)]:
        k=w[layer+'.weight']
        k[:,inp]=0
        k[out]=0
        w[layer+'.bias'][out]=0
        for i,j in zip(out,inp): k[i,j]=factor
    # Coordinates on the final convolutional lattice are four map tiles apart.
    ids=[15,16,19,59,60]
    fc=w['crop.7.weight'].reshape(256,64,7,7)
    fc[:,[ore4,unknown4]]=0
    fc[ids]=0
    w['crop.7.bias'][ids]=0
    ys,xs=np.mgrid[-3:4,-3:4]*4
    length=np.hypot(ys,xs).clip(1)
    for act,(dy,dx) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
        dot=dy*ys+dx*xs
        fc[ids[act],ore4]=.88*dot/length/(1+.11*length)
        if dx:
            fc[ids[act],unknown4]=.07*(dot>0)*np.exp(-abs(ys)/6)
    # A scan gets a seven-tile disk even with the starting scanner.
    fc[ids[4],unknown4]=.38*np.exp(-(length/5.0)**2)*(length<6)
    return ids
