import json,sys
from collections import Counter
import numpy as np
for fn in sys.argv[1:]:
 with open(fn) as f: ds=[json.loads(l) for l in f]
 if not ds: continue
 print(fn,ds[0])
 z=np.load('probes/probe_%s.npz'%ds[0]['seed']);s=z['scal'];act=z['act']
 for i in np.flatnonzero(np.isin(act,[5,6,7,8,9,10,12,13,14,15,16,20,21,22,24])):
    print('%4d %4d xy(%2d,%3d) fu%3d hp%3d cr%4d kg%3d action%2d'%(
       i,round(3000*s[i,17]),round(31*s[i,0]),round(119*s[i,1]),round(1100*s[i,3]),round(300*s[i,6]),
       round(10000*s[i,9]),round(680*s[i,13]),act[i]))
 print('most visited',Counter(map(tuple,(s[:,:2]*[31,119]).round().astype(int))).most_common(5))
 print('last',ds[-1])
