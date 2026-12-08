import argparse
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('seed',type=int)
parser.add_argument('steps',nargs='+',type=int)
args=parser.parse_args()
d=dict(np.load('probes/probe_%s.npz'%args.seed))
for i in args.steps:
    m=d['map'][i];s=d['scal'][i]; x,y=(s[:2]*[31,119]).round().astype(int)
    print(i,x,y, 'fuel',round(s[3]*1100),'credits',round(s[9]*10000),'cargo',round(s[13]*680),'chosen',d['act'][i])
    print('logits',d['logits'][i,:5].round(1),'masked in', np.where(d['mask'][i])[0])
    print('nearby ore',sorted([(abs(a-x)+abs(b-y),a,b,m[1,b,a]) for b,a in zip(*np.where(m[1]>0))])[:8])
    for a in range(max(0,y-12),min(y+13,120)):
        print(f'{a:3d}', ''.join('@' if (b,a)==(x,y) else ' hctaqn'[m[1,a,b]] if m[1,a,b] else '!' if m[2,a,b] else '~.:=#%^&;X$_'[m[0,a,b]] for b in range(32)))
