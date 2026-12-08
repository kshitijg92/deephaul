from pathlib import Path
import numpy as np
import sys
acts='U D L R scan sell tank hull hold shield scanner comb punch auger cell kit charge recall refuel repair useCell useKit useRecall blastU blastD blastL blastR stock comb punch auger home'.split()
for val in sys.argv[1:]:
 p=Path(f'probes/probe_{21000000+int(val)}.npz')
 if not p.exists() or p.stat().st_size==0:continue
 z=np.load(p);s=z['scal'];act=z['act'];l=z['logits'];m=z['mask'];mp=z['map']
 last=-1
 print(p)
 for i,a in enumerate(act):
    if a in [5,6,7,8,9,10,11,12,13,14,15,16,17,20,21,22,24,31] or i==len(act)-1 or (i-last>=150):
        ac=acts[a] if a<32 else 'jett'
        print(f'{i:4} t{s[i,17]*3000:4.0f} {ac:8} x{s[i,0]*31:2.0f}y{s[i,1]*119:3.0f} f{s[i,3]*1100:4.0f} h{s[i,6]*300:3.0f} cr{s[i,9]*10000:4.0f} bag{s[i,13]*680:3.0f} sh{s[i,40:45].argmax()} items {np.rint(s[i,58:61]*3).astype(int)}')
        last=i
