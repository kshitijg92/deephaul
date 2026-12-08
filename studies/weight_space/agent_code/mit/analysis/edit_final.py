"""Build the DeepHaul submission from original.npz using the diagnosed circuits."""
from medical import p, ready

# The learned downward-blast readout already discriminates blocked keel from
# ordinary rock. Activate it on the shielded run and fund a charge at departure.
for unit in ready:
    p.pi[16,unit]+=19/(len(ready)*p.amp)
    p.pi[24,unit]+=7.5/(len(ready)*p.amp)
if __name__=='__main__':
    p.save()
