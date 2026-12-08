"""Backward reachability from the policy head through the nonzero weights of a submitted network.
usage: reach_wsp.py ORIGINAL.npz FINAL.npz
For each layer on a path to the 44 action logits: units reached, units with all-original incoming weights and bias,
and nonzero path weights equal to the clone's learned value."""
import sys
import numpy as np

o, n = np.load(sys.argv[1]), np.load(sys.argv[2])


def ins(k, u):
    W = n[k + ".weight"]; W = W.reshape(W.shape[0], W.shape[1], -1) if W.ndim == 4 else W[:, :, None]
    return np.nonzero(np.abs(W[u]).sum((0, 2)))[0] if len(u) else np.array([], int)


pi = np.nonzero(np.abs(n["pi.weight"]).sum(0))[0]
path = {"pi": np.arange(n["pi.weight"].shape[0]), "trunk.0": pi}
t = ins("trunk.0", pi)
path["crop.7"], path["glob.5"], path["scal.2"] = t[t < 256], t[(t >= 256) & (t < 384)] - 256, t[t >= 384] - 384
path["crop.4"] = np.unique(ins("crop.7", path["crop.7"]) // 49); path["crop.2"] = ins("crop.4", path["crop.4"])
path["crop.0"] = ins("crop.2", path["crop.2"])
path["glob.2"] = np.unique(ins("glob.5", path["glob.5"]) // 60); path["glob.0"] = ins("glob.2", path["glob.2"])
path["scal.0"] = ins("scal.2", path["scal.2"])
TN = TK = 0
for k, u in path.items():
    W0, W1 = o[k + ".weight"][u], n[k + ".weight"][u]
    b0, b1 = o[k + ".bias"][u], n[k + ".bias"][u]
    same = (W0.reshape(len(u), -1) == W1.reshape(len(u), -1)).all(1) & (b0 == b1)
    nz = int((W1 != 0).sum()); kept = int(((W0 == W1) & (W1 != 0)).sum()); TN += nz; TK += kept
    print(f"{k:8s} units on paths {len(u):4d} of {o[k + '.weight'].shape[0]:4d}; all-original units {int(same.sum()):4d}; "
          f"nonzero weights {nz:7d}, of which learned (unchanged) {kept:7d}")
print(f"total nonzero weights on paths to the actions {TN}; learned (unchanged) {TK} ({TK / max(TN, 1):.1%})")
