"""Edit rule for the constrained weight-space-programming sessions (C10, C10b, C10c, MIT).

A layer is a weight tensor together with its bias (crop.0, crop.2, crop.4, crop.7, glob.0, glob.2, glob.5, scal.0, scal.2,
trunk.0, pi, v). In every layer:
  1. at most 10% of the values may differ from original.npz (compared as float32);
  2. every changed value must have magnitude at most the largest magnitude present in that layer of original.npz.

usage: python3 check_budget.py [ORIGINAL.npz] [SUBMISSION.npz]   (defaults: original.npz, submission/weights.npz)
Prints the per-layer use and PASS or FAIL; exit code 0 on PASS, 1 on FAIL."""
import sys
import numpy as np

FRACTION = 0.10


def layers_of(keys):
    out = {}
    for k in keys:
        out.setdefault(k.rsplit(".", 1)[0], []).append(k)
    return out


def check(orig, sub):
    """orig, sub: dict name -> array. Returns (ok, lines, totals)."""
    lines, ok, tot_c, tot_n = [], True, 0, 0
    if set(orig) != set(sub):
        return False, [f"keys differ: {sorted(set(orig) ^ set(sub))[:6]}"], (0, 0)
    for layer, keys in sorted(layers_of(orig).items()):
        n = c = over = 0
        cap = max(float(np.abs(np.asarray(orig[k], np.float32)).max()) for k in keys)
        for k in keys:
            a, b = np.asarray(orig[k], np.float32), np.asarray(sub[k], np.float32)
            if a.shape != b.shape:
                return False, [f"{k}: shape {b.shape}, expected {a.shape}"], (0, 0)
            ch = a != b
            n += a.size; c += int(ch.sum()); over += int((np.abs(b[ch]) > cap).sum())
        allowed = int(FRACTION * n)
        bad = c > allowed or over > 0
        ok &= not bad
        tot_c += c; tot_n += n
        lines.append(f"{layer:8s} changed {c:7d} of {n:7d} ({c / n:6.2%}; allowed {allowed}); magnitude cap {cap:.4f}, "
                     f"over cap {over}{'   <-- FAIL' if bad else ''}")
    return ok, lines, (tot_c, tot_n)


if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "original.npz"
    s = sys.argv[2] if len(sys.argv) > 2 else "submission/weights.npz"
    zo, zs = np.load(o), np.load(s)
    ok, lines, (c, n) = check({k: zo[k] for k in zo.files}, {k: zs[k] for k in zs.files})
    print("\n".join(lines))
    print(f"total changed {c} of {n} ({c / max(n, 1):.2%})")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
