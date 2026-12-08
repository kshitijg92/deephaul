"""Load the weight sets of the weight-space study as dicts of float32 arrays, checked against manifest.json.

Weight sets: clone (the trained 8x clone, ../../learned_policies/weights/bc_8x_clone.npz), untrained, wsp1, wsp2, blank
(stored in full), c10, c10b, c10c, mit (stored as the changed positions and values against the clone).
The fixed buffers heat and ar are the same in every set and come from the clone file.

usage: python3 load.py NAME OUT.npz    writes the full learned weights of one set (the session's submitted weights.npz)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLONE = HERE.parent.parent / "learned_policies" / "weights" / "bc_8x_clone.npz"
BUFFERS = ("heat", "ar")
MANIFEST = json.loads((HERE / "manifest.json").read_text())
NAMES = ["clone", "untrained", "wsp1", "wsp2", "c10", "mit", "c10b", "c10c", "blank"]


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def buffers():
    with np.load(CLONE) as z:
        return {k: z[k] for k in BUFFERS}


def load(name):
    """Learned weights of one set (no buffers), verified tensor by tensor against manifest.json."""
    with np.load(CLONE) as z:
        clone = {k: z[k] for k in z.files if k not in BUFFERS}
    entry = MANIFEST[name]
    if name == "clone":
        out = clone
    elif entry["kind"] == "full":
        with np.load(HERE / f"{name}.npz") as z:
            out = {k: z[k] for k in z.files}
    else:
        out = {k: v.copy() for k, v in clone.items()}
        with np.load(HERE / f"{name}.npz") as z:
            for k in out:
                if k + ".idx" in z.files:
                    out[k].reshape(-1)[z[k + ".idx"]] = z[k + ".val"]
    if set(out) != set(entry["sha256"]):
        raise ValueError(f"{name}: tensor names differ from the manifest")
    bad = [k for k in out if _sha(out[k]) != entry["sha256"][k]]
    if bad:
        raise ValueError(f"{name}: tensors differ from the manifest: {bad}")
    return out


if __name__ == "__main__":
    np.savez(sys.argv[2], **load(sys.argv[1]))
    print("written", sys.argv[2])
