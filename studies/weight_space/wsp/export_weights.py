"""Export a checkpoint's policy weights to a named-array .npz, or import such an .npz back into a checkpoint (WSP).
usage: export_weights.py export CKPT OUT.npz | import BASE_CKPT IN.npz OUT.pt
Import validates: the same keys, shapes and dtype float32, and all values finite. The config is the base checkpoint's,
marked wsp=True."""
import sys
import numpy as np
import torch

BUFFERS = ("heat", "ar")   # fixed lookup buffers, not learned weights: never exported, always restored from the base

if sys.argv[1] == "export":
    ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    params = {k: v for k, v in ck["model"].items() if k not in BUFFERS}
    np.savez(sys.argv[3], **{k: v.numpy().astype(np.float32) for k, v in params.items()})
    print({k: tuple(v.shape) for k, v in params.items()})
else:
    base = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    z = np.load(sys.argv[3])
    ref = base["model"]
    learned = [k for k in ref if k not in BUFFERS]
    assert set(z.files) == set(learned), f"keys differ: {set(z.files) ^ set(learned)}"
    sd = {k: ref[k] for k in BUFFERS}
    for k in learned:
        v = ref[k]
        a = z[k]
        assert a.shape == tuple(v.shape), f"{k}: shape {a.shape} != {tuple(v.shape)}"
        assert np.isfinite(a).all(), f"{k}: non-finite values"
        sd[k] = torch.from_numpy(a.astype(np.float32)).to(v.dtype)
    cfg = dict(base["config"], wsp=True)
    torch.save(dict(model=sd, update=base["update"], global_step=base["global_step"], config=cfg), sys.argv[4])
    changed = {k: int((sd[k] != ref[k]).sum()) for k in learned}
    print({"changed_values": sum(changed.values()), "total_values": sum(ref[k].numel() for k in learned),
           "layers_changed": {k: n for k, n in changed.items() if n}})
