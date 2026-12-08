"""Untrained network for the WSP blank arm: the 8x clone's architecture and config with
PyTorch's default initialisation under torch.manual_seed(SEED). The fixed buffers heat and ar are computed constants (rl/model.py)
and are checked equal to the clone's; the optimizer state is dropped, so nothing learned from data is carried over.
usage: make_blank.py CLONE_CKPT OUT_CKPT [SEED]"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "learned_policies"))
from rl.model import Agent  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ck = torch.load(src, map_location="cpu", weights_only=False)
cfg = ck["config"]
torch.manual_seed(seed)
ag = Agent(cfg["n_scalar"], scale=cfg.get("scale", 1))
sd = ag.state_dict()
assert set(sd) == set(ck["model"]), sorted(set(sd) ^ set(ck["model"]))
for k in ("heat", "ar"):
    assert torch.equal(sd[k].cpu(), ck["model"][k].cpu()), k
same = sum(int(torch.equal(sd[k], ck["model"][k])) for k in sd if k not in ("heat", "ar"))
torch.save({"model": sd, "config": cfg, "update": 0, "global_step": 0, "init_seed": seed}, dst)
n = sum(v.numel() for k, v in sd.items() if k not in ("heat", "ar"))
print(f"blank network: {n} weights, default init seed {seed}; tensors identical to the clone's: {same}; written {dst}")
