"""Build the shared demonstration sample for BC-anchored PPO.

Samples N bot states uniformly from the 8x clone's TRAINING games (the same split as rl/bc.py: kept games with seed
below --holdout-from), with numpy default_rng(--seed), and writes map/scal/mask/act .npy files to OUT.
Arms load them with mmap_mode="r", so the page cache holds one copy for all arms.
usage: python -m rl.dapg_demos --demos D1,D2,D3 --holdout-from 15001350 --n 200000 --out rl/runs/dapg_demos"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--demos", required=True)
ap.add_argument("--holdout-from", type=int, required=True)
ap.add_argument("--n", type=int, default=200_000)
ap.add_argument("--seed", type=int, default=20261124)
ap.add_argument("--out", required=True)
a = ap.parse_args()
entries = []
for d in map(Path, a.demos.split(",")):
    rows = [json.loads(l) for l in open(d / "index.jsonl") if l.strip()]
    entries += [(d, s) for s in sorted({r["seed"] for r in rows if r["kept"]}) if s < a.holdout_from]
lens = np.array([len(np.load(d / f"{s}.npz")["act"]) for d, s in entries])
total = int(lens.sum())
rng = np.random.default_rng(a.seed)
pick = np.sort(rng.choice(total, size=a.n, replace=False))
starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
os.makedirs(a.out, exist_ok=True)
z0 = np.load(entries[0][0] / f"{entries[0][1]}.npz")
mp = np.lib.format.open_memmap(os.path.join(a.out, "map.npy"), mode="w+", dtype=np.uint8, shape=(a.n,) + z0["map"].shape[1:])
sc = np.empty((a.n,) + z0["scal"].shape[1:], np.float32); mk = np.empty((a.n,) + z0["mask"].shape[1:], bool)
ac = np.empty((a.n,), np.int64)
o = 0
for (d, s), st, ln in zip(entries, starts, lens):
    lo, hi = np.searchsorted(pick, st), np.searchsorted(pick, st + ln)
    if hi == lo:
        continue
    rows = pick[lo:hi] - st
    z = np.load(d / f"{s}.npz")
    k = hi - lo
    mp[o:o + k], sc[o:o + k], mk[o:o + k], ac[o:o + k] = z["map"][rows], z["scal"][rows], z["mask"][rows], z["act"][rows]
    o += k
assert o == a.n
mp.flush(); np.save(os.path.join(a.out, "scal.npy"), sc); np.save(os.path.join(a.out, "mask.npy"), mk); np.save(os.path.join(a.out, "act.npy"), ac)
json.dump(dict(games=len(entries), total_states=total, n=a.n, seed=a.seed, holdout_from=a.holdout_from,
               max_train_seed=int(max(s for _, s in entries)), demos=a.demos), open(os.path.join(a.out, "info.json"), "w"), indent=1)
print(f"games {len(entries)}; training states {total}; sampled {a.n}; max training seed {max(s for _, s in entries)}")
