"""Behaviour cloning of the scripted bot into the RL network.

  python -m rl.bc --demos DIR --run-dir rl/runs/bc_s1 --scale 1 [--epochs 15 --batch 1024 --lr 3e-4 --seed 1]

- **Data:** the kept games in DIR/index.jsonl (rl/demos.py), split by seed. Games with seed >= --holdout-from are
  held out, and are used only for the loss/accuracy readout and checkpoint selection. No environment episode is
  played here.
- **Loss:** cross-entropy of the masked logits (Agent.masked) against the bot's action. The value head is not
  trained.
- **Optimiser:** Adam (eps 1e-5), lr cosine-annealed to 0 over all epochs, grad-norm clip 0.5.
- **Checkpoints:** best.pt = lowest held-out loss (strict improvement); final.pt = last epoch. Same format as
  rl/ppo.py, so rl/evaluate.py loads them (config carries n_scalar, recall_limit 1, reward_cfg, scale).
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from rl.model import Agent  # noqa: E402

MOVES = set(range(E.MOVE0, E.MOVE0 + len(E.DIRS)))


def load(demos, holdout_from: int, train_frac: float = 1.0, seed: int = 1, memmap_dir=None):
    """demos: one directory or a list of them (rl/demos.py output). With memmap_dir, the map arrays are written to
    disk-backed .npy memmaps there (needed once the demonstrations exceed RAM)."""
    dirs = [Path(d) for d in (demos if isinstance(demos, (list, tuple)) else [demos])]
    entries = []
    for d in dirs:
        rows = [json.loads(l) for l in open(d / "index.jsonl") if l.strip()]
        entries += [(d, s) for s in sorted({r["seed"] for r in rows if r["kept"]})]
    assert len({s for _, s in entries}) == len(entries), "a seed appears in two demo directories"
    parts = {"train": [e for e in entries if e[1] < holdout_from], "hold": [e for e in entries if e[1] >= holdout_from]}
    if train_frac < 1.0:   # data-scaling check: a seeded subset of training games, same held-out set
        k = round(len(parts["train"]) * train_frac)
        pick = np.random.default_rng(seed).choice([s for _, s in parts["train"]], size=k, replace=False).tolist()
        parts["train"] = sorted([e for e in parts["train"] if e[1] in set(pick)], key=lambda e: e[1])
    out = {}
    for name, items in parts.items():
        lens = [len(np.load(d / f"{s}.npz")["act"]) for d, s in items]
        n = sum(lens)
        z = np.load(items[0][0] / f"{items[0][1]}.npz")
        shape = (n,) + z["map"].shape[1:]
        if memmap_dir:
            os.makedirs(memmap_dir, exist_ok=True)
            mp = np.lib.format.open_memmap(os.path.join(memmap_dir, f"{name}_map.npy"), mode="w+", dtype=np.uint8, shape=shape)
        else:
            mp = np.empty(shape, np.uint8)
        sc = np.empty((n,) + z["scal"].shape[1:], np.float32)
        mk = np.empty((n,) + z["mask"].shape[1:], bool)
        ac = np.empty((n,), np.int64)
        i = 0
        for (d, s), k in zip(items, lens):
            z = np.load(d / f"{s}.npz")
            mp[i:i + k], sc[i:i + k], mk[i:i + k], ac[i:i + k] = z["map"], z["scal"], z["mask"], z["act"]
            i += k
        if memmap_dir:
            mp.flush()
        out[name] = dict(map=mp, scal=sc, mask=mk, act=ac, games=len(items), seeds=[s for _, s in items])
    return out


def batches(d, idx, bs, dev):
    for j in range(0, len(idx), bs):
        b = np.sort(idx[j:j + bs])
        yield (torch.from_numpy(d["map"][b]).to(dev, non_blocking=True),
               torch.from_numpy(d["scal"][b]).to(dev, non_blocking=True),
               torch.from_numpy(d["mask"][b]).to(dev, non_blocking=True),
               torch.from_numpy(d["act"][b]).to(dev, non_blocking=True))


@torch.no_grad()
def evaluate(agent, d, dev, bs=4096):
    agent.eval()
    tot, n, hit, hit_mv, n_mv, hit_ot, n_ot = 0.0, 0, 0, 0, 0, 0, 0
    for mp, sc, mk, ac in batches(d, np.arange(len(d["act"])), bs, dev):
        logits, _ = agent(mp, sc)
        lg = agent.masked(logits, mk)
        tot += F.cross_entropy(lg, ac, reduction="sum").item()
        pred = lg.argmax(1)
        ok = pred == ac
        mv = torch.isin(ac, torch.tensor(sorted(MOVES), device=dev))
        n += len(ac); hit += ok.sum().item()
        n_mv += mv.sum().item(); hit_mv += (ok & mv).sum().item()
        n_ot += (~mv).sum().item(); hit_ot += (ok & ~mv).sum().item()
    agent.train()
    return dict(loss=tot / n, acc=hit / n, acc_moves=hit_mv / max(n_mv, 1), acc_other=hit_ot / max(n_ot, 1),
                n=n, n_moves=n_mv, n_other=n_ot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--holdout-from", type=int, default=15_001_350)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--memmap-dir", default="", help="write the map arrays to disk-backed memmaps here")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many epochs without a held-out improvement (0 = off); the cosine schedule "
                         "stays tied to --epochs, so checkpoints up to the stop equal the full run's")
    ap.add_argument("--train-fit", type=int, default=1, help="0 = skip the final full-train-set accuracy pass")
    args = ap.parse_args()
    core = engine_path.check_engine()
    os.makedirs(args.run_dir, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    t0 = time.monotonic()
    data = load(args.demos.split(","), args.holdout_from, args.train_frac, args.seed, args.memmap_dir or None)
    tr, ho = data["train"], data["hold"]
    S = tr["scal"].shape[1]
    agent = Agent(S, scale=args.scale).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    steps_per_epoch = math.ceil(len(tr["act"]) / args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, total) / total)))
    config = dict(vars(args), kind="bc", engine_core_tree=core, engine_commit=engine_path.ENGINE_COMMIT,
                  n_scalar=S, n_actions=E.A, action_names=E.ACTION_NAMES, reward_cfg=asdict(E.RewardCfg()),
                  recall_limit=1, scale=args.scale, torch=torch.__version__, numpy=np.__version__,
                  params=sum(p.numel() for p in agent.parameters()),
                  train_games=tr["games"], train_samples=len(tr["act"]),
                  hold_games=ho["games"], hold_samples=len(ho["act"]), hold_seeds=ho["seeds"])
    json.dump(config, open(os.path.join(args.run_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(args.run_dir, "train.jsonl"), "a")
    print(json.dumps({k: config[k] for k in ("params", "train_games", "train_samples", "hold_games", "hold_samples")}),
          flush=True)

    def save(name, epoch, seen):
        torch.save(dict(model=agent.state_dict(), optim=opt.state_dict(), update=epoch, global_step=seen,
                        config=config), os.path.join(args.run_dir, name))

    best, seen, since = math.inf, 0, 0
    for epoch in range(1, args.epochs + 1):
        te = time.monotonic()
        idx = rng.permutation(len(tr["act"]))
        tl, tn = 0.0, 0
        for mp, sc, mk, ac in batches(tr, idx, args.batch, dev):
            logits, _ = agent(mp, sc)
            loss = F.cross_entropy(agent.masked(logits, mk), ac)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
            sched.step()
            tl += loss.item() * len(ac); tn += len(ac); seen += len(ac)
        h = evaluate(agent, ho, dev)
        is_best = h["loss"] < best
        if is_best:
            best = h["loss"]
            save("best.pt", epoch, seen)
        row = dict(type="epoch", epoch=epoch, train_loss=tl / tn, hold=h, best=is_best, lr=sched.get_last_lr()[0],
                   epoch_s=round(time.monotonic() - te, 1), wall_s=round(time.monotonic() - t0, 1))
        log.write(json.dumps(row) + "\n"); log.flush()
        print(json.dumps(row), flush=True)
        since = 0 if is_best else since + 1
        if args.patience and since >= args.patience:
            log.write(json.dumps(dict(type="early_stop", epoch=epoch, patience=args.patience)) + "\n"); log.flush()
            break
    tfit = evaluate(agent, tr, dev) if args.train_fit else None
    save("final.pt", epoch, seen)
    log.write(json.dumps(dict(type="end", train_fit_final=tfit, wall_s=round(time.monotonic() - t0, 1))) + "\n")
    print(json.dumps(dict(type="end", train_fit_final=tfit)), flush=True)


if __name__ == "__main__":
    main()
