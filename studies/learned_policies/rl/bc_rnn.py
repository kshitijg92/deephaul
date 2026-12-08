"""Recurrent behaviour cloning, plus a held-out split for any clone.

  python -m rl.bc_rnn --demos D1,D2 --run-dir rl/runs/gru_4x --epochs 30 --patience 3
  python -m rl.bc_rnn --demos D1,D2 --eval-only rl/runs/bc_s1_4x/best.pt      (held-out split of a clone)

- **Data:** the same games and held-out split as rl/bc.py (seed >= --holdout-from is held out).
- **Training as it plays:**
  - each batch takes B whole games, chosen in a shuffled order;
  - it walks them from their first step in chunks of L steps, carrying the GRU state from chunk to chunk (detached);
  - the loss is the cross-entropy of the masked logits on real (unpadded) steps.
- **Optimiser:** as rl/bc.py. Adam 3e-4, eps 1e-5, cosine to 0 over the nominal --epochs, grad clip 0.5, seed 1.
- **Checkpoints:** best.pt = lowest held-out loss (strict); --patience stops after that many epochs without
  improvement. config["recurrent"] = True, so rl.evaluate builds a RecurrentAgent.
- **Held-out readout:** top-1 overall, on moves and on other actions, and split by whether the bot's action repeats
  its previous action. That split exposes a network that gains by copying its last action.
"""
import argparse
import json
import math
import os
import sys
import threading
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
from rl.model import Agent, RecurrentAgent  # noqa: E402

MOVES = sorted(range(E.MOVE0, E.MOVE0 + len(E.DIRS)))


def games(demos, holdout_from):
    out = {"train": [], "hold": []}
    for d in demos.split(","):
        d = Path(d)
        for l in open(d / "index.jsonl"):
            r = json.loads(l) if l.strip() else None
            if r and r["kept"]:
                out["hold" if r["seed"] >= holdout_from else "train"].append(d / f"{r['seed']}.npz")
    for k in out:
        out[k].sort(key=lambda p: int(p.stem))
    return out


def load_batch(paths):
    zs = [np.load(p) for p in paths]
    arrs = [(z["map"], z["scal"], z["mask"], z["act"].astype(np.int64)) for z in zs]
    n = max(len(a[3]) for a in arrs)
    B = len(arrs)
    mp = np.zeros((B, n) + arrs[0][0].shape[1:], np.uint8); sc = np.zeros((B, n) + arrs[0][1].shape[1:], np.float32)
    mk = np.zeros((B, n) + arrs[0][2].shape[1:], bool); mk[:, :, 0] = True
    ac = np.zeros((B, n), np.int64); valid = np.zeros((B, n), bool); rep = np.zeros((B, n), bool)
    for i, (m, s, k, a) in enumerate(arrs):
        L = len(a)
        mp[i, :L], sc[i, :L], mk[i, :L], ac[i, :L], valid[i, :L] = m, s, k, a, True
        rep[i, 1:L] = a[1:] == a[:-1]
    return mp, sc, mk, ac, valid, rep


def prefetch(groups):
    """Load group k+1 in a thread while group k trains."""
    nxt = {}

    def work(k):
        nxt[k] = load_batch(groups[k])
    t = threading.Thread(target=work, args=(0,)); t.start()
    for k in range(len(groups)):
        t.join()
        cur = nxt.pop(k)
        if k + 1 < len(groups):
            t = threading.Thread(target=work, args=(k + 1,)); t.start()
        yield cur


def run_batch(agent, batch, dev, chunk, train, opt=None, sched=None, recurrent=True):
    mp, sc, mk, ac, valid, rep = batch
    B, n = ac.shape
    h = agent.init_hidden(B, dev) if recurrent else None
    tot = dict(loss=0.0, n=0, hit=0, mv=0, mv_hit=0, ot=0, ot_hit=0, rep=0, rep_hit=0, chg=0, chg_hit=0)
    for t0 in range(0, n, chunk):
        sl = slice(t0, min(n, t0 + chunk))
        v = torch.from_numpy(valid[:, sl]).to(dev)
        if not v.any():
            break
        m_ = torch.from_numpy(mp[:, sl]).to(dev); s_ = torch.from_numpy(sc[:, sl]).to(dev)
        k_ = torch.from_numpy(mk[:, sl]).to(dev); a_ = torch.from_numpy(ac[:, sl]).to(dev)
        if recurrent:
            logits, _, h = agent.forward_seq(m_, s_, h)
            h = h.detach()
        else:
            L = m_.shape[1]
            logits, _ = agent(m_.flatten(0, 1), s_.flatten(0, 1))
            logits = logits.view(B, L, -1)
        lg = agent.masked(logits, k_)
        ce = F.cross_entropy(lg.flatten(0, 1), a_.flatten(), reduction="none").view(v.shape)
        loss = (ce * v).sum() / v.sum()
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step(); sched.step()
        with torch.no_grad():
            ok = (lg.argmax(-1) == a_) & v
            mv = torch.isin(a_, torch.tensor(MOVES, device=dev)) & v
            rp = torch.from_numpy(rep[:, sl]).to(dev) & v
            tot["loss"] += float((ce * v).sum()); tot["n"] += int(v.sum()); tot["hit"] += int(ok.sum())
            tot["mv"] += int(mv.sum()); tot["mv_hit"] += int((ok & mv).sum())
            tot["ot"] += int((v & ~mv).sum()); tot["ot_hit"] += int((ok & ~mv).sum())
            tot["rep"] += int(rp.sum()); tot["rep_hit"] += int((ok & rp).sum())
            tot["chg"] += int((v & ~rp).sum()); tot["chg_hit"] += int((ok & ~rp).sum())
    return tot


def summary(tots):
    s = {k: sum(t[k] for t in tots) for k in tots[0]}
    return dict(loss=s["loss"] / s["n"], acc=s["hit"] / s["n"], acc_moves=s["mv_hit"] / max(s["mv"], 1),
                acc_other=s["ot_hit"] / max(s["ot"], 1), acc_repeat=s["rep_hit"] / max(s["rep"], 1),
                acc_change=s["chg_hit"] / max(s["chg"], 1), n=s["n"], n_repeat=s["rep"], n_change=s["chg"])


@torch.no_grad()
def evaluate(agent, paths, dev, chunk, recurrent):
    agent.eval()
    tots = [run_batch(agent, b, dev, chunk, False, recurrent=recurrent) for b in prefetch([paths[i:i + 8] for i in range(0, len(paths), 8)])]
    agent.train()
    return summary(tots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--games-per-batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--holdout-from", type=int, default=15_001_350)
    ap.add_argument("--eval-only", default="", help="checkpoint (feed-forward or recurrent) for the held-out split")
    args = ap.parse_args()
    core = engine_path.check_engine()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    G = games(args.demos, args.holdout_from)
    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        rec = bool(ck["config"].get("recurrent"))
        agent = (RecurrentAgent if rec else Agent)(ck["config"]["n_scalar"], scale=ck["config"].get("scale", 1)).to(dev)
        agent.load_state_dict(ck["model"])
        print(json.dumps(dict(ckpt=args.eval_only, recurrent=rec, hold_games=len(G["hold"]),
                              hold=evaluate(agent, G["hold"], dev, args.chunk, rec))))
        return
    os.makedirs(args.run_dir, exist_ok=False)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    S = np.load(G["train"][0])["scal"].shape[1]
    agent = RecurrentAgent(S).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    n_train = sum(len(np.load(p)["act"]) for p in G["train"])
    steps_per_epoch = sum(math.ceil(len(np.load(p)["act"]) / args.chunk) for p in G["train"]) // args.games_per_batch + 1
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, total) / total)))
    config = dict(vars(args), kind="bc_rnn", recurrent=True, engine_core_tree=core, engine_commit=engine_path.ENGINE_COMMIT,
                  n_scalar=S, n_actions=E.A, action_names=E.ACTION_NAMES, reward_cfg=asdict(E.RewardCfg()),
                  recall_limit=1, scale=1, torch=torch.__version__, numpy=np.__version__,
                  params=sum(p.numel() for p in agent.parameters()), train_games=len(G["train"]),
                  train_samples=n_train, hold_games=len(G["hold"]))
    json.dump(config, open(os.path.join(args.run_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(args.run_dir, "train.jsonl"), "a")
    print(json.dumps({k: config[k] for k in ("params", "train_games", "train_samples", "hold_games")}), flush=True)

    def save(name, epoch):
        torch.save(dict(model=agent.state_dict(), optim=opt.state_dict(), update=epoch, global_step=epoch * n_train,
                        config=config), os.path.join(args.run_dir, name))

    best, since, t0 = math.inf, 0, time.monotonic()
    for epoch in range(1, args.epochs + 1):
        te = time.monotonic()
        order = rng.permutation(len(G["train"]))
        groups = [[G["train"][i] for i in order[j:j + args.games_per_batch]] for j in range(0, len(order), args.games_per_batch)]
        tr = summary([run_batch(agent, b, dev, args.chunk, True, opt, sched) for b in prefetch(groups)])
        h = evaluate(agent, G["hold"], dev, args.chunk, True)
        is_best = h["loss"] < best
        if is_best:
            best = h["loss"]; save("best.pt", epoch)
        since = 0 if is_best else since + 1
        row = dict(type="epoch", epoch=epoch, train=tr, hold=h, best=is_best, lr=sched.get_last_lr()[0],
                   epoch_s=round(time.monotonic() - te, 1), wall_s=round(time.monotonic() - t0, 1))
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
        if args.patience and since >= args.patience:
            log.write(json.dumps(dict(type="early_stop", epoch=epoch)) + "\n"); log.flush()
            break
    save("final.pt", epoch)


if __name__ == "__main__":
    main()
