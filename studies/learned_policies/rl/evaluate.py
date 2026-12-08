"""Evaluate a checkpoint: play each seed greedily (argmax, one episode) and/or sampled.

  python -m rl.evaluate --ckpt rl/runs/x/best.pt --seeds val:0-63 \\
      --samples 4 --out eval.jsonl

--seeds: "val:A-B" (validation seeds 20_000_000+i), "r1" (the 16 R1 seeds; requires --allow-r1,
final evaluation only), or a comma list.

Modes: "primary" = sampled, one episode per seed, torch seed --seed (deterministic cuDNN), the
main readout; "greedy" = argmax, secondary; "sampleK" = extra sampled episodes with torch
seed --seed + K (K = 1..--samples). Rows: one per (seed, mode) with outcome, Haul, ticks, recalls
used, steps (calls), deepest row, credits earned, rejected mask-allowed actions; then one summary
row per mode with the arrival rate and mean Haul.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import torch  # noqa: E402

from rl import engine_path  # noqa: E402
from rl.vec import R1_SEEDS, VAL_BASE, VecEnv  # noqa: E402


def parse_seeds(spec: str, allow_r1: bool) -> list[int]:
    if spec == "r1":
        if not allow_r1:
            raise SystemExit("R1 seeds are for the final evaluation only: pass --allow-r1")
        return list(R1_SEEDS)
    if spec.startswith("val:"):
        a, b = spec[4:].split("-")
        return [VAL_BASE + i for i in range(int(a), int(b) + 1)]
    seeds = [int(x) for x in spec.split(",")]
    if set(seeds) & set(R1_SEEDS) and not allow_r1:
        raise SystemExit("R1 seeds are for the final evaluation only: pass --allow-r1")
    return seeds


def main(argv=None):
    from rl.model import Agent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--allow-r1", action="store_true")
    ap.add_argument("--greedy", type=int, default=1, help="1 = also play greedily")
    ap.add_argument("--samples", type=int, default=0, help="extra sampled episodes per seed (secondary)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recall-limit", type=int, default=None, help="override the checkpoint's (-1 = none)")
    ap.add_argument("--seed", type=int, default=0, help="torch seed of the primary sampled episode")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    engine_path.check_engine()
    seeds = parse_seeds(args.seeds, args.allow_r1)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    limit = cfg["recall_limit"] if args.recall_limit is None else (None if args.recall_limit < 0 else args.recall_limit)
    w = min(args.workers, len(seeds))
    venv = VecEnv(w, -(-len(seeds) // w), "eval", limit, cfg["reward_cfg"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.get("recurrent"):
        from rl.model import RecurrentAgent
        agent = RecurrentAgent(cfg["n_scalar"], scale=cfg.get("scale", 1)).to(dev)
    else:
        agent = Agent(cfg["n_scalar"], scale=cfg.get("scale", 1)).to(dev)
    agent.load_state_dict(ck["model"])
    agent.eval()
    torch.manual_seed(args.seed)
    meta = dict(ckpt=os.path.abspath(args.ckpt), update=ck["update"], global_step=ck["global_step"],
                recall_limit=limit, seeds=args.seeds, engine_core_tree=engine_path.check_engine())
    rows = []
    try:
        _run(args, agent, venv, seeds, dev, meta, rows)
    finally:
        venv.close()


def _run(args, agent, venv, seeds, dev, meta, rows):
    from rl.ppo import play, summarize
    with open(args.out, "w") as f:
        def emit(row):
            f.write(json.dumps(row) + "\n")
            f.flush()
        modes = ["primary"] + (["greedy"] if args.greedy else []) + [f"sample{k}" for k in range(1, args.samples + 1)]
        for mode in modes:
            t = time.monotonic()
            sseed = args.seed if mode == "primary" else (args.seed + int(mode[6:]) if mode.startswith("sample") else None)
            infos = play(agent, venv, seeds, dev, greedy=(mode == "greedy"), sample_seed=sseed)
            for i in infos:
                row = dict(type="episode", mode=mode, seed=str(i["seed"]), outcome=i["outcome"], haul=i["haul"],
                           ticks=i["ticks"], recalls_used=i["recalls_used"], steps=i["steps"],
                           max_row=i["max_row"], earned=i["earned"], tiers=i["tiers"], rejected=i["rejected"])
                emit(row)
                rows.append(row)
            s = summarize(infos)
            emit(dict(type="summary", mode=mode, wall_s=round(time.monotonic() - t, 1), **meta, **s))
            print(json.dumps(dict(mode=mode, n=s["n"], arrival_rate=s["arrival_rate"], mean_haul=s["mean_haul"],
                                  mean_max_row=s["mean_max_row"], outcomes=s["outcomes"])), flush=True)
        if args.samples:
            sampled = [r for r in rows if r["mode"] != "greedy"]   # primary + extra samples
            emit(dict(type="summary", mode="sampled_all", **meta, n=len(sampled),
                      arrival_rate=sum(r["outcome"] == "arrived" for r in sampled) / len(sampled),
                      mean_haul=sum(r["haul"] for r in sampled) / len(sampled)))


if __name__ == "__main__":
    main()
