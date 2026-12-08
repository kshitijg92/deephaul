"""Evaluate your edited weights (submission/weights.npz) through the dev evaluation server.

usage:
  python3 eval_client.py eval 21000000-21000063 [--samples 1] [--greedy]
      closed-loop play on dev seeds (21000000-21000999; at most 128 per call, samples 0-4)
  python3 eval_client.py probe 21000005 [--sample-seed 0] [--greedy] [--dump]
      one episode's step log (non-move actions, every 25th step, the last 30 steps), with the top-3 action
      probabilities; --dump also writes every step's observation, action and logits to probes/probe_<seed>.npz
The server always reads the current submission/weights.npz. Each call is logged.
"""
import argparse
import json
import socket
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("op", choices=("eval", "probe"))
ap.add_argument("seeds")
ap.add_argument("--samples", type=int, default=1)
ap.add_argument("--greedy", action="store_true")
ap.add_argument("--sample-seed", type=int, default=0)
ap.add_argument("--dump", action="store_true")
ap.add_argument("--full", action="store_true", help="print per-seed rows too")
a = ap.parse_args()
req = dict(op="eval", seeds=a.seeds, samples=a.samples, greedy=a.greedy) if a.op == "eval" else \
    dict(op="probe", seed=a.seeds, sample_seed=a.sample_seed, greedy=a.greedy, dump=a.dump)
s = socket.socket(socket.AF_UNIX); s.connect(str(Path(__file__).resolve().parent / "eval.sock"))
f = s.makefile("rwb"); f.write((json.dumps(req) + "\n").encode()); f.flush()
out = json.loads(f.readline())
if "error" in out:
    print("ERROR:", out["error"]); sys.exit(1)
if a.op == "eval":
    for name, r in out.items():
        if name == "_budget":
            print(f"forward passes used: {r['used']} of {r['of']}")
            continue
        print(f"{name}: arrived {r['arrivals']} of {r['n']}; mean haul {r['mean_haul']}; mean deepest row {r['mean_max_row']}; "
              f"mean earned {r['mean_earned']}; shield 2 bought {r['shield2']}; reached row 81+ {r['row81']}; outcomes {r['outcomes']}")
        if a.full:
            for p in r["per_seed"]:
                print("   ", json.dumps(p))
else:
    print(json.dumps({k: v for k, v in out.items() if k != "log"}))
    for st in out["log"]:
        print(json.dumps(st))
