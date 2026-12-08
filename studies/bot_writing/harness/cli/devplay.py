"""Play your controller on dev seeds through the dev server.

usage: python devplay.py [SEEDS] [--variant fog|full] [--trace] [--policy submission/policy.py]
  SEEDS: e.g. 9500-9507 or 9500,9503 (dev seeds are 9500-9599). Default 9500-9507.
Prints one line per episode (outcome, Haul, ticks, calls, deepest row) and the totals.
--trace prints every action with the rig status and the public reply's error or interruption.
Your policy runs in this process here; in evaluation it runs alone with no network or files.
"""
import argparse
import importlib.util
import json
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Dev:
    def __init__(self, path=str(HERE / "dev.sock")):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.connect(path)
        self.f = self.s.makefile("rwb")

    def call(self, **req):
        self.f.write((json.dumps(req) + "\n").encode())
        self.f.flush()
        out = json.loads(self.f.readline())
        if "error" in out:
            raise RuntimeError(out["error"])
        return out


def seeds_of(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b) + 1) if b else [int(a)]
    return out


def load_policy(path):
    spec = importlib.util.spec_from_file_location("submission_policy", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    return mod.make_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", nargs="?", default="9500-9507")
    ap.add_argument("--variant", default="fog")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--policy", default=str(HERE / "submission" / "policy.py"))
    a = ap.parse_args()
    make_policy = load_policy(a.policy)
    dev = Dev()
    total = arrived = 0
    for seed in seeds_of(a.seeds):
        st = dev.call(op="start", seed=seed, variant=a.variant)
        pol = make_policy()
        pol.reset(st["info"])
        obs, out, deep, t0 = st["obs"], None, 0, time.time()
        while True:
            action = pol.act(obs)
            out = dev.call(op="act", action=action)
            obs = out["obs"]
            s = obs["status"]
            deep = max(deep, s["pos"][1])
            if a.trace:
                r = out["reply"]
                print(f"  i={s['calls_used']} t={s['tick']} pos={s['pos']} fuel={s['fuel']} hull={s['hull']} cr={s['credits']} "
                      f"{json.dumps(action)} err={r.get('error')} intr={r.get('interrupted')}")
            if out["outcome"] != "running":
                break
        total += out["haul"]
        arrived += out["outcome"] == "arrived"
        print(f"seed {seed} {a.variant}: {out['outcome']} haul={out['haul']} ticks={s['tick']} calls={s['calls_used']} "
              f"deepest={deep} ({time.time() - t0:.1f}s)", flush=True)
    print(f"TOTAL arrived {arrived}/{len(seeds_of(a.seeds))} haul {total}")


if __name__ == "__main__":
    main()
