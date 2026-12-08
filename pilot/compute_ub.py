"""Recompute UB_market, the denominator of Haul / UB_market, for the 16 maps of a round with the engine, and compare
each value with the published one: Round 1 with the UB table in pilot/arm_table.py, Round 2 with
results/round2/ub_market.json (pilot/ub_r2.json holds the same values). No game is played.
usage: python pilot/compute_ub.py r1|r2      exit status 0 when all 16 values are identical"""
import argparse
import ast
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from deephaul.core import constants as C, engine  # noqa: E402
from deephaul.tools import upper_bound as U  # noqa: E402


def literal(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(name)


def bound(seed):
    cfg = engine.make_config(mode="haul", variant="fog")
    st = engine.initial_state(engine.generate_world(seed, cfg), cfg)
    inp = U.bound_inputs(st, fresh_reset=True)
    return U.market_bound(C.profile(st.config.profile), inp["ore_counts"], inp["prices"], start=inp["start"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("round", choices=["r1", "r2"])
    args = ap.parse_args()
    if args.round == "r1":
        seeds = literal(REPO / "pilot/v1_table.py", "SEEDS")
        published = literal(REPO / "pilot/arm_table.py", "UB")
    else:
        seeds = [int(s) for s in (REPO / "results/round2/seeds.txt").read_text().split()]
        published = json.loads((REPO / "results/round2/ub_market.json").read_text())
        assert published == json.loads((REPO / "pilot/ub_r2.json").read_text()), "pilot/ub_r2.json differs"
    same = 0
    for seed in seeds:
        prefix = str(seed)[:7]
        ub = bound(seed)
        same += ub == published[prefix]
        print(f"{prefix}  computed {ub:>6}  published {published[prefix]:>6}  {'same' if ub == published[prefix] else 'DIFFERENT'}")
    print(f"{args.round.upper()}: {same} of {len(seeds)} UB_market values identical to the published ones")
    sys.exit(0 if same == len(seeds) else 1)


if __name__ == "__main__":
    main()
