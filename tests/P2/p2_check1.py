"""§6.4 check 1 for P_B: every frozen tiny case, both variants, against X1's certified optimum.

    python tests/P2/p2_check1.py OUT.json [--budget 30] [--workers 6] [--cases a,b,...]

Each case is the frozen suite state from `tiny_world_cases()` (C0-18), planned through `plan_state`
with the check-1 CPU budget; the companion variant is the same descriptor with only the variant
overridden before initialization (E-005). The optimum is X1's OPTIMAL ExactReport (`proposed` rows of
tests/X1/measurements.csv, joined on fixture and initial state hash).
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def optima() -> dict[str, int]:
    from deephaul.core import engine as E
    from deephaul.core.hashing import state_hash
    from deephaul.testing.fixtures import tiny_world_cases
    suite = json.loads((ROOT / "deephaul/testing/fixtures/frozen_tiny_suite.json").read_text())
    hashes = {name: state_hash(s) for name, s in tiny_world_cases(backend=E)}
    assert [[n, hashes[n]] for n, _ in suite] == suite, "suite state hashes differ from the frozen suite"
    rows = {(r["fixture"], r["initial_state_hash"]): r for r in csv.DictReader(open(ROOT / "tests/X1/measurements.csv"))
            if r["group"] == "proposed"}
    out = {}
    for name, h in suite:
        row = rows[(name, h)]
        assert row["status"] == "OPTIMAL", name
        out[name] = int(row["optimum"])
    return out


def run_one(args):
    name, variant, budget = args
    from deephaul.core import engine as E
    from deephaul.planners.b.plan import plan_state
    from deephaul.testing.fixtures import _load, materialize
    case = next(c for c in _load("tiny_cases")["cases"] if c["name"] == name)
    state = materialize(case, backend=E, variant=variant)
    r = plan_state(state, budget)
    return dict(fixture=name, variant=variant, primary=variant == case["config"]["variant"], arrived=r["arrived"],
                haul=r["haul"], outcome=r["outcome"], ticks=r["arrival_tick"], calls=r["calls"], cpu_s=r["cpu_s"],
                actions=r["actions"], code_hash=r["code_hash"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--budget", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cases", default="")
    args = ap.parse_args(argv)
    best = optima()
    names = [n for n in best if not args.cases or n in args.cases.split(",")]
    jobs = [(n, v, args.budget) for n in names for v in ("fog", "full")]
    with ProcessPoolExecutor(max_workers=min(6, args.workers)) as pool:
        rows = list(pool.map(run_one, jobs))
    for row in rows:
        row["optimum"] = best[row["fixture"]]
        row["exact"] = row["arrived"] and row["haul"] == row["optimum"]
        row["gap"] = row["optimum"] - row["haul"]
    args.out.write_text(json.dumps(rows, indent=1))
    exact = sum(r["exact"] for r in rows)
    print(f"exact {exact}/{len(rows)}")
    for r in rows:
        if not r["exact"]:
            print(f"MISS {r['fixture']:18s} {r['variant']:4s} haul {r['haul']:5d} optimum {r['optimum']:5d} gap {r['gap']:5d}"
                  f" outcome {r['outcome']}")
    above = [r for r in rows if r["haul"] > r["optimum"]]
    assert not above, f"P_B exceeds a certified optimum: {above}"


if __name__ == "__main__":
    main()
