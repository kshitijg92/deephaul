"""Run P_A and P_B on one source tree and audit their plans on that tree's engine.

usage: planner_check.py TREE OUT.jsonl RULES_VERSION BUDGET_S [--units N] SEED [SEED ...]

Every engine call the search makes is counted by its error (a wrapper around core.engine.step), so a
refusal the planner's own model failed to foresee shows up even if the planner then discards it.
Each final plan is replayed from a fresh reset under the same rules version and its refused actions
and executed recalls are counted. With --units N (and a generous BUDGET_S) both planners stop at a
deterministic work target, which makes the dh-0.2.1 plan comparable across two source trees.
Single process; one planner at a time.
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("out")
ap.add_argument("rules_version")
ap.add_argument("budget", type=float)
ap.add_argument("seeds", type=int, nargs="+")
ap.add_argument("--units", type=int, default=None)
ap.add_argument("--planners", default="P_A,P_B")
args = ap.parse_args()
TREE = Path(args.tree).resolve()
sys.path.insert(0, str(TREE))
from deephaul.core import engine  # noqa: E402
assert Path(engine.__file__).resolve().is_relative_to(TREE)

gate = collections.Counter()
recall_gate = collections.Counter()      # recall actions the search submitted, by kind and acceptance
_step = engine.step


def counting_step(state, action):
    after, reply = _step(state, action)
    if reply.get("kind") == "result" and not reply["ok"]:
        gate[reply["error"]] += 1
    if isinstance(action, dict) and action.get("item") == "recall" and action.get("type") in ("buy", "use"):
        recall_gate[f'{action["type"]}_{"ok" if reply.get("ok") else reply.get("error")}'] += 1
    return after, reply


engine.step = counting_step
from deephaul.planners.a.plan import plan_state as plan_a  # noqa: E402
from deephaul.planners.b.plan import plan_state as plan_b  # noqa: E402

with open(args.out, "a") as out:
    for seed in args.seeds:
        for planner in args.planners.split(","):
            cfg = engine.make_config(variant="fog", rules_version=args.rules_version)
            initial = engine.reset(seed, cfg)
            gate.clear()
            recall_gate.clear()
            kw = {} if args.units is None else {"stop_after_units": args.units}
            result = (plan_a if planner == "P_A" else plan_b)(initial, args.budget, search_seed=0, **kw)
            seen, recall_seen = dict(gate), dict(recall_gate)
            state, refused, recalls = engine.reset(seed, cfg), collections.Counter(), 0
            for a in result["actions"]:
                if state.outcome != "running":
                    break
                held = state.rig.items[3]
                state, reply = _step(state, a)
                if not reply["ok"]:
                    refused[reply["error"]] += 1
                recalls += (a.get("type") == "use" and a.get("item") == "recall" and reply["ok"]
                            and state.rig.items[3] == held - 1)
            row = dict(tree=str(TREE), rules_version=args.rules_version, planner=planner, seed=seed,
                       budget=args.budget, units=args.units, work_units=result.get("work_units"),
                       cpu_s=round(result.get("cpu_s", 0), 1), planner_haul=result["haul"],
                       replay_haul=engine.haul(state), outcome=state.outcome, actions=len(result["actions"]),
                       actions_sha=hashlib.sha256(json.dumps(result["actions"], sort_keys=True).encode()).hexdigest()[:16],
                       recalls_in_plan=recalls, recalls_used=getattr(state, "recalls_used", None),
                       refused_on_replay=dict(refused), gate_refusals=seen,
                       gate_recall_limit=seen.get("recall_limit", 0), gate_recall_actions=recall_seen)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps({k: row[k] for k in ("rules_version", "planner", "seed", "work_units", "cpu_s",
                                                   "planner_haul", "replay_haul", "recalls_in_plan",
                                                   "refused_on_replay", "gate_recall_limit", "gate_recall_actions",
                                                   "actions_sha")}),
                  flush=True)
