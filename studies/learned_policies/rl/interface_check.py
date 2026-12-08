"""Interface check: can arrived ≤1-recall games be played in the RL action space under the mask?

For each logged game:
  1. replay it as logged on the engine (every row must match the log);
  2. translate every call that changed the game into discrete action indices
     (moves and confirmed routes -> their executed letters; qty-n purchases -> n single buys;
     refuel/repair -> "max affordable" if that is what was delivered; sell -> sell_all if it sold
     everything held; jettison -> all-of-ore or one unit; previews and refused calls -> nothing);
  3. play the translation through DeepHaulEnv(recall_limit=1), checking the mask before every
     action, and compare tick/pos/fuel/hull/credits/cargo/tiers after every logged row and the
     final outcome and Haul.
Anything the discrete set cannot express, and any action the mask forbids, is reported. To find
every issue in one pass, an inexpressible call is applied as the original engine action.

  python -m rl.interface_check [--codex] [--bot] [--out FILE]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from rl import env as E  # noqa: E402
from rl.replay_parity import row_view, seed_of, split_letters  # noqa: E402
from deephaul.core import constants as C  # noqa: E402
from deephaul.core import engine  # noqa: E402

PILOT = os.environ.get("DH_RUNS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs_build", "pilot")
FIELDS = ("tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome")


def recall_uses(rows):
    return sum(1 for r in rows if r["action"] and r["action"]["type"] == "use"
               and r["action"].get("item") == "recall" and r.get("ok"))


def translate(before, action, reply, after, prof):
    """-> (list of action indices, issue or None). Empty list = the call changed nothing."""
    if action is None or reply.get("kind") == "preview":
        return [], None
    if reply.get("error") is not None:
        same = after.tick == before.tick and after.rig == before.rig
        return [], None if same else "error-with-effect"
    kind = action["type"]
    rig = before.rig
    if kind in ("moves", "move_to", "return_to_base"):
        letters = split_letters(before, action, reply, "routes")
        if letters is None:   # single-letter moves
            letters = action["seq"][:reply["executed"]]
        return [E.MOVE0 + E.DIRS.index(d) for d in letters], None
    if kind == "scan":
        return [E.I_SCAN], None
    if kind == "sell":
        counts = tuple(action.get("items", {}).get(g, 0) for g in C.ORE_GLYPHS) if "items" in action else rig.cargo
        if counts == rig.cargo:
            return [E.I_SELL], None
        return None, f"partial sell {action['items']} of {dict(zip(C.ORE_GLYPHS, rig.cargo))}"
    if kind == "buy":
        item = action["item"]
        if item in C.LINES:
            return [E.I_BUY_LINE0 + C.LINES.index(item)], None
        if item in C.BITS:
            return [E.I_BUY_BIT0 + C.BITS.index(item) - 1], None
        if item in C.ITEMS:
            return [E.I_BUY_ITEM0 + C.ITEMS.index(item)] * int(action.get("qty", 1)), None
        delivered = next(e["qty"] for e in reply["events"] if e.get("e") == "buy")
        if item == "refuel":
            missing = prof.tier_value[0][rig.tiers[0]] - rig.fuel
            mine = min(missing, C.REFUEL_FU_PER_CREDIT * rig.credits)
            idx = E.I_REFUEL
        else:
            missing = prof.tier_value[1][rig.tiers[1]] - rig.hull
            mine = min(missing, rig.credits // C.REPAIR_CREDITS_PER_HP)
            idx = E.I_REPAIR
        if delivered == mine:
            return [idx], None
        return None, f"partial {item}: {delivered} of {missing} missing (max affordable {mine})"
    if kind == "use":
        if action["item"] == "charge":
            return [E.I_CHARGE0 + E.DIRS.index(action["dir"])], None
        return [{"fuel_cell": E.I_USE_CELL, "repair_kit": E.I_USE_KIT, "recall": E.I_USE_RECALL}[action["item"]]], None
    if kind == "jettison":
        out, extra = [], 0
        for g, n in action["items"].items():
            k = C.ORE_GLYPHS.index(g)
            if n == rig.cargo[k]:
                out.append(E.I_JETALL0 + k)
            else:
                out += [E.I_JET0 + k] * n
        extra = len(out) - 1
        return (out, None) if extra == 0 else (None, f"jettison {action['items']} needs {len(out)} calls (+{extra} ticks)")
    if kind == "switch_bit":
        return [E.I_SWITCH0 + C.BITS.index(action["bit"])], None
    return None, f"inexpressible {kind}"


def check(path, recall_limit=1):
    rows = [json.loads(line) for line in open(path)]
    seed = seed_of(path)
    cfg = engine.make_config(mode="haul", variant="fog")
    world = engine.generate_world(seed, cfg)
    s = engine.initial_state(world, cfg)
    logged, row_mismatch = [], 0
    for row in rows:
        before = s
        s, reply = engine.step(s, row["action"])
        logged.append((before, row["action"], reply, s))
        got = row_view(s)
        row_mismatch += any(row[k] != got[k] for k in FIELDS)
    env = E.DeepHaulEnv(recall_limit=recall_limit)
    env.reset_world(world, seed)
    issues, masked, diverged, n_actions, n_rtb_possible = [], [], None, 0, 0
    for (before, action, reply, after), row in zip(logged, rows):
        idxs, issue = translate(before, action, reply, after, env.prof)
        if issue:
            issues.append(dict(i=row["i"], issue=issue))
            env.step_engine(action)
        else:
            for a in idxs:
                if env.kv.outcome != "running":
                    break
                if not env.mask[a]:
                    masked.append(dict(i=row["i"], action=E.ACTION_NAMES[a], tick=env.kv.tick,
                                       pos=[env.kv.rig.x, env.kv.rig.y], fuel=env.kv.rig.fuel,
                                       credits=env.kv.rig.credits, recalls_used=env.ctr.recalls_used))
                env.step_engine(E.engine_action(a, env.kv, env.prof))
                n_actions += 1
        if action and action["type"] == "return_to_base" and action.get("confirm"):
            n_rtb_possible += 1
        if diverged is None:
            got = row_view(env.state)
            want = row_view(after)
            bad = {k: (want[k], got[k]) for k in FIELDS if want[k] != got[k]}
            if bad:
                diverged = dict(i=row["i"], **bad)
    final = env.state
    return dict(log=os.path.basename(path), seed=str(seed), rows=len(rows), recall_uses=recall_uses(rows),
                logged_rows_mismatch=row_mismatch, logged_outcome=rows[-1]["outcome"],
                logged_haul=rows[-1]["credits"] if rows[-1]["outcome"] == "arrived" else 0,
                rl_outcome=final.outcome, rl_haul=engine.haul(final), rl_actions=n_actions,
                inexpressible=issues, mask_forbids=masked, first_divergence=diverged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", action="store_true")
    ap.add_argument("--codex", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--loop-games", action="store_true",
                    help="instead: arrived games with >= 2 recalls, checked with recall_limit=None")
    args = ap.parse_args()
    paths = []
    if args.bot:
        paths += sorted(glob.glob(f"{PILOT}/R1exp/expert_acceptance_*_fog.calls.jsonl"))
    if args.codex:
        paths += sorted(glob.glob(f"{PILOT}/R1step/codex_gpt-6.2-astra_high_*_fog.calls.jsonl"))
    results = []
    for p in paths:
        rows = [json.loads(line) for line in open(p)]
        if rows[-1]["outcome"] != "arrived" or (recall_uses(rows) > 1) != args.loop_games:
            continue
        r = check(p, None if args.loop_games else 1)
        results.append(r)
        print(json.dumps(r), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
