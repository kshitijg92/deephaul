"""Replay logged R1 step games call by call (engine parity) and with moves split into single letters.

Item 1 (engine parity): every logged row's post-action tick, pos, fuel, hull, credits, cargo, tiers
and outcome must be reproduced by the engine in this worktree, from the logged action alone.

Item 4 (action granularity): the same game is replayed a second time with every executed
multi-letter movement split into one-letter `moves` calls. Where a macro stopped early, only its
executed letters are issued (the executed count comes from the as-logged reply). Two split modes:
  moves  - split only `moves` calls (the literal question);
  routes - also split confirmed `move_to` / `return_to_base` and plan commits into their executed
           route letters (the route is the one the engine planned in the as-logged state).
The split run uses call_cap 65535 (splitting needs more calls than 400); it is compared with the
as-logged run row by row on everything except calls, know_rev, plan and invalid_streak.

Usage:
  python -m rl.replay_parity                 # the default Codex game
  python -m rl.replay_parity --all           # all 16 Codex high R1 step games
  python -m rl.replay_parity --world-hash SEED   # print the world hash only (venv parity)
"""
import argparse
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl import engine_path  # noqa: E402

from deephaul.core import engine  # noqa: E402
from deephaul.core.hashing import state_record  # noqa: E402
from deephaul.core.canon import canon  # noqa: E402

R1STEP = os.path.join(os.environ.get("DH_RUNS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs_build", "pilot"), "R1step")
DEFAULT_LOG = f"{R1STEP}/codex_gpt-6.2-astra_high_355464386698371550_fog.calls.jsonl"
ROW_FIELDS = ("tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome")
IGNORED = {"calls", "know_rev", "plan", "invalid_streak"}


def world_hash(seed: int, cfg) -> dict:
    w = engine.generate_world(seed, cfg)
    out = {}
    for name in ("terrain0", "ore0", "hazard0", "vein_id0", "spine"):
        a = getattr(w, name)
        out[name] = hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()[:16]
    out["rules"] = hashlib.sha256(repr(w.rules).encode()).hexdigest()[:16]
    return out


def row_view(state) -> dict:
    r = state.rig
    return dict(tick=state.tick, pos=[r.x, r.y], fuel=r.fuel, hull=r.hull, credits=r.credits,
                cargo=list(r.cargo), tiers=list(r.tiers), outcome=state.outcome)


def state_digest(state) -> str:
    rec = state_record(state)
    for key in IGNORED:
        rec.pop(key, None)
    rec.pop("config", None)  # call_cap differs by design between the two runs
    return hashlib.sha256(canon(rec)).hexdigest()


def comparable(state) -> dict:
    rec = state_record(state)
    for key in IGNORED | {"config"}:
        rec.pop(key, None)
    return rec


def first_diff(a, b, path=""):
    if type(a) is not type(b):
        return path or "/"
    if isinstance(a, dict):
        for k in a:
            if k not in b:
                return f"{path}/{k}"
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return path
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else path


def seed_of(path: str) -> int:
    return int(os.path.basename(path).split("_")[-2])


def split_letters(before, action, reply, mode: str) -> str | None:
    """Executed letters of a movement call, or None if the call is issued unchanged."""
    if action is None or reply.get("kind") != "result":
        return None
    kind = action["type"]
    n = reply["executed"]
    if kind == "moves":
        return action["seq"][:n] if len(action["seq"]) > 1 else None
    if mode != "routes" or kind not in ("move_to", "return_to_base"):
        return None
    if "plan_id" in action:
        return before.plan.seq[:n]
    if not action.get("confirm", False):
        return None
    target = ((int(action["x"]), int(action["y"])) if kind == "move_to" else (16, 0))
    est = engine.plan_path(engine.knowledge_view(before), target, action.get("objective", "fuel"),
                           action.get("avoid_flagged", True))
    return est["seq"][:n]


def replay(path: str, mode: str = "moves") -> dict:
    rows = [json.loads(line) for line in open(path)]
    seed = seed_of(path)
    cfg_log = engine.make_config(mode="haul", variant="fog")             # call_cap 400, as played
    cfg_big = engine.make_config(mode="haul", variant="fog", call_cap=65535)
    world = engine.generate_world(seed, cfg_log)

    # Pass 1: as logged, call_cap 400. Every row must match the log.
    s = engine.initial_state(world, cfg_log)
    row_mismatch = []
    logged = []  # (before, action, reply, after)
    for i, row in enumerate(rows):
        before = s
        s, reply = engine.step(s, row["action"])
        logged.append((before, row["action"], reply, s))
        got = row_view(s)
        bad = {k: (row[k], got[k]) for k in ROW_FIELDS if row[k] != got[k]}
        if bad:
            row_mismatch.append(dict(i=row["i"], **bad))
    final_logged = s

    # Pass 1b: as logged but call_cap 65535 (isolates the call-cap change).
    s = engine.initial_state(world, cfg_big)
    for row in rows:
        s, _ = engine.step(s, row["action"])
    big_same = state_digest(s) == state_digest(final_logged)

    # Pass 2: split executed multi-letter movement into single letters, call_cap 65535.
    s = engine.initial_state(world, cfg_big)
    split_calls = 0
    diverged = None
    refused = []
    per_row_dticks = []
    n_split_rows = 0
    for i, (before, action, reply, after) in enumerate(logged):
        letters = split_letters(before, action, reply, mode)
        if letters is None:
            if action is not None and "plan_id" in action and s.plan is not None:
                # Plan IDs are numbered by call count, which splitting changes. Commit the
                # split run's own pending preview instead (same route: identical knowledge).
                action = {**action, "plan_id": s.plan.plan_id}
            s, _ = engine.step(s, action)
            split_calls += 1
        else:
            n_split_rows += 1
            for k, d in enumerate(letters):
                if s.outcome != "running":
                    refused.append(dict(i=rows[i]["i"], k=k, why="episode_over"))
                    break
                s, r1 = engine.step(s, {"type": "moves", "seq": d})
                split_calls += 1
                if r1["executed"] != 1:
                    refused.append(dict(i=rows[i]["i"], k=k, why=r1.get("interrupted") or r1.get("error")))
        per_row_dticks.append((s.tick - after.tick, s.rig.fuel - after.rig.fuel))
        if diverged is None:
            d = first_diff(comparable(after), comparable(s))
            if d:
                diverged = dict(i=rows[i]["i"], field=d, logged=row_view(after), split=row_view(s))
    final_split = s
    return dict(
        log=os.path.basename(path), seed=str(seed), rows=len(rows), mode=mode,
        logged_outcome=final_logged.outcome, logged_haul=engine.haul(final_logged),
        logged_tick=final_logged.tick, logged_fuel_burned=final_logged.ledger.fuel_burned,
        row_mismatches=row_mismatch[:5], n_row_mismatches=len(row_mismatch),
        cap65535_same_final=big_same,
        split_rows=n_split_rows, split_calls=split_calls,
        split_outcome=final_split.outcome, split_haul=engine.haul(final_split),
        split_tick=final_split.tick, split_fuel_burned=final_split.ledger.fuel_burned,
        split_refusals=refused[:5], n_split_refusals=len(refused),
        rows_with_tick_or_fuel_diff=sum(1 for dt, df in per_row_dticks if dt or df),
        first_divergence=diverged,
        final_same=state_digest(final_split) == state_digest(final_logged),
        final_digest_logged=state_digest(final_logged),
        world=world_hash(seed, cfg_log),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--all", action="store_true", help="all Codex high R1 step logs")
    ap.add_argument("--mode", choices=("moves", "routes", "both"), default="both")
    ap.add_argument("--world-hash", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.world_hash is not None:
        cfg = engine.make_config(mode="haul", variant="fog")
        print(json.dumps(dict(seed=args.world_hash, numpy=__import__("numpy").__version__,
                              python=sys.version.split()[0], world=world_hash(args.world_hash, cfg))))
        return
    logs = (sorted(glob.glob(f"{R1STEP}/codex_gpt-6.2-astra_high_*_fog.calls.jsonl"))
            if args.all else [args.log])
    modes = ("moves", "routes") if args.mode == "both" else (args.mode,)
    results = []
    for path in logs:
        for mode in modes:
            res = replay(path, mode)
            results.append(res)
            print(json.dumps({k: v for k, v in res.items() if k not in ("world",)}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
