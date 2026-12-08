"""Rebuild the exact prompts of a logged game (decision-replay exam).

The engine is deterministic: replaying a game from engine.reset(seed) with each logged call's action rebuilds every
prompt the model saw. The logged notes and the logged named reason of a rejected reply are used as recorded (the raw
reply is stored truncated for most arms). verify() checks, for every call, the system and user byte counts against
sys_bytes and user_bytes and the rig state after the call against the logged tick, position, fuel, hull, credits,
tiers and outcome.

usage: replay_decisions.py verify PILOTDIR/SUBDIR TAG [TAG ...]"""
import json
import sys
from pathlib import Path

PILOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PILOT))
import run_pilot as RP  # noqa: E402  (engine, harness and the prompt assets, as the runner uses them)


def replay(d: Path, tag: str):
    """Yield one dict per logged call, BEFORE the call is applied: the prompt inputs (notes, history, obs, cfg), the
    rebuilt (system, user) bytes, the logged record, and the engine state."""
    row = next(json.loads(l) for l in open(d / "summary.jsonl") if l.strip() and json.loads(l)["tag"] == tag)
    rv = row.get("rules_version") or "dh-0.2.1"
    hint = None
    if row.get("hint"):
        hint = PILOT / "hints" / f"{row['hint']}.txt"
    tmpl, rules = RP.prompt_assets(rv, str(hint) if hint else None)
    calls = [json.loads(l) for l in open(d / f"{tag}.calls.jsonl") if l.strip()]
    if rv == "dh-0.2.1":
        state = RP.engine.reset(row["seed"], RP.engine.make_config(variant=row["variant"]))
    else:
        state = RP.engine.reset(row["seed"], RP.engine.make_config(variant=row["variant"], rules_version=rv))
    cfg = state.config
    obs = RP.enrich_observation(RP.engine.observe(state), None)
    notes, history = "", []
    for rec in calls:
        system, user = RP.build_prompt(tmpl, rules, RP.ACTS, notes, history, obs, cfg)
        yield dict(i=rec["i"], rec=rec, system=system, user=user, notes=notes, history=list(history), obs=obs, cfg=cfg,
                   state=state, tmpl=tmpl, rules=rules, row=row)
        action = rec["action"] if rec["valid"] else None
        state, full = RP.engine.step(state, action)
        pub = RP.public_reply(full)
        if rv != "dh-0.2.1" and not rec["valid"]:
            pub = {**pub, "reason": rec.get("reason")}
        history.append(pub)
        obs = RP.enrich_observation(RP.engine.observe(state), pub)
        if rec["valid"]:
            notes = rec.get("notes") or ""
        r = state.rig
        got = dict(tick=state.tick, pos=[r.x, r.y], fuel=r.fuel, hull=r.hull, credits=r.credits, tiers=list(r.tiers),
                   outcome=state.outcome)
        bad = {k: (rec.get(k), v) for k, v in got.items() if rec.get(k) != v}
        if bad:
            raise AssertionError(f"{tag} call {rec['i']}: state differs from the log: {bad}")


def verify(d: Path, tag: str):
    n = bad = 0
    for x in replay(d, tag):
        n += 1
        r = x["rec"]
        if (len(x["system"]), len(x["user"])) != (r["sys_bytes"], r["user_bytes"]):
            bad += 1
            if bad <= 3:
                print(f"  call {r['i']}: bytes system {len(x['system'])} vs {r['sys_bytes']}, user {len(x['user'])} vs {r['user_bytes']}")
    return n, bad


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        d = Path(sys.argv[2])
        for tag in sys.argv[3:]:
            try:
                n, bad = verify(d, tag)
                print(f"{tag}: calls {n}; prompt byte mismatches {bad}")
            except AssertionError as e:
                print(f"{tag}: STATE MISMATCH {e}")
