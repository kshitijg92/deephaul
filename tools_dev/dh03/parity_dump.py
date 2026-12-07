"""dh-0.2.1 parity dump: replay logged games and plans through one source tree's engine and runner.

usage: parity_dump.py TREE OUT.json

Run it once on the pre-change tree (git archive 25a8bd8) and once on the dh-0.3 worktree, each in
its own process, then compare the two dumps with parity_compare.py. Inputs (read-only):
  runs_build/pilot/{R1step,R1hint,R1reason,R1exp}/*.calls.jsonl  step-play and scripted-bot games
  runs_build/pilot/planner_R1/act-*.json + rows.jsonl             the 32 R1 planner plans
Each game is driven by the logged action (None for a rejected reply), never by the raw reply.
Per game the dump holds:
  - mismatches of every logged post-call field (tick, pos, fuel, hull, credits, cargo, tiers,
    outcome, error, ok) against the replay;
  - the state hash at reset and at the end, and the haul;
  - a chained SHA-256 over canon(full reply), canon(observation with last receipt) and the state
    hash after every call;
  - for step play, a chained SHA-256 over the (system, user) prompt bytes the runner's default
    path builds before every call, plus mismatches of their lengths against the logged
    sys_bytes and user_bytes (not for R1reason, whose receipts carried the reason arm's extra field).
"""
import glob
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

TREE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path[:0] = [str(TREE), str(TREE / "tests/B2")]
spec = importlib.util.spec_from_file_location("run_pilot_under_test", TREE / "pilot/run_pilot.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)                       # the runner's module-level prompt assets
assert Path(rp.__file__).resolve().parents[1] == TREE
from deephaul.core import engine  # noqa: E402
from deephaul.core.canon import canon  # noqa: E402
from deephaul.core.hashing import state_hash  # noqa: E402
from deephaul.core.wire import enrich_observation, public_reply  # noqa: E402
from deephaul.harness.prompts import build_prompt  # noqa: E402
assert Path(engine.__file__).resolve().is_relative_to(TREE)

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
RUNS = RUNS_DIR
FIELDS = ("tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome", "error", "ok")
TAG = re.compile(r"^(?P<base>.+?)_(?P<seed>\d+)_(?P<variant>fog|full)(?:_hint-(?P<hint>[\w-]+))?(?:_reason)?$")


def assets(hint):
    """The default path's (template, rules) bytes: prompt_assets if the runner has it, else the old main()."""
    hint_path = TREE / "pilot/hints" / f"{hint}.txt" if hint else None
    if hasattr(rp, "prompt_assets"):
        return rp.prompt_assets("dh-0.2.1", hint_path)
    rules = rp.RULES + (b"\n\n" + hint_path.read_bytes() if hint_path else b"")
    return rp.TMPL, rules


def receipt(full, valid, raw, cfg):
    if hasattr(rp, "receipt"):
        return rp.receipt(full, {"valid": valid}, raw, cfg)
    return public_reply(full)


def chain(h, *parts):
    for p in parts:
        h.update(hashlib.sha256(p).digest())


def step_game(path, arm):
    tag = Path(path).name[:-len(".calls.jsonl")]
    m = TAG.match(tag)
    seed, variant, hint = int(m["seed"]), m["variant"], m["hint"]
    rows = [json.loads(line) for line in open(path)]
    state = engine.reset(seed, engine.make_config(variant=variant))
    cfg = state.config
    tmpl, rules = assets(hint)
    obs = enrich_observation(engine.observe(state), None)
    notes, history = "", []
    g = dict(arm=arm, tag=tag, calls=len(rows), reset_hash=state_hash(state), mismatch={}, len_mismatch={})
    h_state, h_prompt = hashlib.sha256(), hashlib.sha256()
    for r in rows:
        system, user = build_prompt(tmpl, rules, rp.ACTS, notes, history, obs, cfg)
        chain(h_prompt, system, user)
        if arm != "R1reason" and "user_bytes" in r:
            for key, value in (("sys_bytes", len(system)), ("user_bytes", len(user))):
                if r[key] != value:
                    g["len_mismatch"][key] = g["len_mismatch"].get(key, 0) + 1
        state, full = engine.step(state, r["action"])
        pub = receipt(full, r["valid"], r.get("raw", ""), cfg)
        history.append(pub)
        obs = enrich_observation(engine.observe(state), pub)
        if r["valid"] and r.get("notes") is not None:
            notes = r["notes"]
        rig = state.rig
        got = dict(tick=state.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
                   cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=state.outcome,
                   error=pub.get("error"), ok=pub.get("ok"))
        for key in FIELDS:
            if key in r and r[key] != got[key]:
                g["mismatch"][key] = g["mismatch"].get(key, 0) + 1
        chain(h_state, canon(full), canon(obs), state_hash(state).encode())
    g.update(final_hash=state_hash(state), haul=engine.haul(state), outcome=state.outcome,
             state_chain=h_state.hexdigest(), prompt_chain=h_prompt.hexdigest(),
             sys_sha=hashlib.sha256(system).hexdigest(), rules_sha=hashlib.sha256(rules).hexdigest()[:16])
    return g


def plan_game(path, logged):
    m = re.search(r"act-haul-U-(P_[AB])-(\d+)\.json", path)
    planner, seed = m[1], int(m[2])
    state = engine.reset(seed, engine.make_config(variant="fog"))
    g = dict(arm="planner_R1", tag=f"{planner}-{seed}", reset_hash=state_hash(state), refused=0, recalls=0)
    h = hashlib.sha256()
    actions = json.load(open(path))
    for a in actions:
        if state.outcome != "running":
            break
        before = state.rig.items[3]
        state, full = engine.step(state, a)
        g["refused"] += not full["ok"]
        g["recalls"] += a.get("type") == "use" and a.get("item") == "recall" and full["ok"] and state.rig.items[3] == before - 1
        chain(h, canon(full), state_hash(state).encode())
    haul = engine.haul(state)
    g.update(calls=len(actions), final_hash=state_hash(state), haul=haul, outcome=state.outcome,
             state_chain=h.hexdigest(), logged_haul=logged[(planner, seed)]["haul"],
             haul_match=haul == logged[(planner, seed)]["haul"])
    return g


def main():
    games = []
    for arm in ("R1step", "R1hint", "R1reason", "R1exp"):
        for path in sorted(glob.glob(str(RUNS / arm / "*.calls.jsonl"))):
            games.append(step_game(path, arm))
    rows = [json.loads(line) for line in open(RUNS / "planner_R1/rows.jsonl") if line.strip()]
    logged = {(r["planner"], r["seed"]): r for r in rows}
    for path in sorted(glob.glob(str(RUNS / "planner_R1/act-*.json"))):
        games.append(plan_game(path, logged))
    pilot_rules = (TREE / "pilot/RULES_pilot.md").read_bytes()
    out = dict(tree=str(TREE), rules_pilot_sha=hashlib.sha256(pilot_rules).hexdigest(),
               step_txt_sha=hashlib.sha256(rp.TMPL).hexdigest(), actions_txt_sha=hashlib.sha256(rp.ACTS).hexdigest(),
               games=games)
    OUT.write_text(json.dumps(out, indent=1))
    by = {}
    for g in games:
        b = by.setdefault(g["arm"], dict(games=0, calls=0, field_mismatch=0, len_mismatch=0, haul_match=0))
        b["games"] += 1
        b["calls"] += g["calls"]
        b["field_mismatch"] += sum(g.get("mismatch", {}).values())
        b["len_mismatch"] += sum(g.get("len_mismatch", {}).values())
        b["haul_match"] += g.get("haul_match", 0)
    print(json.dumps(by, indent=1))


if __name__ == "__main__":
    main()
