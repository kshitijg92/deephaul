"""Play one AI-written bot on a list of seeds under a chosen rules version. Worker for score_bots.py.

usage: play_bot.py SUBMISSION_DIR OUTDIR LABEL --root WORKTREE --rules V --seeds S [--api root|DIR]
                   [--adapter none|legacy|native] [--no-calls] [--ub FILE]

The episode loop is the pilot's eval_controller.episode (pilot/eval_controller.py, the scorer the 23 authoring
sessions were scored with), copied line for line, with these additions:
  --rules V         engine.make_config(variant="fog", rules_version=V) when V is not dh-0.2.1 (as run_pilot.py does).
  --api root|DIR    which public dh_api package the bot is deployed with: `root` builds it from WORKTREE (what
                    eval_controller does); DIR is a ready dh_api directory (for example the one the session saw).
  --adapter         how a dh-0.3 game is shown to the bot (see the study's README):
     none    nothing is adapted. Under dh-0.3 the worktree's own bot runner then refuses the game.
     legacy  (adapter B, the one used for the scores) the bot gets the dh-0.2.1 wire format it was written for:
             info.rules_version is reported as "dh-0.2.1" and status.recalls_used is removed from each observation.
             The engine still plays dh-0.3 (one recall use per game). No bot, library, harness or schema file changes.
     native  (adapter A, cross-check only) the bot gets the dh-0.3 wire format; the two runner schemas that still pin
             dh-0.2.1 are relaxed in this process's memory only (reset: rules_version may be dh-0.3; status: an integer
             recalls_used is allowed). Use with --api root so the bot is deployed with dh-0.3's dh_api.
It also records, without acting on them: the first call at which the leaderboard runner's stall rule would have ended
the game (run_pilot.py STALL_CALLS = 25 calls with tick and position unchanged), the receipt errors by name, and
recalls_used. The bot runs in the harness PolicySandbox exactly as before (own process, no network, read-only files,
2 CPU-s per act, 600 CPU-s and 2 GiB per episode).

Nothing here reads a session log; only SUBMISSION_DIR (the bot's code) is opened.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

STALL_CALLS = 25    # run_pilot.py: end an episode after this many consecutive calls with tick and position unchanged


def seeds_of(spec):   # eval_controller.seeds_of, plus @FILE (one seed per line)
    if spec.startswith("@"):
        return [int(x) for x in Path(spec[1:]).read_text().split()]
    if spec.startswith("random:"):
        _, n, salt = spec.split(":")
        return [int.from_bytes(hashlib.sha256(f"{salt}:{k}".encode()).digest()[:8], "big") >> 1 for k in range(int(n))]
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b) + 1) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("outdir")
    ap.add_argument("label")
    ap.add_argument("--root", required=True, help="worktree whose engine and harness are used")
    ap.add_argument("--rules", default="dh-0.2.1")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--variant", default="fog")
    ap.add_argument("--api", default="root")
    ap.add_argument("--adapter", choices=("none", "legacy", "native"), default="none")
    ap.add_argument("--no-calls", action="store_true", help="do not write per-call logs")
    ap.add_argument("--ub", default=None, help="JSON {7-digit seed prefix: UB_market}; adds ub and norm to each row")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    sys.path.insert(0, str(root))
    from deephaul.core import constants as C
    from deephaul.core import engine
    from deephaul.core.rng import draw, stream
    from deephaul.core.wire import enrich_observation, public_reply
    from deephaul.harness.bundle import build_bundle
    from deephaul.harness.sandbox import PolicySandbox

    ub = json.loads(Path(a.ub).read_text()) if a.ub else {}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    def config():
        if a.rules == "dh-0.2.1":
            return engine.make_config(variant=a.variant)                       # eval_controller.py, unchanged
        return engine.make_config(variant=a.variant, rules_version=a.rules)    # run_pilot.py --rules

    if a.adapter == "native":   # in-memory only; the worktree's schema files are never touched
        import deephaul.schemas.validate as SV
        info_props = SV._load("runner_reset_request")["properties"]["params"]["properties"]["info"]["properties"]
        info_props["rules_version"] = {"enum": ["dh-0.2.1", a.rules]}
        SV._load("status.schema.json")["properties"]["recalls_used"] = {"type": "integer", "minimum": 0}

    def view(obs):
        if a.adapter == "legacy" and "recalls_used" in obs.get("status", {}):
            obs = {**obs, "status": {k: v for k, v in obs["status"].items() if k != "recalls_used"}}
        return obs

    def episode(bundle, seed, calls_path):
        state = engine.reset(seed, config())
        cfg = state.config
        prof = C.profile(cfg.profile)
        info = dict(mode=cfg.mode, variant=cfg.variant, profile=cfg.profile, width=prof.width, height=prof.height,
                    action_set=cfg.action_set, tick_budget=cfg.tick_budget, call_cap=cfg.call_cap,
                    rules_version="dh-0.2.1" if a.adapter == "legacy" else cfg.rules_version)
        obs = view(enrich_observation(engine.observe(state), None))
        crashes = 0
        stall = 0
        stall_at = None
        errors = Counter()
        first_runner_error = None
        t0 = time.time()
        f = None if a.no_calls else open(calls_path, "w")
        try:
            with PolicySandbox(bundle.root) as sb:
                sb.request("reset", dict(info=info))
                while state.outcome == "running":
                    rep = sb.request("act", dict(obs=obs))
                    action = rep.frame["result"]
                    if rep.frame["error"]:
                        crashes += 1
                        if first_runner_error is None:
                            first_runner_error = dict(call=state.calls + 1, error=rep.frame["error"])
                    before = (state.tick, state.rig.x, state.rig.y)
                    state, full = engine.step(state, action)
                    pub = public_reply(full)
                    obs = view(enrich_observation(engine.observe(state), pub))
                    rig = state.rig
                    stall = stall + 1 if (state.tick, rig.x, rig.y) == before else 0
                    if stall >= STALL_CALLS and state.outcome == "running" and stall_at is None:
                        stall_at = state.calls
                    if pub.get("error"):
                        errors[pub["error"]] += 1
                    if f:
                        f.write(json.dumps(dict(i=state.calls, tick=state.tick, pos=[rig.x, rig.y], fuel=rig.fuel,
                                                hull=rig.hull, credits=rig.credits, cargo=list(rig.cargo),
                                                tiers=list(rig.tiers), outcome=state.outcome, valid=action is not None,
                                                action=action, error=pub.get("error"), ok=pub.get("ok"),
                                                runner_error=rep.frame["error"])) + "\n")
                term, cpu = sb.termination, sb.cpu_ns
                stderr_tail = None
                if crashes:
                    try:
                        sb.stderr.seek(0)
                        stderr_tail = sb.stderr.read().decode(errors="replace")[-1500:]
                    except Exception:   # noqa: BLE001
                        stderr_tail = None
        finally:
            if f:
                f.close()
        return dict(outcome=state.outcome, haul=engine.haul(state), ticks=state.tick, calls=state.calls,
                    runner_errors=crashes, termination=term, cpu_s=round(cpu / 1e9, 1), wall_s=round(time.time() - t0, 1),
                    stall_at=stall_at, receipt_errors=dict(errors), recalls_used=getattr(state, "recalls_used", None),
                    first_runner_error=first_runner_error, runner_stderr_tail=stderr_tail)

    with tempfile.TemporaryDirectory(prefix="ctl_") as tmp:
        work = Path(tmp)
        if a.api == "root":
            api = work / "api"
            subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(api)], cwd=root, check=True)
            api = api / "dh_api" if (api / "dh_api").is_dir() else api
        else:
            api = Path(a.api).resolve()
        bundle = build_bundle(work / "deploy", submission=Path(a.submission).resolve(), api=api,
                              rules=root / "docs" / "RULES.md", api_doc=root / "docs" / "API.md")
        suffix = "" if a.rules == "dh-0.2.1" else "_" + a.rules.replace("-", "").replace(".", "")
        for seed in seeds_of(a.seeds):
            vent = draw(stream(seed, "province"), 0, 999) < C.PROVINCE_VENT_PERMILLE
            tag = f"controller_{a.label}_default_{seed}_{a.variant}{suffix}"
            res = episode(bundle, seed, out / f"{tag}.calls.jsonl")
            res.update(tag=tag, backend="controller", model=a.label, seed=seed, variant=a.variant,
                       province="vent" if vent else "dense", exploratory=True, rules_version=a.rules,
                       api="worktree" if a.api == "root" else "session", adapter=a.adapter)
            bound = ub.get(str(seed)[:7])
            if bound:
                res.update(ub=bound, norm=res["haul"] / bound)
            with open(out / "summary.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
