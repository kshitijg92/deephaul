"""Evaluate an LLM-written controller (exploratory pilot; never scored).

usage: eval_controller.py SUBMISSION_DIR OUTDIR LABEL SEEDS VARIANT
  SEEDS: comma list / a-b range, or random:N:SALT for N fresh 64-bit seeds derived from SALT
The submission is packed with the public dh_api by the harness's build_bundle and played in the
harness's PolicySandbox (separate process, user/net/pid namespaces, read-only filesystem), so the
policy sees only observations. Episodes run on the in-process engine; logs mirror run_pilot.py.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deephaul.core import constants as C  # noqa: E402
from deephaul.core import engine  # noqa: E402
from deephaul.core.rng import draw, stream  # noqa: E402
from deephaul.core.wire import enrich_observation, public_reply  # noqa: E402
from deephaul.harness.bundle import build_bundle  # noqa: E402
from deephaul.harness.sandbox import PolicySandbox  # noqa: E402


def seeds_of(spec):
    if spec.startswith("random:"):
        _, n, salt = spec.split(":")
        return [int.from_bytes(hashlib.sha256(f"{salt}:{k}".encode()).digest()[:8], "big") >> 1 for k in range(int(n))]
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b) + 1) if b else [int(a)]
    return out


def deploy(submission, work):
    api = work / "api"
    subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(api)], cwd=ROOT, check=True)
    return build_bundle(work / "deploy", submission=Path(submission).resolve(), api=api / "dh_api" if (api / "dh_api").is_dir() else api,
                        rules=ROOT / "docs" / "RULES.md", api_doc=ROOT / "docs" / "API.md")


def episode(bundle, seed, variant, calls_path):
    state = engine.reset(seed, engine.make_config(variant=variant))
    cfg = state.config
    prof = C.profile(cfg.profile)
    info = dict(mode=cfg.mode, variant=cfg.variant, profile=cfg.profile, width=prof.width, height=prof.height,
                action_set=cfg.action_set, tick_budget=cfg.tick_budget, call_cap=cfg.call_cap, rules_version=cfg.rules_version)
    obs = enrich_observation(engine.observe(state), None)
    crashes = 0
    t0 = time.time()
    with PolicySandbox(bundle.root) as sb, open(calls_path, "w") as f:
        sb.request("reset", dict(info=info))
        while state.outcome == "running":
            rep = sb.request("act", dict(obs=obs))
            action = rep.frame["result"]
            if rep.frame["error"]:
                crashes += 1
            state, full = engine.step(state, action)
            pub = public_reply(full)
            obs = enrich_observation(engine.observe(state), pub)
            rig = state.rig
            f.write(json.dumps(dict(i=state.calls, tick=state.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull,
                                    credits=rig.credits, cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=state.outcome,
                                    valid=action is not None, action=action, error=pub.get("error"), ok=pub.get("ok"),
                                    runner_error=rep.frame["error"], raw="", notes="", meta={})) + "\n")
        term, cpu = sb.termination, sb.cpu_ns
    return dict(outcome=state.outcome, haul=engine.haul(state), ticks=state.tick, calls=state.calls,
                runner_errors=crashes, termination=term, cpu_s=round(cpu / 1e9, 1), wall_s=round(time.time() - t0, 1))


def main():
    sub, outdir, label, spec, variant = sys.argv[1:6]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ctl_") as tmp:
        bundle = deploy(sub, Path(tmp))
        for seed in seeds_of(spec):
            vent = draw(stream(seed, "province"), 0, 999) < C.PROVINCE_VENT_PERMILLE
            tag = f"controller_{label}_default_{seed}_{variant}"
            res = episode(bundle, seed, variant, out / f"{tag}.calls.jsonl")
            res.update(tag=tag, backend="controller", model=label, seed=seed, variant=variant,
                       province="vent" if vent else "dense", exploratory=True)
            with open(out / "summary.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
