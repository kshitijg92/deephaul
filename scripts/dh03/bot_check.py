"""Scripted bot (expert, acceptance config) under dh-0.2.1 and dh-0.3, through the step runner's text path.

usage: bot_check.py OUTDIR SEED [SEED ...]

Runs pilot/run_pilot.py expert acceptance SEED fog OUTDIR/{v021,v03} [--rules dh-0.3] one game at a
time (no LLM). Then:
  - dh-0.2.1: every call row must equal the logged R1exp row (runs_build/pilot/R1exp) in action,
    tick, pos, fuel, hull, credits, cargo, tiers, outcome, error, ok, sys_bytes and user_bytes;
  - dh-0.3: counts refused actions (ok false, by error), recall uses and purchases, and the outcome.
Set TMPDIR to keep the runner's temporary dh_api build out of /tmp.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
OUT = Path(sys.argv[1])
SEEDS = [int(s) for s in sys.argv[2:]]
import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
R1EXP = RUNS_DIR / "R1exp"
KEYS = ("action", "tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome", "error", "ok",
        "sys_bytes", "user_bytes")


def run(seed, version):
    out = OUT / ("v03" if version else "v021")
    tag = f"expert_acceptance_default_{seed}_fog" + ("_dh03" if version else "")
    path = out / f"{tag}.calls.jsonl"
    if not path.exists():
        cmd = [PY, str(ROOT / "pilot/run_pilot.py"), "expert", "acceptance", str(seed), "fog", str(out)]
        subprocess.run(cmd + (["--rules", version] if version else []), check=True, capture_output=True)
    return [json.loads(line) for line in open(path)]


def tally(rows):
    act = lambda r, t, i: r["action"] and r["action"].get("type") == t and r["action"].get("item") == i  # noqa: E731
    refused = {}
    for r in rows:
        if not r["ok"]:
            refused[r["error"]] = refused.get(r["error"], 0) + 1
    last = rows[-1]
    return dict(calls=len(rows), outcome=last["outcome"], haul=last["credits"] if last["outcome"] == "arrived" else 0,
                recall_uses=sum(1 for r in rows if act(r, "use", "recall") and r["ok"]),
                recall_buys=sum(1 for r in rows if act(r, "buy", "recall") and r["ok"]), refused=refused)


def main():
    report = []
    for seed in SEEDS:
        logged = [json.loads(line) for line in open(R1EXP / f"expert_acceptance_default_{seed}_fog.calls.jsonl")]
        old = run(seed, None)
        diff = sum(1 for a, b in zip(old, logged) if any(a.get(k) != b.get(k) for k in KEYS)) + abs(len(old) - len(logged))
        new = run(seed, "dh-0.3")
        row = dict(seed=seed, v021_rows=len(old), v021_rows_differing_from_R1exp=diff, v021=tally(old), v03=tally(new))
        report.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "bot_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
