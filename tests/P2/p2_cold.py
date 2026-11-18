"""P_B cold planning on dev seeds and its replayable E-011 evidence (a P2 measurement script).

    python tests/P2/p2_cold.py RUN_DIR [--seeds 0-7] [--budget 600] [--workers 6] [--evidence-only]

Phase 1 runs `planners.b.plan.plan(seed, config, budget)` for every (seed, variant) at the §6.4
standard schedule, search seed 0, no incumbent, in at most `--workers` processes. Checkpoints go to
RUN_DIR/checkpoints/pb/<job_id>.bin (§7.1). Phase 2 registers one planner job per run plus its
planner_replay companion in the other variant (E-010/E-011), plays both action lists through the real
server (S1) with V1's committed-batch harness, seals the run, validates every log with tools/replay.py,
and writes E-011 planner_run rows (validated against C0's schema) and a summary with X1's UB_market.
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("fog", "full")


def job_id(seed: int, variant: str) -> str:
    return f"pb-cold-dev{seed:03d}-{variant}"


def plan_one(args):
    seed, variant, budget, run_dir = args
    from deephaul.core import engine as E
    from deephaul.planners.b.plan import plan
    out = Path(run_dir) / "planner_b"
    out.mkdir(parents=True, exist_ok=True)
    ck = Path(run_dir) / "checkpoints" / "pb" / f"{job_id(seed, variant)}.bin"
    wall = time.time()
    r = plan(seed, E.make_config("haul", variant), budget, checkpoint_out=ck)
    r["wall_s"] = time.time() - wall
    (out / f"{job_id(seed, variant)}.json").write_text(json.dumps(r))
    return seed, variant, r["arrived"], r["haul"], round(r["cpu_s"], 1)


def evidence(run_dir: Path, seeds, budget, *, evidence_dir: str = "evidence_run"):
    sys.path.insert(0, str(ROOT / "tests" / "integration"))
    from v1_batch import Batch, job
    from deephaul.core import constants as C
    from deephaul.core import engine as E
    from deephaul.planners.b import evidence as EV
    from deephaul.schemas.validate import validate
    from deephaul.tools.replay import validate as replay_validate
    from deephaul.tools.upper_bound import bound_inputs, market_bound

    results = {(s, v): json.loads((run_dir / "planner_b" / f"{job_id(s, v)}.json").read_text())
               for s in seeds for v in VARIANTS}
    rows, plays = [], []
    for (seed, variant), r in results.items():
        agent = dict(kind="planner", name="P_B", phase="cold", objective="haul", budget_s=budget, search_seed=0,
                     code_sha256=r["code_hash"])
        primary = job(job_id(seed, variant), seed=seed, config=E.make_config("haul", variant), agent=agent,
                      purpose="planner")
        other = "full" if variant == "fog" else "fog"
        replay = job(job_id(seed, variant) + "-replay", seed=seed, config=E.make_config("haul", other), agent=agent,
                     purpose="planner_replay", replay_of=primary["job_id"])
        for row in (primary, replay):
            validate("job_row", row)
            rows.append(row)
            plays.append((row, r["actions"]))
    batch = Batch(run_dir / evidence_dir, rows)
    finals = {}
    with batch.server() as rpc:
        for row, actions in plays:
            start = batch.start(rpc, row)
            eid = start["episode_id"]
            for i, action in enumerate(actions, 1):
                rpc("play.act", dict(episode_id=eid, i=i, action=action))
            finals[row["job_id"]] = rpc("episode.finalize", dict(episode_id=eid))
    anchors = batch.seal()
    manifest = json.loads((batch.root / "manifest.json").read_text())
    episodes = {e["job_id"]: e for e in manifest["episodes"]}
    reports = {}
    for jid, e in episodes.items():
        reports[jid] = replay_validate(batch.root / e["log"], batch.seeds, batch.root, **anchors)
    planner_runs, summary = [], []
    for (seed, variant), r in results.items():
        jid = job_id(seed, variant)
        other = "full" if variant == "fog" else "fog"
        reps = {}
        for v, j in ((variant, jid), (other, jid + "-replay")):
            e = episodes[j]
            first = json.loads((batch.root / e["log"]).read_text().splitlines()[0])
            reps[v] = {"job_id": j, "log": e["log"], "final_hash": e["final_hash"],
                       "initial_state_hash": first["initial_state_hash"],
                       "config_hash": EV.config_hash(E.make_config("haul", v))}
        # the evidence must support every number reported from it
        assert {reports[reps[v]["job_id"]]["status"] for v in reps} == {"valid_final"}, jid
        assert {finals[reps[v]["job_id"]]["haul"] for v in reps} == {r["haul"]}, jid
        assert reps[variant]["initial_state_hash"] == r["initial_state_hash"], jid
        assert reps[variant]["config_hash"] == r["config_hash"], jid
        assert r["code_hash"] == EV.code_hash(), jid                 # results come from the current sources
        assert all(row["agent"]["code_sha256"] == r["code_hash"] for row in rows if row["job_id"].startswith(jid))
        row = EV.planner_run(r, phase="cold", budget_s=budget, job_id=jid, log=reps[variant]["log"],
                             log_final_hash=reps[variant]["final_hash"], replays=reps, cpu_s_total=r["cpu_s"],
                             work_units_this_run=r["work_units"])
        validate("planner_run", row)
        planner_runs.append(row)
        inputs = bound_inputs(E.reset(seed, E.make_config("haul", "fog")), fresh_reset=True)
        ub = market_bound(C.DEFAULT, inputs["ore_counts"], inputs["prices"], start=inputs["start"])
        summary.append(dict(seed=seed, variant=variant, arrived=r["arrived"], haul=r["haul"],
                            arrival_tick=r["arrival_tick"], calls=r["calls"], cpu_s=r["cpu_s"],
                            work_units=r["work_units"], ub_market=ub, ratio=r["haul"] / ub if ub else None,
                            replay={v: reports[reps[v]["job_id"]]["status"] for v in reps},
                            replay_haul={v: finals[reps[v]["job_id"]]["haul"] for v in reps}))
    (run_dir / "planner_runs.json").write_text(json.dumps(planner_runs, indent=1))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--budget", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--evidence-only", action="store_true")
    ap.add_argument("--evidence-dir", default="evidence_run")
    args = ap.parse_args(argv)
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not args.evidence_only:
        jobs = [(s, v, args.budget, str(args.run_dir)) for s in seeds for v in VARIANTS]
        with ProcessPoolExecutor(max_workers=min(6, args.workers)) as pool:
            for done in pool.map(plan_one, jobs):
                print("planned", *done, flush=True)
    summary = evidence(args.run_dir, seeds, args.budget, evidence_dir=args.evidence_dir)
    for row in summary:
        print(json.dumps(row), flush=True)
    by = {v: [r for r in summary if r["variant"] == v] for v in VARIANTS}
    for v, rs in by.items():
        hauls = [r["haul"] for r in rs]
        print(v, "arrived", sum(r["arrived"] for r in rs), "/", len(rs), "haul median", statistics.median(hauls),
              "min", min(hauls), "max", max(hauls), "mean ratio",
              round(statistics.mean(r["ratio"] for r in rs if r["ratio"] is not None), 3), flush=True)


if __name__ == "__main__":
    main()
