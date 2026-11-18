"""T43 offline dev measurement. Run with python -m tests.P1.dev_cold RUN_DIRECTORY."""
import argparse
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import file_digest
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys

from deephaul.core import engine
from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash
from deephaul.planners.a import evidence, plan as planner
from deephaul.schemas.validate import validate as schema

# V1's integration test support uses its own directory for sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integration"))
try:
    from v1_batch import Batch, digest, job
    import v1_batch
    from test_replay_evidence import checked
finally:
    sys.path.pop(0)


def run_search(task):
    directory, seed, variant, budget = task
    name = f"pa-{seed:03d}-{variant}"
    path = directory / "checkpoints" / "pa" / (name + ".bin")
    result = planner.plan(seed, engine.make_config(variant=variant), budget, checkpoint_out=path)
    schema("plan_result", result)
    assert digest(path.read_bytes()) == result["checkpoint_id"]
    (directory / "result.json").write_bytes(canon(result))
    print(name, result["arrived"], result["haul"], round(result["cpu_s"], 3), result["work_units"], flush=True)
    return result


def register_pair(directory, seed, variant, budget, *, fixture=None):
    cfg = engine.make_config(variant=variant)
    if fixture:
        from deephaul.testing.fixtures import tiny_world_cases
        state = dict(tiny_world_cases())[fixture]
        cfg = replace(state.config, variant=variant)
        source = v1_batch.SeedStore(backend=engine)
        opening = source.fixture("fixture:" + fixture, config=cfg)
    else:
        opening = engine.reset(seed, cfg)
    code = planner._identity(opening)["code_hash"]
    primary = (f"pa-{seed:03d}" if fixture is None else f"pa-{fixture}") + "-" + variant
    agent = dict(kind="planner", name="P_A", phase="cold", objective=cfg.mode,
                 budget_s=budget, search_seed=0, code_sha256=code)
    jobs = []
    for v in (variant, "full" if variant == "fog" else "fog"):
        companion = v != variant
        config = replace(cfg, variant=v)
        kw = (dict(ref="fixture:" + fixture, commitment=source.commitment("fixture:"+fixture, config=config))
              if fixture else {})
        jobs.append(job(primary + ("-replay" if companion else ""), config=config, seed=seed, agent=agent,
                        purpose="planner_replay" if companion else "tiny" if fixture else "planner",
                        replay_of=primary if companion else None, **kw))
    return Batch(directory, jobs)


def dual_replay(batch, result):
    schema("plan_result", result)
    rows = batch.rows
    with batch.server(shim=False) as rpc:
        for row in rows:
            start = batch.start(rpc, row)
            eid = start["episode_id"]
            calls = start["observation"]["status"]["calls_used"]
            for i, action in enumerate(result["actions"], calls+1):
                step = rpc("play.act", dict(episode_id=eid, i=i, action=action))
                assert step["reply"]["ok"]
            rpc("episode.finalize", dict(episode_id=eid))
    batch.seal()
    replays, outcomes = {}, {}
    for row, path in zip(rows, batch.paths, strict=True):
        report = checked(batch, path)
        assert report["status"] == "valid_final"
        records = (batch.root/path).read_bytes().splitlines()
        header, final = json.loads(records[0]), json.loads(records[-1])
        variant = row["config"]["variant"]
        assert (final["outcome"], final["calls"]) == (result["outcome"], result["calls"])
        if result["arrived"]:
            assert final["tick"] == result["arrival_tick"]
        replays[variant] = dict(job_id=row["job_id"], log=path, final_hash=final["hash"],
                                initial_state_hash=header["initial_state_hash"],
                                config_hash=digest(canon(header["config"])))
        outcomes[variant] = (final["outcome"] == "arrived", final["haul"])
    first = rows[0]
    run = evidence.planner_run(result, job_id=first["job_id"], phase=first["agent"]["phase"],
                               budget_s=first["agent"]["budget_s"], variant=first["config"]["variant"],
                               replays=replays, replay_results=outcomes, registrations={r["job_id"]:r for r in rows})
    schema("planner_run", run)
    (batch.root / "planner_run.json").write_bytes(canon(run))
    (batch.root / "anchors.json").write_bytes(canon(batch.anchors))
    return run


def compare_exact(directory, paths):
    from deephaul.testing.fixtures import tiny_world_cases
    cases = dict(tiny_world_cases())
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        schema("exact_report", report)
        assert digest(raw) == path.stem and report["status"] == "OPTIMAL"
        with path.with_name(report["labels_sha"] + ".json").open("rb") as proof:
            assert file_digest(proof, "sha256").hexdigest() == report["labels_sha"]
        name = report["fixture"]
        state = cases[name]
        assert state_hash(state) == report["initial_state_hash"]
        batch = register_pair(directory/name, None, state.config.variant, 30, fixture=name)
        result = planner.plan_state(state, 30)
        run = dual_replay(batch, result)
        assert run["result"]["config_hash"] == report["config_hash"]
        assert run["result"]["arrived"] and run["result"]["haul"] == report["optimum"]
        (batch.root / "exact_digest.json").write_bytes(canon(path.stem))
        print(name, report["optimum"], result["haul"], "two valid_final logs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exact-report", action="append", type=Path,
                        help="Measure matching certified openings from content-addressed X1 reports.")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    v1_batch.ENGINE = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    timestamp = subprocess.check_output(["git", "show", "-s", "--format=%ct", "HEAD"], text=True)
    v1_batch.UTC = datetime.fromtimestamp(int(timestamp), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.exact_report:
        compare_exact(directory, args.exact_report)
        return
    tasks, batches = [], []
    for seed in range(8):
        for variant in ("fog", "full"):
            root = directory / f"pa-{seed:03d}-{variant}"
            batch = register_pair(root, seed, variant, evidence.COLD_BUDGETS[0])
            (root / "checkpoints" / "pa").mkdir(parents=True)
            batches.append(batch)
            tasks.append((root, seed, variant, evidence.COLD_BUDGETS[0]))
    with get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        results = pool.map(run_search, tasks, chunksize=1)
    for batch, result in zip(batches, results, strict=True):
        assert result["arrived"] and result["haul"] >= 1
        run = dual_replay(batch, result)
        print(run["job_id"], "two valid_final logs", flush=True)


if __name__ == "__main__":
    main()
