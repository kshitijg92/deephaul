"""Regressions for S1's five rows in the wave-1 cross-module contract audit."""
from dataclasses import asdict
from decimal import Decimal
import json

import pytest

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon
from deephaul.core.hashing import state_hash
from deephaul.core.rng import seed_commitment
from deephaul.core.types import SchemaError
from deephaul.harness.run import register
from deephaul.server import logwriter
from deephaul.server.seeds import read_registry, registered_jobs
from deephaul.testing.fixtures import corpus
from tests.S1.conftest import Run, params, sha, vector
from test_transport import invoke


def test_w1_01_ordinary_server_uses_real_engine(tmp_path):
    frame = next(c["input"] for c in corpus("rpc") if c["id"] == "episode.start-valid")
    start = frame["params"]
    expected = engine.reset(0, engine.make_config(**start["config"]))
    assert start["seed_ref"] == "dev:000"
    response, = invoke(["--role", "dev", "--run-dir", str(tmp_path), "--run-id", start["run_id"]], [canon(frame)])
    result = response["result"]
    header = json.loads((tmp_path / (result["episode_id"] + ".jsonl")).read_bytes())
    assert header["initial_state_hash"] == state_hash(expected)
    assert result["observation"] == header["initial_observation"] == engine.observe(expected)


def test_w1_03_signed_batches_follow_phase_5_4_5(run):
    root = run.path / "revised"
    parent = None
    study = "a" * 64
    commitments = {}
    for job, phase in (("first", 5), ("revision", 4), ("second", 5)):
        row = dict(run.row, job_id=job, phase=phase, purpose="preflight")
        batch = dict(run.head, run_id=root.name, phase=phase, parent_sha=parent, prereg_sha=study, rows=[row])
        register(root, batch, signed_parent=parent, signed_study=study, membership={}, commit=commitments.__setitem__)
        parent = commitments["registry"]["registry_sha"]
    head = read_registry(root, parent)
    jobs = registered_jobs(head, root)
    assert [(job, row["phase"]) for job, row in jobs.items()] == [("first", 5), ("revision", 4), ("second", 5)]
    with pytest.raises(ValueError, match="authority changed"):
        registered_jobs(dict(head, prereg_sha="b" * 64), root)
    with pytest.raises(SchemaError):
        registered_jobs(dict(head, rows=[dict(head["rows"][0], phase=4)]), root)
    (root / "registries" / (head["parent_sha"] + ".json")).write_bytes(canon(batch))
    with pytest.raises(ValueError, match="committed head"):
        registered_jobs(head, root)


def step_job():
    ref = vector("reference_vectors")
    return next(row for row in ref["files"][ref["b_head"]["path"]]["rows"] if row["agent"]["kind"] == "llm_step")


@pytest.mark.parametrize("purpose,ref", [("preflight", "dev:000"), ("policy", "fixture:stub")])
def test_w1_04_null_canary_survives_registered_start_and_resume(tmp_path, purpose, ref):
    agent = dict(step_job()["agent"], canary_run_id=None)
    run = Run(tmp_path, agent=agent)
    run.row.update(purpose=purpose, seed_ref=ref)
    if purpose == "preflight":
        run.row.update(config=asdict(engine.make_config()), seed_commitment=seed_commitment(0), launcher_key="a" * 64)
    run.dispatch = run.server()
    start = run.start()
    assert run.rows()[0]["agent"] == agent
    run.dispatch = run.server()
    assert run.cursor()["result"]["calls"] == 0
    assert run.start() == start
    bad = dict(params(run.head, run.row), agent=dict(agent, canary_run_id="unregistered"))
    assert run.send("episode.start", **bad)["error"]["code"] == -32602


def test_w1_04_step_canaries_must_match_and_scored_binding_is_required(run):
    scored = step_job()
    head = dict(run.head, phase=scored["phase"], prereg_sha="a" * 64)
    assert registered_jobs(dict(head, rows=[scored]), run.path)[scored["job_id"]] == scored
    for agent_id, row_id, error, message in (
        (None, "canary", SchemaError, "/rows/0/agent/canary_run_id"),
        ("canary", None, SchemaError, "/rows/0/agent/canary_run_id"),
        ("canary", "other", ValueError, "registered canary mismatch"),
    ):
        agent = dict(scored["agent"], canary_run_id=agent_id)
        row = dict(run.row, agent=agent, agent_tag="sha256:" + sha(canon(agent)), canary_run_id=row_id,
                   launcher_key=scored["launcher_key"], purpose="preflight")
        with pytest.raises(error, match=message):
            registered_jobs(dict(run.head, rows=[row]), run.path)
    agent = dict(scored["agent"], canary_run_id=None)
    unbound = dict(scored, agent=agent, agent_tag="sha256:" + sha(canon(agent)), canary_run_id=None)
    for seed_ref in (scored["seed_ref"], "dev:000"):
        with pytest.raises((SchemaError, ValueError)):
            registered_jobs(dict(head, rows=[dict(unbound, seed_ref=seed_ref)]), run.path)
    with pytest.raises((SchemaError, ValueError)):
        registered_jobs(dict(head, rows=[dict(scored, launcher_key=None)]), run.path)
    del agent["canary_run_id"]
    with pytest.raises(SchemaError):
        registered_jobs(dict(run.head, rows=[dict(run.row, agent=agent, agent_tag="sha256:" + sha(canon(agent)))]),
                        run.path)


@pytest.mark.parametrize("ordinary", [1.0, -0.0, 1e-7])
def test_w1_09_ordinary_log_bytes_with_unbounded_int_and_mixed_numbers(tmp_path, ordinary):
    entry = next(c["input"] for c in corpus("log") if c["id"] == "step-1-valid")
    provenance = vector("recovery_vectors")["crashes"][-1]["link"]["provenance"]
    amount = b"1" + b"0" * 4999
    action = dict(type="buy", item="refuel", qty=10**4999)
    precise = Decimal("0.20000000000000001")
    quota = dict(five_hour=dict(used_pct=precise, reset_utc=None), seven_day=dict(used_pct=ordinary, reset_utc=None))
    fields = dict(entry, **provenance)
    fields.update(parsed=action, raw=request_canon({"action": action}).decode(), quota=quota)
    del fields["hash"], fields["prev"]
    with (tmp_path / "episode.jsonl").open("w+b") as out:
        tip = logwriter.append(out, fields, logwriter.GENESIS)["hash"]
        out.seek(0)
        line = out.readline()
        assert b'"used_pct":0.20000000000000001' in line and b'"used_pct":' + canon(ordinary) in line
        recovered, = logwriter.records(out)
    assert recovered["parsed"] == action and recovered["quota"]["five_hour"]["used_pct"] == precise
    # Build an independent §4.9 digest without passing the large integer through json.dumps.
    template = dict(fields, prev=logwriter.GENESIS, parsed=dict(action, qty=12345),
                    quota=dict(quota, five_hour=dict(used_pct=float(precise), reset_utc=None)))
    expected = canon(template).replace(b'"qty":12345', b'"qty":' + amount)
    assert recovered["hash"] == tip == sha(expected)


@pytest.mark.parametrize("purpose", ["qualification", "policy", "stage_b"])
def test_w1_12_qualification_shares_scored_tuple_across_signed_batches(run, purpose):
    scored = step_job()
    parent = dict(run.head, prereg_sha="a" * 64, phase=scored["phase"], rows=[dict(scored, purpose="qualification")])
    directory = run.path / "registries"
    directory.mkdir()
    digest = sha(canon(parent))
    (directory / (digest + ".json")).write_bytes(canon(parent))
    repeated = dict(scored, job_id="second", purpose=purpose)
    child = dict(parent, parent_sha=digest, rows=[repeated])
    with pytest.raises(ValueError, match="duplicate scored policy tuple"):
        registered_jobs(child, run.path)
    distinct = dict(repeated, seed_ref="heldout:H001", seed_commitment=seed_commitment(1))
    assert len(registered_jobs(dict(child, rows=[distinct]), run.path)) == 2
    assert len(registered_jobs(dict(child, rows=[dict(repeated, purpose="preflight")]), run.path)) == 2


def test_w1_12_distinct_reference_planner_jobs_remain_admissible(run):
    planner = dict(kind="planner", name="P_A", phase="cold", objective="haul", budget_s=1,
                   search_seed=0, code_sha256="c" * 64)
    row = dict(run.row, agent=planner, agent_tag="sha256:" + sha(canon(planner)), purpose="qualification")
    assert len(registered_jobs(dict(run.head, rows=[row, dict(row, job_id="test-job-2")]), run.path)) == 2
