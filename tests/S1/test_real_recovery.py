"""An offline H1 client recovers its original grants against E1 and the server log."""
from dataclasses import asdict
from datetime import UTC, datetime
import json
import multiprocessing
import os
from pathlib import Path

import pytest

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import state_hash
from deephaul.core.types import SyntheticProvenance
from deephaul.harness import run as orchestrator
from deephaul.harness.budget import InvocationJournal, interrupted
from deephaul.harness.cli_adapters import AttemptResult
from deephaul.harness.prompts import TEMPLATES, build_prompt
from deephaul.harness.step_loop import StepLoop
from deephaul.schemas.validate import validate
from deephaul.server import logwriter
from deephaul.server.rpc import RpcError, make_dispatch
from deephaul.server.seeds import SeedStore
from deephaul.testing import stub_probes
from deephaul.testing.fixtures import corpus, tiny_world
from deephaul.testing.stub_seeds import make_store
from tests.S1.conftest import params, request, sha, vector


def test_spent_grants_after_probe_and_terminal_crashes(tmp_path):
    root = tmp_path / "recovery"
    ref = "fixture:probe-recovery"
    config = engine.make_config(profile="tiny-stub", tick_budget=48, call_cap=24)
    opening = engine.initial_state(tiny_world("stub"), config)
    template = (TEMPLATES / "step.txt").read_bytes()
    rules = Path("docs/RULES.md").read_bytes()
    actions = (TEMPLATES / "actions.txt").read_bytes()
    system, _ = build_prompt(template, rules, actions, "", [], {}, opening.config)
    vectors = vector("reference_vectors")
    original = vectors["files"][vectors["b_head"]["path"]]["rows"][0]
    agent = dict(original["agent"], prompt_template_sha=sha(template), actions_sha=sha(actions),
                 rules_sha=sha(rules), system_sha=sha(system))
    row = dict(original, phase=0, purpose="preflight", job_id="probe-recovery",
               agent=agent, agent_tag="sha256:" + sha(canon(agent)), seed_ref=ref,
               seed_commitment=state_hash(opening), config=asdict(opening.config))
    head = dict(schema="deephaul.job_registry/0.2", phase=0, run_id=root.name, parent_sha=None,
                prereg_sha=None, rows=[row])
    commitments = {}
    orchestrator.register(root, head, signed_parent=None, signed_study=None, membership={},
                          commit=commitments.__setitem__)

    def scripted(system, user):
        if b"\n\nPROBE\n" in user:
            raw = '{"p_hazard":0.2,"hold_value":"bad"}'
        else:
            obs = json.loads(user.split(b"\n\nOBSERVATION\n")[1].split(b"\n\nREQUEST\n")[0])
            i = obs["status"]["calls_used"] + 1
            action = {"type": "move_to", "x": opening.rig.x, "y": i % 3}
            if i == 21:
                action = {"type": "end_run"}
            raw = canon(dict(action=action, notes=f"turn {i}")).decode()
        return AttemptResult("ok", raw, agent["model"], sha(raw.encode()), 0, 10, None, 100, None,
                             {"source": "scripted"}, delivered_system=system, delivered_user=user)

    def connect(invoke=scripted):
        seeds = make_store(physical={}, fixtures={(ref, config): opening})
        dispatch = make_dispatch(backend=engine, seeds=seeds, run_dir=root, role="harness", registry=head)

        def rpc(method, payload):
            frame = dispatch(request(method, payload))
            if "error" in frame:
                raise RpcError(frame["error"]["code"])
            return frame["result"]

        return StepLoop(rpc=rpc, probes=stub_probes, forecasts=stub_probes.forecasts, invoke=invoke,
                        journal=InvocationJournal(root), now=lambda: datetime(2026, 11, 18, tzinfo=UTC),
                        job_id=row["job_id"], seed_ref=ref, vendor=agent["cli"], account="test",
                        model=agent["model"], effort=agent["effort"], config=opening.config,
                        template=template, rules=rules, actions=actions, preflight=True)

    loop = connect()
    eid = loop.start(row)
    episode = dict(episode_id=eid)
    log = root / (eid + ".jsonl")
    history = []
    for _ in range(20):
        result = loop.advance(eid)
        assert result["status"] == "step"
        reply = result["result"]["reply"]
        assert reply["kind"] == "preview"
        history.append(reply)

    def crash_after_append(kind):
        append = logwriter.append

        def crash(file, fields, prev):
            record = append(file, fields, prev)
            if record["rec"] == kind:
                os._exit(75)
            return record

        logwriter.append = crash
        connect().advance(eid)

    def no_launch(*args):
        pytest.fail("retry consumed a second grant")

    for kind in ("probe", "step"):
        child = multiprocessing.get_context("fork").Process(target=crash_after_append, args=(kind,))
        child.start()
        try:
            child.join(20)
            assert child.exitcode == 75
        finally:
            if child.is_alive():
                child.kill()
                child.join()
        durable = log.read_bytes()
        with log.open("ab") as file:
            file.write(b'{"rec":"')
        recovered = connect(no_launch)
        assert recovered.start(row) == eid
        cursor = recovered.call("episode.resume", run_id=root.name, **episode)
        assert cursor["last_probe_i"] == 20
        assert cursor["notes"] == f"turn {cursor['calls']}"
        if kind == "probe":
            assert cursor["calls"] == 20 and cursor["history"] == history[-12:] and not cursor["done"]
        else:
            assert cursor["calls"] == 21 and cursor["done"]
            assert cursor["history"][:-1] == history[-11:]
        result = recovered.advance(eid)
        assert result["status"] == kind and log.read_bytes() == durable
        if kind == "step":
            assert result["result"]["observation"] == cursor["observation"]

    final = recovered.advance(eid)["result"]
    assert recovered.call("episode.finalize", **episode) == final
    records = [strict_loads(line) for line in log.read_bytes().splitlines()]
    assert [r["rec"] for r in records] == ["header", *["step"] * 20, "probe", "step", "final"]
    for record in records:
        validate("log", record)
    probe = records[-3]
    assert probe["truth"] == engine.probe_truth(opening, probe["seq"])  # All 20 actions were previews.
    assert probe["answers"] == strict_loads('{"fuel_to_surface":null,"hold_value":null,"p_hazard":0.2}')
    assert probe["hash"] == sha(request_canon({k: v for k, v in probe.items() if k != "hash"}))
    ledger = InvocationJournal(root)
    attempts = [a for rec in records for a in rec.get("attempts", [])]
    assert attempts == [ledger.finishes[i]["attempt"] for i in range(1, 23)]
    assert final["final_hash"] == records[-1]["hash"]

    # A separate, interrupted offline control remains ledger-only at the barrier.
    grant = ledger.reserve(now=loop.now(), purpose="smoke", vendor=agent["cli"], account="test")
    ledger.recover_controls()
    assert ledger.finishes[grant["invocation_id"]] == interrupted(grant)
    meta = {k: records[0][k] for k in ("engine_git", "numpy", "python", "started_utc")}
    meta.update(ended_utc=meta["started_utc"], rules_version=opening.config.rules_version,
                reference_set_hash=None, seed_set_hash=sha(canon([row["seed_commitment"]])))
    digest = commitments["registry"]["registry_sha"]
    orchestrator.seal(root, meta, ledger=InvocationJournal(root), signed_registry=digest,
                      signed_authority=digest, log_paths=[log.name], commit=commitments.__setitem__)
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["ledger_sha"] == sha(ledger.path.read_bytes())
    assert manifest["invocations"] == dict(stage_b_reserved=0, shared_reserved=0, preflight_reserved=23)
    assert manifest["episodes"][0]["final_hash"] == final["final_hash"]


def test_real_rpc_errors_and_abort(tmp_path):
    ref = vector("reference_vectors")
    head = ref["files"][ref["prestudy"]["path"]]
    row = next(r for r in head["rows"] if r["job_id"] == "random-dev")
    seeds = SeedStore(backend=engine)

    def server(role="harness"):
        return make_dispatch(backend=engine, seeds=seeds, run_dir=tmp_path, registry=head, role=role)

    dispatch = server()
    for case in corpus("rpc"):
        if not case["expected"]["valid"]:
            assert dispatch(case["input"])["error"]["code"] == case["expected"]["code"]
    for role in ("dev", "public"):
        restricted = server(role)
        assert restricted(request("harness.probe_truth", {}))["error"]["code"] == -32001
        start = dict(params(head, row), seed_ref="heldout:H000")
        assert restricted(request("episode.start", start))["error"]["code"] == (-32001 if role == "public" else -32602)
    start_params = params(head, row)
    start = dispatch(request("episode.start", start_params))
    eid = start["result"]["episode_id"]
    episode = dict(episode_id=eid)
    assert dispatch(request("episode.start", start_params)) == start
    assert dispatch(request("episode.finalize", episode))["error"]["code"] == -32003
    assert dispatch(request("harness.reveal_truth", dict(episode, what=["map"])))["error"]["code"] == -32001
    action = dict(episode, i=1, action=["invalid"])
    template = next(r["input"] for r in corpus("log") if r["expected"]["valid"] and r["input"]["rec"] == "step")
    provenance = {k: template[k] for k in SyntheticProvenance.__required_keys__}
    provenance.update(valid=False, raw=request_canon({"action": action["action"]}).decode())
    assert dispatch(request("harness.act", dict(action, provenance=provenance)))["error"]["code"] == -32602
    accepted = dispatch(request("play.act", action))
    assert accepted["result"]["reply"]["error"] == "bad_action"
    assert dispatch(request("play.act", dict(action, i=3)))["error"]["code"] == -32602
    abort = request("harness.abort", dict(episode, reason="aborted", detail="offline stop", attempts=[]))
    assert dispatch(abort)["result"] == {"ok": True}
    dispatch = server()
    saved = (tmp_path / (eid + ".jsonl")).read_bytes()
    for method, p in [("episode.resume", dict(episode, run_id=head["run_id"])), ("episode.finalize", episode),
                      ("play.act", dict(action, i=2)), ("harness.probe_truth", dict(episode, seq="D"))]:
        assert dispatch(request(method, p))["error"]["code"] == -32004
    assert dispatch(request("play.act", action)) == accepted
    assert dispatch(request("play.act", dict(action, action=None)))["error"]["code"] == -32602
    assert dispatch(abort)["result"] == {"ok": True}
    assert saved == (tmp_path / (eid + ".jsonl")).read_bytes()
    terminal = json.loads(saved.splitlines()[-1])
    validate("log_attempt_final", terminal)
    assert terminal["calls"] == 1 and terminal["state_hash"] == json.loads(saved.splitlines()[1])["state_hash"]
