"""Production stdio, real transitions and H1's manifest barrier on physical seeds."""
from contextlib import contextmanager
from dataclasses import asdict
import itertools
import json
from pathlib import Path
from select import select
import subprocess
import sys

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon
from deephaul.core.hashing import obs_hash, state_hash, state_record
from deephaul.core.rng import seed_commitment
from deephaul.core.wire import enrich_observation, public_reply, state_delta
from deephaul.harness import run as orchestrator
from deephaul.harness.budget import InvocationJournal
from deephaul.schemas.validate import validate
from tests.S1.conftest import params, request, sha


@contextmanager
def stdio(root, registry_sha):
    argv = [sys.executable, "-m", "deephaul.server.main", "--role", "harness", "--run-id", root.name,
            "--run-dir", str(root), "--registry-sha", registry_sha]
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as server:
        ids = itertools.count(1)

        def rpc(method, p):
            ident = next(ids)
            server.stdin.write(canon(request(method, p, ident)) + b"\n")
            server.stdin.flush()
            assert select([server.stdout], [], [], 20)[0], f"no response to {method}"
            frame = json.loads(server.stdout.readline())
            assert frame["id"] == ident and "result" in frame, frame
            validate("rpc_" + method.replace(".", "_") + "_result", frame)
            return frame["result"]

        try:
            yield rpc
            server.stdin.close()
            assert server.wait(timeout=10) == 0
            assert server.stdout.read() == b""
        finally:
            if server.poll() is None:
                server.kill()


def play_episode(rpc, root, head, row, seed):
    config = engine.make_config(**row["config"])
    state = engine.reset(seed, config)
    start = rpc("episode.start", params(head, row))
    episode = {"episode_id": start["episode_id"]}
    observation = start["observation"]
    assert observation == engine.observe(state)
    opening_hash = state_hash(state)
    assert rpc("harness.state_hash", episode)["hash"] == opening_hash
    actions = [{"type": "buy", "item": "scanner"}, {"type": "moves", "seq": "DD"},
               {"type": "scan"}, {"type": "return_to_base"},
               {"type": "return_to_base", "confirm": True}, {"type": "end_run"}]
    expected_steps = []
    for i, action in enumerate(actions, 1):
        if action.get("confirm"):
            action = dict(action, plan_id=observation["last_receipt"]["plan_id"])
        p = dict(episode, i=i, action=action)
        delivered = rpc("play.act", p)
        before = state
        state, full = engine.step(before, action)
        public = public_reply(full)
        observation = enrich_observation(engine.observe(state), public)
        assert delivered == dict(reply=public, observation=observation, done=state.outcome != "running",
                                 outcome=state.outcome)
        expected_steps.append(dict(i=i, raw=request_canon({"action": action}).decode(), parsed=action,
                                   valid=True, tick_before=before.tick, state_hash=state_hash(state),
                                   reply_full=full, reply_public=public, observation=observation,
                                   obs_hash=obs_hash(observation), delta=state_delta(before, state),
                                   request_sha=sha(request_canon(["play.act", p]))))
    assert state.outcome == "abandoned"
    summary = rpc("episode.finalize", episode)
    assert (summary["haul"], summary["ticks"], summary["calls"]) == (engine.haul(state), state.tick, len(actions))
    data = (root / summary["log"]).read_bytes()
    assert data.endswith(b"\n")
    records = [json.loads(line) for line in data.splitlines()]
    assert [r["rec"] for r in records] == ["header", *["step"] * len(actions), "final"]
    previous = "0" * 64
    for rec in records:
        validate("deephaul.log/0.2", rec)
        assert rec["prev"] == previous
        previous = sha(canon({k: v for k, v in rec.items() if k != "hash"}))
        assert rec["hash"] == previous
    header = records[0]
    assert all(header[k] == row[k] for k in ("job_id", "seed_ref", "seed_commitment", "agent", "config"))
    assert header["initial_state_hash"] == opening_hash and header["initial_observation"] == start["observation"]
    for record, expected in zip(records[1:-1], expected_steps, strict=True):
        assert {k: record[k] for k in expected} == expected
    final = records[-1]
    assert (final["outcome"], final["tick"], final["calls"], final["max_depth"], final["haul"]) == (
        state.outcome, state.tick, state.calls, state.max_depth, engine.haul(state))
    assert final["final_state_hash"] == state_hash(state) and final["ledger"] == state_record(state.ledger)
    assert previous == summary["final_hash"]
    return header, summary


def test_real_stdio_episodes_and_sealed_manifest(tmp_path):
    root = tmp_path / "stdio"
    agent = dict(kind="controller", name="stdio-script", policy_sha256=sha(Path(__file__).read_bytes()),
                 author={"vendor": "offline", "model": "test"})
    rows = []
    for seed in range(10):
        for variant in ("fog", "full"):
            config = engine.make_config(variant=variant, obs_format="ascii_json" if seed % 2 else "json")
            rows.append(dict(job_id=f"script-{seed:03d}-{variant}", phase=0, purpose="policy", agent=agent,
                             agent_tag="sha256:" + sha(canon(agent)), seed_ref=f"dev:{seed:03d}",
                             seed_commitment=seed_commitment(seed), config=asdict(config), rollout=None,
                             grant={"kind": "ordinary"}, replay_of=None, launcher_key=None, canary_run_id=None))
    head = dict(schema="deephaul.job_registry/0.2", run_id=root.name, phase=0, rows=rows,
                parent_sha=None, prereg_sha=None)
    commitments = {}
    registry = orchestrator.register(root, head, signed_parent=None, signed_study=None,
                                     membership={}, commit=commitments.__setitem__)
    digest = commitments["registry"]["registry_sha"]
    assert digest == registry["sha256"]
    expected_tips, paths, membership = {}, [], []
    with stdio(root, digest) as rpc:
        assert rpc("session.hello", {})["rules"] == "dh-0.2.1"
        for row in rows:
            seed = int(row["seed_ref"][4:])
            header, final = play_episode(rpc, root, head, row, seed)
            expected_tips[(row["job_id"], header["episode_id"])] = final["final_hash"]
            paths.append(final["log"])
            if row["config"]["variant"] == "fog":
                membership.append([row["seed_ref"], seed, row["seed_commitment"], header["world_attempt"]])
    metadata = {key: header[key] for key in ("engine_git", "numpy", "python", "started_utc")}
    metadata.update(rules_version=header["config"]["rules_version"], ended_utc=header["started_utc"],
                    reference_set_hash=None, seed_set_hash=sha(canon(membership)))
    orchestrator.seal(root, metadata, ledger=InvocationJournal(root), signed_registry=digest,
                      signed_authority=digest, log_paths=paths, commit=commitments.__setitem__)
    sealed = (root / "manifest.json").read_bytes()
    assert sha(sealed) == commitments["manifest"]["manifest_sha"]
    manifest = json.loads(sealed)
    validate("run_manifest", manifest)
    assert len(manifest["episodes"]) == len(set(paths)) == 20
    assert {(ep["job_id"], ep["episode_id"]): ep["final_hash"] for ep in manifest["episodes"]} == expected_tips
