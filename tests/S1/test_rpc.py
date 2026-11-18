from dataclasses import replace
from hashlib import sha256
import json

import pytest

from deephaul.core.canon import canon
from deephaul.core.rng import stream
from deephaul.schemas.validate import validate
from deephaul.server import rpc
from deephaul.server.seeds import SeedStore
from deephaul.testing import stub_engine as engine
from deephaul.testing.fixtures import corpus, materialize
from tests.S1.conftest import Run, params, request, sha, vector


@pytest.mark.parametrize("case", corpus("rpc"), ids=lambda c: c["id"])
def test_rpc_corpus(run, case):
    incoming, expected = case["input"], case["expected"]
    if expected["valid"]:
        validate("rpc_request", incoming)
        validate("rpc_" + incoming["method"].replace(".", "_") + "_result", expected["result"])
    else:
        assert run.dispatch(incoming)["error"]["code"] == expected["code"]


@pytest.mark.parametrize(("data", "code", "ident"), [
    (b'{', -32700, None), (b'\xff', -32700, None), (b'{"k":1,"k":2}', -32700, None),
    (b'{"id":NaN}', -32700, None), (br'{"k":"\ud800"}', -32700, None),
    (b'[]', -32600, None), (b'false', -32600, None), (b'{}', -32600, None),
    (b'{"jsonrpc":"2.0","method":"session.hello","params":{}}', -32600, None),
    (b'{"jsonrpc":"2.0","id":true,"method":"session.hello","params":{}}', -32600, None),
    (b'{"jsonrpc":"2.0","id":7,"method":"session.hello","params":[]}', -32600, 7),
    (b'{"jsonrpc":"2.0","id":1.0,"method":"none","params":{}}', -32601, 1),
])
def test_transport_errors(run, data, code, ident):
    frame = rpc.dispatch_bytes(run.dispatch, data)
    assert frame["error"]["code"] == code and frame["id"] == ident
    validate("rpc_error", frame)


@pytest.mark.parametrize("role", ["dev", "public"])
def test_roles_precede_params_and_lookup(run, role):
    dispatch = run.server(role)
    for method in ("episode.resume", "harness.act", "harness.probe_truth", "harness.log_probe",
                   "harness.reveal_truth", "harness.abort", "harness.state_hash"):
        assert dispatch(request(method, {}))["error"]["code"] == -32001
    p = params(run.head, run.row)
    assert dispatch(request("episode.start", dict(p, seed_ref="heldout:H000")))["error"]["code"] == (
        -32001 if role == "public" else -32602)
    assert dispatch(request("session.hello", {}))["result"]["protocol"] == "dh-rpc/0.2"


def test_invalid_start_and_action_wrappers(run):
    p = params(run.head, run.row)
    for key, value in (("config", dict(p["config"], extra=0)), ("config", dict(p["config"], rules_version="wrong")),
                       ("config", dict(p["config"], profile="unregistered")), ("run_id", "../bad"),
                       ("seed_ref", "dev:128"), ("job_id", "unregistered"), ("baseline_rollout", 0),
                       ("agent", dict(p["agent"], policy_sha256="0"*64))):
        assert run.send("episode.start", **dict(p, **{key: value}))["error"]["code"] == -32602
    assert not list(run.path.glob("*.jsonl"))
    run.start()
    assert run.call("play.act", i=1)["error"]["code"] == -32602
    assert run.call("play.act", i=1, action=False, provenance={})["error"]["code"] == -32602
    assert run.call("play.act", i=1.00001, action=False)["error"]["code"] == -32602
    assert run.send("harness.state_hash", episode_id="e-00000000")["error"]["code"] == -32002
    assert run.cursor()["result"]["calls"] == 0


def test_runner_failure_and_method_identity(run):
    run.start()
    failure = {"error":"bad_json", "raw":"[1", "bytes_sha":sha(b"[1")}
    synthetic = {k: None for k in ("tokens notes_sha system_sha user_sha prompt_bytes latency_ms model_reported "
                                    "effort exit_code tool_attempts overhead_tokens quota stdout_sha").split()}
    provenance = dict(synthetic, raw='{"action":null}', valid=False, cred_rewritten=False,
                      attempts=[], retries=0, usage_missing=False, runner=failure)
    p = dict(action=None, i=1, provenance=provenance)
    result = run.call("harness.act", **p)["result"]
    assert result["reply"]["error"] == "bad_action"
    assert run.call("play.act", i=1, action=None)["error"]["code"] == -32602
    assert run.call("harness.act", i=2, action={"type":"scan"}, provenance=provenance)["error"]["code"] == -32602
    assert run.rows()[1]["runner"] == failure
    run.dispatch = run.server()
    assert run.call("harness.act", **p)["result"] == result


def configured(tmp_path, head_name):
    reference = vector("reference_vectors")
    first = reference["prestudy"]
    registry_dir = tmp_path / "registries"
    registry_dir.mkdir(exist_ok=True)
    (registry_dir / (first["sha256"] + ".json")).write_bytes(canon(reference["files"][first["path"]]))
    head = reference["files"][reference[head_name]["path"]]
    dispatch = rpc.make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                                 role="harness", registry=head)
    jobs = {r["job_id"]: r for r in reference["files"][first["path"]]["rows"] + head["rows"]}
    def start(key):
        return dispatch(request("episode.start", params(head, jobs[key])))["result"]
    return reference, head, dispatch, start


def test_a4_and_dual_planner_replays(tmp_path):
    reference, head, dispatch, start = configured(tmp_path, "prestudy")
    for arm in reference["a4"]:
        eid = start(arm["job_id"])["episode_id"]
        assert dispatch(request("harness.state_hash", dict(episode_id=eid)))["result"]["hash"] == arm["state_hash"]
        header = json.loads((tmp_path / (eid + ".jsonl")).read_bytes())
        assert sha(canon(header["config"])) == arm["config_hash"]
    results = []
    for planner in [*reference["planner_runs"], reference["continuation"]]:
        for variant in ("fog", "full"):
            replay = planner["replays"][variant]
            r = start(replay["job_id"])
            eid = r["episode_id"]
            assert r["observation"]["variant"] == variant
            assert dispatch(request("harness.state_hash", dict(episode_id=eid)))["result"]["hash"] == replay["initial_state_hash"]
            result = dispatch(request("play.act", dict(episode_id=eid, i=1, action=dict(type="moves", seq="DDDDD"))))
            assert result["result"]["outcome"] == "arrived"
            summary = dispatch(request("episode.finalize", dict(episode_id=eid)))["result"]
            assert summary["haul"] == planner["result"]["haul"]
            records = [json.loads(line) for line in (tmp_path / summary["log"]).read_bytes().splitlines()]
            assert records[0]["job_id"] == replay["job_id"] and summary["final_hash"] == records[-1]["hash"]
            results.append(eid)
    assert len(set(results)) == len(results) == 6


def test_a4_requires_registered_dev_planner(tmp_path):
    _, head, _, _ = configured(tmp_path, "prestudy")
    row = next(r for r in head["rows"] if r["job_id"] == "a4-default-a4-fog")
    for change in ({"purpose": "planner"}, {"seed_ref": "dev:032"}, {"phase": 2}):
        changed = dict(row, **change)
        seeds = SeedStore(backend=engine)
        changed["seed_commitment"] = seeds.commitment(changed["seed_ref"])
        altered = dict(head, rows=[changed], phase=changed["phase"])
        from deephaul.core.types import SchemaError
        with pytest.raises(SchemaError):
            rpc.make_dispatch(backend=engine, seeds=seeds, run_dir=tmp_path, role="harness", registry=altered)
    assert not list(tmp_path.glob("*.jsonl"))


def test_oracle_projection_and_random_grants(tmp_path):
    reference, head, dispatch, start = configured(tmp_path, "dev_head")
    random = start("random-dev")
    assert random["baseline_rng_state"] == stream(0, "policy", 6).bit_generator.state
    assert random == start("random-dev")
    first = reference["files"][reference["prestudy"]["path"]]
    random_row = next(r for r in first["rows"] if r["job_id"] == "random-dev")
    p = params(head, random_row)
    p.pop("baseline_rollout")
    for bad in (p, dict(p, baseline_rollout=0)):
        assert dispatch(request("episode.start", bad))["error"]["code"] == -32602
    for case in reference["truth_requests"]:
        projection = case["projection"]
        job = {"ordinary":"P_A-straight-fog", "random":"random-dev"}.get(projection, "read-"+projection)
        eid = start(job)["episode_id"]
        frame = dispatch(request("harness.reveal_truth", dict(episode_id=eid, what=case["what"])))
        if case["allowed"]:
            assert set(frame["result"]) == set(case["what"])
            if projection == "map":
                assert sha(canon(frame["result"])) == reference["files"]["dev-audit/grant/read-map.json"]["reads"][0]["result_sha"]
        else:
            assert frame["error"]["code"] == (-32602 if len(set(case["what"])) != len(case["what"]) or not case["what"] else -32001)


def test_registry_integrity_and_job_uniqueness(tmp_path):
    reference, head, _, _ = configured(tmp_path, "dev_head")
    first = reference["files"][reference["prestudy"]["path"]]
    primary, companion = [r for r in first["rows"] if r["job_id"].startswith("P_A-straight")]
    from deephaul.core.types import SchemaError
    invalid = [dict(head, rows=[primary]), dict(first, rows=[primary, primary]),
               dict(first, rows=[dict(companion, replay_of="absent")]),
               dict(first, rows=[primary, dict(companion, config=primary["config"])]),
               dict(first, rows=[dict(primary, agent_tag="sha256:"+"1"*64)]),
               dict(first, rows=[dict(head["rows"][0], grant={"kind":"ordinary"})])]
    for registry in invalid:
        with pytest.raises((ValueError, SchemaError)):
            rpc.make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                              role="harness", registry=registry)
    (tmp_path / "registries" / (head["parent_sha"]+".json")).write_bytes(canon(head))
    with pytest.raises(ValueError, match="committed head"):
        rpc.make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                          role="harness", registry=head)


def test_seed_store_derivation_and_variant_commitments():
    from deephaul.core.types import Config
    salt = bytes(range(32))
    expected = sha256(salt + b"heldout" + (192).to_bytes(4, "big")).digest()[:8]
    manifest = vector("seed_manifest_example")
    row = dict(manifest["rows"][0], logical_ref="heldout:H000", source_index=192, seed_commitment="sha256:"+sha(expected))
    manifest.update(salt_commitment="sha256:"+sha(salt), rows=[row], candidates_used=193,
                    membership_sha=sha(canon([[row[k] for k in ("logical_ref","source_index","seed_commitment","world_attempt")]])))
    store = SeedStore(backend=engine, heldout_manifest=manifest, salt=salt)
    assert store.resolve("heldout:H000") == int.from_bytes(expected)
    assert store.commitment("heldout:H000") == row["seed_commitment"]
    assert store.resolve("dev:127") == 127 and store.fixture("heldout:H000") is None
    for bad in ("dev:128", "dev:1", "heldout:H001", "fixture:straight", "dev:１２３"):
        with pytest.raises(KeyError):
            store.resolve(bad)
    with pytest.raises(ValueError):
        SeedStore(backend=engine, heldout_manifest=manifest, salt=b"z"*32)
    with pytest.raises(KeyError):
        SeedStore(backend=engine).resolve("heldout:H000")
    openings = vector("reference_vectors")["stub_openings"]["excavated"]
    original = store.fixture("fixture:excavated")
    for variant in ("full", "fog"):
        cfg = replace(original.config, variant=variant)
        assert store.commitment("fixture:excavated", config=cfg) == openings[variant]
    with pytest.raises(ValueError):
        store.fixture("fixture:excavated", config=Config())
    with pytest.raises(KeyError):
        store.fixture("fixture:no-such-case")


def test_opening_prefix_counts_without_history(tmp_path):
    state = SeedStore(backend=engine).fixture("fixture:excavated")
    assert state.calls > 0
    run = Run(tmp_path, state=state)
    start = run.start()
    assert start["observation"]["last_receipt"] is None
    assert run.cursor()["result"]["history"] == []
    assert run.call("play.act", i=state.calls, action=None)["error"]["code"] == -32602
    assert run.call("play.act", i=state.calls+1, action={"type":"end_run"})["result"]["done"]
    assert run.call("episode.finalize")["result"]["calls"] == state.calls + 1


@pytest.mark.parametrize("transition", vector("transition_vectors")["transitions"], ids=lambda t:t["case"]["name"])
def test_transitions_and_terminal_preview(tmp_path, transition):
    state = materialize(transition["case"], backend=engine)
    run = Run(tmp_path, state=state)
    run.start()
    assert run.call("harness.state_hash")["result"]["hash"] == transition["state_hashes"][0]
    for i, action in enumerate(transition["actions"], state.calls+1):
        frame = run.call("play.act", i=i, action=action)["result"]
        index = i-state.calls-1
        assert frame["reply"] == transition["expected"][index]
        if frame["reply"].get("error") == "episode_over":
            assert frame["observation"]["last_receipt"] == transition["expected"][index-1]
        else:
            assert frame["observation"]["last_receipt"] == frame["reply"]
        assert run.call("harness.state_hash")["result"]["hash"] == transition["state_hashes"][index+1]
    if transition["case"]["name"] == "stranded-preview":
        assert frame["reply"]["kind"] == "preview" and frame["outcome"] == "stranded" and frame["done"]
        assert run.rows()[-1]["delta"]["cargo"] == {k:-v for k,v in frame["reply"]["cargo_lost"].items()}
    assert run.cursor()["result"]["calls"] == frame["observation"]["status"]["calls_used"]


def test_diagnostic_launcher_bundle_binding(tmp_path):
    reference, head, _, _ = configured(tmp_path, "dev_head")
    diagnostic = next(r for r in head["rows"] if r["job_id"] == "read-map")
    launcher_files = [obj for obj in reference["files"].values() if "os_user" in obj]
    assert launcher_files
    for bundle, allowed in [(diagnostic["grant"]["bundle_sha"], True), ("f"*64, False)]:
        launcher = dict(launcher_files[0], bundle_sha=bundle)
        digest = sha(canon(launcher))
        evidence = tmp_path / "evidence/v1"
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / (digest + ".json")).write_bytes(canon(launcher))
        row = dict(diagnostic, job_id="key-"+digest[:10], launcher_key=digest)
        batch = dict(head, rows=[row])
        dispatch = rpc.make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                                     role="harness", registry=batch)
        eid = dispatch(request("episode.start", params(batch, row)))["result"]["episode_id"]
        frame = dispatch(request("harness.reveal_truth", dict(episode_id=eid, what=["map"])))
        if allowed:
            assert frame["result"].keys() == {"map"}
        else:
            assert frame["error"]["code"] == -32001


def test_reveal_uses_original_maps_and_live_hazards(tmp_path):
    import numpy as np
    from deephaul.testing.fixtures import tiny_world
    config = engine.make_config(profile="tiny-stub")
    w = tiny_world("stub")
    ore, vein, terrain, hazard = (a.copy() for a in (w.ore0, w.vein_id0, w.terrain0, w.hazard0))
    ore[1, 3], ore[2, 1] = 1, 2
    vein[1, 3] = 4
    terrain[1, 3] = 2
    hazard[1, 3] = 2
    live = np.zeros_like(hazard)
    live[2, 0] = 1
    w = replace(w, ore0=ore, vein_id0=vein, terrain0=terrain, hazard0=hazard)
    state = engine.initial_state(w, config, ore=np.zeros_like(ore), terrain=terrain.copy(), hazard=live)
    agent = dict(kind="diagnostic", base="frp", oracle="map", config_sha256="d"*64)
    # Start from the same injected literal as Run, with a registered diagnostic grant.
    run = Run(tmp_path, state=state)
    run.row.update(agent=agent, agent_tag="sha256:"+sha(canon(agent)), purpose="diagnostic",
                   grant=dict(kind="diagnostic", bundle_sha="e"*64, projection="map"))
    run.dispatch = run.server()
    run.start()
    truth = run.call("harness.reveal_truth", what=["hazards","map"])["result"]
    assert truth["hazards"] == [[0,2,"gas"]]
    assert truth["map"]["ores"] == [[3,1,"h"],[1,2,"c"]] and truth["map"]["veins"] == [[3,1,4]]
    assert truth["map"]["terrain"][1][3] == ":"


def test_admitted_heldout_start_is_harness_only(tmp_path):
    import copy
    from deephaul.core.rng import heldout_seed, salt_commitment, seed_commitment
    salt = bytes(range(32))
    seed = heldout_seed(salt, 192)
    manifest = vector("seed_manifest_example")
    row = manifest["rows"][0]
    row.update(logical_ref="heldout:H000", source_index=192, seed_commitment=seed_commitment(seed))
    manifest.update(candidates_used=193, salt_commitment=salt_commitment(salt),
                    membership_sha=sha(canon([[row["logical_ref"], 192, row["seed_commitment"], row["world_attempt"]]])))
    seeds = SeedStore(backend=engine, heldout_manifest=manifest, salt=salt)
    refs = vector("reference_vectors")
    head = copy.deepcopy(refs["files"][refs["held_head"]["path"]])
    head["parent_sha"] = None
    job = head["rows"][0]
    job["seed_commitment"] = row["seed_commitment"]
    p = params(head, job)
    def server(role):
        return rpc.make_dispatch(backend=engine, seeds=seeds, run_dir=tmp_path, role=role, registry=head)
    harness = server("harness")
    eid = harness(request("episode.start", p))["result"]["episode_id"]
    header = (tmp_path / (eid+".jsonl")).read_bytes()
    assert str(seed).encode() not in header and salt.hex().encode() not in header
    assert json.loads(header)["seed_commitment"] == row["seed_commitment"]
    dev = server("dev")
    assert dev(request("episode.start", p))["error"]["code"] == -32602
    assert dev(request("play.act", dict(episode_id=eid, i=1, action=None)))["error"]["code"] == -32002
    with pytest.raises(rpc.RpcError) as exc:
        server("public").bind_public(head["run_id"], eid)
    assert exc.value.code == -32002
