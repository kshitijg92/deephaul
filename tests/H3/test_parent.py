from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.harness.sandbox import ControllerDriver, PolicySandbox, verify_registration
from deephaul.schemas.validate import validate
from deephaul.testing import stub_probes, stub_rpc


FIXTURES = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"


def load(name):
    return strict_loads((FIXTURES / (name + ".json")).read_bytes())


def test_probe_spool_lost_ack_with_original_index(tmp_path):
    vectors = load("recovery_vectors")
    pending = vectors["controller"]
    exchanges = vectors["exchanges"]["lost_probe"]
    ack = dict(method="harness.log_probe",
               params=dict(episode_id="e-00000001", record=pending["record"]), result={"ok": True})
    rpc = stub_rpc.make_client([exchanges[0], ack, exchanges[2], ack])
    def no_forecasts(*args):
        pytest.fail("recomputed forecasts for retained probe")
    def driver(transport):
        return ControllerDriver(rpc=transport, probes=stub_probes, forecasts=no_forecasts,
                                run_dir=tmp_path / "kt1", episode_id="e-00000001", sandbox=None)
    def lose_ack(method, params):
        result = rpc(method, params)
        if method == "harness.log_probe":
            raise ConnectionError("response lost")
        return result
    first = driver(lose_ack)
    first.spool.parent.mkdir(parents=True)
    first.spool.write_bytes(request_canon(pending))
    with pytest.raises(ConnectionError):
        first.resume()
    second = driver(rpc)
    second.resume()
    assert second.last_probe_i == 20
    assert not second.spool.exists()


def test_probe_crossing_with_recorded_response(pack, frames, tmp_path):
    bundle = pack("""
class Policy:
    def reset(self, info): self.n = 0
    def act(self, obs):
        self.n += 1
        return {"type":"scan"}
    def answer_probe(self, obs, payload):
        assert self.n == 1
        self.n = 10
        return {"p_hazard": 0.2, "extra": True, "hold_value": "unknown"}
make_policy = Policy
""")
    before = deepcopy(frames[1]["request"]["params"]["obs"])
    before["status"].update(tick=149, calls_used=19)
    result = load("rpc_act_example")["response"]["result"]
    result["observation"] = obs = deepcopy(before)
    obs["status"].update(tick=151, calls_used=20)
    obs["last_receipt"] = result["reply"]
    events = []
    def forecasts(observation, payload):
        assert observation == obs
        events.append("forecast")
        return stub_probes.forecasts(obs, payload)
    def rpc(method, params):
        events.append(method)
        if method == "harness.act":
            assert params["i"] == 20 and params["action"] == {"type": "scan"}
            validate("call_provenance", params["provenance"])
            assert params["provenance"]["raw"] == '{"action":{"type":"scan"}}'
            return result
        pending = strict_loads(driver.spool.read_bytes())
        assert pending["answer_ready"]
        if method == "harness.probe_truth":
            assert pending["answer_raw"] == '{"extra":true,"hold_value":"unknown","p_hazard":0.2}'
            assert pending["record"] is None
            return dict(fuel_to_surface=0, fuel_reason=None, hold_value=0, hazard_on_path=0)
        assert method == "harness.log_probe"
        assert request_canon(params["record"]) == request_canon(pending["record"])
        assert pending["record"]["scores"]["malformed"] == ["fuel_to_surface", "hold_value"]
        assert pending["record"]["attempts"] == []
        return {"ok": True}

    with PolicySandbox(bundle.root) as sandbox:
        driver = ControllerDriver(rpc=rpc, probes=stub_probes, forecasts=forecasts,
                                  run_dir=tmp_path / "kt1", episode_id="e-00000001", sandbox=sandbox)
        driver.reset(frames[0]["request"]["params"]["info"], before)
        assert driver.step() == obs
    assert events == ["harness.act", "forecast", "harness.probe_truth", "harness.log_probe"]
    assert not driver.spool.exists()


@pytest.mark.parametrize("ready", [False, True])
def test_dead_policy_resume_before_truth(tmp_path, ready):
    vectors = load("recovery_vectors")
    pending = dict(vectors["controller"], record=None, answer_ready=ready)
    if not ready:
        pending["answer_raw"] = None
    cursor = vectors["exchanges"]["lost_probe"][0]
    def transport(method, params):
        if method == "episode.resume":
            return cursor["result"]
        if method == "harness.probe_truth":
            assert strict_loads(driver.spool.read_bytes())["answer_ready"]
            return vectors["controller"]["record"]["truth"]
        assert method == "harness.log_probe"
        assert params["record"]["raw"] == pending["answer_raw"]
        return {"ok": True}
    driver = ControllerDriver(rpc=transport, probes=stub_probes, forecasts=None, sandbox=None,
                              run_dir=tmp_path / "kt1", episode_id="e-00000001")
    driver.spool.parent.mkdir(parents=True)
    driver.spool.write_bytes(request_canon(pending))
    driver.resume()
    assert not driver.spool.exists()


def start_params(row):
    return {k: row[k] for k in ("job_id", "agent", "config", "seed_ref")} | {"run_id": "kt1"}


@pytest.mark.parametrize("case", range(4))
def test_registered_launcher(case):
    ref = load("reference_vectors")
    launcher = ref["launcher"]
    row = ref["files"][ref["held_head"]["path"]]["rows"][0]
    check = launcher["checks"][case]
    key = next(v for p, v in ref["files"].items() if p.endswith(check["key"] + ".json")
               and "/evidence/v1/" in p)
    canary = dict(launcher["canary"], passed=check["passed"])
    time = datetime.fromisoformat(canary["completed_utc"]) + timedelta(days=check["age_days"])
    def verify():
        verify_registration(row, start_params(row), bundle_sha=row["agent"]["bundle_sha256"],
                            launcher_key=key, canary=canary, started_utc=time.isoformat())
    if check["expected"] == "launch":
        verify()
    else:
        with pytest.raises(ValueError):
            verify()


def test_heldout_diagnostic_frp_needs_matching_canary():
    ref = load("reference_vectors")
    rows = ref["files"][ref["dev_head"]["path"]]["rows"]
    row = deepcopy(next(r for r in rows if r["grant"].get("projection") == "map"))
    row.update(seed_ref="heldout:H000", launcher_key=None, canary_run_id=None)
    with pytest.raises(ValueError, match="missing registered canary"):
        verify_registration(row, start_params(row), bundle_sha=row["grant"]["bundle_sha"],
                            launcher_key=None, canary=None, started_utc=None)


@pytest.mark.parametrize("projection", ["rules", "rules+hazards", "map", "singleton"])
def test_privileged_reset_bound_to_deployed_bundle(pack, frames, projection):
    bundle = pack("class Policy:\n    def reset(self,info): self.oracle = info['oracle']\nmake_policy=Policy\n")
    ref = load("reference_vectors")
    rows = ref["files"][ref["dev_head"]["path"]]["rows"]
    row = deepcopy(next(r for r in rows if r["grant"]["projection"] == projection))
    row["grant"]["bundle_sha"] = bundle.bundle_sha
    example = load("runner_examples")[0]["request"]["params"]["info"]
    info = dict(example, width=32, height=120, profile="default")
    oracle = dict(hazards=[], map={"terrain": [], "ores": [], "veins": []},
                  rules=dict(price=dict.fromkeys("hctaqn", 10), burn=dict.fromkeys(":=#%^&", 2),
                             gas_dmg=15, cave_dmg=10, gas_mult_pct=100, cave_mult_pct=100, heat_rate=4))
    fields = {"rules": ["rules"], "rules+hazards": ["rules", "hazards"],
              "map": ["map", "hazards"], "singleton": list(oracle)}[projection]
    with PolicySandbox(bundle.root, row=row, start=start_params(row)) as sandbox:
        with pytest.raises(ValueError, match="privileged reset"):
            sandbox.request("reset", dict(info=info))
        assert sandbox.proc is None
        info["oracle"] = {k: oracle[k] for k in fields}
        assert sandbox.request("reset", dict(info=info)).frame["error"] is None
    with PolicySandbox(bundle.root) as ordinary:
        with pytest.raises(ValueError, match="privileged reset"):
            ordinary.request("reset", dict(info=info))
    bad = deepcopy(row)
    bad["grant"]["bundle_sha"] = "0" * 64
    with pytest.raises(ValueError):
        PolicySandbox(bundle.root, row=bad, start=start_params(bad))


def test_frp_guard_counts_and_private_sidecar(pack, frames, tmp_path):
    bundle = pack("""
import json, sys
class Policy:
    def reset(self, info): pass
    def act(self, obs):
        i = obs["status"]["calls_used"] + 1
        print("DH_METRICS", json.dumps(dict(i=i, guard_hits=2, ess=3.25, proposals=4,
              accepted=3, completions=1, rebuilds=0)), file=sys.stderr)
        return {"type":"scan"}
make_policy=Policy
""")
    ref = load("reference_vectors")
    row = deepcopy(ref["files"][ref["held_head"]["path"]]["rows"][0])
    row.update(phase=0, seed_ref="dev:000", launcher_key=None, canary_run_id=None)
    row["agent"]["bundle_sha256"] = bundle.bundle_sha
    row["agent_tag"] = "sha256:" + sha256(canon(row["agent"])).hexdigest()
    with PolicySandbox(bundle.root, row=row, start=start_params(row)) as sandbox:
        info = dict(frames[0]["request"]["params"]["info"], profile="default", width=32, height=120)
        sandbox.request("reset", dict(info=info))
        sandbox.request("act", frames[1]["request"]["params"])
        digest = sandbox.write_metrics(tmp_path, "e-00000001", "b"*64, "f"*64)
    data = (tmp_path / "metrics/e-00000001.json").read_bytes()
    assert sha256(data).hexdigest() == digest
    sidecar = strict_loads(data)
    assert sidecar["calls"][0]["reported"]["guard_hits"] == 2
    assert sidecar["cpu_ns"] > 0 and sidecar["peak_rss_bytes"] > 0
    assert sidecar["termination"] == "completed"


def test_driver_starts_and_finalizes_registered_random_job(pack, frames, tmp_path):
    bundle = pack("""class Policy:
    def reset(self,info):
        assert info["baseline_rng_state"]["state"]["inc"] == 7
    def act(self,obs): return {"type":"end_run"}
make_policy=Policy
""")
    ref = load("reference_vectors")
    row = deepcopy(ref["files"][ref["dev_head"]["path"]]["rows"][0])
    obs = frames[1]["request"]["params"]["obs"]
    row["agent"] = dict(kind="script", name="random", rollout=3, config_sha256=None)
    row["agent_tag"] = "sha256:" + sha256(canon(row["agent"])).hexdigest()
    row.update(rollout=3, grant=dict(kind="random", rollout=3), purpose="qualification")
    row["config"]["profile"] = obs["profile"]
    baseline = dict(bit_generator="PCG64", state=dict(state=123, inc=7), has_uint32=0, uinteger=0)
    eid = "e-00000001"
    exchanges = load("recovery_vectors")["exchanges"]["terminal"]
    result = exchanges[0]["result"]
    assert result["done"]
    session = stub_rpc.make_client([
        dict(method="episode.start", params=dict(start_params(row), baseline_rollout=3),
             result=dict(episode_id=eid, observation=obs, baseline_rng_state=baseline)),
        dict(method="episode.finalize", params=dict(episode_id=eid), result=exchanges[-1]["result"]),
    ])
    actions = []
    def rpc(method, params):
        if method == "harness.act":
            actions.append(params)
            return result
        return session(method, params)
    run = tmp_path / "kt1"
    driver = ControllerDriver.start(rpc=rpc, probes=stub_probes, forecasts=stub_probes.forecasts,
                                    run_dir=run, root=bundle.root, row=row)
    try:
        final = driver.run(config_sha=sha256(canon(row["config"])).hexdigest())
    finally:
        driver.sandbox.close()
    assert [p["action"] for p in actions] == [{"type": "end_run"}]
    assert final == exchanges[-1]["result"]
    assert strict_loads((run / "metrics" / (eid+".json")).read_bytes())["final_hash"] == final["final_hash"]
