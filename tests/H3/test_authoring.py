from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from deephaul.core.canon import canon, strict_loads
import pytest

from deephaul.harness.authoring import author, run_offline_session
from deephaul.harness.bundle import build_bundle, check_import_closure, freeze_bundle, verify_deployment
from deephaul.harness.sandbox import PolicySandbox, namespace_args
from deephaul.schemas.validate import validate_phase_result
from deephaul.testing.stub_rpc import RpcError, make_client


FIXTURES = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"


def test_authoring_namespace_uses_only_dev_broker(pack):
    bundle = pack("def make_policy(): pass", authoring=True)
    code = """
import sys
sys.path.insert(0,"/opt/dh")
from dev_client import DevClient, RpcError
from pathlib import Path
try:
    import deephaul
except ImportError:
    pass
else:
    raise AssertionError("private package")
client = DevClient(sys.stdin.buffer, sys.stdout.buffer)
assert client.request("session.hello", {})["protocol"] == "dh-rpc/0.2"
for method, params, code in [
    ("harness.reveal_truth", {}, -32001),
    ("episode.start", {"seed_ref":"heldout:H001"}, -32602)
]:
    try:
        client.request(method, params)
    except RpcError as exc:
        assert exc.code == code
    else:
        raise AssertionError(method)
Path("/opt/dh/submission/helper.py").write_text("VALUE = 1")
"""
    exchanges = [
        dict(method="session.hello", params={},
             result=dict(protocol="dh-rpc/0.2", engine="fixture", rules="dh-0.2.1")),
        dict(method="episode.start", params={"seed_ref": "heldout:H001"},
             error=dict(code=-32602, message="bad params")),
    ]
    rpc = make_client(exchanges)
    with subprocess.Popen(namespace_args(bundle.root, authoring=True) + ["-c", code], env={},
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        for _ in exchanges:
            req = strict_loads(proc.stdout.readline())
            try:
                body = {"result": rpc(req["method"], req["params"])}
            except RpcError as err:
                body = {"error": dict(code=err.code, message=err.message)}
            proc.stdin.write(canon(dict(jsonrpc="2.0", id=req["id"], **body)) + b"\n")
            proc.stdin.flush()
        assert proc.wait(timeout=5) == 0, proc.stderr.read()
    assert (bundle.root / "submission/helper.py").read_text() == "VALUE = 1"


def test_fake_vendor_authors_controller_using_real_dev_server(pack, tmp_path, monkeypatch, production_api):
    bundle = pack("def make_policy(): pass", api=production_api, fixture=False, authoring=True)
    with (FIXTURES / "log_example.jsonl").open("rb") as stream:
        expected = strict_loads(stream.readline())
    params = {k: expected[k] for k in ("config", "seed_ref", "agent")}
    params.update(run_id="dev", job_id="author")
    monkeypatch.setenv("DH_PRIVATE_CANARY", "parent-only")
    fake = f"""import json, os
from pathlib import Path
from dev_client import DevClient, RpcError
assert sys.stdin.buffer.read() == b"Write a DeepHaul policy."
assert "DH_PRIVATE_CANARY" not in os.environ
assert all(not list(Path(os.environ[k]).iterdir()) for k in ("HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR"))
client = DevClient.inherited()
params = {params!r}
start = client.request("episode.start", params)
for method, args, expected in [
    ("episode.start", dict(params, seed_ref="heldout:H000"), -32602),
    ("episode.start", dict(params, seed_ref="dev:999"), -32602),
    ("harness.reveal_truth", {{}}, -32001),
]:
    try:
        client.request(method, args)
    except RpcError as exc:
        assert exc.code == expected
    else:
        raise AssertionError(method)
action = client.request("play.act", dict(episode_id=start["episode_id"], i=1, action={{"type": "scan"}}))
assert not action["done"] and action["reply"]["ok"]
print(start["episode_id"], flush=True)
print("finished writing helpers", file=sys.stderr)
output = Path("/opt/dh/submission")
(output / "helper.py").write_text("def act(obs): return dict(type='scan')\\n")
(output / "policy.py").write_text("from .helper import act\\nclass Policy:\\n"
    "    def reset(self, info): pass\\n    act = staticmethod(act)\\nmake_policy = Policy\\n")
"""
    session = tmp_path / "session"
    source = run_offline_session(bundle.root, session, fake_vendor=fake, prompt=b"Write a DeepHaul policy.")
    eid, message = (session / "transcript").read_text().splitlines()
    assert message == "finished writing helpers"
    header, step = map(strict_loads, (session / "dev" / (eid + ".jsonl")).read_bytes().splitlines())
    assert header["initial_state_hash"] == expected["initial_state_hash"]
    assert header["initial_observation"] == expected["initial_observation"]
    assert step["observation"]["status"]["outcome"] == "running"
    assert not (bundle.root / "submission/helper.py").exists()
    runtime = dict(api=bundle.root / "dh_api", rules=bundle.root / "RULES.md", api_doc=bundle.root / "API.md")
    frozen = freeze_bundle(tmp_path / "bundles", submission=source, **runtime)
    image = build_bundle(tmp_path / "scored", submission=frozen / "submission", **runtime)
    assert image.bundle_sha == verify_deployment(frozen, frozen.name)["bundle_sha"]
    check_import_closure(image.root)
    info = {k: params["config"][k] for k in ("mode", "variant", "profile", "action_set",
                                             "tick_budget", "call_cap", "rules_version")}
    with PolicySandbox(image.root) as runner:
        assert runner.request("reset", {"info": dict(info, width=32, height=120)}).frame["error"] is None
        assert runner.request("act", {"obs": header["initial_observation"]}).frame["result"] == {"type": "scan"}


def test_phase_handoff_with_captured_sessions(tmp_path):
    gate = strict_loads((FIXTURES / "gate_vectors.json").read_bytes())
    # Use the committed C0 preflight evidence and phase-zero authority and head.
    inputs = next(v["job"]["inputs"].copy() for v in gate["envelopes"]
                  if v["job"]["operation"] == "dev")
    inputs["preflight"] = next(v["job"]["inputs"]["preflight"] for v in gate["envelopes"]
                               if v["job"]["operation"] == "stage_b")
    files = json.loads((FIXTURES / "reference_vectors.json").read_bytes())["files"]
    files.update(json.loads((FIXTURES / "gate_vectors.json").read_bytes())["files"])
    preflight = files[inputs["preflight"]["path"]]
    needed = list(inputs.values()) + preflight["files"]
    for ref in needed:
        relative = ref["path"]
        value = files[relative]
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canon(value))
    job = dict(operation="author", phase=0, run_dir=str(tmp_path), inputs=inputs,
               output_path="author.result.json")
    path = tmp_path / "job.json"
    path.write_bytes(canon(job))
    proc = subprocess.run([sys.executable, "-m", "deephaul.harness.authoring", "--job", str(path)],
                          check=True, capture_output=True)
    result = strict_loads(proc.stdout)
    validate_phase_result(job, result)
    assert result["status"] == "blocked" and result["reason"] == "operational_hold"
    registration = json.loads((FIXTURES / "reference_vectors.json").read_bytes())["launcher"]["registration"]
    omitted = author(job, controller_registration=registration)
    validate_phase_result(job, omitted)
    empty_index = tmp_path / omitted["outputs"]["controllers"]["path"]
    assert strict_loads(empty_index.read_bytes())["files"] == []
    assert proc.stdout == (tmp_path / "author.result.json").read_bytes() + b"\n"
    captures = []
    for name in ("a-1", "a-2", "b-1", "b-2"):
        capture = tmp_path / name
        capture.write_text("class Policy: pass\n# " + name)
        captures.append((name, capture))
    argv = [sys.executable, "-m", "deephaul.harness.authoring", "--job", str(path)]
    for name, source in captures:
        argv.extend(("--capture", name, str(source)))
    proc = subprocess.run(argv, capture_output=True, check=True)
    result = strict_loads(proc.stdout)
    assert proc.stdout == (tmp_path / job["output_path"]).read_bytes() + b"\n"
    validate_phase_result(job, result)
    ref = result["outputs"]["controllers"]
    data = (tmp_path / ref["path"]).read_bytes()
    assert sha256(data).hexdigest() == ref["sha256"]
    entries = strict_loads(data)["files"]
    assert [entry["name"] for entry in entries] == ["bundle/" + name for name, _ in captures]
    for entry, (_, original) in zip(entries, captures, strict=True):
        capture = tmp_path / entry["path"]
        assert capture.read_bytes() == original.read_bytes()
        frozen = capture.parent
        record = verify_deployment(frozen, frozen.name)
        assert record["capture_sha"] == sha256(original.read_bytes()).hexdigest() == entry["sha256"]
        assert record["bundle_sha"] == sha256(canon([["policy.py", entry["sha256"]]])).hexdigest()
        assert record["kernel_source_sha"] is record["kernel_vendored_sha"] is None
    capture.write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen record"):
        verify_deployment(frozen, frozen.name)
    (tmp_path / inputs["registry"]["path"]).write_bytes(b"{}")
    proc = subprocess.run([sys.executable, "-m", "deephaul.harness.authoring", "--job", str(path)],
                          capture_output=True)
    assert proc.returncode and strict_loads(proc.stdout)["status"] == "error"


def test_offline_authoring_deadline(pack, tmp_path, monkeypatch):
    image = pack("def make_policy(): pass", authoring=True)
    monkeypatch.setattr("deephaul.harness.authoring.SESSION_SECONDS", 0.1)
    with pytest.raises(subprocess.TimeoutExpired):
        run_offline_session(image.root, tmp_path / "limited", fake_vendor="import time; time.sleep(60)",
                            prompt=b"Offline timeout control")
