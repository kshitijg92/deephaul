from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from deephaul.core.canon import canon, strict_loads
from deephaul.harness.authoring import author
from deephaul.harness.sandbox import namespace_args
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
    result = author(job, completed_sessions=captures)
    validate_phase_result(job, result)
    ref = result["outputs"]["controllers"]
    data = (tmp_path / ref["path"]).read_bytes()
    assert sha256(data).hexdigest() == ref["sha256"]
    entries = strict_loads(data)["files"]
    assert [entry["name"] for entry in entries] == ["bundle/" + name for name, _ in captures]
    for entry in entries:
        assert sha256((tmp_path / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    (tmp_path / inputs["registry"]["path"]).write_bytes(b"{}")
    proc = subprocess.run([sys.executable, "-m", "deephaul.harness.authoring", "--job", str(path)],
                          capture_output=True)
    assert proc.returncode and strict_loads(proc.stdout)["status"] == "error"
