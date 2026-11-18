"""Contracts shared with the registry, evidence producers and log consumers."""
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from deephaul.core import engine
from deephaul.core.canon import (canon, log_record_canon, log_record_hash, log_record_loads,
                                ordinary_canon, ordinary_loads, request_canon, strict_loads)
from deephaul.core.types import SchemaError
from deephaul.harness.run import register
from deephaul.schemas.validate import validate, validate_audit_link, validate_study_projection
from deephaul.server import logwriter
from deephaul.server.rpc import Dispatch
from deephaul.server.seeds import SeedStore, registered_jobs

DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
REFERENCE = json.loads((DATA / "reference_vectors.json").read_bytes())
GATES = json.loads((DATA / "gate_vectors.json").read_bytes())
FILES = REFERENCE["files"] | GATES["files"]


def read(ref, base=Path()):
    data = canon(FILES[str(base / ref["path"])])
    assert sha256(data).hexdigest() == ref["sha256"]
    return json.loads(data)


def test_preflight_registration(tmp_path):
    head = read(REFERENCE["preflight_registry"])
    root = tmp_path / head["run_id"]
    ref = register(root, head, signed_parent=None, signed_study=None, membership={}, commit=lambda *_: None)
    assert ref["sha256"] == REFERENCE["preflight_registry"]["sha256"]
    row, = head["rows"]
    assert registered_jobs(head, root)[row["job_id"]] == row
    assert row["agent"]["canary_run_id"] is row["canary_run_id"] is None
    key = row["launcher_key"]
    path = Path("evidence/v1") / (key + ".json")
    launcher = read(dict(path=str(path), sha256=key), Path(head["run_id"]))
    (root / path.parent).mkdir(parents=True)
    (root / path).write_bytes(canon(launcher))
    dispatch = Dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=root, role="harness",
                        registry=head, engine_git="fixture", started_utc="2026-11-16T09:00:00Z")
    try:
        params = {k:row[k] for k in ("job_id", "seed_ref", "agent", "config")}
        reply = dispatch(dict(jsonrpc="2.0", id=1, method="episode.start", params=dict(params, run_id=root.name)))
        header = log_record_loads((root / (reply["result"]["episode_id"] + ".jsonl")).read_bytes())
        assert header["agent"] == row["agent"] and log_record_hash(header) == header["hash"]
    finally:
        dispatch.close()
    validate("job_row", dict(row, purpose="policy", launcher_key=None))
    validate("job_row", dict(row, seed_ref="fixture:stub", launcher_key=None))
    agent = row["agent"].copy()
    del agent["canary_run_id"]
    for bad in (dict(row, agent=agent), dict(row, canary_run_id="other"),
                dict(row, agent=dict(agent, canary_run_id="other")),
                dict(row, purpose="stage_b"),
                dict(row, seed_ref="heldout:H000", phase=5, purpose="stage_b")):
        with pytest.raises(SchemaError):
            validate("job_row", bad)
    scored, = read(REFERENCE["b_head"])["rows"]
    validate("job_row", scored)
    assert scored["agent"]["canary_run_id"] == scored["canary_run_id"] and scored["canary_run_id"] is not None


def test_study_projection():
    study = read(REFERENCE["study"])
    validate_study_projection(study)
    validate("study_projection", study)
    validate_study_projection({k:v for k,v in study.items() if k != "canary"})
    with pytest.raises(SchemaError):
        validate_study_projection(dict(study, canary={}))
    source = study["dev_authority"]
    dev = Path(source["run_id"])
    tiny_sha = REFERENCE["reference_evidence"]["tiny_report_sha"]
    tiny = read(dict(path=f"evidence/v1/{tiny_sha}.json", sha256=tiny_sha), dev)
    assert study["suite_sha"] == tiny["suite_sha"]
    assert study["planner_codes"] == [run["result"]["code_hash"] for run in REFERENCE["planner_runs"]]
    assert study["constants_hash"] == REFERENCE["bounds"][0]["inputs"]["constants_hash"]
    assert study["model_ids"][0] == read(REFERENCE["b_head"])["rows"][0]["agent"]["model"]
    names = ["a1", "a2", "b1", "b2"]
    index = dict(schema="deephaul.phase_evidence/0.2", kind="controllers", files=[
        dict(name="bundle/" + name, path=name, sha256=sha256(name.encode()).hexdigest()) for name in names])
    enabled = dict(study, controllers=names, selected_scripts=["expert", "b1"], controller_track="enabled",
                   controller_reason=None, design={"controllers": {"path":"index", "sha256":sha256(canon(index)).hexdigest()}})
    validate_study_projection(enabled, controller_index=index)
    for key in ("controllers", "model_ids", "planner_codes", "selected_scripts", "suite_sha", "constants_hash",
                "a7_flagged", "budget_s", "q10", "dev_authority", "controller_track", "controller_reason"):
        with pytest.raises(SchemaError):
            validate_study_projection({k:v for k,v in enabled.items() if k != key})
    for change in (dict(model_ids=["m", "m"]), dict(planner_codes=["P_A", "P_B"]), dict(budget_s=30),
                   dict(a7_flagged=["fog", "full"]), dict(controllers=names[:-1]), dict(controllers=names[::-1]),
                   dict(controllers=["a1", "a2", "b1", "other"]), dict(selected_scripts=["b1", "outside"])):
        with pytest.raises(SchemaError):
            validate_study_projection(enabled | change, controller_index=index)
    with pytest.raises(SchemaError):
        validate_study_projection(dict(study, selected_scripts=["expert", "a1"]))


def test_upstream_summaries():
    evidence = read(next(e for e in GATES["envelopes"] if e["name"] == "release-b")["job"]["inputs"]["evidence"])
    entries = {f["name"]:read(f) for f in evidence["files"]}
    validate("phase_job", GATES["a7_job"])
    dev = read(GATES["a7_job"]["inputs"]["evidence"])
    entries.update({f["name"]:read(f) for f in dev["files"] if f["name"] in ("frp_offline_controls", "strength")})
    for name in ("validity", "operations", "bound_controls", "frp_offline_controls", "strength"):
        validate(name, entries[name])
    validate("strength", {"measurable":False, "calibration":{"observations":0}})
    validate("bound_controls", {"toy_equal":63, "tiny_at_least_optimum":39})
    for schema, bad in (("validity",dict(entries["validity"], freeze=1)), ("validity",{}),
                        ("operations",{"ready":True}), ("operations",dict(entries["operations"], active=True)),
                        ("bound_controls",dict(entries["bound_controls"], toy_equal=True)),
                        ("bound_controls",dict(entries["bound_controls"], tiny_at_least_optimum=41)),
                        ("frp_offline_controls",{"passed":True}), ("strength",{}), ("strength",{"measurable":0})):
        with pytest.raises(SchemaError):
            validate(schema, bad)


def test_nested_audit_join_reused_job_id():
    dev, study = map(Path, REFERENCE["run_ids"])
    source = REFERENCE["audit_source"]
    phase = read(REFERENCE["bound_index"])
    local = {entry["name"]:entry for entry in phase["files"]}
    raw = canon(read(local["audit_evidence"], study))
    audit = validate_audit_link(phase, study.name, source, raw)
    external = {entry["name"]:entry for entry in audit["files"]}
    name = "validation/P_A-straight-full"
    for base, entries in ((study, local), (dev, external)):
        manifest = read(entries["manifest"], base)
        ep, = [e for e in manifest["episodes"] if e["job_id"] == name.removeprefix("validation/")]
        assert read(entries[name], base)["log"] == ep["log"]
    assert local[name]["sha256"] != external[name]["sha256"]
    assert validate_audit_link(audit, dev.name, source) == audit
    for wrong in (None, raw + b"\n"):
        with pytest.raises(SchemaError):
            validate_audit_link(phase, study.name, source, wrong)
    flat = dict(phase, files=[f for f in phase["files"] if f["name"] != "audit_evidence"])
    with pytest.raises(SchemaError):
        validate_audit_link(flat, study.name, source)
    with pytest.raises(SchemaError):
        validate_audit_link(phase, study.name, dict(source, manifest_sha=local["manifest"]["sha256"]), raw)
    for path in ("/collision", "../reports/r", "./r", "reports/../r", "x//y"):
        bad = deepcopy(audit)
        bad["files"][0]["path"] = path
        with pytest.raises(SchemaError):
            validate("audit_evidence", bad)
    with pytest.raises(SchemaError):
        validate("audit_evidence", dict(audit, files=[f for f in audit["files"] if f["name"] != "manifest"]))


def test_ordinary_chain_keeps_float_spellings_and_unbounded_integers():
    limit = sys.get_int_max_str_digits()
    digits = "9" * 5000
    ordinary = ('{"a":[' + digits + ',-' + digits + ',1.0,1e-07,-0.0],"é":true}').encode()
    obj = ordinary_loads(ordinary)
    assert obj["a"][:2] == [10**5000-1, 1-10**5000]
    assert ordinary_canon(obj) == ordinary
    assert sys.get_int_max_str_digits() == limit
    for invalid in (b'{"x":0,"x":1}', b'NaN', b'1e9999', b'"\xff"', r'"\ud800"'):
        with pytest.raises(ValueError):
            ordinary_loads(invalid)


def test_record_hash_matches_server_on_large_step_and_exact_probe(tmp_path):
    rows = [strict_loads(raw) for raw in (DATA / "log_example.jsonl").read_bytes().splitlines()]
    step = deepcopy(next(r for r in rows if r["rec"] == "step"))
    huge = 10**4999
    step.update(parsed={"type":"buy","item":"refuel","qty":huge}, raw=request_canon({"action":{
        "type":"buy","item":"refuel","qty":huge}}).decode())
    del step["hash"]
    previous = step.pop("prev")
    with (tmp_path / "log").open("w+b") as stream:
        sealed = logwriter.append(stream, step, previous)
        stream.seek(0)
        raw = stream.read()
    assert log_record_hash(log_record_loads(raw)) == sealed["hash"]
    assert ordinary_loads(raw)["parsed"]["qty"] == huge

    probe = deepcopy(next(r for r in rows if r["rec"] == "probe"))
    probe["answers"] = dict(fuel_to_surface=huge, hold_value=Decimal("1.00000000000000001"), p_hazard=Decimal("1e-7"))
    probe.pop("hash")
    assert log_record_hash(probe) == sha256(request_canon(probe)).hexdigest()
    assert log_record_canon(probe) == request_canon(probe)
    assert log_record_hash(log_record_loads(log_record_canon(probe))) == log_record_hash(probe)
    mixed = dict(rec="step", value=1.0, quota=Decimal("0.20000000000000001"), exp=1e-7)
    raw = log_record_canon(mixed)
    assert strict_loads(raw)["quota"] == mixed["quota"]
    assert log_record_hash(mixed) == sha256(canon(json.loads(raw))).hexdigest()
