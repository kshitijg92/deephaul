from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.types import SchemaError
from deephaul.harness import run
from deephaul.harness.budget import InvocationJournal, atomic_write, digest, instant
from deephaul.harness.mcp_wrapper import NativeTools
from deephaul.schemas.validate import validate
from deephaul.testing import fixtures
from deephaul.testing.stub_rpc import make_client

DATA = Path("deephaul/testing/fixtures")
REF = json.loads((DATA / "reference_vectors.json").read_bytes())
GATE = json.loads((DATA / "gate_vectors.json").read_bytes())
FILES = REF["files"] | GATE["files"]
JOBS = {r["name"]:r for r in GATE["envelopes"]}


@pytest.fixture
def disk(tmp_path):
    for name, obj in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canon(obj))
    for name, rows in REF["logs"].items():
        (tmp_path / name).write_bytes(b"".join(canon(r)+b"\n" for r in rows))
    return tmp_path


def test_registry_authority_and_grant_shapes(disk):
    root = disk / "dev-audit"
    rows, chain = run.registry(root, REF["dev_head"]["sha256"])
    assert len(chain) == 2 and len(rows) == 15
    bad = deepcopy(FILES[REF["dev_head"]["path"]])
    bad["rows"] = [dict(rows["random-dev"])]
    commit = lambda *a: pytest.fail("unauthorized head")
    for kwargs in ({"signed_parent":None}, {"signed_parent":bad["parent_sha"]}):
        with pytest.raises(ValueError):
            run.register(root, bad, **kwargs, signed_study=None, membership={}, commit=commit)
    bad["rows"][0]["job_id"] += "-new"
    with pytest.raises(ValueError, match="policy tuple"):
        run.register(root, bad, signed_parent=bad["parent_sha"], signed_study=None, membership={}, commit=commit)
    first = deepcopy(FILES[REF["prestudy"]["path"]])
    for row in first["rows"]:
        if row["purpose"] == "planner_replay":
            row["replay_of"] = row["job_id"]
            break
    with pytest.raises(ValueError, match="companion"):
        run.register(root, first, signed_parent=None, signed_study=None, membership={}, commit=commit)
    # Two distinct planner jobs may share config, planner and seed.
    ok = deepcopy(FILES[REF["prestudy"]["path"]])
    signed = []
    ref = run.register(root, ok, signed_parent=None, signed_study=None, membership={},
                       commit=lambda *pair:signed.append(pair))
    assert ref["sha256"] == REF["prestudy"]["sha256"]
    assert signed == [("registry", dict(run_id="dev-audit", registry_sha=ref["sha256"], parent_sha=None,
                                        prereg_sha=None, authorizing_result=None))]


def test_both_registered_replays_and_retained_colds(disk):
    root = disk / "dev-audit"
    anchor = REF["audit_source"]
    rows, _ = run.registry(root, anchor["registry_sha"])
    manifest = run.document(root, dict(path=f"manifests/{anchor['manifest_sha']}.json", sha256=anchor["manifest_sha"]))
    episodes = {e["job_id"]:e for e in manifest["episodes"]}
    validated = {k:json.loads((root / "reports" / (k+".json")).read_bytes()) for k in episodes}
    seed = dict(logical_ref="fixture:straight", planner_runs=REF["planner_runs"],
                cold_jobs={f"{p}_{k}":f"P_{p[1].upper()}-straight-fog"
                           for p in ("pa", "pb") for k in ("standard","retained")})
    run.check_reference_jobs(seed, rows, episodes, validated)
    with pytest.raises((KeyError, ValueError)):
        run.check_reference_jobs(dict(seed,cold_jobs=dict(seed["cold_jobs"],pa_retained="P_B-straight-fog")),
                                 rows, episodes, validated)
    bad = deepcopy(seed)
    bad["planner_runs"][0]["replays"]["full"] = bad["planner_runs"][0]["replays"]["fog"]
    with pytest.raises(ValueError):
        run.check_reference_jobs(bad, rows, episodes, validated)


def test_manifest_and_ledger_seal(disk):
    root = disk / "dev-audit"
    anchor = REF["audit_source"]
    saved = json.loads((root / "manifests" / (anchor["manifest_sha"]+".json")).read_bytes())
    ledger = InvocationJournal(root)
    commits = []
    def seal(paths):
        return run.seal(root, saved, ledger=ledger, signed_registry=anchor["registry_sha"],
                        signed_authority=anchor["authority_sha"], log_paths=paths,
                        commit=lambda *pair:commits.append(pair))
    paths = [e["log"] for e in saved["episodes"]]
    ref = seal(paths)
    m = run.document(root, ref)
    assert (root/"manifest.json").read_bytes() == canon(m)
    assert len(m["episodes"]) == len(paths)
    assert (root/"ledgers"/(m["ledger_sha"]+".jsonl")).read_bytes() == b""
    assert commits[0][1]["manifest_sha"] == ref["sha256"]
    with pytest.raises(ValueError):
        seal(paths + paths[:1])
    with pytest.raises(ValueError):
        run.seal(root, saved, ledger=ledger, signed_registry=anchor["registry_sha"],
                 signed_authority="a"*64, log_paths=[], commit=lambda *a: None)


def test_preflight_bindings_and_controller_omission(disk):
    ca = REF["launcher"]
    key = json.loads((disk/"synthetic-study/evidence/v1"/(ca["key"]+".json")).read_bytes())
    row = FILES[REF["held_head"]["path"]]["rows"][0]
    b = ca["canary"]
    run.check_canary(row, [b], key, instant(b["completed_utc"])+timedelta(days=7))
    for binding in (dict(b, passed=False), dict(b, launcher_key="1"*64),
                    dict(b, completed_utc="2020-01-01T00:00:00Z")):
        with pytest.raises(ValueError, match="preflight_failed"):
            run.check_canary(row, [binding], key, instant(b["completed_utc"]))
    root = disk/"study"
    expert = {name:run.archive(root, "blobs", canon(["frozen",name]))
              for name in ("bundle", "configs")}
    design = {name:run.archive(root, "inputs", canon(["fixture",name])) for name in
              "rules constants engine frp launchers prompts adapters killtest statistics resources quota_projection seeds planners bounds oc preflight".split()}
    study = dict(FILES[REF["study"]["path"]], expert=expert, design=design)
    checks = dict(frp=True, claude=True, codex=True)
    kwargs = dict(q10=study["q10"], frozen_expert=expert, signed_dev=REF["audit_source"], acceptance_passed=True, a7_released=True,
                  calibration=dict(claude=True,codex=True), enabled_checks=checks,
                  projections=dict(claude=timedelta(days=84),codex=timedelta(days=50)),
                  commit=lambda *a: None)
    assert run.freeze_study(root, study, **(kwargs | {"q10":None}))["reason"] == "missing_prereg_evidence"
    assert run.freeze_study(root, study, **(kwargs | {"enabled_checks":dict(checks,frp=False)}))["reason"] == "preflight_failed"
    assert run.freeze_study(root, study, **(kwargs | {"projections":{}}))["reason"] == "operational_hold"
    assert run.freeze_study(root, study, **(kwargs | {"frozen_expert":{}}))["reason"] == "missing_prereg_evidence"
    assert run.freeze_study(root, study, **kwargs)["sha256"] == digest(canon(study))


def test_phase_stdout_file_inputs_and_nested_digests(disk):
    fixture = JOBS["phase-zero"]
    job = dict(fixture["job"], run_dir=str(disk))
    good = canon(fixture["result"])
    def runner(argv, **options):
        assert argv[1:4] == ["-m", "deephaul.tools.seedsets", "--job"]
        assert json.loads(Path(argv[-1]).read_bytes()) == job and options["close_fds"]
        atomic_write(disk/job["output_path"], good)
        return SimpleNamespace(returncode=0, stdout=good+b"\n")
    assert run.dispatch(job, runner=runner) == fixture["result"]
    assert run.dispatch(job, runner=lambda *_a,**_kw: SimpleNamespace(returncode=0, stdout=good)) == run.invalid()
    (disk/job["inputs"]["authority"]["path"]).write_bytes(b"tampered")
    assert run.dispatch(job, runner=lambda *_a, **_kw: pytest.fail("launched before input checks")) == run.invalid()


def test_stage_b_independent_authorization_and_late_k2(disk):
    root = disk/"synthetic-study"
    case = JOBS["release-b"]
    job = dict(case["job"], run_dir=str(disk))
    signed = {k:r["sha256"] for k,r in job["inputs"].items()}
    decisions = []
    basis = run.pin_decision(root, job, case["result"], signed_inputs=signed, commit=lambda *a:decisions.append(a))
    assert decisions == [("decision",basis)]
    b = dict(JOBS["stage-b"]["job"], run_dir=str(disk))
    kw = dict(signed_decision=basis, signed_study=REF["study"]["sha256"], signed_registry=REF["b_head"]["sha256"],
              allowed_jobs={"b-h000"}, signed_preflight=b["inputs"]["preflight"]["sha256"])
    assert list(run.verify_stage_b(root,b,**kw)) == ["b-h000"]
    with pytest.raises(ValueError):
        run.verify_stage_b(root,b,**(kw | dict(signed_registry=REF["held_head"]["sha256"])))
    seeds = run.document(disk,b["inputs"]["seeds"])
    for snapshot in GATE["k2"]:
        seeds["reference_evidence"] = dict(uncovered=[dict(logical_ref=r) for r in snapshot["uncovered"]])
        assert len(snapshot["completed"]) == 52 and run.failed_k2(seeds) == snapshot["failed_slots"]
    with pytest.raises(ValueError):
        run.pin_decision(root, job, case["result"], signed_inputs=dict(signed,jobs="e"*64), commit=lambda *a:None)


def test_post_b_extension_preserves_b_jobs_and_reports_at_phase_five():
    calls = []
    decisions = iter(("run_stage_b","extend_k1","finish"))
    def perform(phase, op):
        calls.append((phase,op))
        return dict(status="ok", reason=None, next=next(decisions) if op=="clause1" else "none")
    run.evaluation(perform)
    assert calls == [(4,"clause1"),(5,"stage_b"),(5,"polish"),(5,"clause1"),(4,"qualify"),
                     (4,"collect"),(4,"polish"),(5,"clause1"),(5,"report")]
    def held(phase, op):
        calls.append((phase,op))
        return run.blocked("a7_hold") if op=="a7" else dict(status="ok")
    calls.clear()
    assert run.study_sequence(held, controllers_enabled=False, review_a8=lambda r: {"question":"Q-10","gating_scope":"durable"})["reason"] == "a7_hold"
    assert calls[-1] == (0,"a7") and all(op not in ("preflight","author") for _,op in calls)


def test_native_wrapper_only_named_actions():
    rpc_case = next(c for c in fixtures.corpus("rpc") if c["id"] == "episode.start-valid")
    start = dict(rpc_case["input"]["params"], agent=dict(kind="native",cli="offline",model="m"))
    sample = json.loads((DATA/"rpc_act_example.json").read_bytes())
    obs = fixtures.recorded_observations()[0]
    eid = "e-00000001"
    params = dict(episode_id=eid, i=obs["status"]["calls_used"]+1, action={"type":"scan"})
    served = sample["response"]["result"]
    native = NativeTools(rpc=make_client([dict(method="episode.start",params=start,result=dict(episode_id=eid,observation=obs)),
                                        dict(method="play.act",params=params,result=served)]), start=start)
    for name, arguments in (("harness.probe_truth",{}),("scan",dict(type="harness.abort"))):
        with pytest.raises(ValueError):
            native.call(name,arguments)
    assert native.call("scan",{}) == served and eid not in str(served)


def test_fixed_witnesses_and_final_rung():
    refs = ["dev:031","dev:032","dev:063","dev:064","heldout:H000"]
    for rung in (600,1200,2400):
        initial = list(run.standard_cold_jobs(refs,rung))
        assert [r[-1] for r in initial[::2]] == [rung,60,60,rung,rung]
        assert initial[1][1] == "P_B"
        assert all(r[0] not in refs[1:3] for r in run.standard_cold_jobs(refs,rung,advancing=True))
    with pytest.raises(ValueError):
        list(run.standard_cold_jobs(refs,4800))


def test_q10_waits_at_a8_before_tuning():
    calls = []
    def perform(phase, operation):
        calls.append(operation)
        return dict(status="ok")
    assert run.study_sequence(perform, controllers_enabled=True, review_a8=lambda r: None) == run.blocked("missing_prereg_evidence")
    assert calls == ["dev","acceptance"]


def test_anchored_invocations_join_once_and_standalones_stay_private(disk):
    root = disk / "synthetic-study"
    vec = strict_loads((DATA/"recovery_vectors.json").read_bytes())
    original = vec["crashes"][-1]
    row = FILES[REF["b_head"]["path"]]["rows"][0]
    res = dict(original["journal"][0], job_id=row["job_id"],vendor=row["agent"]["cli"],seed_ref=row["seed_ref"])
    for sha, value in vec["blobs"].items():
        atomic_write(root/"blobs"/sha, value.encode())
    records = [res, original["expected_finish"]]
    for entry in vec["standalone"]:
        modified = dict(entry, invocation_id=2)
        if modified["rec"] == "finish":
            modified["attempt"] = dict(modified["attempt"], invocation_id=2)
        records.append(modified)
    atomic_write(root/"invocations.jsonl", b"".join(request_canon(r)+b"\n" for r in records))
    ledger = InvocationJournal(root, vendors=("offline","other"))
    # Keep the C0 episode wire shapes; the paid output is the original saved final-call submission.
    log = deepcopy(REF["logs"]["synthetic-study/e-00000001.jsonl"])
    header = log[0] | {k:row[k] for k in ("job_id","agent","config","seed_ref","seed_commitment")}
    step = log[1] | original["link"]["provenance"] | dict(i=res["i"], parsed=original["link"]["action"])
    for item in (header,step):
        validate("log", item)
    path = "e-00000001.jsonl"
    def write(rows):
        atomic_write(root/path, b"".join(request_canon(r)+b"\n" for r in rows))
    write([header,step,log[-1]])
    meta = json.loads((DATA/"run_manifest_example.json").read_bytes())
    def seal():
        return run.seal(root, meta, ledger=ledger, signed_registry=REF["b_head"]["sha256"],
                        signed_authority=REF["study"]["sha256"], log_paths=[path], commit=lambda *a:None)
    ref = seal()
    manifest = run.document(root,ref)
    assert manifest["invocations"] == dict(stage_b_reserved=1, shared_reserved=0, preflight_reserved=1)
    assert (root/"ledgers"/(manifest["ledger_sha"]+".jsonl")).read_bytes() == ledger.path.read_bytes()
    for bad in ([header, log[-1]], [header,step,step,log[-1]]):
        write(bad)
        with pytest.raises(ValueError):
            seal()
