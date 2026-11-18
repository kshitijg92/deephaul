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


def test_preflight_bindings(disk):
    ca = REF["launcher"]
    key = json.loads((disk/"synthetic-study/evidence/v1"/(ca["key"]+".json")).read_bytes())
    row = FILES[REF["held_head"]["path"]]["rows"][0]
    b = ca["canary"]
    run.check_canary(row, [b], key, instant(b["completed_utc"])+timedelta(days=7))
    for binding in (dict(b, passed=False), dict(b, launcher_key="1"*64),
                    dict(b, completed_utc="2020-01-01T00:00:00Z")):
        with pytest.raises(ValueError, match="preflight_failed"):
            run.check_canary(row, [binding], key, instant(b["completed_utc"]))


@pytest.fixture
def registration(disk):
    root = disk/"study"
    key = FILES["synthetic-study/evidence/v1/" + REF["launcher"]["model_key"] + ".json"]
    expert = {name:run.archive(root, "blobs", canon(["frozen",name]))
              for name in ("bundle", "configs")}
    design = {name:run.archive(root, "inputs", canon(["fixture",name])) for name in
              "rules constants engine frp launchers prompts adapters killtest statistics resources quota_projection seeds planners bounds oc preflight".split()}
    study = dict(FILES[REF["study"]["path"]], expert=expert, design=design)
    def archived(value):
        return run.archive(root, "inputs", canon(value))
    planners = {name: archived(["source", name]) for name in ("P_A", "P_B")}
    design.update(launchers=archived([archived(dict(key, model=m)) for m in study["model_ids"]]),
                  planners=archived(dict(planners, budget_s=study["budget_s"])),
                  tiny_suite=archived([["straight", REF["stub_openings"]["straight"]["fog"]]]),
                  bound_constants=archived(["constants"]),
                  a7=archived(dict(flagged=study["a7_flagged"], selected_scripts=study["selected_scripts"])))
    study.update(planner_codes=[v["sha256"] for v in planners.values()], suite_sha=design["tiny_suite"]["sha256"],
                 constants_hash=design["bound_constants"]["sha256"])
    checks = dict(frp=True, claude=True, codex=True)
    kwargs = dict(q10=study["q10"], frozen_expert=expert, signed_dev=REF["audit_source"], acceptance_passed=True, a7_released=True,
                  calibration=dict(claude=True,codex=True), enabled_checks=checks,
                  projections=dict(claude=timedelta(days=84),codex=timedelta(days=50)),
                  commit=lambda *a: None)
    return root, study, kwargs


def test_w1_06_study_projection_and_omission(registration):
    root, study, kwargs = registration
    checks = kwargs["enabled_checks"]
    assert run.freeze_study(root, study, **(kwargs | {"q10":None}))["reason"] == "missing_prereg_evidence"
    assert run.freeze_study(root, study, **(kwargs | {"enabled_checks":dict(checks,frp=False)}))["reason"] == "preflight_failed"
    assert run.freeze_study(root, study, **(kwargs | {"projections":{}}))["reason"] == "operational_hold"
    assert run.freeze_study(root, study, **(kwargs | {"frozen_expert":{}}))["reason"] == "missing_prereg_evidence"
    for field, changed in (("model_ids", study["model_ids"][::-1]), ("planner_codes", study["planner_codes"][::-1]),
                           ("constants_hash", "a"*64), ("suite_sha", "f"*64), ("budget_s", 2400),
                           ("a7_flagged", ["fog"])):
        with pytest.raises(ValueError, match="projection"):
            run.freeze_study(root, dict(study, **{field: changed}), **kwargs)
    with pytest.raises(SchemaError):
        run.freeze_study(root, {k:v for k,v in study.items() if k != "controllers"}, **kwargs)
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


def test_w1_04_registration_binds_actual_canary_ids(disk):
    original = FILES[REF["preflight_registry"]["path"]]
    root = disk / original["run_id"]
    row, = original["rows"]
    commits = {}
    args = dict(signed_parent=None, signed_study=None, membership={}, commit=commits.__setitem__)
    assert run.register(root, original, **args)["sha256"] == REF["preflight_registry"]["sha256"]
    assert row["agent"]["canary_run_id"] is row["canary_run_id"] is None
    agent = dict(row["agent"], canary_run_id="different")
    bad = dict(row, agent=agent, agent_tag="sha256:"+digest(canon(agent)), canary_run_id="registered")
    with pytest.raises(ValueError, match="canary registration mismatch"):
        run.register(root, dict(original, rows=[bad]), **args)
    with pytest.raises(SchemaError):
        run.register(root, dict(original, rows=[dict(row, phase=5, seed_ref="heldout:H000", purpose="stage_b")]),
                     **args)


def test_w1_12_qualification_tuple_across_heads(disk):
    original = FILES[REF["prestudy"]["path"]]
    row = next(r for r in original["rows"] if r["grant"]["kind"] == "random")
    root = disk / "qualification"
    batch = dict(original, run_id=root.name, rows=[dict(row, purpose="qualification")])
    args = dict(signed_study=None, membership={}, commit=lambda *a: None)
    head = run.register(root, batch, signed_parent=None, **args)["sha256"]
    for purpose in ("qualification", "policy"):
        more = dict(batch, parent_sha=head, rows=[dict(row, purpose=purpose, job_id="another")])
        with pytest.raises(ValueError, match="policy tuple"):
            run.register(root, more, signed_parent=head, **args)
    planner = next(r for r in original["rows"] if r["purpose"] == "planner")
    jobs = [dict(planner, job_id=j, purpose="qualification") for j in ("a", "b")]
    assert run.register(root, dict(batch, parent_sha=head, rows=jobs), signed_parent=head, **args)


def test_w1_05_06_enabled_controller_deployments_and_names(registration):
    root, study, kwargs = registration
    captures, packed = [], {}
    names = ["claude-1", "claude-2", "codex-1", "codex-2"]
    for name in names:
        capture = run.archive(root, "captures", ("# " + name + "\ndef make_policy(): pass\n").encode(), ".py")
        captures.append(dict(name="bundle/"+name, **capture))
        packed[name] = SimpleNamespace(bundle_sha=digest(canon([["policy.py", capture["sha256"]]])),
                                       kernel_source_sha=None, kernel_vendored_sha=None)
    index = dict(schema="deephaul.phase_evidence/0.2", kind="controllers", files=captures)
    inputs = study["design"]
    inputs["controllers"] = run.archive(root, "indices", canon(index))
    inputs["deployments"] = run.controller_deployments(root, inputs["controllers"], packed)
    study.update(controller_track="enabled", controller_reason=None)
    del study["controllers"]  # Derived in H3's signed index order.
    kwargs["enabled_checks"].update(controller=True, authoring=True)
    with pytest.raises(SchemaError):
        run.freeze_study(root, dict(study, controllers=names[::-1]), **kwargs)
    committed = run.freeze_study(root, study, **kwargs)
    assert run.document(root, committed)["controllers"] == names

    template, = FILES[REF["b_head"]["path"]]["rows"]
    deployed = packed[names[0]].bundle_sha
    agent = dict(kind="controller", name=names[0], policy_sha256=deployed, author=dict(vendor="claude", model="m"))
    key = FILES["synthetic-study/evidence/v1/" + REF["launcher"]["key"] + ".json"]
    base = dict(template, phase=4, purpose="policy", agent=agent, agent_tag="sha256:"+digest(canon(agent)))
    signed = dict(signed_parent=None, signed_study=committed["sha256"],
                  membership={base["seed_ref"]:base["seed_commitment"]}, commit=lambda *_: None)

    def register(agent, key_sha):
        launcher = run.archive(root, "evidence/v1", canon(dict(key, bundle_sha=key_sha)))
        row = dict(base, agent=agent, agent_tag="sha256:"+digest(canon(agent)), launcher_key=launcher["sha256"])
        batch = dict(schema="deephaul.job_registry/0.2", run_id=root.name, phase=4, rows=[row],
                     prereg_sha=committed["sha256"], parent_sha=None)
        return run.register(root, batch, **signed)

    assert register(agent, deployed)["sha256"]
    capture_sha = captures[0]["sha256"]
    for changed, key_sha in ((dict(agent, policy_sha256=capture_sha), deployed), (agent, capture_sha)):
        with pytest.raises(ValueError, match="deployment"):
            register(changed, key_sha)


def test_w1_07_external_audit_namespace_and_w1_06_named_summaries(disk):
    root = disk / "synthetic-study"
    audit_root = disk / REF["audit_source"]["run_id"]
    phase = FILES[REF["bound_index"]["path"]]
    local = {r["name"]: {k:r[k] for k in ("path","sha256")} for r in phase["files"]}
    nested = run.document(root, local.pop("audit_evidence"))
    audit_ref = run.archive(audit_root, "indices", canon(nested))
    op = {"operations": dict(ready=True, closed=False)}
    def prepare(source):
        return run.evidence_index(root, local, summaries=op, audit_source=source, audit_index=audit_ref)
    index = run.document(root, prepare(REF["audit_source"]))
    files = {item["name"]:item for item in index["files"]}
    assert run.document(root, files["operations"]) == op["operations"]
    assert run.document(root, files["audit_evidence"]) == nested
    same = "validation/P_A-straight-full"
    external = next(f for f in nested["files"] if f["name"] == same)
    assert files[same]["sha256"] != external["sha256"]
    with pytest.raises(SchemaError):
        prepare(dict(REF["audit_source"], manifest_sha=local["manifest"]["sha256"]))
    with pytest.raises(SchemaError):
        run.evidence_index(root, local, summaries={"operations": {"ready":True}})
    with pytest.raises(SchemaError):
        run.evidence_index(root, local, audit_source=REF["audit_source"])
    (audit_root / external["path"]).write_text("changed")
    with pytest.raises(ValueError, match="artifact digest"):
        prepare(REF["audit_source"])


def test_registered_phase_tools_dry_run_from_dev_through_extension_and_b(disk):
    import subprocess
    import sys

    def indexed(kind, **refs):
        obj = dict(schema="deephaul.phase_evidence/0.2", kind=kind,
                   files=[dict(name=name, **ref) for name, ref in sorted(refs.items())])
        return run.archive(disk, "dry-run", canon(obj))

    dev = JOBS["phase-zero"]
    a7 = GATE["a7_job"]
    clause = JOBS["release-b"]["job"]
    b_inputs = JOBS["stage-b"]["job"]["inputs"]
    closed = JOBS["post-b"]["job"]["inputs"]
    result_file = run.archive(disk, "dry-run", canon({"fixture":True}))
    a7_ref, release = indexed("a7", results=result_file), indexed("release")
    decision_sequence = iter(("inconclusive", "release-b", "post-b"))
    log = []
    staged = []
    consumed = []

    def prepare_job(phase, op):
        log.append((phase, op))
        if op == "dev":
            inputs, outputs = dev["job"]["inputs"], dev["result"]["outputs"]
        elif op == "acceptance":
            inputs = JOBS["held-registration"]["job"]["inputs"]
            outputs = dict(acceptance=indexed("acceptance", results=result_file))
        elif op == "polish":
            inputs = (a7["inputs"] if phase == 0 else
                      {"authority": b_inputs["study"], **{k:(closed if phase == 5 else clause["inputs"])[k]
                                                         for k in ("registry","seeds","jobs","evidence")}})
            outputs = {k:inputs[k] for k in ("seeds", "evidence")}
        elif op == "a7":
            inputs, outputs = a7["inputs"], dict(a7=a7_ref)
        elif op == "preflight":
            inputs = dict(dev["job"]["inputs"], a7=a7_ref, release=release)
            outputs = dict(preflight=b_inputs["preflight"])
        elif op == "author":
            inputs = dict(dev["job"]["inputs"], preflight=b_inputs["preflight"])
            outputs = dict(controllers=indexed("controllers", **{"bundle/"+n:result_file for n in ("a","b","c","d")}))
        elif op == "qualify":
            inputs = {k:clause["inputs"][k] for k in ("study","registry","seeds")}
            outputs = {k:clause["inputs"][k] for k in ("seeds","evidence")}
        elif op == "clause1":
            fixture = JOBS[next(decision_sequence)]
            inputs, outputs = fixture["job"]["inputs"], fixture["result"]["outputs"]
        elif op == "stage_b":
            inputs, outputs = b_inputs, JOBS["stage-b"]["result"]["outputs"]
        else:
            assert op == "report"
            inputs = dict(closed, decision=JOBS["post-b"]["result"]["outputs"]["decision"])
            outputs = dict(report=indexed("report", report=result_file))
        result = dict(status="ok", reason=None, outputs=outputs, next=(
            fixture["result"]["next"] if op == "clause1" else "finish" if op == "report" else "none"))
        staged.append(run.archive(disk, "fake-results", canon(result)))
        return dict(phase=phase, operation=op, run_dir=str(disk), inputs=inputs, output_path="dispatch.json")

    # Each fake module invocation runs in a fresh local process, using the exact job on disk.
    program = """
import json, os, sys
from pathlib import Path
artifact, module, flag, path = sys.argv[1:]
assert flag == "--job"
job = json.loads(Path(path).read_bytes())
data = Path(artifact).read_bytes()
dest = Path(job['run_dir']) / job['output_path']
tmp = dest.with_suffix('.tmp')
tmp.write_bytes(data)
os.replace(tmp, dest)
sys.stdout.buffer.write(data + b'\\n')
"""
    def runner(argv, **kwargs):
        _, module_flag, module, job_flag, path = argv
        assert module_flag == "-m" and module == "deephaul." + run.MODULES[log[-1][1]]
        return subprocess.run([sys.executable, "-I", "-c", program, disk/staged[-1]["path"],
                               module, job_flag, path], **kwargs)

    def barrier(phase, op):
        log.append((phase, op))
        return dict(status="ok")
    result = run.dispatch_study(prepare_job=prepare_job, local_barrier=barrier, runner=runner,
                                consume_result=lambda job, result: consumed.append((job["operation"], result["next"])),
                                controllers_enabled=True, review_a8=lambda r: {"question":"Q-10","gating_scope":"durable"})
    assert result["next"] == "finish"
    assert log == [(0, op) for op in ("dev","acceptance","expert_freeze","dev_convergence","frp_selection",
                  "collect","polish","a7","preflight","author","collect","polish","a7","script_selection")] + [
        (1,"preregister"), (2,"admit"), (2,"qualify"), (3,"commit"), (4,"collect"), (4,"polish"),
        (4,"clause1"), (4,"qualify"), (4,"collect"), (4,"polish"), (4,"clause1"),
        (5,"stage_b"), (5,"polish"), (5,"clause1"), (5,"report")]
    assert [op for op, state in consumed] == [op for phase, op in log if op in run.MODULES]


def test_heldout_policy_cohorts_match_registered_counts():
    from collections import Counter
    from deephaul.tools.check_spec_numbers import counts

    base = FILES[REF["study"]["path"]]
    study = dict(base, controller_track="enabled", controller_reason=None,
                 controllers=["a", "b", "c", "d"], selected_scripts=["expert", "b"])
    numbers = counts()

    def jobs(op, **kw):
        roster = list(run.heldout_policy_jobs(study, op, **kw))
        assert len(roster) == len(set(roster))
        return roster

    a = jobs("collect")
    assert Counter(row[3] for row in a) == dict(script=numbers["simple_policies"]+numbers["expert_sprint"],
        frp=numbers["frp"], controller=numbers["controllers"], diagnostic=numbers["oracle"])
    assert len(jobs("qualify")) == numbers["random_k1"]
    extension = jobs("collect", extension=True)
    assert all(r[0] >= "heldout:H096" and r[2] == "haul" for r in extension)
    assert {r[4] for r in extension if r[3] == "controller"} == {"b"}
    assert len(extension) + len(jobs("qualify", extension=True)) == (
        numbers["k1x_trajectories"] - numbers["k1x_haul_cold"] - numbers["k1x_polish"])
    b = jobs("stage_b")
    assert len(b) == numbers["stage_b_episodes"]
    assert {r[0] for r in b} == {f"heldout:H{i:03d}" for i in range(26)}
    assert {r[1:4] for r in b} == {("fog", "haul", "llm_step")}
    omitted = list(run.heldout_policy_jobs(base, "collect", sprint=False))
    assert len(omitted) == numbers["stage_a_non_sprint_policy_trajectories"] - numbers["controllers"]


def test_canary_renewal_uses_its_first_grant_across_restart(disk):
    from deephaul.core.types import Config
    row, = FILES[REF["b_head"]["path"]]["rows"]
    agent = row["agent"]
    key = FILES["synthetic-study/evidence/v1/" + row["launcher_key"] + ".json"]
    renewed = dict(key, os_image_sha="f"*64)
    sha = digest(canon(renewed))
    binding = dict(REF["launcher"]["model_canary"], canary_run_id="renewed", launcher_key=sha)
    first = instant(binding["completed_utc"])
    renewal = dict(job_id=row["job_id"], first_invocation_id=1, launcher_key=sha, canary_run_id="renewed")
    journal = InvocationJournal(disk / "renewal", vendors=(agent["cli"], "other"))
    args = dict(bindings=[binding], launcher=lambda _: renewed, run_start=first-timedelta(days=10),
                check_settings=lambda *_:None, renewals=[renewal], journal=journal)
    who = (row["job_id"], row["seed_ref"], agent["cli"], key["account"], agent["model"],
           agent["effort"], Config(**row["config"]))
    start = run.stage_grant_check({row["job_id"]:row}, **args, now=lambda:first)
    assert journal.reserve(now=first, purpose="step", i=1, job_id=row["job_id"], seed_ref=row["seed_ref"],
                           vendor=agent["cli"], account=key["account"], system_sha="0"*64, user_sha="0"*64,
                           before_grant=lambda n:start(*who,n))
    later = first + timedelta(days=8)
    resumed = run.stage_grant_check({row["job_id"]:row}, **args, now=lambda:later)
    resumed(*who, 2)
    with pytest.raises(ValueError, match="preflight_failed"):
        resumed(*who, 1)
