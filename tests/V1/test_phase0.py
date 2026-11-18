"""Offline phase-0 orchestration. The checking panel is entirely synthetic."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from deephaul.core.canon import log_record_hash
from deephaul.tools import phase0 as p


def fail(*args, **kwargs):
    pytest.fail("unexpected execution")


def invoke(root, name, *extra):
    return p.main([name, "--run-dir", str(root), *extra])


@pytest.fixture
def synthetic_membership(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    manifest = p.s.admission(generate=lambda *_: SimpleNamespace(attempt=0))
    for row in manifest["rows"]:
        row.update(qualification=dict(status="ok", reason=None), h_cold=100, ub_market=200, ub_list=200)
    p.write(root / "manifests/dev.json", manifest)
    for name in ("reset", "generate_world", "step"):
        monkeypatch.setattr(p.engine, name, fail)
    monkeypatch.setattr(p.s, "server", fail)
    return root


def factory(tmp, *, rung, cadence, singleton):
    config = p.read(p.s.PACKAGE / "baselines/frp_config.json")
    config.update(zip(("particles", "beam", "outer", "inner"), config["ladder"][rung], strict=True))
    config.update(cadence=cadence, singleton=singleton)
    # Match B3's merged encoding (tests/B3/dev_panel.py deploy_cadence).
    config["scan_policy"] = "voi" if cadence is None else "never" if cadence == "never" else {"cadence": cadence}
    source = tmp / "source"
    p.write(source / "frp_config.json", config)
    (source / "policy.py").write_text("def make_policy(): return None\n")
    # Real H3 packaging, with an inert policy. No policy process is launched.
    return p.build_bundle(tmp / "bundle", api=p.build_api(tmp / "runtime"), submission=source,
                          rules=p.ROOT / "docs/RULES.md", api_doc=p.ROOT / "docs/API.md",
                          kernel=p.s.PACKAGE / "planners/a/trip_kernel.py").root


def score(haul):
    return dict(haul=haul, outcome="arrived" if haul else "abandoned", tick=1, calls=1,
                actions_sha=p.s.digest(b"synthetic actions"))


def test_frozen_grid_and_fixture_gate(monkeypatch, tmp_path):
    with p.public_api(tmp_path):
        grid = p.expert_grid()
        assert len(grid) == len({r["config_sha256"] for r in grid}) == 384
    seen = []
    def reject(args, **kwargs):
        seen.append(args)
        return SimpleNamespace(returncode=1, stdout="low return reserve", stderr="")
    monkeypatch.setattr(p.subprocess, "run", reject)
    with pytest.raises(ValueError, match="B2 policy fixtures"):
        p.fixture_gate()
    assert len([arg for arg in seen[0] if "::test_fixture_" in arg]) == 5


def test_expert_order_validation_resume_and_status(synthetic_membership, monkeypatch):
    root = synthetic_membership
    with p.public_api(root):
        grid = p.expert_grid()[:4]
    monkeypatch.setattr(p, "expert_grid", lambda: grid)
    monkeypatch.setattr(p, "fixture_gate", lambda: "six fixtures passed")
    def local(i, v, r):
        return score((10, 10, 1, 0)[r["index"]] if v == "fog" else (0, 1, 10, 10)[r["index"]])
    monkeypatch.setattr(p, "local_expert", local)
    attempted = []
    def control(session, ep, work):
        assert session.registered[ep.key]["purpose"] == "tuning"
        attempted.append(ep.key)
        if len(attempted) == 2:
            raise RuntimeError("power cut")
        return dict(score=local(ep.slot, ep.variant, grid[int(ep.key.split("-")[1])]), entry={}, files={})
    monkeypatch.setattr(p, "measured", control)
    with pytest.raises(RuntimeError, match="power cut"):
        invoke(root, "tune-expert", "--seeds", "0-1")
    assert invoke(root, "status", "--workers", "2") == 0
    before = p.read(root / "phase0/status/manifest.json")["commands"]["tune-expert"]
    assert before["state"] == "interrupted" and before["remaining"] == 21
    assert invoke(root, "tune-expert", "--seeds", "0-1") == 0
    path = root / "phase0/tune-expert"
    result = p.read(path / "result.json")
    expected = dict(fog=grid[0]["config_sha256"], full=grid[2]["config_sha256"])
    assert result["selected"] == expected
    assert result["patch"] == p.read(path / "expert-selected.patch.json") == [
        {"op": "replace", "path": "/selected", "value": expected}]
    assert [r["candidate"] for r in result["table"]] == [r["config_sha256"] for r in grid]
    assert result["table"][0]["fog"] == dict(total=20, arrivals=2)
    assert attempted.count(attempted[0]) == 1 and attempted.count(attempted[1]) == 2
    assert len(list((root / "registries").glob("*.json"))) == 1
    grid_rows, _ = p.run.registry(path / "grid", result["grid_registration"]["registry_sha"])
    assert len(grid_rows) == 16 and all(r["purpose"] == "tuning" for r in grid_rows.values())
    monkeypatch.setattr(p, "local_expert", fail)
    monkeypatch.setattr(p, "measured", fail)
    assert invoke(root, "tune-expert", "--seeds", "0-1", "--workers", "2") == 0
    assert invoke(root, "status") == 0
    status = p.read(root / "phase0/status/manifest.json")
    assert status["commands"]["tune-expert"]["remaining"] == 0 and status["seeds"] == [0, 1]
    assert status["bundle_shas"] and status["config_shas"] and status["status_cpu_ns"] > 0
    with pytest.raises(ValueError, match="inputs changed"):
        invoke(root, "tune-expert", "--seeds", "0")
    assert p.read(path / "manifest.json")["state"] == "complete"


def test_control_mismatch_never_selects(synthetic_membership, monkeypatch):
    root = synthetic_membership
    with p.public_api(root):
        record = p.expert_grid()[0]
    monkeypatch.setattr(p, "expert_grid", lambda: [record])
    monkeypatch.setattr(p, "fixture_gate", lambda: True)
    monkeypatch.setattr(p, "local_expert", lambda *args: score(1))
    monkeypatch.setattr(p, "measured", lambda *args: dict(score=dict(score(1), actions_sha="x"), entry={}, files={}))
    with pytest.raises(ValueError, match="control differs"):
        invoke(root, "tune-expert", "--seeds", "1")
    assert not (root / "phase0/tune-expert/expert-selected.patch.json").exists()


@pytest.mark.parametrize("pairs,expected", [
    ([(0, 100), (0, 101), (1, 200)], 0),
    ([(0, 100), (1, 100), (1, 101)], 1),
    ([(100, 100), (102, 100), (102, 102)], 2),
    ([(10**22, 100), (101*10**20+1, 99), (0, 0)], 1),
])
def test_adjacent_integer_totals(pairs, expected):
    table = [dict(candidate=i, fog=dict(total=a), full=dict(total=b)) for i,(a,b) in enumerate(pairs)]
    assert p.ladder_choice(table) == expected


def test_rung_and_cadence_cli(synthetic_membership, monkeypatch):
    root = synthetic_membership
    monkeypatch.setattr(p, "load_factory", lambda path: factory)
    def measured(session, ep, work):
        bundle = ep.deploy.verify(root)
        cfg = p.read(bundle / "submission/frp_config.json")
        grant = session.registered[ep.key]
        assert grant["agent"]["bundle_sha256"] == ep.deploy.bundle_sha and grant["purpose"] == "tuning"
        if ep.role == "ladder":
            h = (0, 100, 101)[[16,24,48].index(cfg["particles"])]
        else:
            assert cfg["particles"] == 24
            h = int(cfg["cadence"] == "never") if ep.variant == "full" else 1
        return dict(score=score(h), entry={}, files={})
    monkeypatch.setattr(p, "measured", measured)
    for name in ("frp-ladder", "frp-cadence"):
        assert invoke(root, name, "--workers", "2", "--seeds", "0-1") == 0
    ladder = p.result_of(root, "frp-ladder", [0,1])
    assert ladder["selected"] == 1 and len(ladder["table"]) == 3
    assert ladder["bundle_sha"] == ladder["table"][1]["deployment"]["bundle_sha"]
    cadence = p.result_of(root, "frp-cadence", [0,1])
    assert cadence["selected"] == dict(full="never", fog=24)
    assert [r["candidate"] for r in cadence["table"]] == list(p.CADENCES)
    assert len({r["deployment"]["bundle_sha"] for r in cadence["table"]}) == 6
    manifest = p.read(root / "phase0/frp-cadence/manifest.json")
    assert manifest["cpu_ns"] > 0 and manifest["contract"]["seeds"] == [0,1]
    assert manifest["cpu_affinity"] and set(manifest["contract"]["trees"]) == set(p.TREES)
    monkeypatch.setattr(p, "measured", fail)
    assert invoke(root, "frp-cadence", "--seeds", "0-1") == 0
    with pytest.raises(ValueError):
        invoke(root, "frp-ladder", "--seeds", "64")
    with pytest.raises(ValueError, match="matching tuning panel"):
        p.result_of(root, "frp-ladder", p.TUNING)


def test_recovery_retains_unmeasured_prefix_keeps_completed_log(tmp_path, monkeypatch):
    eid = "e-00000001"
    ep = p.Episode("ladder-0-full-000", 0, "full", "ladder", None)
    session = SimpleNamespace(root=tmp_path, head="head", extra=[],
                              registered={ep.key: dict(job_id=ep.key, agent={}, config={}, seed_ref=ep.ref)})
    ended = False
    @contextmanager
    def server(*args):
        yield lambda method, params: (dict(episode_id=eid) if method == "episode.start" else
                                      dict(done=ended, calls=3))
    monkeypatch.setattr(p.s, "server", server)
    log = tmp_path / (eid + ".jsonl")
    log.write_bytes(b"durable prefix")
    work = tmp_path / "work"
    p.recover_partial(session, ep, work)
    assert not log.exists()
    assert next((work / "interrupted").rglob(log.name)).read_bytes() == b"durable prefix"
    ended = True
    log.write_bytes(b"durable final")
    p.write(tmp_path / "metrics" / (eid + ".json"), {})
    p.recover_partial(session, ep, work)
    assert log.read_bytes() == b"durable final"


def test_checker_final_barrier_on_synthetic_logs(synthetic_membership, monkeypatch):
    root = synthetic_membership
    snapshot = p.read(root / "manifests/dev.json")
    dirs = {}
    for role in ("expert", "voi", "singleton", "cadence"):
        directory = root / "fixture-bundles" / role
        p.write(directory / "submission/config.json", role)
        dirs[role] = p.deployment(root, directory, p.s.digest(p.canon(role)))
    def seed_result(name, result):
        j = p.Journal(root, name)
        contract = dict(**p.revision(), seeds=list(p.TUNING))
        j.start(contract)
        j.record(contract, "complete", result=p.s.save(root, result))
    refs = dict(seeds=p.s.save(root, snapshot), evidence={})
    seed_result("tune-expert", dict(deployments=dict.fromkeys(p.s.VARIANTS, asdict(dirs["expert"])), convergence=refs))
    seed_result("frp-ladder", dict(selected=0, bundle_sha=dirs["voi"].bundle_sha,
                                   table=[dict(deployment=asdict(dirs["voi"]))]))
    seed_result("frp-cadence", dict(selected=dict.fromkeys(p.s.VARIANTS, 24), rung=0, voi_bundle_sha=dirs["voi"].bundle_sha,
                                    table=[dict(candidate=24, deployment=asdict(dirs["cadence"]))]))
    monkeypatch.setattr(p, "restore", lambda root, snap, evidence, slots: p.s.MeasuredRun(root, snap))
    monkeypatch.setattr(p, "pack_frp", lambda *args, **kwargs: dirs["singleton"])
    final_template = p.ordinary_loads((p.s.PACKAGE / "testing/fixtures/log_example.jsonl").read_bytes().splitlines()[-1])
    def measured(session, ep, work):
        row = session.registered[ep.key]
        eid = "e-" + p.s.digest(ep.key.encode())[:8]
        tip = "0"*64
        hdr = dict(rec="header", **{k: row[k] for k in ("config","job_id","agent","seed_ref","seed_commitment")},
                   run_id=root.name, episode_id=eid, prev=tip)
        hdr["hash"] = log_record_hash(hdr)
        # An oracle alone beats cold. It must initiate rescue and appear in check 3.
        h = dict(expert=80, frp=95, oracle=105 if ep.slot == 64 else 95, true=100, cadence=90)[ep.role]
        final = dict(final_template, calls=1, haul=h, outcome="arrived", prev=hdr["hash"])
        final["hash"] = log_record_hash(final)
        path = eid + ".jsonl"
        (root / path).write_bytes(p.canon(hdr) + b"\n" + p.canon(final) + b"\n")
        report = dict(ok=True, status="valid_final", log=path, checks=1, first_divergence=None)
        reported = dict(i=1, ess=2, proposals=3, accepted=1, rebuilds=0, completions=2, guard_hits=0)
        metric = dict(episode_id=eid, final_hash=final["hash"], config_sha=ep.deploy.config_sha,
                      bundle_sha=ep.deploy.bundle_sha, cpu_ns=100, calls=[dict(reported=reported)])
        name = f"metrics/{eid}.json"
        p.write(root / name, metric)
        files = {"validation/"+ep.key: p.s.save(root, report),
                 "metrics/"+ep.key: dict(path=name, sha256=p.s.digest(p.canon(metric)))}
        if row["grant"]["kind"] == "diagnostic":
            files["grant/"+ep.key] = p.s.save(root, dict(job_id=ep.key, projection=row["agent"]["oracle"],
                                                        bundle_sha=ep.deploy.bundle_sha, reads=[], init_sha=tip))
        entry = dict(job_id=ep.key, log=path, seed_ref=ep.ref, mode="haul", status="final",
                     metrics_sha=files["metrics/"+ep.key]["sha256"], final_hash=final["hash"])
        return dict(score=score(h), entry=entry, files=files)
    calls = []
    def polish(session, row, logs, *, stage, new_job_ids):
        assert stage == "A" and len(logs) == len(new_job_ids) == 10
        calls.append(row["logical_ref"])
        return dict(row, h_ref=max(row["h_cold"], *(log[-1]["haul"] for log in logs))), []
    monkeypatch.setattr(p, "measured", measured)
    monkeypatch.setattr(p.s, "polish_slot", polish)
    p.write(root / "phase0/calibration.json", [dict(event="arrival", predicted=.9, actual=True)])
    p.write(root / "phase0/offline-controls.json", True)
    assert invoke(root, "checking") == 0
    result = p.read(root / "phase0/checking/result.json")
    report = result["report"]
    assert report["release"] and report["cold_reference"]["slots"] == ["dev:064"]
    assert report["selected_scripts"] == ["expert", "expert"] and report["flagged"] == []
    assert report["agents"]["frp"]["fog"]["hauls"] == [95]*64
    assert report["agents"]["expert/rules+hazards"]["full"]["hauls"][0] == 105
    assert report["strength"]["variants"]["fog"]["cadence_pass"]
    assert len(calls) == 64 and len(p.Journal(root,"checking").items("episode/")) == 640
    assert p.run.document(root, result["inputs"]["jobs"])["reference_set_hash"] == report["ref_frozen_hash"]
    assert p.read(root / "phase0/checking/a7.json") == report
    monkeypatch.setattr(p, "measured", fail)
    monkeypatch.setattr(p.s, "polish_slot", fail)
    assert invoke(root, "checking") == 0
    assert p.read(root / "phase0/checking/result.json") == result


def test_convergence_escalates_existing_colds_preserving_witnesses(synthetic_membership, monkeypatch):
    root = synthetic_membership
    manifest = p.read(root / "manifests/dev.json")
    anchors = p.s.save(root, {"fog": [0]*8, "full": [0]*8})
    files = {"random/"+r["logical_ref"]: anchors for r in manifest["rows"]}
    session = SimpleNamespace(root=root, files=files, evidence=lambda: p.s.index(root, "evidence", files), planner=fail)
    monkeypatch.setattr(p, "restore", lambda *args: session)
    checked, renewed = [], []
    def compare(session, snapshot, slots):
        checked.append(list(slots))
        return len(checked) == 2
    def qualify(session, row, budget, scores):
        assert budget == 1200 and scores == p.run.document(root, anchors)
        renewed.append(row["source_index"])
        return dict(row, h_cold=111)
    monkeypatch.setattr(p.s, "reached_convergence", compare)
    monkeypatch.setattr(p.s, "qualify_slot", qualify)
    j = p.Journal(root, "tune-expert")
    result = p.dev_convergence(j, manifest, {})
    revised = p.run.document(root, result["seeds"])
    assert result["budget_s"] == 1200 and checked == [list(range(24))]*2
    assert renewed == [*range(32), *range(64, 128)]
    assert revised["rows"][33] == manifest["rows"][33]
    assert revised["rows"][0]["h_cold"] == 111 and manifest["rows"][0]["h_cold"] == 100
    assert revised["parent_sha"] == p.read(root / "phase0/tune-expert/convergence-600.json")["seeds"]["sha256"]


def test_dev_index_and_planner_budget(tmp_path):
    row = dict(logical_ref="dev:000", planner_runs=[dict(job_id="planner")])
    refs = {k: p.s.save(tmp_path, [1]) for k in ("random/dev:000", "validation/planner")}
    expected = p.s.index(tmp_path, "evidence", refs)
    assert p.dev_index(tmp_path, None, dict(rows=[row])) == expected
    assert p.read(tmp_path / "phase0/dev-evidence.json") == expected
    plan = dict(job_id="planner", budget_s=600, result=dict(cpu_s=600))
    p.check_budgets(dict(planner_runs=[plan]))
    plan["result"]["cpu_s"] = 600.001
    with pytest.raises(ValueError, match="budget"):
        p.check_budgets(dict(planner_runs=[plan]))


def test_completed_planner_restores_both_replay_links(tmp_path):
    journal = p.Journal(tmp_path, "checking")
    session = SimpleNamespace(files={}, logs={})
    record = dict(job_id="synthetic", budget_s=300, result=dict(cpu_s=1))
    def search(ref, cfg, name, budget, **options):
        for variant in p.s.VARIANTS:
            session.files["validation/" + variant] = {"path": variant}
            session.logs[variant] = {"log": variant}
        return record, {"actions": []}
    session.planner = search
    args = ("dev:000", p.engine.make_config(), "P_B", 300)
    p.checkpoint_planners(journal, session)
    expected = session.planner(*args, phase="polish")
    resumed = SimpleNamespace(files={}, logs={}, planner=fail)
    p.checkpoint_planners(p.Journal(tmp_path, "checking"), resumed)
    assert resumed.planner(*args, phase="polish") == expected
    assert (resumed.files, resumed.logs) == (session.files, session.logs)
    assert journal.usage()[0] == 1


def test_default_b3_handoff(monkeypatch, tmp_path):
    import tests.B3.dev_panel as dev_panel
    monkeypatch.setattr(dev_panel, "deploy", lambda path, rung: ("voi", rung))
    monkeypatch.delattr(dev_panel, "deploy_cadence", raising=False)
    assert p.default_factory(tmp_path, rung=2, cadence=None, singleton=False) == ("voi", 2)
    with pytest.raises(ValueError, match="bundle-factory"):
        p.default_factory(tmp_path, rung=0, cadence=24, singleton=False)
    monkeypatch.setattr(dev_panel, "deploy_cadence", lambda path, d, rung: (d, rung), raising=False)
    assert p.default_factory(tmp_path, rung=1, cadence="never", singleton=False) == ("never", 1)
    assert p.default_factory(tmp_path, rung=1, cadence=None, singleton=True) == ("voi", 1)
