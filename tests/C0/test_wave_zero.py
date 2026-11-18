"""Wave-0 delivery checks and patched wire contracts."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from deephaul.core import constants as C
from deephaul.core.hashing import canon, obs_hash, state_hash
from deephaul.core.parse import parse_envelope, apply_envelope_notes
from deephaul.core.types import Config, SchemaError
from deephaul.core.wire import enrich_observation, state_delta, public_reply
from deephaul.schemas.validate import validate, validate_action
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import corpus, tiny_world, tiny_world_cases, tiny_world_spares

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "deephaul/testing/fixtures"


def test_original_setting_and_generated_document_bytes(tmp_path):
    banned = [bytes.fromhex(x).decode() for x in (
        "6d6f746865726c6f6164", "6d617273", "646576696c", "64656d6f6e",
        "69726f6e69756d", "62726f6e7a69756d", "73696c76657269756d", "676f6c6469756d",
        "706c6174696e756d", "65696e737465696e69756d", "656d6572616c64", "72756279",
        "6469616d6f6e64", "616d617a6f6e697465")]
    subprocess.run([sys.executable, "-m", "deephaul", "generate-rules", "--docs", str(tmp_path)],
                   cwd=ROOT, check=True)
    for name in ("RULES.md", "API.md", "rules_manifest.json"):
        assert (tmp_path / name).read_bytes() == (ROOT / "docs" / name).read_bytes(), name
    files = [*(ROOT / "deephaul").rglob("*"), *(ROOT / "spec_checks").rglob("*"), *(ROOT / "tests").rglob("*.py"), ROOT / "docs/RULES.md", ROOT / "docs/API.md"]
    for path in files:
        if path.is_file() and "__pycache__" not in path.parts:
            data = path.read_bytes().lower()
            assert not any(b.encode() in data for b in banned), path


def test_schema_ids_and_stdlib_startup(tmp_path):
    # -S excludes site-packages, so both imports must succeed without NumPy.
    subprocess.run([sys.executable, "-S", "-B", "-c", """
import sys
from deephaul.core.canon import canon
from deephaul.schemas.validate import validate
assert canon(["Å"]) == '["Å"]'.encode()
validate("deephaul.action/0.2", {"type": "scan"})
assert "numpy" not in sys.modules
"""], cwd=ROOT, check=True)
    from deephaul.schemas.validate import _audit, _load
    for path in (ROOT / "deephaul/schemas").glob("*.schema.json"):
        stem = path.name.removesuffix(".schema.json")
        document = json.loads(path.read_bytes())
        assert document["$id"] == f"deephaul.{stem}/0.2"
        for name in (path.name, stem, document["$id"]):
            assert _load(name) == document
    with pytest.raises(ValueError, match="unsupported schema keywords"):
        _audit({"properties": {"option": {"format": "unknown"}}})


def test_package_markers_and_cli_unavailable(monkeypatch, capsys):
    import ast
    from deephaul import __main__ as cli
    for path in (ROOT / "deephaul").rglob("__init__.py"):
        assert not any(isinstance(node, (ast.Import, ast.ImportFrom))
                       for node in ast.walk(ast.parse(path.read_text())))
    monkeypatch.setitem(cli.COMMANDS, "server", "deephaul.server.wave_zero_missing")
    assert cli.main(["server"]) != 0


@pytest.mark.parametrize("n", (1, 9999, 10000, 65535))
def test_canonical_commit_grammar(n):
    ident = f"p-{n:04d}"
    for family in ("move_to", "return_to_base"):
        accepted = dict(type=family, plan_id=ident, confirm=True)
        assert validate_action(accepted, Config()) is None
        for invalid in [dict(accepted, plan_id=bad) for bad in
                        ("p-0000", "p-00001", "p-65536", ident + "\n", "p-０１２３")]:
            assert validate_action(invalid, Config()) is not None
        for field in ("x", "y", "objective", "avoid_flagged"):
            assert validate_action({**accepted, field: 0}, Config()) is not None


def test_config_profile_and_semantic_refusals():
    for name in ("default", "default-a4", "tiny-charge-gap"):
        prof = C.profile(name)
        for i, mode in enumerate(("haul", "sprint")):
            cfg = E.make_config(mode, profile=name, call_cap=65535, view_radius=max(prof.width,prof.height))
            assert cfg.tick_budget == prof.budgets[i][0]
            validate("config", asdict(cfg))
            bad = dict(asdict(cfg), view_radius=max(prof.width,prof.height)+1)
            with pytest.raises(SchemaError):
                validate("config", bad)
    for overrides in ({"call_cap": True}, {"tick_budget": False}, {"view_radius": False}, {"tick_budget": 0},
                      {"call_cap":65536}, {"rules_version":"dh-0.2"}, {"profile":"missing"},
                      {"unknown":1}, {"action_set":"batch"}):
        with pytest.raises(ValueError):
            E.make_config(**overrides)
    cfg = E.make_config(action_set="primitive", profile="default-a4")
    with pytest.raises(ValueError):
        E.reset(0,cfg)
    assert validate_action({"type":"buy", "item":"stock"}, cfg) is not None
    state = E.initial_state(E.reset(0, Config()).world, cfg)
    for action in ({"type":"buy", "item":"punch"}, {"type":"moves", "seq":"DD"}, {"type":"return_to_base"}):
        assert validate_action(action, cfg) is None
        next_state, reply = E.step(state, action)
        assert reply["error"] == "not_available" and next_state.invalid_streak == 0


def test_parser_recovery_strict_numbers_notes_and_arrays():
    cfg = Config()
    good = '{"action":{"type":"scan"}}'
    for raw in (f'[{good}]', f'[{good},[0,{good}]]', '{"action":{"type":"scan","seq":"D\\n"}}',
                '{"action":{"type":"buy","item":"refuel","qty":1.00000000000000000000001}}',
                '{"action":{"type":"scan"},"\\udcff":5}'):
        assert parse_envelope(raw,cfg) == dict(action=None, notes=None, valid=False, error="invalid_envelope")
    assert parse_envelope(f'[{good}] {good} [{{"action":{{"type":"end_run"}}}}]',cfg)["action"] == {"type":"scan"}
    assert parse_envelope('unmatched [ '+good,cfg)["valid"]
    assert parse_envelope(f'In prose "{good}"',cfg)["valid"]
    assert parse_envelope('{"action":{"type":"buy","item":"refuel","qty":123000e-3}}',cfg)["action"]["qty"] == 123
    raw = '{"action":{"type":"buy","item":"refuel"},"notes":""}'
    assert E.step(E.reset(0,cfg),parse_envelope(raw,cfg)["action"])[1]["ok"] is False
    assert apply_envelope_notes("keep",raw,cfg) == ""


def test_terminal_preview_carries_forfeiture_and_delta():
    cfg = E.make_config(profile="tiny-stub", call_cap=10000)
    initial = E.initial_state(tiny_world("stub"),cfg)
    state = replace(initial,calls=9999,rig=replace(initial.rig,cargo=(1,0,0,0,0,0)))
    done, preview = E.step(state,dict(type="return_to_base"))
    assert preview["plan_id"] == "p-10000" and done.plan is None
    assert preview["end"] == {"e":"end","outcome":"call_cap"} and preview["cargo_lost"] == {"h":1}
    validate("preview", preview)
    assert public_reply(preview) is preview
    assert state_delta(state, done)["cargo"] == {"h":-1}
    assert done.ledger.ore_lost == (1,0,0,0,0,0)
    assert enrich_observation(E.observe(done), public_reply(preview))["last_receipt"] == preview
    for key in ("end", "cargo_lost"):
        with pytest.raises(SchemaError):
            validate("preview", {k:v for k,v in preview.items() if k != key})


def test_hot_scan_and_empty_depot_sale():
    state = dict(tiny_world_cases(backend=E))["hot-kit"]
    state = replace(state, rig=replace(state.rig, hull=1))
    done, receipt = E.step(state, {"type":"scan"})
    assert done.outcome == "destroyed" and done.scan_index == state.scan_index
    assert receipt["d"]["ticks"] == C.SCAN_TICKS and receipt["d"]["fuel"] == -C.SCAN_FUEL
    assert [e["e"] for e in receipt["events"]] == ["heat", "end"]
    state = E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub"))
    assert E.haul(state) == 0 and E.probe_truth(state,"D")["fuel_to_surface"] == 0
    done, receipt = E.step(state, {"type":"moves","seq":"DDDDD"})
    validate("receipt_full",receipt)
    assert receipt["events"][-2] == {"e":"sell","market":"depot","lines":[],"credits":0}
    assert E.haul(done) == state.rig.credits


def test_descriptor_interval_and_conformance_index():
    cases, spares = tiny_world_cases(backend=E), tiny_world_spares(backend=E)
    assert len(cases) == 40 and len(spares) == 8 and tuple(k for k,_ in spares) == C.SPARE_NAMES
    for name, state in cases + spares:
        if name == "late-upgrades":
            assert (state.calls, state.tick, state.rig.y, state.rig.tiers[2]) == (2, 5, 4, 4)
            assert state.ledger.credits_spent == 16 and sum(state.ledger.ore_mined) == 1
            continue
        if name == "excavated":
            assert state.calls == 1 and state.ledger.fuel_burned > 0 and state.max_depth > state.rig.y
            continue
        assert (state.calls,state.scan_index,state.invalid_streak,state.know_rev) == (0,0,0,0)
        assert state.plan is None and state.max_depth == state.rig.y and state.outcome == "running"
        assert E.haul(state) == 0 and not any(state.ledger.ore_mined) and state.ledger.credits_earned == 0
        assert state.terrain[state.rig.y,state.rig.x] in (1,10)
        assert not (state.know.ore_k[state.know.terrain_k == 0]).any()
    assert state_hash(spares[0][1]) == state_hash(tiny_world_spares(backend=E)[0][1])
    expected_kinds = {"action","event","rpc","log","terminal","boundaries","regressions","observation",
                      "hash","path","long_macro","route_merge"}
    assert set(json.loads((DATA/"corpus.json").read_bytes())) == expected_kinds
    for kind in expected_kinds:
        cases = corpus(kind)
        assert cases and len({c["id"] for c in cases}) == len(cases)
        assert all(c.keys() == {"id","input","expected"} for c in cases)
    with pytest.raises(KeyError):
        corpus("missing")


def test_phase_job_and_result():
    inputs = {key: {"path": key+".json", "sha256": "a"*64} for key in ("study","registry","seeds")}
    job = dict(phase=2, operation="qualify", run_dir="runs/test", inputs=inputs, output_path="snapshot.json")
    result = dict(status="ok", reason=None, outputs=dict(seeds=inputs["seeds"], evidence=inputs["registry"]), next="none")
    for name, record in (("phase_job", job), ("phase_result",result)):
        validate(name,record)
        with pytest.raises(SchemaError):
            validate(name,dict(record,extra=True))
    for bad in (dict(job, operation="launch"),dict(job,inputs={"file":{"sha256":"b"*64}})):
        with pytest.raises(SchemaError):
            validate("phase_job",bad)
    with pytest.raises(SchemaError):
        validate("phase_result", dict(result,next="extend"))


def test_complete_recorded_examples_and_render_hashes():
    from deephaul.core import engine as E
    example = json.loads((DATA/"obs_example.json").read_bytes())
    validate("observation",example)
    assert example["last_receipt"]["action"] == "scan"
    rpc = json.loads((DATA/"rpc_act_example.json").read_bytes())
    assert rpc["request"]["params"]["i"] == example["status"]["calls_used"]
    assert rpc["response"]["result"]["observation"] == example
    assert rpc["response"]["result"]["reply"] == example["last_receipt"]
    for error in json.loads((DATA/"rpc_protocol_examples.json").read_bytes())["errors"]:
        validate("rpc_error",error)
    for key,value in json.loads((DATA/"probe_example.json").read_bytes()).items():
        validate("probe_"+key,value)
    for name, row in json.loads((DATA/"golden_hashes.json").read_bytes())["renderings"].items():
        obs = row["value"]
        kv = E.decode_obs(obs)
        expected = enrich_observation(E.render(kv, "ascii_json" if "ascii" in name else "json"), obs["last_receipt"])
        assert expected == obs and obs_hash(expected) == row["digest"]


def test_strict_provenance_and_probe_shapes():
    rows = [json.loads(line) for line in (DATA/"log_example.jsonl").read_text().splitlines()]
    step = rows[1]
    method = "play.act"
    params = dict(episode_id=rows[0]["episode_id"], i=step["i"], action=step["parsed"])
    assert step["request_sha"] == sha256(canon([method, params])).hexdigest()
    cli = next(c["input"]["params"]["provenance"] for c in corpus("rpc") if c["id"] == "harness.act-valid")
    synthetic = {k:step[k] for k in cli}
    validate("call_provenance", synthetic)
    validate("call_provenance", dict(synthetic,raw='{"action":null}',valid=False,
                                    runner=dict(error="crash", raw=None, bytes_sha=None)))
    for invalid in (dict(synthetic, retries=1), dict(cli,usage_missing=True),
                    dict(cli,runner={"error":"timeout"}),dict(cli,quota={"five_hour":{}, "seven_day":None})):
        with pytest.raises(SchemaError):
            validate("call_provenance",invalid)
    validate("runner_probe_response", {"id":3,"result":{"p_hazard":0.2},"error":None})
    row = next(c["input"] for c in corpus("log") if c["id"].startswith("probe") and c["expected"]["valid"])
    validate("log_probe",dict(row,answers=dict(p_hazard=0.2,hold_value=None,fuel_to_surface=None)))
    with pytest.raises(SchemaError):
        validate("log_probe",dict(row,answers={"p_hazard":0.2}))


def test_synthetic_parser_examples_and_manifest_snapshots():
    for case in json.loads((DATA/"parser_examples.json").read_bytes()):
        assert parse_envelope(case["input"],Config()) == case["expected"]
    manifest = json.loads((DATA/"seed_manifest_example.json").read_bytes())
    member = manifest["rows"][0]
    logical = member["logical_ref"]
    membership = [[member[k] for k in ("logical_ref", "source_index", "seed_commitment", "world_attempt")]]
    assert manifest["membership_sha"] == sha256(canon(membership)).hexdigest()
    committed = "a"*64
    evidence = dict(audit_source=dict(run_id="dev",manifest_sha=committed,registry_sha=committed,authority_sha=committed),reset_audit_sha=None,membership_sha=manifest["membership_sha"], tiny_report_sha=committed, independence_sha=committed,
                    certification_sha=None, reached_slots=[logical], cold_violations_A=[logical],
                    cold_violations_B=[], trajectories=["g1"],
                    uncovered=[dict(logical_ref=logical, job_id="g1", variant="fog", final_hash=committed, haul=50)])
    updated = dict(manifest,parent_sha=sha256(canon(manifest)).hexdigest(),reference_evidence=evidence)
    validate("seed_manifest",updated)
    bounds = dict(start=None,ore_counts=[0]*6, prices=[12,25,42,105,80,280], reset_hash="sha256:"+committed,
                  constants_hash=committed, inputs_sha=committed, certificate_sha=None, lp=None)
    updated["rows"] = [dict(member,qualification={"status":"ok","reason":None},ub_inputs=bounds)]
    validate("seed_manifest",updated)
    with pytest.raises(SchemaError):
        validate("seed_manifest",dict(updated,reference_evidence={**evidence,"cached_truth":True}))
    with pytest.raises(SchemaError):
        validate("seed_manifest",dict(updated,rows=[dict(member,ref_source="unbound")]))


def test_public_and_private_dataclasses_match_the_frozen_declarations():
    import ast
    from dataclasses import fields
    from typing import get_type_hints
    import numpy as np
    from deephaul.core import state, types
    spec = (ROOT/"docs/SPEC.md").read_text().split("### 4.1 Engine API")[1].split("**Functions.**")[0]
    for block in spec.split("```python\n")[1:]:
        for node in ast.parse(block.split("```",1)[0]).body:
            if isinstance(node,ast.ClassDef) and node.decorator_list:
                cls = getattr(types,node.name,None) or getattr(state,node.name)
                expected = [line.target.id for line in node.body if isinstance(line,ast.AnnAssign)]
                if node.name == "RulesProfile":
                    expected.insert(expected.index("bands")+1, "band_terrains")
                assert [f.name for f in fields(cls)] == expected, node.name
                assert cls.__dataclass_params__.frozen and tuple(expected) == cls.__slots__
    assert get_type_hints(types.Knowledge)["hz_tot"] is np.ndarray
    assert hasattr(state,"SeedStore") and not hasattr(types,"SeedStore")
    assert get_type_hints(types.Preview)["end"] is types.EndEvent
