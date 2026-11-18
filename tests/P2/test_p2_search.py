"""P_B search plumbing on the model-backed engine double (SHIM(E1), see p2_model_backend.py).

These runs exercise constructors, the repair beam, checkpoints and determinism on the
40 fixtures with digging, sales and purchases. Agreement with the double proves
plumbing only: the double shares P_B's model. Engine-verified versions are wave 3.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import p2_model_backend as MB
from deephaul.planners.b import checkpoint as CK
from deephaul.planners.b import evidence as EV
from deephaul.planners.b.bound import market_bound
from deephaul.planners.b.lns import AUDIT_SEEDS, BEAM, COLD_SEEDS, OPS, POPULATION, WEIGHTS
from deephaul.planners.b.plan import plan_state_with_backend
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import tiny_world_cases

ROOT = Path(__file__).resolve().parents[2]
CASES = tiny_world_cases(backend=E)
BY_NAME = dict(CASES)


def test_frozen_search_constants():
    assert WEIGHTS == {"standard": (30, 20, 20, 20, 10), "audit": (30, 20, 20, 20, 20)}
    assert OPS == ("trip", "purchase", "final", "local", "suffix")
    assert BEAM == {"standard": 128, "audit": 256} and POPULATION == 16
    assert COLD_SEEDS >= 4 and AUDIT_SEEDS >= 2


@pytest.mark.parametrize("name,state", CASES, ids=[n for n, _ in CASES])
def test_constructors_arrive_on_every_fixture_within_the_market_bound(name, state):
    r = plan_state_with_backend(state, 30, backend=MB, stop_after_units=400)
    validate("plan_result", r)
    assert r["arrived"] and r["outcome"] == "arrived"
    assert r["haul"] <= market_bound(state)
    assert r["calls"] <= state.config.call_cap and r["arrival_tick"] <= state.config.tick_budget


def test_same_seed_and_units_give_identical_results(tmp_path):
    s = BY_NAME["cave-fall"]
    a = plan_state_with_backend(s, 60, backend=MB, stop_after_units=2500, checkpoint_out=tmp_path / "a.bin")
    b = plan_state_with_backend(s, 60, backend=MB, stop_after_units=2500, checkpoint_out=tmp_path / "b.bin")
    assert a["actions"] == b["actions"] and a["work_units"] == b["work_units"]
    assert [(p["work_units"], p["haul"], p["arrival_tick"]) for p in a["curve"]] == \
           [(p["work_units"], p["haul"], p["arrival_tick"]) for p in b["curve"]]
    assert CK.logical_digest((tmp_path / "a.bin").read_bytes()) == CK.logical_digest((tmp_path / "b.bin").read_bytes())


def test_results_do_not_depend_on_the_hash_seed():
    code = ("import sys,json;sys.path.insert(0,'tests/P2');import p2_model_backend as MB;"
            "from deephaul.testing import stub_engine as E;from deephaul.testing.fixtures import tiny_world_cases;"
            "from deephaul.planners.b.plan import plan_state_with_backend as P;"
            "s=dict(tiny_world_cases(backend=E))['damaged-hull'];r=P(s,60,backend=MB,stop_after_units=1500);"
            "print(json.dumps([r['actions'],r['work_units'],[p['work_units'] for p in r['curve']]]))")
    outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(ROOT))).stdout
            for seed in (0, 7)]
    assert outs[0] == outs[1] and json.loads(outs[0])[1] >= 1500


def test_own_checkpoint_continuation_reproduces_an_uninterrupted_run(tmp_path):
    s = BY_NAME["excavated"]
    straight = plan_state_with_backend(s, 60, backend=MB, stop_after_units=3000, checkpoint_out=tmp_path / "s.bin")
    first = plan_state_with_backend(s, 60, backend=MB, stop_after_units=1200, checkpoint_out=tmp_path / "1.bin")
    second = plan_state_with_backend(s, 60, backend=MB, stop_after_units=3000, checkpoint_in=tmp_path / "1.bin",
                                     checkpoint_out=tmp_path / "2.bin")
    assert second["checkpoint_parent_sha"] == first["checkpoint_id"] == EV.sha256(
        (tmp_path / "1.bin").read_bytes()).hexdigest()
    assert second["actions"] == straight["actions"] and second["work_units"] == straight["work_units"]
    assert [p["work_units"] for p in second["curve"]] == [p["work_units"] for p in straight["curve"]]
    assert CK.logical_digest((tmp_path / "2.bin").read_bytes()) == CK.logical_digest((tmp_path / "s.bin").read_bytes())
    body = json.loads((tmp_path / "2.bin").read_bytes())
    assert abs(body["cpu_s_total"] - (first["cpu_s"] + second["cpu_s"])) < 1e-9     # budget_s is additional CPU
    validate("plan_result", second)


def test_audit_continuation_resumes_its_own_population_with_new_seeds(tmp_path):
    s = BY_NAME["consumed-gas"]
    cold = plan_state_with_backend(s, 60, backend=MB, stop_after_units=800, checkpoint_out=tmp_path / "c.bin")
    seeds_before = json.loads((tmp_path / "c.bin").read_bytes())["cursor"]["next_seed"]
    audit = plan_state_with_backend(s, 60, backend=MB, schedule="audit", stop_after_units=2500,
                                    checkpoint_in=tmp_path / "c.bin", checkpoint_out=tmp_path / "a.bin")
    body = json.loads((tmp_path / "a.bin").read_bytes())
    assert audit["schedule"] == body["schedule"] == "audit"
    assert body["cursor"]["next_seed"] >= seeds_before + AUDIT_SEEDS
    assert audit["checkpoint_parent_sha"] == cold["checkpoint_id"]
    assert audit["haul"] >= cold["haul"] and audit["work_units"] >= 2500
    assert audit["curve"][:len(cold["curve"])] == cold["curve"]
    replays = {v: {"job_id": f"pb-audit-{v}", "log": f"e-{i:08x}.jsonl", "final_hash": str(i) * 64,
                   "initial_state_hash": audit["initial_state_hash"], "config_hash": audit["config_hash"]}
               for i, v in enumerate(("fog", "full"), 1)}
    row = EV.planner_run(audit, phase="audit", budget_s=60, job_id="pb-audit-fog", log="e-00000001.jsonl",
                         log_final_hash="1" * 64, replays=replays, cpu_s_total=body["cpu_s_total"],
                         work_units_this_run=audit["work_units"] - cold["work_units"])
    validate("planner_run", row)
    assert row["work_units_total"] == cold["work_units"] + row["work_units_this_run"]


def test_checkpoint_from_another_start_is_rejected(tmp_path):
    plan_state_with_backend(BY_NAME["straight"], 10, backend=MB, stop_after_units=50,
                            checkpoint_out=tmp_path / "x.bin")
    with pytest.raises(ValueError):
        plan_state_with_backend(BY_NAME["surface"], 10, backend=MB, checkpoint_in=tmp_path / "x.bin")


def test_operator_attempts_are_recorded(tmp_path):
    plan_state_with_backend(BY_NAME["retained-cargo"], 60, backend=MB, stop_after_units=6000,
                            checkpoint_out=tmp_path / "x.bin")
    body = json.loads((tmp_path / "x.bin").read_bytes())
    assert set(body["op_stats"]) == set(OPS) and sum(v[0] for v in body["op_stats"].values()) > 0
    assert all(v[1] <= v[0] for v in body["op_stats"].values())
    assert 0 < len(body["population"]) <= POPULATION and body["best"] is not None


def test_cpu_budget_is_respected():
    r = plan_state_with_backend(BY_NAME["gas-interrupt"], 0.4, backend=MB)
    assert r["arrived"] and r["cpu_s"] < 0.4 + 0.3


@pytest.mark.parametrize("name", ["single-pickup", "charge-gap", "cave-fall", "retained-cargo", "return-from-core"])
def test_trajectories_are_portable_across_variants(name):
    from test_p2_contract import DESCRIPTORS
    from deephaul.testing.fixtures import materialize
    pair = {v: materialize(DESCRIPTORS[name], backend=E, variant=v) for v in ("fog", "full")}
    r = plan_state_with_backend(pair["fog"], 30, backend=MB, stop_after_units=600)
    out = EV.replay_variants(r["actions"], pair, MB)
    assert EV.portable(out) and out["fog"]["haul"] == r["haul"]


def _sprint_case(name):
    from test_p2_contract import DESCRIPTORS
    from deephaul.testing.fixtures import materialize
    case = DESCRIPTORS[name]
    return materialize(dict(case, config=dict(case["config"], mode="sprint")), backend=E)


@pytest.mark.parametrize("name", ["cave-fall", "retained-cargo", "shield-two"])
def test_sprint_objective_arrives_and_ranks_by_time(name):
    s = _sprint_case(name)
    r = plan_state_with_backend(s, 30, backend=MB, stop_after_units=800)
    validate("plan_result", r)
    assert r["objective"] == "sprint" and r["arrived"]
    ticks = [p["arrival_tick"] for p in r["curve"]]
    assert ticks == sorted(ticks, reverse=True) and ticks[-1] == r["arrival_tick"]   # anytime curve improves time


@pytest.mark.parametrize("name,backend", [("two-columns", E), ("two-pickups", MB)])   # straight: one call (C0-13)
def test_primitive_action_set_packs_one_direction_per_call(name, backend):
    from test_p2_contract import DESCRIPTORS
    from deephaul.testing.fixtures import materialize
    case = DESCRIPTORS[name]
    s = materialize(dict(case, config=dict(case["config"], action_set="primitive")), backend=E)
    r = plan_state_with_backend(s, 30, backend=backend, stop_after_units=400)
    assert r["arrived"] and r["actions"] == [{"type": "moves", "seq": "D"}] * 5 and r["calls"] == 5


@pytest.mark.parametrize("mode", ["haul", "sprint"])
def test_default_geometry_finances_the_gate_and_arrives(mode):
    from p2_synthetic import synthetic_world
    s = E.initial_state(synthetic_world(0), E.make_config(mode, "full"))
    r = plan_state_with_backend(s, 60, backend=MB, stop_after_units=350)
    acts = r["actions"]
    assert r["arrived"] and r["calls"] <= 400 and r["arrival_tick"] <= s.config.tick_budget
    assert acts.count({"type": "buy", "item": "shield"}) == 2                        # the gate kit
    assert max(len(a.get("seq", "")) for a in acts) == 64                            # batch cap reached
    assert 0 < r["haul"] <= market_bound(s)
    if mode == "haul":
        assert {"type": "use", "item": "repair_kit"} in acts and {"type": "use", "item": "fuel_cell"} in acts
