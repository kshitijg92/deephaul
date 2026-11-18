"""T43 (P2 part) contract checks on C0's stub engine: shapes, incumbents, rescue, dual replay."""
from dataclasses import replace

import pytest

from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash
from deephaul.planners.b import evidence as EV
from deephaul.planners.b.construct import rank_key
from deephaul.planners.b.exact import ALPHABET, Label
from deephaul.planners.b.plan import plan_state, plan_state_with_backend
from deephaul.schemas.validate import validate
from deephaul.core import engine as E
from deephaul.testing.fixtures import _load, materialize

from p2_starts import literal

DESCRIPTORS = {c["name"]: c for c in _load("tiny_cases")["cases"]}


class Spy:
    """The real engine behind a gate that fails on any coordinate-routing action."""

    def __init__(self, inner=E):
        self.inner, self.types = inner, []

    def step(self, state, action):
        assert action["type"] in ALPHABET and action["type"] not in ("move_to", "return_to_base")
        self.types.append(action["type"])
        return self.inner.step(state, action)

    def initial_state(self, *a, **k):
        return self.inner.initial_state(*a, **k)

    def haul(self, state):
        return self.inner.haul(state)


def starts(name):
    return {v: materialize(DESCRIPTORS[name], backend=E, variant=v) for v in ("fog", "full")}


def incumbent_for(state, actions):
    """An Incumbent bound to `state` (V1's conversion output, §6.4)."""
    return {"actions": actions, "world_hash": _world_hash(state), "config_hash": EV.config_hash(state.config),
            "initial_state_hash": state_hash(state), "source_log_hash": "0" * 64}


def _world_hash(state):
    from deephaul.planners.b.exact import world_digest
    return world_digest(state.world).hex()


def test_plan_result_shape_and_open_space_arrival():
    s = starts("straight")["fog"]
    spy = Spy()
    r = plan_state_with_backend(s, 10, backend=spy, stop_after_units=200)
    validate("plan_result", r)
    assert (r["arrived"], r["outcome"], r["haul"], r["arrival_tick"], r["calls"]) == (True, "arrived", 24, 5, 1)
    assert r["actions"] == [{"type": "moves", "seq": "DDDDD"}]
    assert r["initial_state_hash"] == state_hash(s) and r["config_hash"] == EV.config_hash(s.config)
    assert r["world_hash"] == _world_hash(s) and r["code_hash"] == EV.code_hash()
    assert r["objective"] == "haul" and r["schedule"] == "standard" and r["checkpoint_parent_sha"] is None
    assert r["curve"] and r["curve"][0]["haul"] == 24 and r["work_units"] >= r["curve"][0]["work_units"]
    assert set(spy.types) <= ALPHABET and not hasattr(spy, "plan_path")


def unaffordable_gate():
    """shield-two with no credits and no ore: the gate can never be financed. One counted call
    (a step off and back onto the base) makes the opening's call counter nonzero."""
    s = materialize(DESCRIPTORS["shield-two"], backend=E)
    s = E.initial_state(s.world, s.config, rig=replace(s.rig, credits=0), ore=s.ore * 0)
    s, reply = E.step(s, {"type": "moves", "seq": "RL"})
    assert reply["ok"] and s.calls == 1 and s.outcome == "running"
    return s


def test_failure_is_a_replayable_end_run_with_absolute_calls():
    s = unaffordable_gate()
    r = plan_state_with_backend(s, 10, backend=Spy(), stop_after_units=300)
    validate("plan_result", r)
    assert (r["arrived"], r["haul"], r["arrival_tick"], r["outcome"]) == (False, 0, None, "abandoned")
    assert r["actions"] == [{"type": "end_run"}] and r["calls"] == s.calls + 1 and r["curve"] == []
    after = s
    for a in r["actions"]:
        after, _ = E.step(after, a)
    assert after.outcome == r["outcome"] and after.calls == r["calls"]


def test_finished_start_returns_no_actions():
    s = starts("straight")["fog"]
    done, _ = E.step(s, {"type": "moves", "seq": "DDDDD"})
    r = plan_state_with_backend(done, 1, backend=E)
    assert r["actions"] == [] and r["outcome"] == "arrived" and r["haul"] == 24 and r["calls"] == 1


def test_summary_and_planner_run_records_validate_with_dual_replays():
    pair = starts("straight")
    r = plan_state_with_backend(pair["fog"], 10, backend=E, stop_after_units=200)
    out = EV.replay_variants(r["actions"], pair, E)
    assert EV.portable(out) and {v["haul"] for v in out.values()} == {r["haul"]}
    assert out["fog"]["initial_state_hash"] != out["full"]["initial_state_hash"]
    replays = {v: {"job_id": f"pb-straight-{v}", "log": f"e-0000000{i}.jsonl", "final_hash": f"{i}" * 64,
                   "initial_state_hash": out[v]["initial_state_hash"], "config_hash": out[v]["config_hash"]}
               for i, v in enumerate(("fog", "full"), 1)}
    validate("plan_summary", EV.plan_summary(r))
    row = EV.planner_run(r, phase="cold", budget_s=10, job_id="pb-straight-fog", log="e-00000001.jsonl",
                         log_final_hash="1" * 64, replays=replays, cpu_s_total=r["cpu_s"],
                         work_units_this_run=r["work_units"])
    validate("planner_run", row)
    assert row["planner"] == "P_B" and row["result"]["checkpoint_parent_sha"] == row["checkpoint_parent_sha"]
    with pytest.raises(ValueError):
        EV.planner_run(r, phase="cold", budget_s=10, job_id="x", log="l", log_final_hash="1" * 64,
                       replays={"fog": replays["fog"]}, cpu_s_total=r["cpu_s"], work_units_this_run=0)
    with pytest.raises(ValueError):
        EV.planner_run(r, phase="cold", budget_s=10, job_id="x", log="l", log_final_hash="1" * 64,
                       replays=replays, cpu_s_total=r["cpu_s"] / 2 - 1, work_units_this_run=0)


def test_ranking_orders_haul_and_sprint():
    s = starts("straight")["fog"]

    def lab(haul, tick, calls, seq="D"):
        st = replace(s, outcome="arrived", rig=replace(s.rig, credits=haul), tick=tick, calls=calls)
        return Label(st, ({"type": "moves", "seq": seq},))
    better_haul, faster = lab(30, 9, 3), lab(24, 5, 3)
    assert rank_key("haul", better_haul) < rank_key("haul", faster)
    assert rank_key("sprint", faster) < rank_key("sprint", better_haul)
    assert rank_key("haul", lab(24, 5, 2)) < rank_key("haul", lab(24, 5, 3)) < rank_key("haul", lab(24, 6, 1))
    assert rank_key("haul", lab(24, 5, 2, "D")) < rank_key("haul", lab(24, 5, 2, "R"))
    failed = Label(replace(s, outcome="abandoned"), ())
    assert rank_key("haul", lab(0, 99, 99)) < rank_key("haul", failed)


# Multi-call cases use a literal open start (the two-columns world, 48 ticks, 24 calls): the frozen
# tiny suite allows one call on these maps (C0-13, C0-18).
def test_incumbent_is_returned_unchanged_on_a_literal_open_start():
    s = literal("two-columns", ticks=48, variant="full")
    inc = incumbent_for(s, [{"type": "moves", "seq": "DD"}, {"type": "moves", "seq": "DDD"}])
    r = plan_state_with_backend(s, 10, backend=E, incumbent=inc, stop_after_units=0)
    assert r["actions"] == inc["actions"] and r["arrived"] and r["calls"] == 2
    better = plan_state_with_backend(s, 10, backend=E, incumbent=inc, stop_after_units=200)
    assert better["actions"] == [{"type": "moves", "seq": "DDDDD"}]        # one call fewer ranks higher


def test_converted_cross_variant_incumbent_passes():
    pair = starts("straight")
    source = plan_state_with_backend(pair["fog"], 10, backend=E, stop_after_units=200)
    inc = incumbent_for(pair["full"], source["actions"])                   # V1 binds it to the target start
    r = plan_state_with_backend(pair["full"], 10, backend=E, incumbent=inc, stop_after_units=0)
    assert r["arrived"] and r["haul"] == source["haul"] and r["actions"] == source["actions"]


@pytest.mark.parametrize("mutation", ["world", "config", "start", "move_to", "end_run", "infeasible"])
def test_incompatible_or_infeasible_incumbents_raise(mutation):
    pair = starts("straight")
    s = pair["fog"]
    inc = incumbent_for(s, [{"type": "moves", "seq": "DDDDD"}])
    if mutation == "world":
        inc["world_hash"] = _world_hash(materialize(DESCRIPTORS["dig-one"], backend=E))
    elif mutation == "config":
        inc["config_hash"] = EV.config_hash(replace(s.config, tick_budget=47))
    elif mutation == "start":
        inc["initial_state_hash"] = state_hash(pair["full"])
    elif mutation == "move_to":
        inc["actions"] = [{"type": "move_to", "x": 1, "y": 5, "confirm": True}]
    elif mutation == "end_run":
        inc["actions"] = [{"type": "moves", "seq": "DD"}, {"type": "end_run"}]
    else:
        inc["actions"] = [{"type": "moves", "seq": "DDD"}]
    with pytest.raises(ValueError):
        plan_state_with_backend(s, 10, backend=E, incumbent=inc, stop_after_units=0)


def test_rescue_is_portable_incumbent_or_cold_on_a_literal_open_start():
    s = literal("two-columns", ticks=48)
    inc = incumbent_for(s, [{"type": "moves", "seq": "DD"}, {"type": "moves", "seq": "DDD"}])
    warm = plan_state_with_backend(s, 10, backend=E, incumbent=inc, stop_after_units=200)
    cold = plan_state_with_backend(s, 10, backend=E, incumbent=None, stop_after_units=200)
    for r in (warm, cold):
        validate("plan_result", r)
    assert warm.keys() == cold.keys() and warm["checkpoint_parent_sha"] is None
    assert warm["haul"] >= 24 and cold["arrived"] and warm["curve"][0]["work_units"] == 0


def test_zero_budget_returns_the_failure_record():
    r = plan_state_with_backend(starts("straight")["fog"], 0, backend=E)
    assert r["actions"] == [{"type": "end_run"}] and not r["arrived"] and r["cpu_s"] < 1


@pytest.mark.parametrize("bad", [dict(schedule="fast"), dict(search_seed=-1), dict(search_seed=2 ** 64),
                                 dict(budget_s=float("nan")), dict(budget_s=-1)])
def test_bad_arguments_raise(bad):
    kw = dict(budget_s=1) | bad
    with pytest.raises(ValueError):
        plan_state_with_backend(starts("straight")["fog"], kw.pop("budget_s"), backend=E, **kw)


def test_frozen_entry_point_binds_the_production_engine():
    s = starts("straight")["fog"]
    r = plan_state(s, 10, stop_after_units=50)
    assert r["arrived"] and r["haul"] == 24 and r["actions"] == [{"type": "moves", "seq": "DDDDD"}]


def test_canonical_actions_are_information_free():
    r = plan_state_with_backend(starts("two-columns")["fog"], 10, backend=E, stop_after_units=100)
    assert all(a["type"] in ALPHABET for a in r["actions"])
    assert canon(r["actions"]) == canon([{"type": "moves", "seq": "DDDDD"}])
