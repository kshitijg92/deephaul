"""Handoff assertions for the normal engine entry points and V1's T24 transport case."""

from dataclasses import replace
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from deephaul.core.hashing import state_hash
from deephaul.core.wire import state_delta
from deephaul.testing import fixtures
from e1_cases import vectors


@pytest.mark.parametrize("row", vectors()["transitions"], ids=lambda r: r["case"]["name"])
def test_real_engine_full_replies_hashes_and_haul(row):
    from deephaul.core import engine, scoring

    s = fixtures.materialize(row["case"], backend=engine)
    for i, action in enumerate(row["actions"]):
        s, r = engine.step(s, action)
        assert r == row["expected"][i] and state_hash(s) == row["state_hashes"][i+1]
        assert scoring.haul(s) == (s.rig.credits if s.outcome == "arrived" else 0)


def test_t1_real_seed_and_action_hashes():
    code = """
from deephaul.core import engine
from deephaul.core.hashing import state_hash
s = engine.reset(29, engine.make_config())
for a in [dict(type="scan"),dict(type="moves",seq="DD"),dict(type="return_to_base",confirm=True)]:
    s, r = engine.step(s, a)
    print(state_hash(s))
"""
    result = [subprocess.check_output([sys.executable, "-B", "-c", code], env={**os.environ, "PYTHONHASHSEED": seed})
              for seed in ["1", "341253"]]
    assert result[0] == result[1]


def test_t7_t32_confirm_longer_than_one_moves_batch():
    from deephaul.core import engine

    world = fixtures.tiny_world("long-macro")
    config = engine.make_config(profile="tiny-long-macro", variant="full")
    terrain = world.terrain0.copy()
    terrain[1:66, 1] = 1
    s = engine.initial_state(world, config, terrain=terrain, ore=world.ore0*0)
    plan, r = engine.step(s, dict(type="move_to", x=1, y=65))
    assert r["seq"] == "D"*65
    end, receipt = engine.step(plan, dict(type="return_to_base", plan_id=r["plan_id"], confirm=True))
    first, _ = engine.step(s, dict(type="moves", seq="D"*64))
    chunks, _ = engine.step(first, dict(type="moves", seq="D"))
    immediate, _ = engine.step(s, dict(type="move_to", x=1, y=65, confirm=True))
    assert receipt["executed"] == 65 and (end.calls, chunks.calls, immediate.calls) == (2, 2, 1)
    assert state_hash(end) == state_hash(chunks) == state_hash(replace(immediate, calls=2))


def test_t24_final_preview_accounting_for_rpc_log_and_replay():
    from deephaul.core import engine

    case = vectors()["transitions"][2]["case"]
    s = fixtures.materialize(case, backend=engine)
    s = replace(s, rig=replace(s.rig, fuel=5), calls=s.config.call_cap-1)
    end, reply = engine.step(s, {"type": "move_to", "x": s.rig.x, "y": s.rig.y})
    assert reply["end"] == dict(e="end", outcome="call_cap") and end.plan is None
    assert reply["cargo_lost"] == {"h": 2} and state_delta(s, end)["cargo"] == {"h": -2}
    # V1 repeats the same transition through RPC, log, resume and replay at the wave gate.


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_t22_real_step_reset_render_and_path(variant):
    from statistics import median
    from timeit import Timer
    from deephaul.core import engine, pathing

    cfg = engine.make_config(variant=variant)
    reset = lambda: engine.reset(0, cfg)
    s = reset()
    action = {"type": "moves", "seq": "D"}
    run = lambda: engine.step(s, action)
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        assert run()[1]["executed"] == 1
        Timer(run).timeit(1000)
        throughput = 100_000 / Timer(run).timeit(100_000)
        kv = engine.knowledge_view(s)
        print(f"{variant} {throughput:,.0f} accepted steps/s on CPU {min(cpus)}, "
              f"Python {sys.version.split()[0]}, NumPy {np.__version__}")
        for name, op in [("reset", reset), ("observe", lambda: engine.observe(s)),
                         ("path to row 3", lambda: pathing.plan_path(kv, (s.rig.x, 3)))]:
            print(name, median(Timer(op).repeat(repeat=100, number=1))*1000, "ms")
    finally:
        os.sched_setaffinity(0, cpus)


def test_backend_matches_frozen_signatures():
    from inspect import getmembers, isfunction, signature
    from deephaul.core import engine
    from deephaul.testing import stub_engine

    frozen = {name for name, fn in getmembers(stub_engine, isfunction)
              if fn.__module__ == stub_engine.__name__ and not name.startswith("_")}
    assert set(engine.__all__) == frozen
    for name in sorted(frozen):
        assert signature(getattr(engine, name)) == signature(getattr(stub_engine, name)), name


def test_coordinate_free_backend_without_routing():
    code = """
import sys
sys.modules["deephaul.core.pathing"] = None
from deephaul.core import engine
from deephaul.core.state import Plan
from dataclasses import replace
s = engine.reset(0, engine.make_config())
s, r = engine.step(s, dict(type="moves", seq="DD"))
assert r["executed"] == 2
s = replace(s, plan=Plan("p-0001", "UU", s.tick, s.know_rev))
s, r = engine.step(s, dict(type="return_to_base", plan_id="p-0001", confirm=True))
assert r["executed"] == 2 and engine.observe(s)["status"]["at_base"]
s, r = engine.step(s, dict(type="scan"))
assert r["ok"]
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_t54_profile_budgets_geometry_and_integer_slots():
    from decimal import Decimal
    from deephaul.core import constants as C, engine

    for profile, prof in C.PROFILES.items():
        for i, mode in enumerate(("haul", "sprint")):
            cfg = engine.make_config(mode, profile=profile, view_radius=max(prof.width, prof.height))
            assert (cfg.tick_budget, cfg.call_cap) == prof.budgets[i]
        with pytest.raises(ValueError):
            engine.make_config(profile=profile, view_radius=max(prof.width, prof.height) + 1)
    for kwargs in [dict(rules_version="wrong"), dict(profile="missing"), dict(variant="other"),
                   dict(mode="other"), dict(action_set="both"), dict(obs_format="ascii"),
                   dict(call_cap=True), dict(tick_budget=0), dict(view_radius=False), dict(width=5)]:
        with pytest.raises(ValueError):
            engine.make_config(**kwargs)
    cfg = engine.make_config(tick_budget=Decimal("4.00"), call_cap=1.0, view_radius=Decimal("0e9"))
    assert (cfg.tick_budget, cfg.call_cap, cfg.view_radius) == (4, 1, 0)
    assert all(type(n) is int for n in (cfg.tick_budget, cfg.call_cap, cfg.view_radius))
    for case in fixtures.corpus("boundaries"):
        if case["id"].startswith("calls-"):
            cap = case["input"]["value"]
            if case["expected"]["valid"]:
                assert engine.make_config(call_cap=cap).call_cap == cap
            else:
                with pytest.raises(ValueError):
                    engine.make_config(call_cap=cap)


@pytest.mark.parametrize("row", fixtures.corpus("path"), ids=lambda r: r["id"])
def test_t31_preview_from_recorded_public_view(row):
    from deephaul.core import engine

    kv = engine.decode_obs(row["input"]["observation"])
    cfg = engine.make_config(profile=kv.profile, variant=kv.variant, mode=kv.mode,
                             tick_budget=kv.tick_budget, call_cap=kv.call_cap)
    world = (fixtures.tiny_world("route-merge") if kv.profile == "tiny-route-merge"
             else engine.generate_world(0, cfg))
    state = engine.initial_state(world, cfg, rig=kv.rig, sold_surface=kv.sold_surface, tick=kv.tick)
    state = replace(state, know=kv.know, calls=kv.calls)
    x, y = row["input"]["target"]
    _, preview = engine.step(state, {"type": "move_to", "x": x, "y": y})
    expected = row["expected"]
    if "fuel" in expected:
        assert preview["est_fuel"]["mid"] == expected["fuel"] and preview["seq"] == expected["seq"]
    else:
        assert preview == dict(ok=True, kind="preview", plan_id=f"p-{kv.calls+1:04d}", **expected)


@pytest.mark.parametrize("variant", ["fog", "full"])
@settings(derandomize=True, deadline=None)
@given(st.integers(0, 4), st.integers(0, 5), st.integers(1, 2))
def test_t8_hidden_maps_rules_and_flags_leave_public_histories_equal(variant, x, y, low_fuel):
    from deephaul.core import engine
    from deephaul.core.wire import knowledge_view_equal
    from e1_cases import opening

    starts = []
    histories = []
    for burn, flag in [(1, 0), (3, 1)]:
        cells = [(0, 4, 2, 0, flag)]
        if variant == "fog" and flag:
            cells.append((4, 3, 4, 1, 0))  # Outside the starting light.
        s = opening(variant=variant, x=0, y=3, fuel=low_fuel, cells=cells,
                    rules={"burn": (burn, 2, 4, 7, 11, 11)})
        starts.append(engine.knowledge_view(s))
        history = [engine.observe(s)]
        for action in [{"type": "move_to", "x": x, "y": y}, {"type": "moves", "seq": "D"}]:
            s, reply = engine.step(s, action)
            history.append((engine.observe(s), reply))
        assert history[-1][1]["interrupted"] == "fuel_low"
        histories.append(history)
    assert knowledge_view_equal(*starts)
    assert histories[0] == histories[1]
