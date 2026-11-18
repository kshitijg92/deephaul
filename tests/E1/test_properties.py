"""Conservation and boundary properties on independently materialized C0 maps."""

from dataclasses import replace
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st

from deephaul.core import constants as C, macros, physics
from deephaul.core.hashing import state_hash
from deephaul.testing import fixtures, stub_knowledge
from e1_cases import action_result, opening, primitive


def test_t1_deterministic_trajectory_across_interpreters():
    code = """
from deephaul.core.hashing import state_hash
from deephaul.testing import fixtures, stub_engine, stub_knowledge, stub_market
from deephaul.core.physics import make_primitive
from deephaul.core.macros import execute
s = dict(fixtures.tiny_world_cases(backend=stub_engine))["single-pickup"]
kernel = make_primitive(stub_knowledge, stub_market.sell)
for seq in ["DD", "UU", "RDDDDD", "LDDDD"]:
    if s.outcome == "running":
        s, events, reason, count = execute(s, seq, kernel)
        print(state_hash(s), repr(events), reason, count)
"""
    traces = [subprocess.check_output([sys.executable, "-B", "-c", code],
                                      env={**os.environ, "PYTHONHASHSEED": seed})
              for seed in ("0", "7124", "987654")]
    assert len(traces[0].splitlines()) >= 2 and len(set(traces)) == 1


def assert_bounds_and_conservation(start, state):
    prof, rig, ledger = C.profile(state.config.profile), state.rig, state.ledger
    fuel, hp, hold = [prof.tier_value[i][rig.tiers[i]] for i in range(3)]
    assert rig.fuel == start.rig.fuel - ledger.fuel_burned + ledger.fuel_added - ledger.fuel_wasted
    assert rig.credits == start.rig.credits + ledger.credits_earned - ledger.credits_spent
    assert rig.hull == start.rig.hull - ledger.hull_lost + ledger.hull_restored
    assert 0 <= rig.fuel <= fuel and 0 <= rig.hull <= hp
    assert rig.hull or state.outcome == "destroyed"
    assert rig.credits >= 0 and C.cargo_mass(rig.cargo) <= hold
    for i in range(6):
        ground = int(np.count_nonzero(state.ore == i+1))
        initial = int(np.count_nonzero(start.ore == i+1))
        assert ground + ledger.ore_mined[i] + ledger.ore_blasted[i] == initial
        assert rig.cargo[i] + ledger.ore_sold[i] + ledger.ore_jettisoned[i] + ledger.ore_lost[i] == (
            start.rig.cargo[i] + ledger.ore_mined[i])
    assert all(0 <= n <= limit for n, limit in zip(rig.items, prof.item_max))
    assert start.tick <= state.tick <= state.config.tick_budget
    assert np.all(state.know.hz_pos <= state.know.hz_tot) and np.all(state.know.hz_tot <= state.calls)
    assert all(not a.flags.writeable for a in (
        state.terrain, state.ore, state.hazard, state.world.terrain0, state.world.ore0,
        state.world.hazard0, state.world.spine, state.world.vein_id0, state.know.terrain_k,
        state.know.ore_k, state.know.hz_pos, state.know.hz_tot))


ACTIONS = (
    [{"type": "moves", "seq": seq} for seq in ("U", "D", "L", "R", "DD", "DDD", "DDDDD", "UU")]
    + [{"type": "use", "item": item} for item in ("fuel_cell", "repair_kit", "recall")]
    + [{"type": "use", "item": "charge", "dir": d} for d in "UDLR"]
    + [{"type": "buy", "item": item} for item in (*C.LINES, *C.BITS[1:], *C.ITEMS, "repair", "refuel")]
    + [{"type": "scan"}, {"type": "sell"}, {"type": "jettison", "items": {"c": 1}},
       {"type": "buy", "item": "fuel_cell", "qty": 2}, {"type": "sell", "items": {"h": 1}}])


@settings(max_examples=90, deadline=None, derandomize=True)
@given(st.lists(st.sampled_from(ACTIONS), min_size=1, max_size=32), st.sampled_from(["fog", "full"]))
@example([dict(type="moves", seq="DD"), dict(type="use", item="recall"), dict(type="sell"),
          dict(type="buy", item="fuel_cell", qty=2), dict(type="use", item="fuel_cell"),
          dict(type="moves", seq="DDDDD")], "fog")
def test_t2_to_t6_action_prefixes(actions, variant):
    start = opening(fuel=120, hull=60, credits=800, variant=variant,
                    cargo=(1, 1, 0, 0, 0, 0), items=(1, 1, 1, 1),
                    cells=[(2, 1, 2, 2, 0), (2, 2, 4, 1, 0), (1, 2, 2, 0, 1),
                           (3, 2, 4, 0, 2)], tick=3, config={"tick_budget": 56, "call_cap": 24})
    state = start
    for action in actions:
        old_hash = state_hash(state)
        after, reply = action_result(state, action)
        assert state_hash(state) == old_hash
        assert_bounds_and_conservation(start, after)
        if reply["executed"]:
            ticks = sum(e["ticks"] for e in reply["events"] if e["e"] in ("move", "dig"))
            ticks += sum(e["e"] == "fall" for e in reply["events"])
        elif reply["error"] or action["type"] == "moves":
            ticks = 0
        elif action["type"] == "buy":
            item = action["item"]
            ticks = 2 if item in ("refuel", "repair") else action.get("qty", 1)
        else:
            ticks = {"use": (C.USE_TICKS[C.ITEMS.index(action["item"])] if action["type"] == "use" else 0),
                     "sell": 2, "scan": 6, "jettison": 1}[action["type"]]
        assert after.tick == state.tick + ticks
        if after.outcome == "arrived":
            assert after.rig.credits == state.rig.credits + reply["events"][-2]["credits"]
        state = after
        if after.outcome != "running":
            break


@settings(derandomize=True, deadline=None)
@given(st.sampled_from(["out_of_bounds", "keel", "heat_lock", "hold_full", "insufficient_fuel", "budget"]),
       st.integers(0, 3), st.sampled_from(["fog", "full"]))
def test_refusal_is_identity(refusal, bit, variant):
    s = opening("default", bit_active=bit, bits_owned=1 | (1 << bit), variant=variant,
                y=73 if refusal == "heat_lock" else 0,
                fuel=0 if refusal == "insufficient_fuel" else 300,
                cargo=(0, 5, 0, 0, 0, 0), cells=[(16, 1, 9 if refusal == "keel" else 2,
                                                   1 if refusal == "hold_full" else 0, 0)])
    if refusal == "budget":
        s = replace(s, tick=s.config.tick_budget)
    before = state_hash(s)
    after, events, reason = primitive(s, "U" if refusal == "out_of_bounds" else "D")
    assert reason == refusal and not events and after is s and state_hash(s) == before


@settings(derandomize=True, deadline=None)
@given(st.integers(0, 3), st.integers(1, 10), st.integers(0, 400), st.integers(0, 6))
def test_atomic_supply_order(carried, qty, cash, budget):
    start = opening(credits=cash, items=(carried, 0, 0, 0), config={"tick_budget": 6}, tick=6-budget)
    action = {"type": "buy", "item": "fuel_cell", "qty": qty}
    after, events, error = physics.nonmovement(start, action, stub_knowledge)
    if carried + qty > 3 or qty * 110 > cash or qty > budget:
        expected = ("item_max" if carried+qty > 3 else
                    "insufficient_credits" if qty*110 > cash else "budget")
        assert after is start and not events and error == expected
    else:
        assert error is None and after.tick == start.tick+qty and after.rig.credits == cash-qty*110
        assert after.rig.items[0] == carried+qty


@settings(derandomize=True, deadline=None)
@given(st.text(alphabet="UDLR", min_size=1, max_size=64), st.sampled_from(["fog", "full"]))
@example("DDDDDDD", "fog")
@example("DDRD", "full")
def test_t7_compare_identical_primitive_prefixes(seq, variant):
    start = opening(variant=variant, cells=[(2, 1, 2, 1, 0), (3, 2, 4, 0, 2)])
    after, events, interrupt, count = macros.execute(start, seq, primitive)
    s, expected = start, []
    for direction in seq[:count]:
        s, ev, refusal = primitive(s, direction)
        assert refusal is None
        expected.extend(ev)
    assert state_hash(after) == state_hash(s) and events == tuple(expected)
    assert after.calls == start.calls and after.know_rev == start.know_rev
    if interrupt == "hazard_damage":
        assert any(e["e"] in ("gas", "cave") for e in events[-7:])
    elif count < len(seq) and s.outcome == "running" and s.tick < s.config.tick_budget:
        _, _, reason = primitive(s, seq[count])
        assert reason in ("out_of_bounds", "keel", "heat_lock", "hold_full", "insufficient_fuel", "budget")


@settings(max_examples=45, deadline=None, derandomize=True)
@given(st.integers(0, 1), st.lists(st.sampled_from(["D", "DD", "R", "L", "U", "recall", "charge"]),
                                    min_size=1, max_size=15))
@example(1, ["D", "DD", "charge", "D", "recall"])
def test_t16_no_gate_bypass(shield, actions):
    s = opening("default", y=76 if shield else 72, tiers=(0, 4, 0, shield, 0),
                items=(0, 0, 3, 1), hull=300, cells=[(16, 77 if shield else 73, 2, 0, 2)])
    for a in actions:
        if a == "recall":
            action = dict(type="use", item="recall")
        elif a == "charge":
            action = dict(type="use", item="charge", dir="D")
        else:
            action = dict(type="moves", seq=a)
        s, r = action_result(s, action)
        assert s.max_depth < (78 if shield else 74)
        if r["interrupted"] == "heat_lock":
            assert r["error"] is None
        if s.outcome != "running":
            break


@pytest.mark.parametrize("direction", ["D", "U"])
@pytest.mark.parametrize("bit", range(4))
@pytest.mark.parametrize("tier", range(5))
def test_t16_s2_crossing_per_tick_armour(direction, bit, tier):
    start = opening("default", y=77 if direction == "D" else 82, tiers=(0, tier, 0, 2, 0),
                    hull=C.DEFAULT.tier_value[1][tier], rules={"heat_rate": 4},
                    cells=[(16, y, 6, 0, 0) for y in range(78, 82)], bits_owned=1 | (1 << bit), bit_active=bit)
    after, events, stop, n = macros.execute(start, direction*4, primitive)
    assert n == 4 and stop is None
    ticks = C.BIT_TICKS[bit][4]
    loss = ticks * ((4 * C.ARMOUR_PCT[tier]+99)//100)
    rows = range(78, 82) if direction == "D" else range(81, 77, -1)
    assert [e for e in events if e["e"] == "heat"] == [
        dict(e="heat", y=y, ticks=ticks, raw_rate=4, dmg=loss) for y in rows]
    assert after.rig.hull == start.rig.hull - 4*loss


@pytest.mark.parametrize("variant", ["full", "fog"])
def test_t22_kernel_throughput(variant):
    s = opening("default", variant=variant, cells=[(16, 1, 2, 1, 0)])
    cpus = os.sched_getaffinity(0)
    cpu = min(cpus)
    try:
        os.sched_setaffinity(0, {cpu})
        for _ in range(1000):
            primitive(s, "D")
        start = time.perf_counter()
        for _ in range(100_000):
            after, events, refusal = primitive(s, "D")
        elapsed = time.perf_counter() - start
    finally:
        os.sched_setaffinity(0, cpus)
    assert refusal is None and after.tick == 2 and events[1]["e"] == "pickup"
    print(f"{variant}: {100_000/elapsed:,.0f} accepted dig+pickup primitives/s "
          f"({platform.machine()}, CPU {cpu}, Python {platform.python_version()}, NumPy {np.__version__})")


@pytest.mark.parametrize("seed", range(50))
@pytest.mark.parametrize("variant", ["fog", "full"])
def test_real_episode_from_reset(seed, variant):
    from deephaul.core import engine
    from deephaul.core.wire import knowledge_view_equal
    from deephaul.schemas.validate import validate

    start = state = engine.reset(seed, engine.make_config(variant=variant))
    validate("observation", engine.observe(start))
    actions = [
        {"type": "buy", "item": "scanner"}, {"type": "buy", "item": "fuel_cell"},
        {"type": "moves", "seq": "DDD"}, {"type": "scan"},
        {"type": "move_to", "x": 18, "y": 3},
        {"type": "move_to", "plan_id": "p-0005", "confirm": True},
        {"type": "return_to_base", "confirm": True}, {"type": "use", "item": "fuel_cell"},
        {"type": "sell"}, {"type": "end_run"},
    ]
    for i, action in enumerate(actions, 1):
        before = state_hash(state)
        after, reply = engine.step(state, action)
        assert state_hash(state) == before
        assert after.calls == i and after.invalid_streak == 0
        assert after.outcome == ("abandoned" if action["type"] == "end_run" else "running")
        if action["type"] != "sell":
            assert reply["ok"]
        validate("reply_full", reply)
        assert_bounds_and_conservation(start, after)
        obs = engine.observe(after, "json" if i % 2 else "ascii_json")
        validate("observation", obs)
        assert knowledge_view_equal(engine.decode_obs(obs), engine.knowledge_view(after))
        state = after
    assert state.scan_index == 1 and state.max_depth >= 3 and engine.haul(state) == 0
