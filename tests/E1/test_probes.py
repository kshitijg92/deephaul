"""Fuel, geometric hazard and spot market truth on a private simulation."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from deephaul.core import engine
from deephaul.core.hashing import state_hash
from deephaul.schemas.validate import validate
from e1_cases import opening


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_return_truth_survives_cave_and_replans_at_true_burn(variant):
    walls = [(x, y, 9, 0, 0) for x in (0, 1, 3, 4) for y in range(1, 5)]
    s = opening(variant=variant, y=4, fuel=0, hull=1, cargo=(0, 4, 0, 0, 0, 0),
                tick=20, config={"tick_budget": 20, "call_cap": 1},
                sold_surface=(0, 29, 0, 0, 0, 0), cells=[*walls, (2, 3, 2, 0, 2)],
                rules={"burn": (3, 4, 6, 5, 4, 6)})
    s = replace(s, outcome="timeout", calls=1)
    before = state_hash(s)
    with patch.object(engine, "plan_path", wraps=engine.plan_path) as router:
        truth = engine.probe_truth(s, "U")
    # Dig up into the cave, fall back, then climb through open, two rubble tiles and base.
    # Four Corrite sell at 42%, 40%, 40%, 40% of their list price of 37.
    assert truth == dict(fuel_to_surface=16, fuel_reason=None, hazard_on_path=1, hold_value=57)
    validate("probe_truth", truth)
    assert router.call_count == 2
    assert router.call_args.args[0].know.terrain_k[2, 2] == 8
    assert state_hash(s) == before


def test_probe_uses_geometric_trace_and_first_base_entry():
    s = opening("default", x=20, cells=[(20, 1, 2, 0, 2), (22, 1, 2, 0, 1)])
    assert engine.probe_truth(s, "D") == dict(fuel_to_surface=1, fuel_reason=None,
                                              hazard_on_path=1, hold_value=0)
    assert engine.probe_truth(s, "UD")["hazard_on_path"] == 0
    assert engine.probe_truth(s, "RRD")["hazard_on_path"] == 1
    at_base, _ = engine.step(s, {"type": "moves", "seq": "L"})
    with patch.object(engine, "plan_path", side_effect=AssertionError("already at base")):
        assert engine.probe_truth(at_base, "")["fuel_to_surface"] == 0


def test_no_route_through_locked_gate():
    s = opening("hot-checkpoint", y=7)
    assert engine.probe_truth(s, "") == dict(fuel_to_surface=None, fuel_reason="no_route",
                                             hazard_on_path=0, hold_value=0)


def test_return_truth_at_search_limit():
    s = opening(y=1, x=0)
    with patch.object(engine, "plan_path", return_value={"seq": "L"}) as router:
        truth = engine.probe_truth(s, "")
    assert (truth["fuel_to_surface"], truth["fuel_reason"]) == (None, "bound")
    assert router.call_count == 128


@pytest.mark.parametrize("last", ["RU", "LR"])
def test_return_truth_at_primitive_limit(last):
    s = opening(y=1, x=1)
    limit = 16 * s.terrain.size
    with patch.object(engine, "plan_path", return_value={"seq": "LR" * (limit // 2 - 1) + last}) as router:
        truth = engine.probe_truth(s, "")
    expected = (limit, None) if last == "RU" else (None, "bound")
    assert (truth["fuel_to_surface"], truth["fuel_reason"]) == expected
    router.assert_called_once()


def test_return_route_through_depot_settles_on_the_copy():
    # The right spur connects to the shaft only through the depot. After sale
    # the five upward moves use empty-hold lift. The live rig retains its ore.
    walls = [(x, y, 9, 0, 0) for x in range(5) for y in range(1, 5)
             if x != 2 and (x, y) != (4, 4)]
    s = opening(x=4, y=4, cells=walls, cargo=(0, 4, 0, 0, 0, 0))
    before = state_hash(s)
    assert engine.probe_truth(s, "")["fuel_to_surface"] == 8
    assert state_hash(s) == before


def test_fatal_fall_restores_local_visibility_only_on_the_probe_copy():
    s = opening("default", variant="fog", y=3, hull=37, cells=[(16, 4, 2, 0, 2)],
                rules={"cave_dmg": 20})
    dead, _ = engine.step(s, {"type": "moves", "seq": "D"})
    assert dead.outcome == "destroyed" and dead.rig.y == 7 and dead.know.terrain_k[6, 16] == 0
    before = state_hash(dead)
    with patch.object(engine, "plan_path", wraps=engine.plan_path) as router:
        truth = engine.probe_truth(dead, "")
    assert router.call_args_list[0].args[0].know.terrain_k[6, 16] == dead.terrain[6, 16] == 1
    assert truth["fuel_to_surface"] >= dead.rig.y and state_hash(dead) == before
