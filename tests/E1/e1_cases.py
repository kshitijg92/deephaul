"""Build literal openings and connect E1 transition helpers to C0 test providers."""

import json
from dataclasses import replace
from importlib.resources import files

from deephaul.core import macros, physics
from deephaul.schemas.validate import validate_action
from deephaul.testing import fixtures, stub_engine, stub_knowledge, stub_market

# SHIM(E3): wave-1 fixture binding. Production physics has no dependency on testing.
primitive = physics.make_primitive(stub_knowledge, stub_market.sell)


def opening(name="stub", *, variant="full", cells=(), rules=None, config=None,
            tick=0, sold_surface=None, **rig_fields):
    config = stub_engine.make_config(variant=variant, profile=(
        "default" if name == "default" else "tiny-" + name), **(config or {}))
    world = (stub_engine.generate_world(7, config) if name == "default"
             else fixtures.tiny_world(name))
    if rules:
        world = replace(world, rules=replace(world.rules, **rules))
    terrain, ore, hazard = (a.copy() for a in (world.terrain0, world.ore0, world.hazard0))
    for x, y, tile, ore_id, flag in cells:
        terrain[y, x], ore[y, x], hazard[y, x] = tile, ore_id, flag
    rig = replace(stub_engine.initial_state(world, config).rig, **rig_fields)
    return stub_engine.initial_state(world, config, rig=rig, terrain=terrain, ore=ore, hazard=hazard,
                                     tick=tick, sold_surface=sold_surface)


def vectors():
    return json.loads(files("deephaul.testing").joinpath("fixtures/transition_vectors.json").read_text())


def action_result(before, action, *, plan_path=stub_engine.plan_path):
    """Test driver supplies only the missing engine's counting, validation and dispatch."""
    if before.outcome != "running":
        return physics.finish_action(before, before, None)
    state = replace(before, calls=before.calls + 1)
    if validate_action(action, state.config) is not None:
        state = replace(state, invalid_streak=state.invalid_streak + 1)
        return physics.finish_action(before, state, None, error="bad_action")
    state = replace(state, invalid_streak=0)
    kind = action["type"]
    if kind in ("moves", "move_to", "return_to_base"):
        state, seq, preview, error = macros.prepare_macro(state, action, stub_engine.knowledge_view, plan_path)
        if seq is None:
            return physics.finish_action(before, state, kind, error=error, preview=preview)
        state, events, stop, executed = macros.execute(state, seq, primitive)
        return physics.finish_action(before, state, kind, events=events, interrupted=stop, executed=executed)
    state, events, error = physics.nonmovement(state, action, stub_knowledge)
    return physics.finish_action(before, state, kind, events=events, error=error)
