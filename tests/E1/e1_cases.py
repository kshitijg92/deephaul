"""Materialize literal test maps with production reset visibility and accounting."""

import json
from dataclasses import replace
from importlib.resources import files

from deephaul.core import engine
from deephaul.core.engine import step as action_result
from deephaul.core.physics import primitive_step as primitive
from deephaul.testing import fixtures, stub_engine


def opening(name="stub", *, variant="full", cells=(), rules=None, config=None,
            tick=0, sold_surface=None, **rig_fields):
    config = engine.make_config(variant=variant, profile=(
        "default" if name == "default" else "tiny-" + name), **(config or {}))
    world = (stub_engine.generate_world(7, config) if name == "default"
             else fixtures.tiny_world(name))
    if rules:
        world = replace(world, rules=replace(world.rules, **rules))
    terrain, ore, hazard = (a.copy() for a in (world.terrain0, world.ore0, world.hazard0))
    for x, y, tile, ore_id, flag in cells:
        terrain[y, x], ore[y, x], hazard[y, x] = tile, ore_id, flag
    rig = replace(engine.initial_state(world, config).rig, **rig_fields)
    return engine.initial_state(world, config, rig=rig, terrain=terrain, ore=ore, hazard=hazard,
                                tick=tick, sold_surface=sold_surface)


def vectors():
    return json.loads(files("deephaul.testing").joinpath("fixtures/transition_vectors.json").read_text())
