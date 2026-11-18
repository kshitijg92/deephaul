"""Literal E-005 starts for P2 tests: a tiny fixture *world* with explicit opening overrides.

The frozen tiny suite (C0-18) is a planner-exactness artifact whose horizons and endowments are
tuned for the exact solver. Tests of individual mechanisms build their own openings here instead, so
they do not depend on the suite's shapes.
"""
from dataclasses import replace

from deephaul.core import engine as E
from deephaul.testing.fixtures import tiny_world


def literal(world_name: str, *, ticks: int = 96, calls: int = 24, variant: str = "fog", mode: str = "haul",
            action_set: str = "macro", rig: dict | None = None, open_tiles=(), tick: int = 0, sold=None):
    """initial_state(world, config, rig=...) for `tiny-<world_name>` with the given horizons."""
    cfg = E.make_config(mode, variant, profile="tiny-" + world_name, tick_budget=ticks, call_cap=calls,
                        action_set=action_set)
    world = tiny_world(world_name)
    start_rig = replace(E.initial_state(world, cfg).rig, **(rig or {}))
    terrain, ore, hazard = world.terrain0.copy(), world.ore0.copy(), world.hazard0.copy()
    for x, y in open_tiles:
        terrain[y, x], ore[y, x], hazard[y, x] = 1, 0, 0
    return E.initial_state(world, cfg, rig=start_rig, terrain=terrain, ore=ore, hazard=hazard, tick=tick,
                           sold_surface=sold)


def pair(world_name: str, **kw):
    """The same literal opening in both variants (only the variant differs, E-005)."""
    return {v: literal(world_name, variant=v, **kw) for v in ("fog", "full")}
