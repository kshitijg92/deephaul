"""Data access for wave-0 conformance and solver inputs."""
import json
from importlib.resources import files

import numpy as np

from deephaul.core import constants as C
from deephaul.core.state import GameState, HiddenRules, World
from deephaul.core.types import Rig

from . import stub_engine


def _load(name: str):
    return json.loads(files(__package__).joinpath("fixtures", name + ".json").read_text(encoding="utf-8"))


def tiny_world(name: str) -> World:
    short_name = name.removeprefix("tiny-")
    worlds = _load("tiny_worlds")
    if short_name not in worlds:
        descriptor = _load("tiny_cases").get(short_name, {})
        short_name = descriptor.get("world", short_name)
    try:
        raw = worlds[short_name]
    except KeyError:
        raise ValueError(f"unknown tiny world {name!r}") from None
    terrain = np.array([[C.TERRAIN_GLYPHS.index(g) for g in row] for row in raw["terrain"]], dtype=np.uint8)
    ore, hazard, veins = (np.zeros_like(terrain) for _ in range(3))
    for x, y, glyph in raw["ores"]:
        ore[y, x] = C.ORE_GLYPHS.index(glyph) + 1
    for x, y, code in raw["hazards"]:
        hazard[y, x] = code
    rules = dict(raw["rules"])
    rules["price"] = tuple(rules["price"])
    rules["burn"] = tuple(rules["burn"])
    return World(terrain, ore, hazard, veins, HiddenRules(**rules),
                 np.array(raw["spine"], dtype=np.int16).reshape((-1, 2)),
                 raw["noise_key"], 0)


def tiny_world_cases() -> list[tuple[str, GameState]]:
    return _cases(C.TINY_NAMES)


def tiny_world_spares() -> list[tuple[str, GameState]]:
    return _cases(C.SPARE_NAMES)


def _cases(names):
    try:
        from deephaul.core import engine as backend
    except ImportError:
        # SHIM(E1): wave 0 materialises the same descriptors on the fixture backend.
        from importlib.util import find_spec
        if find_spec("deephaul.core.engine") is not None:
            raise
        backend = stub_engine
    cases = []
    descriptors = _load("tiny_cases")
    for name in names:
        raw = descriptors[name]
        world = tiny_world(raw["world"])
        config = backend.make_config(profile=raw["profile"], **raw["config"])
        kwargs = {}
        if raw.get("rig"):
            rig = raw["rig"]
            kwargs["rig"] = Rig(**{key: tuple(value) if isinstance(value, list) else value
                                  for key, value in rig.items()})
        for key in ("tick", "sold_surface"):
            if key in raw:
                kwargs[key] = tuple(raw[key]) if key == "sold_surface" else raw[key]
        if raw.get("tiles"):
            terrain, ore, hazard = (array.copy() for array in (world.terrain0, world.ore0, world.hazard0))
            for x, y, glyph in raw["tiles"]:
                terrain[y, x], ore[y, x], hazard[y, x] = C.TERRAIN_GLYPHS.index(glyph), 0, 0
            kwargs.update(terrain=terrain, ore=ore, hazard=hazard)
        state = backend.initial_state(world, config, **kwargs)
        for action in raw.get("prefix", []):
            state, reply = backend.step(state, action)
            if not reply["ok"]:
                raise ValueError(f"illegal fixture prefix in {name}: {reply}")
        cases.append((name, state))
    return cases


def recorded_observations() -> list[dict]:
    return _load("recorded_observations")


def corpus(kind: str) -> list[dict]:
    return _load("corpus")[kind]
