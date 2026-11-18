"""Literal starts for the C0 corpus vectors outside the 40+8 planner suite."""
from dataclasses import replace
from functools import lru_cache

from deephaul.core import engine
from deephaul.core.types import Rig
from deephaul.server.seeds import SeedStore
from deephaul.testing.fixtures import corpus, tiny_world


@lru_cache(maxsize=1)
def cases():
    rows = [r for kind in ("regressions", "boundaries", "long_macro", "route_merge", "terminal") for r in corpus(kind)]
    return {r["id"]: r["input"] for r in rows}


def checkpoint(name):
    v = cases().get(name, {})
    if isinstance(v, list):
        first, second = v
        cap = (10 if first == "invalid_streak" else 1) if second == "call_cap" else 24
        ticks = 2 if first == "destroyed" else 1 if "timeout" in v else 48
        cfg = engine.make_config(profile="tiny-stub", call_cap=cap, tick_budget=ticks)
        world = tiny_world("stub")
        start = engine.initial_state(world, cfg)
        terrain, ore, hazard = world.terrain0.copy(), world.ore0 * 0, world.hazard0 * 0
        fuel = 0 if "stranded" in v else 10
        y = 4 if first == "arrived" else 1
        rig = replace(start.rig, x=2, y=y, cargo=(1, 0, 0, 0, 0, 0), fuel=fuel)
        tick = ticks if "timeout" in v and first not in ("destroyed", "arrived") else 0
        if first == "destroyed":
            rig = replace(rig, hull=1, fuel=world.rules.burn[0])
            terrain[2, 2], hazard[2, 2] = 2, 1
        if first == "arrived":
            rig = replace(rig, fuel=1)
        s = engine.initial_state(world, cfg, rig=rig, terrain=terrain, ore=ore, hazard=hazard, tick=tick)
        if first == "destroyed":
            from deephaul.core.knowledge import learn_burn
            s = replace(s, know=learn_burn(s.know, 2, world.rules.burn[0]))
        if first == "invalid_streak":
            s = replace(s, invalid_streak=9, calls=9)
        return s
    if name == "long_macro":
        world = tiny_world(v["world"])
        cfg = engine.make_config(**v["config"])
        rig = Rig(**{k: tuple(x) if isinstance(x, list) else x for k, x in v["rig"].items()})
        return engine.initial_state(world, cfg, rig=rig)
    if name == "route_merge":
        world = tiny_world(v["world"])
        cfg = engine.make_config(profile=v["observation"]["profile"], variant="full")
        kv = engine.decode_obs(v["observation"])
        return replace(engine.initial_state(world, cfg, rig=kv.rig), know=kv.know)
    if name in ("last-arrival", "last-preview", "controller-probe"):
        world = tiny_world("stub")
        cfg = engine.make_config(profile="tiny-stub", tick_budget=300, call_cap=2 if name == "controller-probe" else 1)
        start = engine.initial_state(world, cfg)
        rig = replace(start.rig, x=2, y=3, cargo=(1, 0, 0, 0, 0, 0))
        terrain = start.terrain.copy()
        terrain[4, 2] = 1
        tick = 149 if name == "controller-probe" else 298
        return engine.initial_state(world, cfg, rig=rig, terrain=terrain, ore=start.ore * 0,
                                    hazard=start.hazard * 0, tick=tick)
    cfg = engine.make_config(tick_budget=2 + v["remaining"] if "remaining" in v else 3000)
    start = engine.reset(0, cfg)
    world = start.world
    terrain, ore, hazard = world.terrain0.copy(), world.ore0 * 0, world.hazard0 * 0
    rig = start.rig
    rules = world.rules
    if name.startswith("consumables-"):
        rig = replace(rig, fuel=v.get("fuel", rig.fuel), hull=v.get("hull", rig.hull),
                      items=(v.get("carried", 1), 1, 0, 0))
    elif name.startswith("shield-4-gas-"):
        rig = replace(rig, y=5, tiers=(0, v["hull_tier"], 0, v["shield_tier"], 0))
        rules = replace(rules, gas_dmg=v["raw"])
        terrain[6, rig.x], hazard[6, rig.x] = 2, 1
    elif name.startswith("heat-order-"):
        rig = replace(rig, y=v["row"], hull=v["hull"], tiers=(0, 0, 0, v["shield"], 0), items=(0, 1, 0, 1))
        rules = replace(rules, heat_rate=v["raw_heat"])
    elif name.startswith("fuel-refusal-"):
        v = cases()["fuel-refusal-0"]
        rig = replace(rig, y=70, fuel=v["fuel"], tiers=(0, 0, 0, 3, 0))
        coefficient = v["burn_values"][int(name.rsplit("-", 1)[1])]
        rules = replace(rules, burn=(*rules.burn[:4], coefficient, rules.burn[5]))
        terrain[71, rig.x] = 6
    elif name.startswith("fall-budget-"):
        rig = replace(rig, x=15, y=5)
        terrain[5, 16], hazard[5, 16] = 2, 2
        terrain[6:6+v["open_below"], 16] = 1
    else:
        raise KeyError(name)
    terrain[rig.y, rig.x] = terrain[rig.y, rig.x] if rig.y == 0 else 1
    world = replace(world, terrain0=terrain, ore0=ore, hazard0=hazard, rules=rules)
    return engine.initial_state(world, cfg, rig=rig)


class CorpusStore(SeedStore):
    def fixture(self, seed_ref, *, config=None):
        if not seed_ref.startswith("fixture:v1-"):
            return super().fixture(seed_ref, config=config)
        state = checkpoint(seed_ref.removeprefix("fixture:v1-"))
        if config is not None and config != state.config:
            raise ValueError("unregistered corpus config")
        return state
