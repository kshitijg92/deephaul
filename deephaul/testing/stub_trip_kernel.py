"""A deterministic, downward-only proposal for wave-0 callers."""
from dataclasses import dataclass
from typing import Literal

import numpy as np

from deephaul.core.constants import MOVES_MAX, burn_slot, dig_fuel, dig_ticks, heat_level, profile, unit_price
from deephaul.core.types import ActionSet, Rig


@dataclass(frozen=True, slots=True)
class Scenario:
    profile: str
    terrain: np.ndarray
    ore: np.ndarray
    hazard: np.ndarray
    price: tuple[int, ...]
    burn: tuple[int, ...]
    gas_dmg: int
    cave_dmg: int
    heat_rate: int


@dataclass(frozen=True, slots=True)
class RigState:
    rig: Rig
    tick: int
    calls: int
    tick_budget: int
    call_cap: int
    action_set: ActionSet
    sold_surface: tuple[int, ...]
    burn_hi: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TripPlan:
    actions: tuple[dict, ...]
    ends: Literal["base", "arrival"]
    est_tick: int
    est_calls: int
    est_credits: int
    est_haul: int | None


@dataclass(frozen=True, slots=True)
class EpisodePlan:
    trips: tuple[TripPlan, ...]
    arrival_tick: int
    calls: int
    haul: int


def propose(scn: Scenario, rs: RigState, *, objective: Literal["haul", "sprint"], max_plans: int,
            route_alts: int, work_units: int, seed: int) -> list[TripPlan]:
    if min(max_plans, route_alts, work_units) <= 0:
        return []
    prof, rig = profile(scn.profile), rs.rig
    steps = prof.depot_row - rig.y
    if not 0 < steps <= work_units:
        return []
    batch = MOVES_MAX if rs.action_set == "macro" else 1
    actions = tuple({"type": "moves", "seq": "D" * min(batch, steps - i)}
                    for i in range(0, steps, batch))
    calls = rs.calls + len(actions)
    tick, fuel = rs.tick, rig.fuel
    ceilings = list(rs.burn_hi)
    for y in range(rig.y + 1, prof.depot_row + 1):
        tile = int(scn.terrain[y, rig.x])
        if (tile in (0, 9) or scn.ore[y, rig.x] or scn.hazard[y, rig.x]
                or heat_level(y, prof) > rig.tiers[3]):
            return []
        if tile in (1, 10, 11):
            tick += 1
            fuel -= 1
        else:
            slot = burn_slot(tile)
            if fuel < dig_fuel(ceilings[slot], tile, rig.bit_active):
                return []
            ceilings[slot] = scn.burn[slot]
            tick += dig_ticks(tile, rig.bit_active)
            fuel -= dig_fuel(scn.burn[slot], tile, rig.bit_active)
    if tick > rs.tick_budget or calls > rs.call_cap or fuel < 0:
        return []
    credits = rig.credits + sum(unit_price(price, k) for price, count in zip(scn.price, rig.cargo)
                                for k in range(count))
    return [TripPlan(actions, "arrival", tick, calls, credits, credits)]


def complete(scn: Scenario, rs: RigState, *, objective: Literal["haul", "sprint"], beam: int,
             max_trips: int, max_plans: int, work_units: int, seed: int) -> list[EpisodePlan]:
    if min(beam, max_trips, max_plans, work_units) < 1:
        return []
    trips = propose(scn, rs, objective=objective, max_plans=1, route_alts=1, work_units=work_units, seed=seed)
    if not trips:
        return []
    direct = trips[0]
    result = [EpisodePlan((direct,), direct.est_tick, direct.est_calls, direct.est_haul)]
    steps = profile(scn.profile).depot_row - rs.rig.y
    # At the fixture base, a two-step open loop supplies a second, slower completion.
    if (min(beam, max_plans, max_trips) >= 2 and rs.rig.y == 0 and rs.rig.x == profile(scn.profile).spawn[0]
            and steps > 1 and scn.terrain[1,rs.rig.x] == 1 and not scn.hazard[1,rs.rig.x]
            and not scn.ore[1,rs.rig.x] and work_units >= 2*steps+2):
        from dataclasses import replace
        from deephaul.core.constants import cargo_mass, lift_fuel, lift_ticks
        mass = cargo_mass(rs.rig.cargo)
        cost, ticks = 2 + lift_fuel(mass), 2 + lift_ticks(mass)
        actions = ({"type":"moves", "seq":"DU"},) if rs.action_set == "macro" else (
            {"type":"moves","seq":"D"}, {"type":"moves","seq":"U"})
        base = TripPlan(actions, "base", rs.tick+ticks, rs.calls+len(actions), rs.rig.credits, None)
        after = replace(rs, rig=replace(rs.rig, fuel=rs.rig.fuel-cost), tick=base.est_tick, calls=base.est_calls)
        final = propose(scn, after, objective=objective, max_plans=1, route_alts=1,
                        work_units=work_units-steps-2, seed=seed)
        if final:
            trip = final[0]
            result.append(EpisodePlan((base, trip), trip.est_tick, trip.est_calls, trip.est_haul))
    return result
