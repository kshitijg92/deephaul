"""Coordinate routing over the public knowledge graph in §4.3."""

from bisect import bisect_left
from heapq import heappop, heappush

import numpy as np

from . import constants as C
from .types import LINES, ORE_GLYPHS, KnowledgeView, Objective, PlanEstimate, RulesProfile, Warning


# An entry cost is (ticks_lo, ticks_hi, fuel_lo, fuel_hi), before lift.
type _Cost = tuple[int, int, int, int]
type _RowCosts = tuple[_Cost, ...]
type _Key = tuple[int, int, str]

_BLOCKED = (0, 0, 0, 0)
_OPEN = (C.OPEN_MOVE_TICKS, C.OPEN_MOVE_TICKS, C.OPEN_MOVE_FUEL, C.OPEN_MOVE_FUEL)
_ORE_MASS = (0, *C.ORE_MASS)
_HULL = LINES.index("hull")
_HOLD = LINES.index("hold")
_SHIELD = LINES.index("shield")


def _entry_costs(kv: KnowledgeView, prof: RulesProfile) -> list[_RowCosts]:
    dig_costs = [_BLOCKED, _OPEN]
    bit = kv.rig.bit_active
    for terrain in range(2, 9):
        slot = C.burn_slot(terrain)
        ticks = C.dig_ticks(terrain, bit)
        dig_costs.append((ticks, ticks,
                          C.dig_fuel(kv.know.burn_lo[slot], terrain, bit),
                          C.dig_fuel(kv.know.burn_hi[slot], terrain, bit)))

    unknown = [_BLOCKED] * prof.height
    for (_, first, last), terrains in zip(prof.bands, prof.band_terrains, strict=True):
        costs = [dig_costs[terrain] for terrain in terrains]
        bounds = (min(c[0] for c in costs), max(c[1] for c in costs),
                  min(c[2] for c in costs), max(c[3] for c in costs))
        unknown[first:last + 1] = [bounds] * (last - first + 1)
    for band in prof.keel_rows:
        for y in band:
            unknown[y] = dig_costs[4]
    unknown[0] = unknown[prof.depot_row] = _OPEN

    known = (*dig_costs[1:], _BLOCKED, _OPEN, _OPEN)
    return [(bounds, *known) for bounds in unknown]


def _entry_lead(cost: _Cost, fuel_weight: int, ticks_weight: int) -> int:
    _, ticks_hi, fuel_lo, fuel_hi = cost
    return ticks_hi * ticks_weight + ((fuel_lo + fuel_hi) // 2) * fuel_weight


def _search(kv: KnowledgeView, target: tuple[int, int], mass: int, capacity: int,
            leads: list[int], pickup_mass: list[int], lift_weight: tuple[int, int]) -> str | None:
    stride = kv.width + 2
    end = (target[1] + 1) * stride + target[0] + 1
    start = (kv.rig.y + 1) * stride + kv.rig.x + 1
    if not leads[end]:
        return None

    initial = (0, 0, "")
    frontier: list[list[tuple[_Key, int]] | None] = [None] * len(leads)
    frontier[start] = [(initial, mass)]
    # A settled label has a smaller key than every subsequent candidate.
    settled_mass = [capacity + 1] * len(leads)
    queue = [(initial, start, mass)]
    moves = []
    for direction in "DLRU":
        dx, dy = C.DIRECTION_OFFSETS[direction]
        moves.append((direction, dx + dy * stride))
    fuel_weight, ticks_weight = lift_weight
    lift_leads = {}

    while queue:
        key, cell, mass = heappop(queue)
        pending = frontier[cell]
        if not pending or pending[0] != (key, mass):
            continue
        del pending[0]
        settled_mass[cell] = mass
        lead, steps, seq = key
        if cell == end:
            return seq

        for direction, offset in moves:
            next_cell = cell + offset
            edge_lead = leads[next_cell]
            if not edge_lead:
                continue
            next_mass = mass + pickup_mass[next_cell]
            if next_mass >= settled_mass[next_cell]:
                continue
            if direction == "U":
                lift = lift_leads.get(mass)
                if lift is None:
                    lift = C.lift_fuel(mass) * fuel_weight + C.lift_ticks(mass) * ticks_weight
                    lift_leads[mass] = lift
                edge_lead += lift

            next_key = (lead + edge_lead, steps + 1, seq + direction)
            candidate = (next_key, next_mass)
            labels = frontier[next_cell]
            if not labels:
                frontier[next_cell] = [candidate]
            else:
                # Pending labels are ordered by increasing key and decreasing mass.
                index = bisect_left(labels, candidate)
                if ((index and labels[index - 1][1] <= next_mass)
                        or (index < len(labels) and labels[index] == candidate)):
                    continue
                # Dominated labels form a contiguous slice after the insertion point.
                last = index
                while last < len(labels) and labels[last][1] >= next_mass:
                    last += 1
                labels[index:last] = [candidate]
            heappush(queue, (next_key, next_cell, next_mass))
    return None


def _estimate(kv: KnowledgeView, target: tuple[int, int], seq: str, mass: int,
              row_costs: list[_RowCosts], heat: list[int], depot_row: int) -> PlanEstimate:
    x, y = kv.rig.x, kv.rig.y
    raw_heat = kv.know.heat_rate_seen
    raw_lo, raw_hi = C.HEAT_RATE_RANGE if raw_heat == -1 else (raw_heat, raw_heat)
    heat_per_tick_lo = C.armour(raw_lo, kv.rig.tiers[_HULL])
    heat_per_tick_hi = C.armour(raw_hi, kv.rig.tiers[_HULL])
    ticks_lo = ticks_hi = fuel_lo = fuel_mid = fuel_hi = heat_lo = heat_hi = 0
    unknown_tiles = flagged_tiles = 0
    pickups = [0] * len(ORE_GLYPHS)

    for direction in seq:
        dx, dy = C.DIRECTION_OFFSETS[direction]
        x, y = x + dx, y + dy
        terrain = int(kv.know.terrain_k[y, x])
        t_lo, t_hi, f_lo, f_hi = row_costs[y][terrain]
        if direction == "U":
            lift_ticks, lift_fuel = C.lift_ticks(mass), C.lift_fuel(mass)
            t_lo, t_hi = t_lo + lift_ticks, t_hi + lift_ticks
            f_lo, f_hi = f_lo + lift_fuel, f_hi + lift_fuel
        ticks_lo += t_lo
        ticks_hi += t_hi
        fuel_lo += f_lo
        fuel_mid += (f_lo + f_hi) // 2
        fuel_hi += f_hi
        if heat[y] > 0:
            heat_lo += t_lo * heat_per_tick_lo
            heat_hi += t_hi * heat_per_tick_hi
        flagged_tiles += int(kv.know.hz_pos[y, x] > 0)
        if terrain == 0:
            unknown_tiles += int(y != 0 and y != depot_row)
        else:
            ore = int(kv.know.ore_k[y, x])
            if ore:
                pickups[ore - 1] += 1
                mass += _ORE_MASS[ore]

    warnings: list[Warning] = []
    if unknown_tiles:
        warnings.append("unknown_ore")
    if flagged_tiles:
        warnings.append("flagged")
    if heat_hi:
        warnings.append("heat")
    if fuel_hi > kv.rig.fuel:
        warnings.append("fuel_upper_exceeds_current")
    if kv.tick + ticks_hi > kv.tick_budget:
        warnings.append("budget")
    return {
        "target": [target[0], target[1]], "steps": len(seq), "seq": seq,
        "est_ticks": {"lo": ticks_lo, "hi": ticks_hi},
        "est_fuel": {"lo": fuel_lo, "mid": fuel_mid, "hi": fuel_hi},
        "est_heat_dmg": {"lo": heat_lo, "hi": heat_hi},
        "unknown_tiles": unknown_tiles, "flagged_tiles": flagged_tiles,
        "ore_on_path": {glyph: n for glyph, n in zip(ORE_GLYPHS, pickups) if n},
        "mass_after": mass, "warnings": warnings,
    }


def plan_path(kv: KnowledgeView, target: tuple[int, int], objective: Objective = "fuel",
              avoid_flagged: bool = True) -> PlanEstimate | None:
    """Return the optimal public estimate used by coordinate previews and commits."""
    x, y = target
    if not (0 <= x < kv.width and 0 <= y < kv.height):
        return None

    prof = C.profile(kv.profile)
    mass = C.cargo_mass(kv.rig.cargo)
    if target == (kv.rig.x, kv.rig.y):
        return _estimate(kv, target, "", mass, [], [], prof.depot_row)

    row_costs = _entry_costs(kv, prof)
    heat = [C.heat_level(y, prof) - kv.rig.tiers[_SHIELD] for y in range(prof.height)]
    fuel_weight, ticks_weight = (1000, 1) if objective == "fuel" else (1, 1000)
    known_leads = tuple(_entry_lead(cost, fuel_weight, ticks_weight) for cost in row_costs[0][1:])
    locked_leads = (0,) * len(row_costs[0])
    row_leads = np.array([
        (_entry_lead(costs[0], fuel_weight, ticks_weight), *known_leads) if deficit < 2 else locked_leads
        for costs, deficit in zip(row_costs, heat, strict=True)
    ])
    terrain = kv.know.terrain_k
    leads = np.take_along_axis(row_leads, terrain, axis=1)
    leads[(np.where(terrain != 0, kv.know.ore_k, 0) > 0) & (np.array(heat)[:, None] > 0)] = 0
    if avoid_flagged:
        leads += 50_000 * ((kv.know.hz_pos > 0) & (leads > 0))
    pickup_mass = np.array(_ORE_MASS)[np.where(terrain != 0, kv.know.ore_k, 0)]
    # The blocked border lets the search use flat offsets in all four directions.
    seq = _search(kv, target, mass, prof.tier_value[_HOLD][kv.rig.tiers[_HOLD]],
                  np.pad(leads, 1).ravel().tolist(), np.pad(pickup_mass, 1).ravel().tolist(),
                  (fuel_weight, ticks_weight))
    if seq is None:
        return None
    return _estimate(kv, target, seq, mass, row_costs, heat, prof.depot_row)
