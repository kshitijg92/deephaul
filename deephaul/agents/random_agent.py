"""The frozen random policy used for the §5.2 anchor."""

import numpy as np

from dh_api.local_preview import plan_path
from dh_api.obs import KnowledgeView, decode_obs
from dh_api.policy import Action, EpisodeInfo, Obs, Policy
from dh_api.public_rules import (
    BITS, ITEMS, LINES, ORE_GLYPHS, ORE_MASS, SCAN_FUEL, TERRAIN_GLYPHS,
    RulesProfile, burn_slot, dig_fuel, heat_level, lift_fuel, profile,
)


_DIRECTIONS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
_KEEL = TERRAIN_GLYPHS.index("X")
_ROCK = TERRAIN_GLYPHS.index("#")
_OPEN_TILES = tuple(TERRAIN_GLYPHS.index(glyph) for glyph in ".$_")
_SHIELD = LINES.index("shield")
_RADIUS = 6

# SHIM(C0): E-012 omits these public §1.5 and §1.8 costs from the allowlist.
_OPEN_MOVE_FUEL = 1
_REFUEL_FU_PER_CREDIT = 5
_REPAIR_CREDITS_PER_HP = 2


def _in_bounds(kv: KnowledgeView, x: int, y: int) -> bool:
    return 0 <= x < kv.width and 0 <= y < kv.height


def _move_admissible(kv: KnowledgeView, prof: RulesProfile, direction: str,
                     mass: int, capacity: int) -> bool:
    rig = kv.rig
    dx, dy = _DIRECTIONS[direction]
    x, y = rig.x + dx, rig.y + dy
    if not _in_bounds(kv, x, y) or heat_level(y, prof) - rig.tiers[_SHIELD] >= 2:
        return False

    terrain = int(kv.know.terrain_k[y, x])
    if terrain == _KEEL:
        return False
    ore = int(kv.know.ore_k[y, x])
    if ore and mass + ORE_MASS[ore - 1] > capacity:
        return False

    lift = lift_fuel(mass) if direction == "U" else 0
    if terrain in _OPEN_TILES or (terrain == 0 and y in (0, prof.depot_row)):
        return rig.fuel >= lift + _OPEN_MOVE_FUEL

    terrains = (terrain,)
    if terrain == 0:
        # Ordinary play reveals all neighbors. For a partial view use §4.3 bounds.
        if any(y in rows for rows in prof.keel_rows):
            terrains = (_ROCK,)
        else:
            terrains = next(
                (codes for (_, lo, hi), codes in zip(prof.bands, prof.band_terrains)
                 if lo <= y <= hi),
                (),
            )
        if not terrains:
            return False
    cost = max(dig_fuel(kv.know.burn_hi[burn_slot(code)], code, rig.bit_active)
               for code in terrains)
    return rig.fuel >= lift + cost


def _line_buyable(kv: KnowledgeView, prof: RulesProfile, index: int) -> bool:
    prices = prof.tier_price[index]
    next_tier = kv.rig.tiers[index] + 1
    return next_tier < len(prices) and 0 <= prices[next_tier] <= kv.rig.credits


def _bit_buyable(kv: KnowledgeView, prof: RulesProfile, index: int) -> bool:
    return (not kv.rig.bits_owned & (1 << index)
            and 0 <= prof.bit_price[index] <= kv.rig.credits)


def _base_actions(kv: KnowledgeView, prof: RulesProfile, fuel_missing: int,
                  hull_missing: int) -> list[Action]:
    rig = kv.rig
    actions: list[Action] = []
    if any(rig.cargo):
        actions.append({"type": "sell"})
    actions.extend({"type": "buy", "item": item} for i, item in enumerate(LINES)
                   if _line_buyable(kv, prof, i))
    actions.extend({"type": "buy", "item": bit} for i, bit in enumerate(BITS[1:], 1)
                   if _bit_buyable(kv, prof, i))
    actions.extend({"type": "buy", "item": item, "qty": 1} for i, item in enumerate(ITEMS)
                   if rig.items[i] < prof.item_max[i] and prof.item_price[i] <= rig.credits)
    if 0 < fuel_missing <= _REFUEL_FU_PER_CREDIT * rig.credits:
        actions.append({"type": "buy", "item": "refuel"})
    if 0 < hull_missing <= rig.credits // _REPAIR_CREDITS_PER_HP:
        actions.append({"type": "buy", "item": "repair"})
    actions.extend({"type": "switch_bit", "bit": bit} for i, bit in enumerate(BITS)
                   if i != rig.bit_active and rig.bits_owned & (1 << i))
    return actions


def _admissible_actions(kv: KnowledgeView, obs: Obs) -> list[Action]:
    rig = kv.rig
    prof = profile(kv.profile)
    status = obs["status"]
    actions = [{"type": "moves", "seq": direction} for direction in _DIRECTIONS
               if _move_admissible(kv, prof, direction, status["cargo_mass"], status["cargo_cap"])]
    if rig.fuel >= SCAN_FUEL:
        actions.append({"type": "scan"})

    at_base = status["at_base"]
    fuel_missing = status["fuel_cap"] - rig.fuel
    hull_missing = status["hull_cap"] - rig.hull
    if at_base:
        actions.extend(_base_actions(kv, prof, fuel_missing, hull_missing))
    cell, kit, charge, recall = rig.items
    if cell and fuel_missing > 0:
        actions.append({"type": "use", "item": "fuel_cell"})
    if kit and hull_missing > 0:
        actions.append({"type": "use", "item": "repair_kit"})
    if charge:
        for direction, (dx, dy) in _DIRECTIONS.items():
            x, y = rig.x + dx, rig.y + dy
            if 0 < y < prof.depot_row and _in_bounds(kv, x, y):
                actions.append({"type": "use", "item": "charge", "dir": direction})
    if recall and not at_base:
        actions.append({"type": "use", "item": "recall"})
    actions.extend({"type": "jettison", "items": {glyph: 1}}
                   for glyph, count in zip(ORE_GLYPHS, rig.cargo) if count)
    return actions


def _targets(kv: KnowledgeView) -> list[tuple[int, int]]:
    x, y = kv.rig.x, kv.rig.y
    return [
        (tx, ty)
        for ty in range(max(0, y - _RADIUS), min(kv.height, y + _RADIUS + 1))
        for tx in range(max(0, x - _RADIUS), min(kv.width, x + _RADIUS + 1))
        if (tx, ty) != (x, y) and kv.know.terrain_k[ty, tx] not in (0, _KEEL)
        and plan_path(kv, (tx, ty)) is not None
    ]


class _RandomPolicy:
    def reset(self, info: EpisodeInfo) -> None:
        self._macro = info["action_set"] == "macro"
        bit_generator = np.random.PCG64(0)
        bit_generator.state = info["baseline_rng_state"]
        self._rng = np.random.Generator(bit_generator)

    def act(self, obs: Obs) -> Action:
        kv = decode_obs(obs)
        branch = self._rng.integers(0, 2, dtype=np.int64)
        if branch == 0 and self._macro:
            targets = _targets(kv)
            if targets:
                x, y = targets[self._rng.integers(0, len(targets), dtype=np.int64)]
                return {"type": "move_to", "x": x, "y": y, "confirm": True}

        actions = _admissible_actions(kv, obs)
        if actions:
            return actions[self._rng.integers(0, len(actions), dtype=np.int64)]
        if self._macro:
            return {"type": "move_to", "x": kv.rig.x, "y": kv.rig.y, "confirm": False}
        return {"type": "end_run"}


def make_policy() -> Policy:
    return _RandomPolicy()
