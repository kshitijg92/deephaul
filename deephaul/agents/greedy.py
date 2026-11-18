"""The frozen nearest-valuable policy (§6.5)."""

from dh_api.local_preview import plan_path
from dh_api.obs import KnowledgeView, decode_obs
from dh_api.policy import Action, EpisodeInfo, Obs, Policy
from dh_api.public_rules import (
    BITS, LINES, ORE_GLYPHS, ORE_MASS, PRICE_RANGE, SCAN_FUEL, TERRAIN_GLYPHS,
    RulesProfile, burn_slot, dig_fuel, heat_level, profile,
)


_PRIORITY = ("tank", "hold", "hold", "punch", "tank", "tank", "scanner", "hold", "hull")
_DEADLINE = 600
_LIGHTEST_ORE = min(ORE_MASS)
_MASS = dict(zip(ORE_GLYPHS, ORE_MASS))
_NEG_DOUBLE_MEAN = {glyph: -sum(bounds) for glyph, bounds in zip(ORE_GLYPHS, PRICE_RANGE)}
_SHIELD = LINES.index("shield")
_KEEL = TERRAIN_GLYPHS.index("X")
_ROCK = TERRAIN_GLYPHS.index("#")
_OPEN_TILES = tuple(TERRAIN_GLYPHS.index(glyph) for glyph in ".$_")

# SHIM(C0): E-012 omits these public §1.5 and §1.8 costs from the allowlist.
_OPEN_MOVE_FUEL = 1
_REFUEL_FU_PER_CREDIT = 5
_REPAIR_CREDITS_PER_HP = 2


def _down_admissible(kv: KnowledgeView, prof: RulesProfile, room: int) -> bool:
    rig = kv.rig
    x, y = rig.x, rig.y + 1
    if y >= kv.height or heat_level(y, prof) - rig.tiers[_SHIELD] >= 2:
        return False
    terrain = int(kv.know.terrain_k[y, x])
    ore = int(kv.know.ore_k[y, x])
    if terrain == _KEEL or (ore and ORE_MASS[ore - 1] > room):
        return False
    if terrain in _OPEN_TILES or (terrain == 0 and y == prof.depot_row):
        return rig.fuel >= _OPEN_MOVE_FUEL

    terrains = (terrain,)
    if terrain == 0:
        # A partial fixture view uses the same upper cost as §4.3.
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
    return rig.fuel >= cost


def _line_buyable(kv: KnowledgeView, prof: RulesProfile, index: int) -> bool:
    prices = prof.tier_price[index]
    next_tier = kv.rig.tiers[index] + 1
    return next_tier < len(prices) and 0 <= prices[next_tier] <= kv.rig.credits


def _bit_buyable(kv: KnowledgeView, prof: RulesProfile, index: int) -> bool:
    return (not kv.rig.bits_owned & (1 << index)
            and 0 <= prof.bit_price[index] <= kv.rig.credits)


def _target(obs: Obs, kv: KnowledgeView, room: int) -> tuple[int, int] | None:
    rig = kv.rig
    # Manhattan distance bounds the steps of every possible route from below.
    candidates = sorted(
        (_NEG_DOUBLE_MEAN[glyph], abs(x - rig.x) + abs(y - rig.y), y, x)
        for x, y, glyph in obs["ores"] if _MASS[glyph] <= room
    )
    best = None
    for candidate in candidates:
        if best is not None and candidate >= best:
            break
        price, _, y, x = candidate
        route = plan_path(kv, (x, y), objective="fuel", avoid_flagged=True)
        if route is not None:
            key = (price, route["steps"], y, x)
            if best is None or key < best:
                best = key
    return (best[3], best[2]) if best is not None else None


def _mine(obs: Obs, kv: KnowledgeView, prof: RulesProfile) -> Action | None:
    status = obs["status"]
    room = status["cargo_cap"] - status["cargo_mass"]
    target = _target(obs, kv, room)
    if target is not None:
        x, y = target
        return {"type": "move_to", "x": x, "y": y, "confirm": True}
    if _down_admissible(kv, prof, room):
        return {"type": "moves", "seq": "D"}
    if kv.rig.fuel >= SCAN_FUEL:
        return {"type": "scan"}
    return None


class _GreedyPolicy:
    def reset(self, info: EpisodeInfo) -> None:
        self._phase = "MINE"
        self._priority_index = 0

    def _base(self, obs: Obs, kv: KnowledgeView, prof: RulesProfile) -> Action | None:
        status = obs["status"]
        rig = kv.rig
        if any(rig.cargo):
            return {"type": "sell"}
        refuel = min(status["fuel_cap"] - rig.fuel, _REFUEL_FU_PER_CREDIT * rig.credits)
        if refuel >= 1:
            return {"type": "buy", "item": "refuel", "qty": refuel}
        repair = min(status["hull_cap"] - rig.hull, rig.credits // _REPAIR_CREDITS_PER_HP)
        if repair >= 1:
            return {"type": "buy", "item": "repair", "qty": repair}
        if self._priority_index < len(_PRIORITY):
            item = _PRIORITY[self._priority_index]
            if item in LINES:
                buyable = _line_buyable(kv, prof, LINES.index(item))
            else:
                buyable = _bit_buyable(kv, prof, BITS.index(item))
            if buyable:
                self._priority_index += 1
                return {"type": "buy", "item": item}
        return None

    def act(self, obs: Obs) -> Action:
        kv = decode_obs(obs)
        prof = profile(kv.profile)
        status = obs["status"]
        deadline = kv.tick_budget - kv.tick <= _DEADLINE
        room = status["cargo_cap"] - status["cargo_mass"]
        low_fuel = 5 * kv.rig.fuel < 2 * status["fuel_cap"]
        return_due = room < _LIGHTEST_ORE or low_fuel or deadline
        if self._phase == "MINE":
            if not return_due:
                action = _mine(obs, kv, prof)
                if action is not None:
                    return action
            self._phase = "RETURN"
        if self._phase == "RETURN":
            if not status["at_base"]:
                return {"type": "return_to_base", "confirm": True}
            self._phase = "BASE"
        if self._phase == "BASE":
            action = self._base(obs, kv, prof)
            if action is not None:
                return action
            if not deadline:
                self._phase = "MINE"
                if not return_due:
                    action = _mine(obs, kv, prof)
                    if action is not None:
                        return action
                return {"type": "end_run"}
            if kv.rig.tiers[_SHIELD] < 2 and _line_buyable(kv, prof, _SHIELD):
                return {"type": "buy", "item": "shield"}
            self._phase = "DESCEND"

        if status["items"]["repair_kit"] and 100 * kv.rig.hull <= 35 * status["hull_cap"]:
            return {"type": "use", "item": "repair_kit"}
        return {"type": "move_to", "x": kv.rig.x, "y": prof.depot_row,
                "confirm": True, "objective": "ticks"}


def make_policy() -> Policy:
    return _GreedyPolicy()
