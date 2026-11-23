"""Physical route proposals on fully specified current maps. Safe to vendor in the FRP."""
from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product
import json
from typing import Literal

import numpy as np

from deephaul.core.constants import (
    BITS, CELL_FU, FALL_DMG, FALL_MAX, ITEMS, KIT_HP, LINES, MOVES_MAX, ORE_GLYPHS,
    ORE_MASS, RUBBLE_MAX, SELL_TICKS, SERVICE_TICKS, SWITCH_TICKS, USE_TICKS,
    armour, burn_slot, cargo_mass, dig_fuel, dig_ticks, gas_after_shield, heat_level,
    lift_fuel, lift_ticks, profile, unit_price,
)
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
class RigState03(RigState):
    """dh-0.3: RigState plus the recall uses so far and the uses allowed per game.

    A subclass, so that the frozen RigState ABI is unchanged; a plain RigState has no cap.
    """
    recalls_used: int = 0
    recall_cap: int = 1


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


# SHIM(C0): E-012's vendored public_rules excludes these named core constants.
# Public rules lines 14, 19, 28-30 specify the same physical units.
_OFFSETS = {"D": (0, 1), "L": (-1, 0), "R": (1, 0), "U": (0, -1)}
_REFUEL_PER_CREDIT = 5
_REPAIR_PER_HP = 2
_ZERO = (0,) * 6


@lru_cache(maxsize=None)
def heat_rows(prof):
    return np.array([heat_level(y, prof) for y in range(prof.height)])


def _slot(values, index, value):
    return values[:index] + (value,) + values[index + 1:]


def _sale(prices, cargo, counters):
    return sum(unit_price(p, k) for p, n, start in zip(prices, cargo, counters)
               for k in range(start, start + n))


def _canonical(actions):
    return json.dumps(actions, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class _Exhausted(Exception):
    pass


@dataclass(slots=True)
class _Work:
    left: int

    def check(self):
        if self.left <= 0:
            raise _Exhausted

    def spend(self):
        self.check()
        self.left -= 1


class _Walk:
    """One speculative prefix. Forks share maps until the first tile mutation."""

    def __init__(self, scn, rs, work):
        self.scn, self.rs, self.work = scn, rs, work
        self.prof = profile(scn.profile)
        self.terrain, self.ore, self.hazard = scn.terrain, scn.ore, scn.hazard
        self.private_maps = False
        self.rig, self.tick, self.calls = rs.rig, rs.tick, rs.calls
        self.sold, self.hi = rs.sold_surface, rs.burn_hi
        self.actions = ()
        self.packing = 0
        self.capacity = MOVES_MAX if rs.action_set == "macro" else 1
        self.outcome = "running"
        self.recalls = getattr(rs, "recalls_used", 0)

    def fork(self, *, new_trip=False):
        branch = copy(self)
        self.private_maps = branch.private_maps = False
        if new_trip:
            branch.actions, branch.packing = (), 0
        return branch

    def writable_maps(self):
        if not self.private_maps:
            self.terrain, self.ore, self.hazard = self.terrain.copy(), self.ore.copy(), self.hazard.copy()
            self.private_maps = True

    def at_base(self):
        lo, hi = self.prof.base_x
        return self.rig.y == 0 and lo <= self.rig.x <= hi

    def cap(self, line):
        return self.prof.tier_value[line][self.rig.tiers[line]]

    def recall_spent(self):
        """dh-0.3: the engine refuses recall use and purchase once the game's recall uses are spent."""
        cap = getattr(self.rs, "recall_cap", None)
        return cap is not None and self.recalls >= cap

    def target(self, direction):
        dx, dy = _OFFSETS[direction]
        return self.rig.x + dx, self.rig.y + dy

    def stranded(self):
        rig = self.rig
        if self.at_base() or rig.items[0] or (rig.items[3] and not self.recall_spent()):
            return False
        candidate = False
        for direction in _OFFSETS:
            x, y = self.target(direction)
            if not (0 <= x < self.prof.width and 0 <= y <= self.prof.depot_row):
                continue
            t = int(self.terrain[y, x])
            if t == 9 or heat_level(y, self.prof) > rig.tiers[3] + 1:
                continue
            if self.ore[y, x] and heat_level(y, self.prof) > rig.tiers[3]:
                continue
            candidate = True
            need = dig_fuel(self.hi[burn_slot(t)], t, rig.bit_active) if 2 <= t <= 8 else 1
            if rig.fuel >= need:
                return False
        return candidate

    def close(self):
        self.packing = 0
        if self.outcome == "running":
            if self.stranded():
                self.fail("stranded")
            elif self.tick >= self.rs.tick_budget:
                self.fail("timeout")
            elif self.calls >= self.rs.call_cap:
                self.fail("call_cap")

    def fail(self, reason):
        self.outcome = reason
        self.rig = replace(self.rig, cargo=_ZERO)

    def heat(self, y, ticks):
        if heat_level(y, self.prof) > self.rig.tiers[3]:
            self.damage(self.scn.heat_rate, ticks)

    def damage(self, raw, events=1):
        hp = max(0, self.rig.hull - events * armour(raw, self.rig.tiers[1]))
        self.rig = replace(self.rig, hull=hp)
        if not hp:
            self.fail("destroyed")

    def costs(self, t, up):
        mass = cargo_mass(self.rig.cargo) if up else 0
        ticks = cost = need = 1
        if 2 <= t <= 8:
            slot, bit = burn_slot(t), self.rig.bit_active
            ticks = dig_ticks(t, bit)
            cost = dig_fuel(self.scn.burn[slot], t, bit)
            need = dig_fuel(self.hi[slot], t, bit)
        return ticks + lift_ticks(mass), cost + lift_fuel(mass), need + lift_fuel(mass)

    def move(self, direction):
        """Append one primitive; refused speculation does not enter the action prefix."""
        self.work.spend()
        r = self.rig
        if self.outcome != "running" or (not self.packing and self.calls >= self.rs.call_cap):
            return "budget"
        x, y = self.target(direction)
        if not (0 <= x < self.prof.width and 0 <= y <= self.prof.depot_row):
            return "out_of_bounds"
        t = int(self.terrain[y, x])
        if t == 9:
            return "keel"
        if heat_level(y, self.prof) > r.tiers[3] + 1:
            return "heat_lock"
        ore = int(self.ore[y, x])
        if ore and heat_level(y, self.prof) > r.tiers[3]:
            return "heat_lock"
        if ore and cargo_mass(r.cargo) + ORE_MASS[ore - 1] > self.cap(2):
            return "hold_full"
        ticks, cost, need = self.costs(t, direction == "U")
        if need > r.fuel:
            return "insufficient_fuel"
        if self.tick + ticks > self.rs.tick_budget:
            return "budget"

        if self.packing:
            seq = self.actions[-1]["seq"] + direction
            self.actions = self.actions[:-1] + ({"type": "moves", "seq": seq},)
        else:
            self.calls += 1
            self.actions += ({"type": "moves", "seq": direction},)
        self.packing += 1
        self.tick += ticks
        cargo, hazard = r.cargo, int(self.hazard[y, x])
        if 2 <= t <= 8:
            self.writable_maps()
            self.terrain[y, x], self.ore[y, x], self.hazard[y, x] = 1, 0, 0
            slot = burn_slot(t)
            self.hi = _slot(self.hi, slot, self.scn.burn[slot])
            if ore:
                cargo = _slot(cargo, ore - 1, cargo[ore - 1] + 1)
        self.rig = replace(r, x=x, y=y, fuel=r.fuel - cost, cargo=cargo)
        if hazard == 1:
            self.damage(gas_after_shield(self.scn.gas_dmg, r.tiers[3]))
        elif hazard == 2:
            self.cave(x, y)
        if self.outcome == "running":
            self.heat(y, ticks)
            for row in range(y + 1, self.rig.y + 1):
                if self.outcome == "destroyed":
                    break
                self.heat(row, 1)
        if self.outcome == "running" and self.rig.y == self.prof.depot_row:
            revenue = _sale(self.scn.price, self.rig.cargo, _ZERO)
            self.rig = replace(self.rig, credits=self.rig.credits + revenue, cargo=_ZERO)
            self.outcome = "arrived"
        if hazard or self.packing == self.capacity or self.outcome != "running" or self.tick == self.rs.tick_budget:
            self.close()
        return None

    def cave(self, x, y):
        self.damage(self.scn.cave_dmg)
        if self.outcome == "destroyed":
            return
        for row in range(y - 1, max(0, y - RUBBLE_MAX - 1), -1):
            if self.terrain[row, x] != 1:
                break
            self.terrain[row, x] = 8
        for row in range(y + 1, min(y + FALL_MAX + 1, self.prof.depot_row)):
            if (self.tick == self.rs.tick_budget or self.terrain[row, x] != 1
                    or heat_level(row, self.prof) > self.rig.tiers[3] + 1):
                break
            self.tick += 1
            self.rig = replace(self.rig, y=row)
            self.damage(FALL_DMG)
            if self.outcome == "destroyed":
                break

    def transaction(self, action):
        """Apply one generated non-movement action. A failed proposal is discarded."""
        self.work.spend()
        if self.packing:
            self.close()
        if self.outcome != "running" or self.calls >= self.rs.call_cap:
            return False
        r, kind = self.rig, action["type"]
        if kind in ("buy", "sell", "switch_bit") and not self.at_base():
            return False
        change, ticks, sold, blast = {}, 1, self.sold, None
        if kind == "use":
            item = ITEMS.index(action["item"])
            if item == 3 and self.recall_spent():
                return False
            if not r.items[item]:
                return False
            ticks = USE_TICKS[item]
            if item <= 1:
                field = ("fuel", "hull")[item]
                value = getattr(r, field)
                if value == self.cap(item):
                    return False
                change[field] = min(self.cap(item), value + (CELL_FU, KIT_HP)[item])
            elif item == 2:
                x, y = self.target(action["dir"])
                if not (0 <= x < self.prof.width and 0 < y < self.prof.depot_row):
                    return False
                blast = (slice(max(1, y - 1), min(self.prof.depot_row, y + 2)),
                         slice(max(0, x - 1), min(self.prof.width, x + 2)))
            else:
                change["x"], change["y"] = self.prof.spawn
        elif kind == "buy":
            sku = action["item"]
            qty = action.get("qty", 1)
            if sku in LINES:
                line = LINES.index(sku)
                tier = r.tiers[line] + 1
                if tier >= len(self.prof.tier_price[line]):
                    return False
                cost = self.prof.tier_price[line][tier]
                change["tiers"] = _slot(r.tiers, line, tier)
            elif sku in BITS:
                bit = BITS.index(sku)
                cost = self.prof.bit_price[bit]
                if cost < 0 or r.bits_owned & (1 << bit):
                    return False
                change.update(bits_owned=r.bits_owned | (1 << bit), bit_active=bit)
            elif sku in ITEMS:
                item = ITEMS.index(sku)
                if item == 3 and self.recall_spent():
                    return False
                if qty < 1 or qty + r.items[item] > self.prof.item_max[item]:
                    return False
                change["items"] = _slot(r.items, item, qty + r.items[item])
                ticks, cost = qty, qty * self.prof.item_price[item]
            else:
                is_fuel = sku == "refuel"
                value = r.fuel if is_fuel else r.hull
                missing = self.cap(0 if is_fuel else 1) - value
                qty = min(missing, action.get("qty", missing))
                if qty <= 0:
                    return False
                ticks = SERVICE_TICKS
                cost = (qty + _REFUEL_PER_CREDIT - 1) // _REFUEL_PER_CREDIT if is_fuel else qty * _REPAIR_PER_HP
                change["fuel" if is_fuel else "hull"] = value + qty
            if cost > r.credits:
                return False
            change["credits"] = r.credits - cost
        elif kind == "switch_bit":
            bit = BITS.index(action["bit"])
            if not r.bits_owned & (1 << bit) or bit == r.bit_active:
                return False
            change["bit_active"], ticks = bit, SWITCH_TICKS
        elif kind in ("sell", "jettison"):
            quantities = action.get("items")
            count = r.cargo if quantities is None else tuple(quantities.get(g, 0) for g in ORE_GLYPHS)
            if not any(count) or any(n > held for n, held in zip(count, r.cargo)):
                return False
            change["cargo"] = tuple(a - b for a, b in zip(r.cargo, count))
            if kind == "sell":
                ticks = SELL_TICKS
                change["credits"] = r.credits + _sale(self.scn.price, count, self.sold)
                sold = tuple(a + b for a, b in zip(self.sold, count))
        else:
            raise ValueError(f"unsupported physical action {kind!r}")
        if self.tick + ticks > self.rs.tick_budget:
            return False
        self.tick += ticks
        self.calls += 1
        self.actions += (action,)
        if kind == "use":
            self.rig = replace(r, items=_slot(r.items, item, r.items[item] - 1))
        self.heat(r.y, ticks)
        if self.outcome == "running":
            if "hull" in change and kind == "use":
                change["hull"] = min(self.cap(1), self.rig.hull + KIT_HP)
            self.rig = replace(self.rig, **change)
            self.sold = sold
            if kind == "use" and item == 3 and isinstance(self.rs, RigState03):
                self.recalls += 1
            if blast:
                self.writable_maps()
                self.terrain[blast], self.ore[blast], self.hazard[blast] = 1, 0, 0
        self.close()
        return self.outcome == "running"

    def trip(self):
        self.close()
        if self.outcome == "arrived":
            return TripPlan(self.actions, "arrival", self.tick, self.calls, self.rig.credits, self.rig.credits)
        if self.outcome == "running" and self.actions and self.at_base():
            return TripPlan(self.actions, "base", self.tick, self.calls, self.rig.credits, None)
        return None


def _distance(w, x, y, goal):
    if goal == "depot":
        return w.prof.depot_row - y
    if goal == "base":
        lo, hi = w.prof.base_x
        return y + max(0, lo - x, x - hi)
    return abs(goal[0] - x) + abs(goal[1] - y)


def _path(w, goal, preference):
    """A geometric column only. Re-simulate mass, hazards, charge footprint and fuel on entry."""
    r, prof = w.rig, w.prof
    start = (r.x, r.y)
    if _distance(w, *start, goal) == 0:
        return ""
    w.work.check()
    if goal == "depot" and any(hi > r.y and level > r.tiers[3] + 1 for _, hi, level in prof.heat_bands):
        return None
    # A straight, open column is already a shortest route for either physical
    # travel cost. This also avoids running A* across a previously dug shaft.
    if goal == "depot":
        column = w.terrain[r.y + 1:prof.depot_row + 1, r.x]
        if len(column) and (column[:-1] == 1).all() and column[-1] in (1, 11):
            return "D" * len(column)
    heat = [heat_level(y, prof) - r.tiers[3] for y in range(prof.height)]
    # Heuristic route objectives diversify columns without altering physical prices.
    time_w, fuel_w, risk_w, rock_w = (
        (1, 0, 1, 0), (0, 1, 1, 0), (1, 1, 4, 0), (1, 1, 1, 4),
        (1, 0, 0, 0), (0, 1, 0, 0), (2, 1, 0, 1), (1, 2, 0, 1),
        (2, 0, 4, 1), (0, 2, 4, 1), (1, 1, 8, 0), (2, 1, 2, 6),
        (1, 2, 1, 3), (2, 1, 5, 1), (2, 2, 1, 5), (1, 3, 5, 3),
    )[preference % 16]
    costs = [1] * 12
    for t in range(2, 9):
        costs[t] = (time_w * dig_ticks(t, r.bit_active)
                    + fuel_w * dig_fuel(w.scn.burn[burn_slot(t)], t, r.bit_active) + rock_w)
    for t in (1, 10, 11):
        costs[t] = time_w + fuel_w
    costs[9] = USE_TICKS[2] + costs[1]
    mass, room = cargo_mass(r.cargo), w.cap(2) - cargo_mass(r.cargo)
    lift = time_w * lift_ticks(mass) + fuel_w * lift_fuel(mass)
    hazard_cost = (0, w.scn.gas_dmg * risk_w, w.scn.cave_dmg * risk_w)
    best, prev = {start: 0}, {}
    heap = [(_distance(w, *start, goal), 0, r.y, r.x)]
    popped = 0
    while heap:
        if popped % 64 == 0:
            w.work.check()
        popped += 1
        _, cost, y, x = heappop(heap)
        if best.get((x, y)) != cost:
            continue
        if not _distance(w, x, y, goal):
            path = []
            while (x, y) != start:
                direction, x, y = prev[x, y]
                path.append(direction)
            return "".join(reversed(path))
        for direction, (dx, dy) in _OFFSETS.items():
            nx, ny = x + dx, y + dy
            if not (0 <= nx < prof.width and 0 <= ny <= prof.depot_row) or heat[ny] >= 2:
                continue
            if ny == prof.depot_row and goal != "depot":
                continue
            tile, ore = int(w.terrain[ny, nx]), int(w.ore[ny, nx])
            if tile == 0 or (tile == 9 and not r.items[2]) or (ore and heat[ny] >= 1):
                continue
            edge = costs[tile] + hazard_cost[int(w.hazard[ny, nx])]
            if preference % 8 in (2, 6) and r.items[2] and 2 <= tile <= 8 and not ore:
                edge = min(edge, USE_TICKS[2] * time_w + costs[1])
            edge += lift if dy < 0 else 0
            if ore and ORE_MASS[ore - 1] > room:
                edge += 8
            if heat[ny] == 1:
                edge += risk_w * w.scn.heat_rate
            new = cost + edge
            if new < best.get((nx, ny), float("inf")):
                best[nx, ny], prev[nx, ny] = new, (direction, x, y)
                heappush(heap, (new + _distance(w, nx, ny, goal), new, ny, nx))
    return None


def _drop_for(w, ore):
    missing = cargo_mass(w.rig.cargo) + ORE_MASS[ore - 1] - w.cap(2)
    dropped = {}
    prices = w.scn.price
    order = sorted(range(6), key=lambda i: (prices[i] * 1000 // ORE_MASS[i], i))
    for i in order:
        n = min(w.rig.cargo[i], (missing + ORE_MASS[i] - 1) // ORE_MASS[i])
        if n:
            dropped[ORE_GLYPHS[i]] = n
            missing -= n * ORE_MASS[i]
        if missing <= 0:
            return w.transaction({"type": "jettison", "items": dropped})
    return False


def _navigate(w, goal, preference, *, route=_path):
    left_base = not w.at_base()
    while w.outcome == "running":
        seq = route(w, goal, preference)
        if seq is None:
            return False
        if not seq:
            return True
        for index, d in enumerate(seq):
            x, y = w.target(d)
            t = int(w.terrain[y, x])
            # Some columns spend a charge to bypass damage or expensive rock.
            # Preserve a target chunk when the blast is elective.
            elective = False
            if (preference % 8 in (2, 6) and w.rig.items[2] and 2 <= t <= 8
                    and (w.hazard[y, x] or dig_ticks(t, w.rig.bit_active) > USE_TICKS[2] + 1)):
                footprint = w.ore[max(1, y-1):min(w.prof.depot_row, y+2),
                                  max(0, x-1):min(w.prof.width, x+2)]
                elective = not footprint.any()
            if t == 9 or elective:
                if not w.transaction({"type": "use", "item": "charge", "dir": d}):
                    return False
                t = int(w.terrain[y, x])
            ticks, _, need = w.costs(t, d == "U")
            ore = int(w.ore[y, x])
            if ore and cargo_mass(w.rig.cargo) + ORE_MASS[ore - 1] > w.cap(2):
                if not _drop_for(w, ore):
                    return False
                ticks, _, need = w.costs(t, d == "U")
            if need > w.rig.fuel and w.rig.items[0]:
                if not w.transaction({"type": "use", "item": "fuel_cell"}):
                    return False
            hazard = int(w.hazard[y, x])
            impact = (0, gas_after_shield(w.scn.gas_dmg, w.rig.tiers[3]), w.scn.cave_dmg)[hazard]
            damage = armour(impact, w.rig.tiers[1])
            if heat_level(y, w.prof) > w.rig.tiers[3]:
                damage += ticks * armour(w.scn.heat_rate, w.rig.tiers[1])
            if hazard == 2:
                damage += FALL_MAX * armour(FALL_DMG, w.rig.tiers[1])
            # A kit takes heat before it heals. Use it on this prefix if the
            # next hot position would leave too little hull to start one there.
            kit_heat = (USE_TICKS[1] * armour(w.scn.heat_rate, w.rig.tiers[1])
                        if heat_level(y, w.prof) > w.rig.tiers[3] else 0)
            needs_kit = w.rig.hull <= damage or (index + 1 < len(seq) and w.rig.hull - damage <= kit_heat)
            if w.rig.items[1] and needs_kit and w.rig.hull < w.cap(1):
                if not w.transaction({"type": "use", "item": "repair_kit"}):
                    return False
            if w.move(d) is not None:
                return False
            if w.outcome != "running":
                return w.outcome == "arrived" and goal == "depot"
            if w.at_base() and left_base:
                if goal == "base":
                    return True
                if not w.packing:
                    return False  # A closed movement action has delivered a base visit.

            left_base |= not w.at_base()
            if (x, y) != (w.rig.x, w.rig.y):
                break  # A fall changed the start of the remaining route.
    return False


def _subsets(cargo):
    for counts in product(*(range(n + 1) for n in cargo)):
        if any(counts):
            yield {g: n for g, n in zip(ORE_GLYPHS, counts) if n}


def _base_actions(w):
    r, p = w.rig, w.prof
    if any(r.cargo):
        yield {"type": "sell"}
    for line, name in enumerate(LINES):
        next_tier = r.tiers[line] + 1
        if next_tier < len(p.tier_price[line]) and p.tier_price[line][next_tier] <= r.credits:
            yield {"type": "buy", "item": name}
    for bit, name in enumerate(BITS):
        if r.bits_owned & (1 << bit):
            if bit != r.bit_active:
                yield {"type": "switch_bit", "bit": name}
        elif 0 <= p.bit_price[bit] <= r.credits:
            yield {"type": "buy", "item": name}
    for i, name in enumerate(ITEMS):
        for qty in range(1, p.item_max[i] - r.items[i] + 1):
            if qty * p.item_price[i] <= r.credits:
                yield {"type": "buy", "item": name, "qty": qty}
    for name, largest in (
        ("refuel", min(w.cap(0) - r.fuel, _REFUEL_PER_CREDIT * r.credits)),
        ("repair", min(w.cap(1) - r.hull, r.credits // _REPAIR_PER_HP)),
    ):
        for qty in range(largest, 0, -1):
            yield {"type": "buy", "item": name, "qty": qty}
    for subset in _subsets(r.cargo):
        if sum(subset.values()) < sum(r.cargo):
            yield {"type": "sell", "items": subset}
        yield {"type": "jettison", "items": subset}


def _targets(w, seed, preferred=()):
    # Ore in a heat row above the shield tier is sealed (refused by the engine).
    levels, tier = heat_rows(w.prof), w.rig.tiers[3]
    cells = [(int(x), int(y)) for y, x in np.argwhere(w.ore) if levels[y] <= tier]
    def key(pos):
        x, y = pos
        value = w.scn.price[int(w.ore[y, x]) - 1]
        return (-value * 1024 // (1 + _distance(w, w.rig.x, w.rig.y, pos)), y, x)
    cells.sort(key=key)
    if preferred:
        cells = list(dict.fromkeys([p for p in preferred if w.ore[p[1], p[0]]] + cells))
    if len(cells) > 16:
        cells = cells[:16] + [cells[16 + seed % (len(cells) - 16)]]
    return cells


def _ends(w, preference):
    for goal in (("depot",) if w.at_base() else ("depot", "base")):
        branch = w.fork()
        if _navigate(branch, goal, preference):
            yield branch
    if w.rig.items[3] and not w.at_base():
        branch = w.fork()
        if branch.transaction({"type": "use", "item": "recall"}):
            yield branch


def _excursions(start, route_alts, seed, preferred):
    targets = _targets(start, seed, preferred)
    for alt in range(route_alts):
        # Direct descent, and the partial first trip from an underground opening.
        yield from _ends(start.fork(new_trip=True), alt)
        if not targets and start.at_base() and alt == 0:
            branch = start.fork(new_trip=True)
            if branch.move("D") is None and branch.outcome == "running" and _navigate(branch, "base", alt):
                yield branch
        if targets:
            for first in targets:
                branch = start.fork(new_trip=True)
                goal = first
                while branch.ore[goal[1], goal[0]]:
                    before = branch.tick
                    if not _navigate(branch, goal, alt) or branch.tick == before:
                        break
                    yield from _ends(branch, alt)
                    remaining = _targets(branch, seed)
                    if not remaining or cargo_mass(branch.rig.cargo) >= branch.cap(2):
                        break
                    goal = remaining[(alt // 2) % len(remaining)]
                    # A longer harvest is a separate column from this underfilled load.
                    if ORE_MASS[int(branch.ore[goal[1], goal[0]]) - 1] + cargo_mass(branch.rig.cargo) > branch.cap(2):
                        break


def _transactions(start):
    if start.at_base():
        for action in _base_actions(start):
            branch = start.fork(new_trip=True)
            if branch.transaction(action):
                yield branch


def _columns(start, route_alts, seed, preferred=()):
    # Interleave both lazy iterators. A large cargo or service quantity cannot
    # monopolise expansion before the first route has been considered.
    routes = _excursions(start, route_alts, seed, preferred)
    services = _transactions(start)
    seen = set()
    for route in routes:
        key = _canonical(route.actions)
        if key not in seen:
            seen.add(key)
            yield route
        if len(seen) >= 2:
            service = next(services, None)
            if service is not None:
                yield service
        if len(seen) == 64:
            break
    yield from services


def _rank(haul, tick, calls, actions, objective):
    first = (-haul, tick) if objective == "haul" else (tick, -haul)
    return (*first, calls, _canonical(actions))


def _trip_rank(trip, w, objective):
    if trip.ends == "arrival":
        return (0, *_rank(trip.est_haul, w.tick, w.calls, trip.actions, objective))
    # Intermediate rank is heuristic. Include saleable cargo and financing the gate.
    unpaid = max((level - 1 for _, hi, level in w.prof.heat_bands if hi > w.rig.y), default=0)
    shield = w.prof.tier_price[3]
    gate_cost = sum(shield[w.rig.tiers[3] + 1:unpaid + 1]) if unpaid < len(shield) else 0
    wealth = w.rig.credits + _sale(w.scn.price, w.rig.cargo, w.sold) - gate_cost
    return (1, -wealth, w.tick, w.calls, _canonical(trip.actions))


def propose(scn: Scenario, rs: RigState, *, objective: Literal["haul", "sprint"], max_plans: int,
            route_alts: int, work_units: int, seed: int) -> list[TripPlan]:
    if min(max_plans, route_alts, work_units) < 1:
        return []
    root = _Walk(scn, rs, _Work(work_units))
    choices = {}
    try:
        for w in _columns(root, route_alts, seed):
            trip = w.trip()
            if trip:
                choices[_canonical(trip.actions)] = (_trip_rank(trip, w, objective), trip)
    except _Exhausted:
        pass
    return [trip for _, trip in sorted(choices.values(), key=lambda pair: pair[0])[:max_plans]]


def complete(scn: Scenario, rs: RigState, *, objective: Literal["haul", "sprint"], beam: int,
             max_trips: int, max_plans: int, work_units: int, seed: int) -> list[EpisodePlan]:
    if min(max_plans, max_trips, beam, work_units) < 1:
        return []
    root = _Walk(scn, rs, _Work(work_units))
    frontier = [((), root)]
    completed = {}

    def record(trips):
        final = trips[-1]
        actions = tuple(a for t in trips for a in t.actions)
        rank = _rank(final.est_haul, final.est_tick, final.est_calls, actions, objective)
        completed[rank] = EpisodePlan(trips, final.est_tick, final.est_calls, final.est_haul)

    try:
        for depth in range(max_trips):
            following = []
            streams = [(prefix, _columns(w, min(8, beam), seed + depth)) for prefix, w in frontier]
            # One column per parent per round. Keep only scored base boundaries.
            for _ in range(24):
                live = []
                for prefix, stream in streams:
                    w = next(stream, None)
                    if w is None:
                        continue
                    live.append((prefix, stream))
                    trip = w.trip()
                    if not trip:
                        continue
                    trips = prefix + (trip,)
                    if trip.ends == "arrival":
                        record(trips)
                    elif depth + 1 < max_trips:
                        final = w.fork(new_trip=True)
                        if _navigate(final, "depot", 0):
                            record(trips + (final.trip(),))
                        if depth + 2 < max_trips:
                            following.append((_trip_rank(trip, w, objective), trips, w))
                streams = live
                if not streams:
                    break
            following.sort(key=lambda item: item[0])
            frontier = [(p, w) for _, p, w in following[:beam]]
            if not frontier:
                break
    except _Exhausted:
        pass
    return [completed[k] for k in sorted(completed)[:max_plans]]
