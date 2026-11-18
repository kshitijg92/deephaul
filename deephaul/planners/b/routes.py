"""P_B's own time/fuel/hull-aware grid labels.

A single-source label search over the *true* current map of one checkpoint.
Each tile keeps its cheapest label under a weighted scalar of ticks, fuel and
hull damage; resources (fuel, hull, ticks, mass, burns learned on the way) are
carried along the label so that infeasible extensions are cut. The result is a
proposal only (an approximation: one label per tile); the engine decides.

Trees are cached under an exact key of everything they depend on, so a cache
hit always equals a recomputation and caching never changes a decision.
"""
from __future__ import annotations

import heapq
from collections import OrderedDict
from hashlib import sha256
from typing import NamedTuple

from deephaul.core import constants as C

from .model import DIRS, FREE, HOLD, HULL, KEEL, OFF, OPEN, SCANNER, SHIELD, Sim


class Pref(NamedTuple):
    """Route preference: integer weights on ticks, fuel and applied damage."""
    wt: int
    wf: int
    wh: int
    cave: bool = False        # may dig unstable ground (the deterministic fall is modelled)
    avoid_ore: bool = False   # non-target ore is impassable
    blast: bool = False       # prefer blasting through keel with carried charges


# Frozen route alternatives: balanced, time, fuel, damage-averse, no incidental
# pickups, cave-tolerant, keel-blasting. Indices are part of trajectory intents.
PREFS = (Pref(2, 1, 3), Pref(8, 1, 3), Pref(1, 4, 3), Pref(2, 1, 24),
         Pref(2, 1, 3, avoid_ore=True), Pref(2, 1, 3, cave=True), Pref(2, 1, 3, blast=True))
BLAST_PREF = 6


class Tree:
    """Labels per tile. `prev`/`par` give the predecessor tile and the direction that left it;
    a tile reached by a cave-in fall has the cave-in dig as its incoming move."""
    __slots__ = ("w", "start", "cost", "par", "prev", "ticks", "fuel", "dmg", "mass", "steps", "done")

    def reached(self, i: int) -> bool:
        return self.cost[i] >= 0

    def seq(self, i: int) -> str:
        out = []
        while i != self.start:
            out.append(self.par[i])
            i = self.prev[i]
        return "".join(reversed(out))


def _digest(sim: Sim) -> bytes:
    return sha256(bytes(sim.t) + bytes(sim.o) + bytes(sim.z)).digest()


class Router:
    """Owns the per-invocation route-tree cache (never a module global)."""

    def __init__(self, limit: int = 512):
        self.cache: OrderedDict[tuple, Tree] = OrderedDict()
        self.limit = limit
        self.hits = self.misses = 0

    def tree(self, sim: Sim, pref: Pref, targets: frozenset[int] | None = None, *,
             relief: tuple[int, int] = (0, 0)) -> Tree:
        key = (_digest(sim), sim.x, sim.y, sim.fuel, sim.hull, tuple(sim.cargo), tuple(sim.tiers), sim.bit,
               tuple(sim.bhi), sim.tick, sim.budget, pref, targets, relief)
        found = self.cache.get(key)
        if found is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return found
        self.misses += 1
        result = build(sim, pref, targets, relief=relief)
        self.cache[key] = result
        if len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return result


def build(sim: Sim, pref: Pref, targets: frozenset[int] | None = None, *,
          relief: tuple[int, int] = (0, 0)) -> Tree:
    w, h = sim.w, sim.h
    n = w * h
    tr = Tree()
    tr.w, tr.start = w, sim.y * w + sim.x
    cost = [-1] * n
    par = [""] * n
    prev = [-1] * n
    ticks, fuel, dmg, mass, steps = [0] * n, [0] * n, [0] * n, [0] * n, [0] * n
    best = {tr.start: 0}
    cap, tank_fuel, hull = sim.value(HOLD), sim.fuel + relief[0], sim.hull + relief[1]
    shield, armour_tier = sim.tiers[SHIELD], sim.tiers[HULL]
    gas_hit = C.armour(C.gas_after_shield(sim.gas, shield), armour_tier)
    cave_hit = C.armour(sim.cave, armour_tier)
    fall_hit = C.armour(C.FALL_DMG, armour_tier)
    heat = [sim.heat_tick(y) for y in range(h)]
    lock = [sim.locked(y) for y in range(h)]
    t_map, o_map, z_map = sim.t, sim.o, sim.z
    remaining = set(targets) if targets is not None else None
    budget_left = sim.budget - sim.tick
    tier = sim.tiers[SCANNER]
    # with an assaying scanner, admission can be relaxed to the assayed ceiling (travel inserts the scan)
    ceiling = [min(sim.bhi[k], C.assay_interval(sim.burn[k], *C.BURN_RANGE[k], C.ASSAY_BUCKETS[tier])[1])
               if tier >= 1 else sim.bhi[k] for k in range(6)]
    heap = [(0, 0, 0, tr.start, -1, "", 0, 0, 0, sim.mass, 0)]
    counter = 0
    while heap:
        c, st, _, i, pi, d, tk, fu, dm, ms, lm = heapq.heappop(heap)
        if cost[i] >= 0:
            continue
        cost[i], par[i], prev[i], ticks[i], fuel[i], dmg[i], mass[i], steps[i] = c, d, pi, tk, fu, dm, ms, st
        if remaining is not None:
            remaining.discard(i)
            if not remaining:
                break
        x, y = i % w, i // w
        for dd in DIRS:
            dx, dy = OFF[dd]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            j = ny * w + nx
            if cost[j] >= 0:
                continue
            t = t_map[j]
            if t == KEEL or lock[ny]:
                continue
            ore = o_map[j]
            m2 = ms
            if ore:
                if pref.avoid_ore and (targets is None or j not in targets):
                    continue
                m2 = ms + C.ORE_MASS[ore - 1]
                if m2 > cap:
                    continue
            up = dd == "U"
            lf, lt = (C.lift_fuel(ms), C.lift_ticks(ms)) if up else (0, 0)
            lm2 = lm
            hit = 0
            land, drop = j, 0
            if t in FREE:
                tk2, f2, need = 1 + lt, 1 + lf, 1 + lf
            else:
                slot = C.burn_slot(t)
                hi = sim.burn[slot] if (lm >> slot) & 1 else ceiling[slot]
                tk2 = C.dig_ticks(t, sim.bit) + lt
                f2 = C.dig_fuel(sim.burn[slot], t, sim.bit) + lf
                need = C.dig_fuel(hi, t, sim.bit) + lf
                lm2 = lm | (1 << slot)
                z = z_map[j]
                if z == 1:
                    hit = gas_hit
                elif z == 2:
                    if not pref.cave:
                        continue
                    drop = falls(sim, j, lock)
                    land = j + drop * w
                    hit = cave_hit + drop * (fall_hit + heat[ny + drop])
            if tank_fuel - fu < need or tk + tk2 + drop > budget_left:
                continue
            hit += heat[ny] * tk2
            if hull - dm - hit <= 0 or cost[land] >= 0:
                continue
            c2 = c + pref.wt * (tk2 + drop) + pref.wf * f2 + pref.wh * hit
            if c2 >= best.get(land, c2 + 1):
                continue
            best[land] = c2
            counter += 1
            heapq.heappush(heap, (c2, st + 1, counter, land, i, dd, tk + tk2 + drop, fu + f2, dm + hit, m2, lm2))
    tr.cost, tr.par, tr.prev, tr.ticks, tr.fuel, tr.dmg, tr.mass, tr.steps = (cost, par, prev, ticks, fuel, dmg,
                                                                              mass, steps)
    tr.done = remaining is None or not remaining
    return tr


def falls(sim: Sim, i: int, lock=None) -> int:
    """Tiles the rig would fall after a cave-in on tile i (open tiles below, at most FALL_MAX)."""
    x, y = i % sim.w, i // sim.w
    n = 0
    for k in range(1, C.FALL_MAX + 1):
        yy = y + k
        if (yy >= sim.prof.depot_row or sim.t[yy * sim.w + x] != OPEN
                or (lock[yy] if lock is not None else sim.locked(yy))):
            break
        n += 1
    return n


def base_tiles(sim: Sim) -> frozenset[int]:
    lo, hi = sim.prof.base_x
    return frozenset(range(lo, hi + 1))


def depot_tiles(sim: Sim) -> frozenset[int]:
    row = sim.prof.depot_row * sim.w
    return frozenset(range(row, row + sim.w))


def nearest(tree: Tree, targets) -> int | None:
    """The reached target of least cost, ties by index (row-major)."""
    found = [(tree.cost[i], i) for i in sorted(targets) if tree.cost[i] >= 0]
    return min(found)[1] if found else None
