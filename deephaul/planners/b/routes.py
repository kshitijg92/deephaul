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
import time
from collections import OrderedDict
from hashlib import sha256
from typing import NamedTuple

from deephaul.core import constants as C

from .exact import Deadline
from .model import CHARGE, DIRS, FREE, HOLD, HULL, KEEL, OFF, OPEN, SCANNER, SHIELD, Sim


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
        self.deadline: float | None = None      # time.process_time() limit of discretionary search

    def tree(self, sim: Sim, pref: Pref, targets: frozenset[int] | None = None, *,
             relief: tuple[int, int] = (0, 0), limit: int | None = None, blast: bool = False) -> Tree:
        if self.deadline is not None and time.process_time() > self.deadline:
            raise Deadline                     # route work is search work: it stops at the same deadline
        key = (_digest(sim), sim.x, sim.y, sim.fuel, sim.hull, tuple(sim.cargo), tuple(sim.tiers), sim.bit,
               tuple(sim.bhi), sim.tick, sim.budget, pref, targets, relief, limit, blast)
        found = self.cache.get(key)
        if found is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return found
        self.misses += 1
        result = build(sim, pref, targets, relief=relief, limit=limit, blast=blast)
        self.cache[key] = result
        if len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return result


def _heuristic(sim: Sim, pref: Pref, targets):
    """A consistent lower bound on the remaining cost to the nearest target, or None.

    Every move costs at least one tick and one fuel (a fall tile at least one tick), so the
    Manhattan distance to a single target, or the row/column distance to a target row segment,
    times that minimum never overestimates."""
    if targets is None:
        return None
    w = sim.w
    unit = pref.wt if pref.cave else pref.wt + pref.wf
    ys = {t // w for t in targets}
    if len(ys) == 1:
        ty = next(iter(ys))
        xs = [t % w for t in targets]
        lo, hi = min(xs), max(xs)
        if hi - lo + 1 == len(xs):                      # one contiguous row segment (base, depot, a tile)
            return lambda x, y: unit * (abs(y - ty) + (lo - x if x < lo else x - hi if x > hi else 0))
    return None


def build(sim: Sim, pref: Pref, targets: frozenset[int] | None = None, *,
          relief: tuple[int, int] = (0, 0), limit: int | None = None, blast: bool = False) -> Tree:
    """Label search (A* toward a target segment, Dijkstra otherwise). With targets, it stops at the
    first target popped: the cheapest reachable target, which is what every caller asks for."""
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
    sealed = [sim.lvl[y] > shield for y in range(h)]     # ore in a heat row needs a shield tier of the row's level
    t_map, o_map, z_map = sim.t, sim.o, sim.z
    budget_left = sim.budget - sim.tick
    tier = sim.tiers[SCANNER]
    # with an assaying scanner, admission can be relaxed to the assayed ceiling (travel inserts the scan)
    ceiling = [min(sim.bhi[k], C.assay_interval(sim.burn[k], *C.BURN_RANGE[k], C.ASSAY_BUCKETS[tier])[1])
               if tier >= 1 else sim.bhi[k] for k in range(6)]
    # per terrain code: (ticks, true fuel, unlearned admission need, burn slot); slot -1 = no dig
    table = []
    for t in range(len(C.TERRAIN_GLYPHS)):
        if t in FREE:
            table.append((1, 1, 1, -1))
        elif 2 <= t <= 8:
            k = C.burn_slot(t)
            table.append((C.dig_ticks(t, sim.bit), C.dig_fuel(sim.burn[k], t, sim.bit),
                          C.dig_fuel(ceiling[k], t, sim.bit), k))
        elif t == KEEL and blast:
            # a charge (USE_TICKS, no fuel) clears the tile, then an ordinary move enters it
            table.append((C.USE_TICKS[CHARGE] + 1, 1, 1, -2))
        else:
            table.append(None)
    ore_mass = (0,) + C.ORE_MASS
    depot_row = sim.prof.depot_row
    wt, wf, wh, cave_ok, avoid = pref.wt, pref.wf, pref.wh, pref.cave, pref.avoid_ore
    heur = _heuristic(sim, pref, targets)
    goal = targets if targets is not None else ()
    moves = [(d, OFF[d][0], OFF[d][1]) for d in DIRS]
    h0 = heur(sim.x, sim.y) if heur else 0
    heap = [(h0, 0, 0, 0, tr.start, -1, "", 0, 0, 0, sim.mass, 0)]
    counter = 0
    found = targets is None
    while heap:
        _, c, st, _, i, pi, d, tk, fu, dm, ms, lm = heapq.heappop(heap)
        if cost[i] >= 0:
            continue
        if limit is not None and c > limit:
            break                                            # a bounded neighbourhood search
        cost[i], par[i], prev[i], ticks[i], fuel[i], dmg[i], mass[i], steps[i] = c, d, pi, tk, fu, dm, ms, st
        if i in goal:
            found = True
            break
        x, y = i % w, i // w
        for dd, dx, dy in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or lock[ny]:
                continue
            j = ny * w + nx
            if cost[j] >= 0:
                continue
            row = table[t_map[j]]
            if row is None:                                  # keel (or unknown): impassable
                continue
            ore = o_map[j]
            m2 = ms
            if ore:
                if sealed[ny] or (avoid and j not in goal):
                    continue
                m2 = ms + ore_mass[ore]
                if m2 > cap:
                    continue
            if dd == "U":
                lf, lt = ms // C.UP_FUEL_KG, ms // C.UP_TICKS_KG
            else:
                lf = lt = 0
            tk2, f2, need, k = row
            tk2 += lt
            f2 += lf
            hit = 0
            land, drop = j, 0
            lm2 = lm
            if k == -2 and not 0 < ny < depot_row:
                continue                                     # a charge centre may not lie in row 0 or the depot row
            if k < 0:
                need = 1 + lf
            else:
                if (lm >> k) & 1:
                    need = f2
                else:
                    need += lf
                lm2 = lm | (1 << k)
                z = z_map[j]
                if z == 1:
                    hit = gas_hit
                elif z == 2:
                    if not cave_ok:
                        continue
                    drop = falls(sim, j, lock)
                    land = j + drop * w
                    hit = cave_hit + drop * (fall_hit + heat[ny + drop])
            if tank_fuel - fu < need or tk + tk2 + drop > budget_left:
                continue
            hit += heat[ny] * tk2
            if hull - dm - hit <= 0 or cost[land] >= 0:
                continue
            c2 = c + wt * (tk2 + drop) + wf * f2 + wh * hit
            if c2 >= best.get(land, c2 + 1):
                continue
            best[land] = c2
            counter += 1
            f = c2 + (heur(land % w, land // w) if heur else 0)
            heapq.heappush(heap, (f, c2, st + 1, counter, land, i, dd, tk + tk2 + drop, fu + f2, dm + hit, m2, lm2))
    tr.cost, tr.par, tr.prev, tr.ticks, tr.fuel, tr.dmg, tr.mass, tr.steps = (cost, par, prev, ticks, fuel, dmg,
                                                                              mass, steps)
    tr.done = found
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
