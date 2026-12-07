"""Beliefs, estimates and frozen constants of the scripted expert (spec dh-0.2.1 §6.5).

Agent-side module. It imports only the public ``dh_api`` package and the standard
library (T20). Every numeric literal used by the expert lives in the constants block
below and is mapped to a public RULES name or to a §6.5 pseudocode parameter in
``expert_manifest.json`` (T42).
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from heapq import heappop, heappush
import math

import numpy as np

from dh_api.local_preview import plan_path
from dh_api.obs import Knowledge, KnowledgeView
from dh_api.public_rules import (
    BIT_TICKS, BITS, CAVE_DMG_RANGE, FN_PERMILLE, FP_PERMILLE, GAS_DMG_RANGE, HAZARD_MIN_ROW,
    HEAT_RATE_RANGE, ITEMS, LINES, MULT_RANGE, ORE_GLYPHS, ORE_MASS, RING_DIST, SWITCH_TICKS,
    TERRAIN_GLYPHS, armour, burn_slot, cave_ppm, dig_fuel, gas_after_shield, gas_ppm, heat_level,
    lift_fuel, lift_ticks, mandatory_shield_tier, ring_permille, unit_price,
)

# ---- BEGIN EXPERT CONSTANTS (each name is declared in expert_manifest.json) ----
# SHIM(C0): E-012 omits these published §1.5/§1.7/§1.8/§1.6 quantities from the
# dh_api.public_rules export list (cf. B1-06). Values are the RULES.md literals.
OPEN_MOVE_FUEL = 1                 # RULES_MANIFEST OPEN_MOVE_FUEL
REFUEL_FU_PER_CREDIT = 5           # RULES_MANIFEST REFUEL_FU_PER_CREDIT
REPAIR_CREDITS_PER_HP = 2          # RULES_MANIFEST REPAIR_CREDITS_PER_HP
BUY_TICKS = 1                      # RULES_MANIFEST BUY_TICKS
SHELF_RING_DIVISOR = 2             # RULES_MANIFEST SHELF_RING_DIVISOR
CHARGE_RADIUS = 1                  # RULES_MANIFEST CHARGE_RADIUS (3 x 3 block)
PPM = 1_000_000                    # parts per million (§1.6 units)
PERMILLE = 1000                    # per mille (§1.6, §1.10 units)
PERCENT = 100                      # percent (§1.6 armour, §6.5 thresholds)

# §6.5 beliefs and helpers (SPEC lines 1965-1972)
PRICE_MID_DIVISOR = 2              # (lo + hi) // 2
BURN_QUARTILE_NUM = 3              # lo + (3 (hi - lo) + 3) // 4
BURN_QUARTILE_DEN = 4
VEIN_MIN_TILES = 3                 # a vein cluster has at least 3 tiles
MULT_DEFAULT = 100                 # mult_est before any scan
MULT_ROUND_DIVISOR = 2             # E // 2 rounding term
SERVICE_TICKS_TRIP = 4             # "upper ticks plus four service ticks"
NO_TARGET_TRIP_TICKS = 150         # est_next_trip with no target
DEADLINE_MARGIN_TICKS = 60         # endgame deadline margin
# §6.5 decision rules (SPEC lines 1977-1994)
KIT_HULL_PCT = 35                  # rule 2 repair kit
CELL_OVERFLOW_DIVISOR = 2          # rule 2 "would not overflow by more than half"
RECALL_HULL_PCT = 20               # rule 2 recall
RETURN_CARGO_PCT = 85              # rule 3
RETURN_HULL_PCT = 40               # rule 3
REPAIR_BELOW_PCT = 90              # rule 4
LATE_GAME_PCT = 45                 # rules 4 and 6: 0.45 budget
SWITCH_SAVING_TICKS = 6            # rules 4 and 5.6
ENDGAME_CELLS_MAX = 3              # rule 5.3
ENDGAME_KITS_MAX = 3               # rule 5.4
ENDGAME_KIT_HITS = 2               # rule 5.4 two-hit allowance
DETOUR_RADIUS = 3                  # rule 5 descent detour, Chebyshev
DETOUR_MARGIN_TICKS = 30           # rule 5 descent detour
RECON_HULL_PCT = 40                # rule 6 S1-dip scan from row 74
RECON_S1_SCANNER = 3               # rule 6 S1-dip: scan from row 73 at R3 or better
RECON_S2_SCANNER = 1               # rule 6 S2-dip: scan from row 77 at R1 or better
SCAN_UNKNOWN_PCT = 60              # rule 7
FUEL_VALUE_DIVISOR = 5             # rule 8 est_fuel / 5 and walk_fuel / 5
HAZARD_WEIGHT = 2                  # rule 8 2 * expected_hazard_hp
RECALL_BUY_USE_TICKS = 21          # rule 8 220 + 21 v (1 buy tick + 20 use ticks)
EXPLORE_DIG_ROWS = 6               # rule 9 dig 6 rows down
EXPLORE_STUB_TILES = 6             # rule 9 6-tile lateral stub
EXPLORE_STUB_ROWS = 3              # rule 9 rows y-3 .. y+3
PRIORITY_CUT = 4                   # cut variants keep the first 4 entries
RECON_S1_TIER = 1                  # rule 6 S1-dip buys shield tier 1
RECON_S2_TIER = 2                  # rule 6 S2-dip buys shield tiers 1 and 2
# Implementation constants (no game or pseudocode meaning; B2-03, B2-05)
RING_SHELF = 1                     # ring class of a shelf vein cluster (200 permille prior)
RING_LODE = 2                      # ring class of a lode vein cluster (400 permille prior)
LOGIT_PLACEHOLDER = 0.5            # finite stand-in where the prior is 0 or 1 (result unused)
ROUTER_CACHE_LIMIT = 4096          # plan_path memo entries before the memo is cleared
# Arrival-safety constants (redesign decision 4, round 2; docs/history/expert/EXPERT_FIX2.md)
DIVE_EXTRA_HITS = 1                # EX2-03: hazard hits budgeted on the dive beyond rule 5.4's two
DIVE_SPARE_WEALTH = 10             # EX2-03, EX3-10: the n-th spare kit or cell needs n * 10 * its price in credits
DIVE_AVOID_PERMILLE = 100          # EX2-10: dive routes treat tiles at or above this hazard estimate as flagged
LEAN_BLOB_MAX = 7                  # EX5-04: largest lode blob of a vent province (public VEIN_SPEC_VENT)
LEAN_KNOWN_PCT = 50                # EX5-04: share of the lode band that must be known before it is judged
LEAN_ORE_PERMILLE = 100            # EX5-04: ore tiles ever seen per thousand known lode tiles, below which the lode is lean
DIVE_PROSPECT_STEPS = 2            # EX3-06: sideways prospecting moves per core vein band
DIVE_DETOUR_RADIUS = 6             # EX3-03: Chebyshev radius of the detour search below the vent band
DIVE_DETOUR_MAX = 6                # EX3-03: nearest detour tiles priced per call below the vent band
SCAN_DISC_NUM = 7                  # EX6-02: a scan disc of radius r holds about 22/7 * r * r tiles
SCAN_DISC_DEN = 22
HOLD_FREIGHT_TIER = 2              # EX6-04, EX6-09: hold tiers up to this one are the working hold, bought together
STOCK_DIVISOR = 2                  # EX6-09: the share of the known ore's sale value counted toward the dive bill
# ---- END EXPERT CONSTANTS ----

RECALL_USE_TICKS = RECALL_BUY_USE_TICKS - BUY_TICKS   # 20 v for a carried recall
TANK, HULL, HOLD, SHIELD, SCANNER = (LINES.index(n) for n in LINES)
CELL, KIT, CHARGE, RECALL = (ITEMS.index(n) for n in ITEMS)
OPEN, BASE, DEPOT = (TERRAIN_GLYPHS.index(g) for g in ".$_")
KEEL = TERRAIN_GLYPHS.index("X")
RUBBLE = TERRAIN_GLYPHS.index(";")
ROCK = TERRAIN_GLYPHS.index("#")
UNKNOWN = TERRAIN_GLYPHS.index("~")
NATURAL = tuple(TERRAIN_GLYPHS.index(g) for g in ":=#%^&")   # hazard-capable terrain codes
OPENISH = (OPEN, BASE, DEPOT)
DIRS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
MASS = dict(zip(ORE_GLYPHS, ORE_MASS))
BURN_GLYPHS = ":=#%^&"                                         # burn slots 0..5 (terrain 2..7)


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def pct_le(value: int, pct: int, cap: int) -> bool:
    """value <= pct% of cap, in integers."""
    return PERCENT * value <= pct * cap


# ----------------------------------------------------------------------------------
# Profile geometry
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    prof: object
    lode_first: int | None
    shelf_rows: tuple[int, int] | None
    vent_rows: tuple[int, int] | None
    mandatory: int
    keel_rows: frozenset

    @property
    def spawn(self):
        return self.prof.spawn

    def at_base(self, x: int, y: int) -> bool:
        lo, hi = self.prof.base_x
        return y == 0 and lo <= x <= hi

    def in_vent(self, y: int) -> bool:
        return self.vent_rows is not None and self.vent_rows[0] <= y <= self.vent_rows[1]

    def band(self, y: int) -> str | None:
        return next((name for name, lo, hi in self.prof.bands if lo <= y <= hi), None)

    def band_terrains(self, y: int) -> tuple[int, ...]:
        """The §4.3 possible terrains of an unknown interior tile in row y."""
        if y in self.keel_rows:
            return (ROCK,)
        for (_, lo, hi), codes in zip(self.prof.bands, self.prof.band_terrains):
            if lo <= y <= hi:
                return codes
        return ()


def geometry(prof) -> Geometry:
    rows = {name: (lo, hi) for name, lo, hi in prof.bands}
    return Geometry(prof, rows["lode"][0] if "lode" in rows else None, rows.get("shelf"),
                    rows.get("vent"), mandatory_shield_tier(prof),
                    frozenset(y for band in prof.keel_rows for y in band))


# ----------------------------------------------------------------------------------
# Beliefs
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Beliefs:
    price: tuple[int, ...]          # price_est per ore id 1..6
    burn: tuple[int, ...]           # burn_est per burn slot (terrain codes 2..7)
    gas: int
    cave: int
    heat: int
    hit_hp: int
    mult: tuple[int, int] | None    # oracle (gas, cave) multipliers, else None
    hazards: frozenset | None       # oracle live hazard tiles (x, y), else None


def price_est(lo: int, hi: int) -> int:
    return lo if lo == hi else (lo + hi) // PRICE_MID_DIVISOR


def burn_est(lo: int, hi: int) -> int:
    return lo if lo == hi else lo + (BURN_QUARTILE_NUM * (hi - lo) + BURN_QUARTILE_NUM) // BURN_QUARTILE_DEN


def make_beliefs(kv: KnowledgeView, oracle: dict | None = None) -> Beliefs:
    know, rig = kv.know, kv.rig
    price = tuple(price_est(lo, hi) for lo, hi in zip(know.price_lo, know.price_hi))
    burn = tuple(burn_est(lo, hi) for lo, hi in zip(know.burn_lo, know.burn_hi))
    gas = know.dmg_seen[0] if know.dmg_seen[0] != -1 else GAS_DMG_RANGE[1]
    cave = know.dmg_seen[1] if know.dmg_seen[1] != -1 else CAVE_DMG_RANGE[1]
    heat = know.heat_rate_seen if know.heat_rate_seen != -1 else HEAT_RATE_RANGE[1]
    mult = hazards = None
    if oracle and "rules" in oracle:
        rules = oracle["rules"]
        price = tuple(int(rules["price"][g]) for g in ORE_GLYPHS)
        burn = tuple(int(rules["burn"][g]) for g in BURN_GLYPHS)
        gas, cave, heat = int(rules["gas_dmg"]), int(rules["cave_dmg"]), int(rules["heat_rate"])
        mult = (int(rules["gas_mult_pct"]), int(rules["cave_mult_pct"]))
    if oracle and "hazards" in oracle:
        hazards = frozenset((int(x), int(y)) for x, y, _ in oracle["hazards"])
    hit = armour(max(gas_after_shield(gas, rig.tiers[SHIELD]), cave), rig.tiers[HULL])
    return Beliefs(price, burn, gas, cave, heat, hit, mult, hazards)


def planning_view(kv: KnowledgeView, oracle: dict | None) -> KnowledgeView:
    """Diagnostic oracles (§6.5) inject the true rules into the planning beliefs."""
    if not oracle:
        return kv
    know = kv.know
    terrain_k, ore_k, hz_pos, hz_tot = know.terrain_k, know.ore_k, know.hz_pos, know.hz_tot
    burn_lo, burn_hi, heat, price_lo, price_hi = (know.burn_lo, know.burn_hi, know.heat_rate_seen,
                                                  know.price_lo, know.price_hi)
    if "rules" in oracle:
        rules = oracle["rules"]
        burn_lo = burn_hi = tuple(int(rules["burn"][g]) for g in BURN_GLYPHS)
        price_lo = price_hi = tuple(int(rules["price"][g]) for g in ORE_GLYPHS)
        heat = int(rules["heat_rate"])
    if "hazards" in oracle:
        hz_pos = np.zeros_like(know.hz_pos)
        for x, y, _ in oracle["hazards"]:
            if int(terrain_k[y, x]) in NATURAL:
                hz_pos[y, x] = 1
        hz_tot = np.maximum(know.hz_tot, hz_pos)
    know = Knowledge(terrain_k, ore_k, hz_pos, hz_tot, price_lo, price_hi, burn_lo, burn_hi,
                     know.dmg_seen, heat)
    return replace(kv, know=know)


def sale_value(prices, counts, sold) -> int:
    """Surface proceeds of `counts`, sold in ore-id order with per-unit rounding (§1.9)."""
    return sum(unit_price(p, s + k) for p, n, s in zip(prices, counts, sold) for k in range(n))


# ----------------------------------------------------------------------------------
# Clusters, ring priors and tile hazard probabilities
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cluster:
    key: tuple[int, int]            # smallest (y, x)
    ore: int                        # ore id 1..6
    tiles: tuple[tuple[int, int], ...]   # (x, y), sorted by (y, x)
    ring: int                       # ring class: 2 lode, 1 shelf, 0 none

    @property
    def glyph(self) -> str:
        return ORE_GLYPHS[self.ore - 1]

    @property
    def vein(self) -> bool:
        return len(self.tiles) >= VEIN_MIN_TILES


def find_clusters(kv: KnowledgeView, geo: Geometry) -> list[Cluster]:
    know = kv.know
    ore = np.where(know.terrain_k != UNKNOWN, know.ore_k, 0)
    seen = np.zeros(ore.shape, dtype=bool)
    clusters = []
    for y, x in zip(*np.nonzero(ore)):
        y, x = int(y), int(x)
        if seen[y, x]:
            continue
        kind = int(ore[y, x])
        stack, tiles = [(x, y)], []
        seen[y, x] = True
        while stack:
            cx, cy = stack.pop()
            tiles.append((cx, cy))
            for dx, dy in DIRS.values():
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < kv.width and 0 <= ny < kv.height and not seen[ny, nx] and ore[ny, nx] == kind:
                    seen[ny, nx] = True
                    stack.append((nx, ny))
        tiles.sort(key=lambda t: (t[1], t[0]))
        key = (tiles[0][1], tiles[0][0])
        ring = 0
        if len(tiles) >= VEIN_MIN_TILES:
            if geo.lode_first is not None and key[0] >= geo.lode_first:
                ring = RING_LODE
            elif geo.shelf_rows is not None and geo.shelf_rows[0] <= key[0] <= geo.shelf_rows[1]:
                ring = RING_SHELF
        clusters.append(Cluster(key, kind, tuple(tiles), ring))
    clusters.sort(key=lambda c: c.key)
    return clusters


def largest_cluster(ore: np.ndarray, first_row: int, last_row: int) -> int:
    """Tiles in the largest four-connected single-ore cluster of `ore` whose top row lies in
    first_row..last_row (EX6-04)."""
    height, width = ore.shape
    seen = np.zeros(ore.shape, dtype=bool)
    best = 0
    for y, x in zip(*np.nonzero(ore)):
        y, x = int(y), int(x)
        if seen[y, x]:
            continue
        kind, stack, size, top = int(ore[y, x]), [(x, y)], 0, y
        seen[y, x] = True
        while stack:
            cx, cy = stack.pop()
            size += 1
            top = min(top, cy)
            for dx, dy in DIRS.values():
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < width and 0 <= ny < height and not seen[ny, nx] and ore[ny, nx] == kind:
                    seen[ny, nx] = True
                    stack.append((nx, ny))
        if first_row <= top <= last_row:
            best = max(best, size)
    return best


def ring_class_map(kv: KnowledgeView, clusters: list[Cluster]) -> np.ndarray:
    """Max ring class within Chebyshev RING_DIST of a vein-cluster tile (2 lode, 1 shelf)."""
    out = np.zeros((kv.height, kv.width), dtype=np.int8)
    d = RING_DIST[1]
    for c in clusters:
        if not c.ring:
            continue
        for x, y in c.tiles:
            region = out[max(0, y - d):y + d + 1, max(0, x - d):x + d + 1]
            np.maximum(region, c.ring, out=region)
    return out


def eligible_map(kv: KnowledgeView, geo: Geometry) -> np.ndarray:
    """Publicly hazard-eligible known tiles: natural solid, no ore, rows 4..depot-1, not vent."""
    know = kv.know
    elig = np.isin(know.terrain_k, NATURAL) & (know.ore_k == 0)
    elig[:min(HAZARD_MIN_ROW, kv.height)] = False
    elig[geo.prof.depot_row:] = False
    if geo.vent_rows is not None:
        elig[geo.vent_rows[0]:geo.vent_rows[1] + 1] = False
    return elig


def prior_ppm_map(kv: KnowledgeView, geo: Geometry, rings: np.ndarray, mg: int, mc: int) -> np.ndarray:
    """Prior hazard rate (ppm) of every tile at multipliers (mg, mc); ring replaces base."""
    h = kv.height
    base = np.array([gas_ppm(y, mg, h) + cave_ppm(y, mc, h) for y in range(h)], dtype=np.int64)
    out = np.repeat(base[:, None], kv.width, axis=1)
    rate = ring_permille(mg, mc)
    out[rings == RING_LODE] = rate * PERMILLE
    out[rings == RING_SHELF] = rate // SHELF_RING_DIVISOR * PERMILLE
    return out


def hazard_probability_map(kv: KnowledgeView, geo: Geometry, rings: np.ndarray, mult: int,
                           bel: Beliefs) -> np.ndarray:
    """§6.5 tile hazard probability on every tile (zero on publicly ineligible tiles)."""
    elig = eligible_map(kv, geo)
    if bel.hazards is not None:
        p = np.zeros(elig.shape)
        for x, y in bel.hazards:
            if elig[y, x]:
                p[y, x] = 1.0
        return p
    mg, mc = bel.mult if bel.mult is not None else (mult, mult)
    h = np.clip(prior_ppm_map(kv, geo, rings, mg, mc), 0, PPM) / PPM
    tier = kv.rig.tiers[SCANNER]
    s = 1 - FN_PERMILLE[tier] / PERMILLE
    f = FP_PERMILLE[tier] / PERMILLE
    k = kv.know.hz_pos.astype(np.float64)
    n = kv.know.hz_tot.astype(np.float64)
    inner = (h > 0) & (h < 1)
    hs = np.where(inner, h, LOGIT_PLACEHOLDER)
    z = np.log(hs / (1 - hs)) + k * math.log(s / f) + (n - k) * math.log((1 - s) / (1 - f))
    ez = np.exp(-np.abs(z))
    logistic = np.where(z >= 0, 1 / (1 + ez), ez / (1 + ez))
    p = np.where(inner, logistic, h)
    return np.where(elig, p, 0.0)


class MultEstimator:
    """§6.5 multiplier estimate from the readings each new scan adds (count deltas)."""

    def __init__(self):
        self.P = 0
        self.E = 0
        self.prev_pos = None
        self.prev_tot = None

    def copy(self) -> "MultEstimator":
        other = MultEstimator()
        other.P, other.E, other.prev_pos, other.prev_tot = self.P, self.E, self.prev_pos, self.prev_tot
        return other

    def update(self, kv: KnowledgeView, geo: Geometry, rings: np.ndarray) -> None:
        tot = kv.know.hz_tot.astype(np.int64)
        pos = kv.know.hz_pos.astype(np.int64)
        if self.prev_tot is None:
            self.prev_tot, self.prev_pos = np.zeros_like(tot), np.zeros_like(pos)
        cleared = tot < self.prev_tot
        prev_tot = np.where(cleared, 0, self.prev_tot)
        prev_pos = np.where(cleared, 0, self.prev_pos)
        dt = tot - prev_tot
        new = (dt > 0) & np.isin(kv.know.terrain_k, NATURAL + (RUBBLE,)) & (kv.know.ore_k == 0)
        if new.any():
            tier = kv.rig.tiers[SCANNER]
            fn, fp = FN_PERMILLE[tier], FP_PERMILLE[tier]
            h = np.where(eligible_map(kv, geo), prior_ppm_map(kv, geo, rings, MULT_DEFAULT, MULT_DEFAULT), 0)
            e = h * (PERMILLE - fn) // PERMILLE + (PPM - h) * fp // PERMILLE
            self.E += int((dt * e)[new].sum())
            self.P += int(np.maximum(pos - prev_pos, 0)[new].sum())
        self.prev_tot, self.prev_pos = tot, pos

    @property
    def value(self) -> int:
        if self.E == 0:
            return MULT_DEFAULT
        lo, hi = MULT_RANGE
        return min(hi, max(lo, (MULT_DEFAULT * self.P * PPM + self.E // MULT_ROUND_DIVISOR) // max(self.E, 1)))


# ----------------------------------------------------------------------------------
# Shaft column
# ----------------------------------------------------------------------------------

def shaft(kv: KnowledgeView, geo: Geometry) -> tuple[int, int]:
    """(shaft_x, depth) of the deepest known open tile reachable from the base zone."""
    terrain = kv.know.terrain_k
    lo, hi = geo.prof.base_x
    reach = np.zeros(terrain.shape, dtype=bool)
    stack = [(x, 0) for x in range(lo, hi + 1) if terrain[0, x] in OPENISH]
    for x, y in stack:
        reach[y, x] = True
    while stack:
        x, y = stack.pop()
        for dx, dy in DIRS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < kv.width and 0 <= ny < kv.height and not reach[ny, nx] and terrain[ny, nx] in OPENISH:
                reach[ny, nx] = True
                stack.append((nx, ny))
    ys, xs = np.nonzero(reach)
    if not len(ys):
        return geo.spawn[0], 0
    depth = int(ys.max())
    sx = geo.spawn[0]
    best = min((abs(int(x) - sx), int(x)) for x in xs[ys == depth])
    return best[1], depth


# ----------------------------------------------------------------------------------
# Routing through dh_api.local_preview with a memo, and derived public copies
# ----------------------------------------------------------------------------------

def map_digest(kv: KnowledgeView) -> bytes:
    know = kv.know
    h = sha256()
    for array in (know.terrain_k, know.ore_k, know.hz_pos):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(repr((kv.profile, know.burn_lo, know.burn_hi, know.heat_rate_seen)).encode())
    return h.digest()


@dataclass(frozen=True)
class Mods:
    """A public copy of the planning view: rig fields and dug or emptied cells."""
    x: int
    y: int
    cargo: tuple[int, ...]
    tiers: tuple[int, ...]
    bit: int
    dug: tuple[tuple[int, int], ...] = ()


class Router:
    """Memoised plan_path. Routes never depend on fuel, credits, tick or calls."""

    def __init__(self, limit: int = ROUTER_CACHE_LIMIT):
        self._cache: dict = {}
        self._limit = limit
        self.calls = 0

    def view(self, kv: KnowledgeView, mods: Mods) -> KnowledgeView:
        rig = kv.rig
        know = kv.know
        if mods.dug:
            terrain_k, ore_k = know.terrain_k.copy(), know.ore_k.copy()
            hz_pos, hz_tot = know.hz_pos.copy(), know.hz_tot.copy()
            for x, y in mods.dug:
                terrain_k[y, x] = OPEN
                ore_k[y, x] = 0
                hz_pos[y, x] = hz_tot[y, x] = 0
            know = Knowledge(terrain_k, ore_k, hz_pos, hz_tot, know.price_lo, know.price_hi,
                             know.burn_lo, know.burn_hi, know.dmg_seen, know.heat_rate_seen)
        rig = replace(rig, x=mods.x, y=mods.y, cargo=mods.cargo, tiers=mods.tiers, bit_active=mods.bit)
        return replace(kv, know=know, rig=rig)

    def plan(self, kv: KnowledgeView, digest: bytes, mods: Mods, target: tuple[int, int],
             objective: str = "fuel", avoid_flagged: bool = True):
        key = (digest, mods, target, objective, avoid_flagged)
        if key in self._cache:
            return self._cache[key]
        self.calls += 1
        view = kv if mods == root_mods(kv) else self.view(kv, mods)
        result = plan_path(view, target, objective, avoid_flagged)
        if len(self._cache) >= self._limit:
            self._cache.clear()
        self._cache[key] = result
        return result


def root_mods(kv: KnowledgeView) -> Mods:
    rig = kv.rig
    return Mods(rig.x, rig.y, rig.cargo, rig.tiers, rig.bit_active)


def entry_cost_maps(kv: KnowledgeView, geo: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Lower bounds (ticks, fuel) for entering each tile with the active bit; -1 = impassable.

    Known terrain uses its exact dig ticks and the lower burn; unknown interior tiles use
    the minimum over their band terrains (§4.3); heat-locked rows and known keel block.
    """
    prof = geo.prof
    know, bit = kv.know, kv.rig.bit_active
    ticks = np.full((kv.height, kv.width), -1, dtype=np.int64)
    fuel = np.full((kv.height, kv.width), -1, dtype=np.int64)
    terrain = know.terrain_k
    for code in OPENISH:
        ticks[terrain == code] = 1
        fuel[terrain == code] = OPEN_MOVE_FUEL
    for code in NATURAL + (RUBBLE,):
        mask = terrain == code
        ticks[mask] = BIT_TICKS[bit][burn_slot(code)]
        fuel[mask] = dig_fuel(know.burn_lo[burn_slot(code)], code, bit)
    for y in range(kv.height):
        row = terrain[y] == UNKNOWN
        if not row.any():
            continue
        if y in (0, prof.depot_row):
            ticks[y, row], fuel[y, row] = 1, OPEN_MOVE_FUEL
            continue
        codes = geo.band_terrains(y)
        if codes:
            ticks[y, row] = min(BIT_TICKS[bit][burn_slot(c)] for c in codes)
            fuel[y, row] = min(dig_fuel(know.burn_lo[burn_slot(c)], c, bit) for c in codes)
    shield = kv.rig.tiers[SHIELD]
    for y in range(kv.height):
        if heat_level(y, prof) - shield > 1:
            ticks[y] = fuel[y] = -1
    return ticks, fuel


def lower_bound_map(cost: np.ndarray, source: tuple[int, int], lift: int, reverse: bool) -> np.ndarray:
    """Dijkstra lower bound of a summed entry cost from `source` (or to it, if reverse).

    Upward moves add `lift` (the surcharge at the current, smallest, mass)."""
    h, w = cost.shape
    flat = cost.ravel().tolist()
    inf = -1
    dist = [inf] * (h * w)
    s = source[1] * w + source[0]
    dist[s] = 0
    queue = [(0, s)]
    while queue:
        d, cell = heappop(queue)
        if d != dist[cell]:
            continue
        y, x = divmod(cell, w)
        for nx, ny, up in ((x, y + 1, False), (x - 1, y, False), (x + 1, y, False), (x, y - 1, True)):
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            n = ny * w + nx
            if reverse:
                # Path n -> cell: enter `cell`; the move is upward iff cell lies above n.
                step = flat[cell]
                upward = not up and ny == y + 1
                if step < 0 or flat[n] < 0:
                    continue
            else:
                step = flat[n]
                upward = up
                if step < 0:
                    continue
            nd = d + step + (lift if upward else 0)
            if dist[n] == inf or nd < dist[n]:
                dist[n] = nd
                heappush(queue, (nd, n))
    out = np.array(dist, dtype=np.int64).reshape(h, w)
    return out


def step_estimate(kv: KnowledgeView, geo: Geometry, pos: tuple[int, int], tile: tuple[int, int],
                  terrain, ore_k, mass: int) -> dict:
    """The exact plan_path estimate for a one-step route into an adjacent known tile.

    A one-step route is the unique optimum for an adjacent target: every other route
    enters the same tile with at least two more positive-cost steps (B2-04)."""
    d = next(k for k, (dx, dy) in DIRS.items() if (pos[0] + dx, pos[1] + dy) == tile)
    x, y = tile
    t = int(terrain[y, x])
    bit = kv.rig.bit_active
    know = kv.know
    lift_t = lift_ticks(mass) if d == "U" else 0
    lift_f = lift_fuel(mass) if d == "U" else 0
    if t in OPENISH:
        t_lo = t_hi = 1
        f_lo = f_hi = OPEN_MOVE_FUEL
    else:
        slot = burn_slot(t)
        t_lo = t_hi = BIT_TICKS[bit][slot]
        f_lo, f_hi = dig_fuel(know.burn_lo[slot], t, bit), dig_fuel(know.burn_hi[slot], t, bit)
    t_lo, t_hi, f_lo, f_hi = t_lo + lift_t, t_hi + lift_t, f_lo + lift_f, f_hi + lift_f
    o = int(ore_k[y, x]) if t != UNKNOWN else 0
    return {"target": [x, y], "steps": 1, "seq": d, "est_ticks": {"lo": t_lo, "hi": t_hi},
            "est_fuel": {"lo": f_lo, "mid": (f_lo + f_hi) // PRICE_MID_DIVISOR, "hi": f_hi},
            "ore_on_path": {ORE_GLYPHS[o - 1]: 1} if o else {},
            "mass_after": mass + (ORE_MASS[o - 1] if o else 0)}


def route_cells(x: int, y: int, seq: str) -> list[tuple[int, int]]:
    cells = []
    for d in seq:
        dx, dy = DIRS[d]
        x, y = x + dx, y + dy
        cells.append((x, y))
    return cells


def chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ----------------------------------------------------------------------------------
# Trip estimate (§6.5 line 1970) and target value (rule 8)
# ----------------------------------------------------------------------------------

@dataclass
class Trip:
    cluster: Cluster
    target: tuple[int, int]
    out: dict                       # the outbound PlanEstimate
    ticks: int                      # est_round_trip_ticks
    fuel_mid: int                   # est_fuel
    fuel_hi_collect: int            # upper fuel of the planned collection
    sale: int                       # est_sale
    hazard_hp: float                # expected_hazard_hp
    walk_fuel: int | None           # return preview midpoint fuel
    walk_ticks: int | None          # return preview upper ticks
    ret_fuel_hi: int | None
    recall_only: bool
    v: float
    chunks: int
    incidental: int = 0             # chunks of other ore picked up on the routes


@dataclass
class TripContext:
    kv: KnowledgeView               # planning view
    digest: bytes
    geo: Geometry
    bel: Beliefs
    router: Router
    pmap: np.ndarray                # tile hazard probabilities
    cap: int                        # hold capacity
    fuel: int
    k1: Fraction
    k2: int
    ret_rig: dict | None            # rig -> spawn fuel preview (the actual return)
    recall_ok: bool                 # a recall is carried, or affordable at the base
    bounds: dict = field(default_factory=dict)
    seam_recall_ok: bool = False    # EX5-02: a recall is carried, or can be bought leaving a full tank's price

    def lower_bounds(self) -> dict:
        """Per-tile lower bounds on outbound and return ticks and fuel (pruning only)."""
        if not self.bounds:
            rig = self.kv.rig
            mass = cargo_mass(rig.cargo)
            ticks, fuel = entry_cost_maps(self.kv, self.geo)
            start = (rig.x, rig.y)
            # A return walks back through tiles the trip itself opens, so its bound charges
            # every passable tile the open-move cost (one tick, one fu) plus the lift.
            unit = np.where(ticks >= 0, OPEN_MOVE_FUEL, -1)
            self.bounds.update(
                entry_ticks=ticks, entry_fuel=fuel,
                out_steps=lower_bound_map(unit, start, 0, False),
                out_ticks=lower_bound_map(ticks, start, lift_ticks(mass), False),
                out_fuel=lower_bound_map(fuel, start, lift_fuel(mass), False),
                ret_ticks=lower_bound_map(unit, self.geo.spawn, lift_ticks(mass), True),
                ret_fuel=lower_bound_map(unit, self.geo.spawn, lift_fuel(mass), True))
        return self.bounds


def fuel_ok(fuel: int, k1: Fraction, ret_fuel: int, k2: int) -> bool:
    """fuel >= k1 * ret_fuel + k2."""
    return fuel * k1.denominator >= k1.numerator * ret_fuel + k2 * k1.denominator


def fuel_low(fuel: int, k1: Fraction, ret_fuel: int, k2: int) -> bool:
    """fuel <= k1 * ret_fuel + k2."""
    return fuel * k1.denominator <= k1.numerator * ret_fuel + k2 * k1.denominator


def _apply_route(state: dict, start: tuple[int, int], est: dict, terrain, ore_k, pmap) -> None:
    """Advance the public copy along a planned route: dig, collect, count hazard exposure."""
    cells = route_cells(start[0], start[1], est["seq"])
    dug = state["dug"]
    cargo = state["cargo"]
    for cell in cells:
        if cell in dug:
            continue
        x, y = cell
        t = int(terrain[y, x])
        if t in OPENISH:
            continue
        if t in NATURAL and cell not in state["exposed"]:
            state["exposed"].add(cell)
            state["hz"] += float(pmap[y, x])
        o = int(ore_k[y, x]) if t != UNKNOWN else 0
        dug.add(cell)
        if o and cargo_mass(cargo) + ORE_MASS[o - 1] <= state["cap"]:
            cargo[o - 1] += 1
            state["collected"].add(cell)
    state["pos"] = cells[-1] if cells else start


def cargo_mass(cargo) -> int:
    return sum(n * m for n, m in zip(cargo, ORE_MASS))


def _dug_cells(state: dict) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(state["dug"], key=lambda c: (c[1], c[0])))


def seam_cluster(geo: Geometry, cluster: Cluster) -> bool:
    """The cluster lies in a heat row (sealed ore, EX5-01)."""
    return any(heat_level(y, geo.prof) for _, y in cluster.tiles)


def sealed_cluster(geo: Geometry, cluster: Cluster, shield: int) -> bool:
    """The shield cannot cut this cluster: it has ore in a row hotter than the shield tier."""
    return any(heat_level(y, geo.prof) > shield for _, y in cluster.tiles)


def trip_estimate(ctx: TripContext, cluster: Cluster, *, max_legs: int | None = None) -> Trip | None:
    """The §6.5 trip estimate for one cluster on a public copy (None if no candidate)."""
    kv, rig, geo = ctx.kv, ctx.kv.rig, ctx.geo
    terrain, ore_k = kv.know.terrain_k, kv.know.ore_k
    mass0 = cargo_mass(rig.cargo)
    m = ORE_MASS[cluster.ore - 1]
    if mass0 + m > ctx.cap or sealed_cluster(geo, cluster, rig.tiers[SHIELD]):
        return None         # EX5-01: plan_path does not know the seal; a sealed cluster is no target
    start = (rig.x, rig.y)
    root = root_mods(kv)

    def best_tile(mods: Mods, pos, tiles, steps_lb=None):
        # Route steps are at least the Manhattan distance, and from the rig at least the
        # BFS step count over the same passable graph (unreachable there: unreachable).
        def lb(t):
            return manhattan(pos, t) if steps_lb is None else int(steps_lb[t[1], t[0]])
        best = None
        for t in sorted(tiles, key=lambda t: (lb(t), t[1], t[0])):
            if lb(t) < 0:
                continue
            if best is not None and lb(t) > best[0][0]:
                break
            est = ctx.router.plan(kv, ctx.digest, mods, t, "fuel", True)
            if est is not None:
                key = (est["steps"], t[1], t[0])
                if best is None or key < best[0]:
                    best = (key, t, est)
        return best

    first = best_tile(root, start, cluster.tiles, ctx.lower_bounds()["out_steps"])
    if first is None:
        return None
    _, target, out = first
    state = dict(dug=set(), cargo=list(rig.cargo), exposed=set(), hz=0.0, collected=set(),
                 cap=ctx.cap, pos=start)
    _apply_route(state, start, out, terrain, ore_k, ctx.pmap)
    fuel_hi = out["est_fuel"]["hi"]
    fuel_mid = out["est_fuel"]["mid"]
    ticks = out["est_ticks"]["hi"]
    # Upper bound on the return during the collection (B2-04): walk every dug route
    # back through its now-open tiles to the rig's start, then take the rig's own return.
    base_ret = ctx.ret_rig
    base_ups = base_ret["seq"].count("U") if base_ret else 0
    chain_steps, chain_ups = len(out["seq"]), out["seq"].count("D")

    def ret_bound(mass: int, steps: int, ups: int) -> int | None:
        if base_ret is None:
            return None
        return (base_ret["est_fuel"]["hi"] + base_ups * (lift_fuel(mass) - lift_fuel(mass0))
                + steps * OPEN_MOVE_FUEL + ups * lift_fuel(mass))

    legs = 0
    while max_legs is None or legs < max_legs:
        mass = cargo_mass(state["cargo"])
        remaining = [t for t in cluster.tiles if t not in state["collected"] and mass + m <= ctx.cap]
        if not remaining:
            break
        adjacent = [t for t in remaining if manhattan(state["pos"], t) == 1]
        if adjacent:
            tile = min(adjacent, key=lambda t: (t[1], t[0]))
            est = step_estimate(kv, geo, state["pos"], tile, terrain, ore_k, mass)
        else:
            mods = Mods(state["pos"][0], state["pos"][1], tuple(state["cargo"]), rig.tiers, rig.bit_active,
                        _dug_cells(state))
            nxt = best_tile(mods, state["pos"], remaining)
            if nxt is None:
                break
            _, tile, est = nxt
        bound = ret_bound(est["mass_after"], chain_steps + len(est["seq"]), chain_ups + est["seq"].count("D"))
        if bound is None or not fuel_ok(ctx.fuel - fuel_hi - est["est_fuel"]["hi"], ctx.k1, bound, ctx.k2):
            break
        _apply_route(state, state["pos"], est, terrain, ore_k, ctx.pmap)
        fuel_hi += est["est_fuel"]["hi"]
        fuel_mid += est["est_fuel"]["mid"]
        ticks += est["est_ticks"]["hi"]
        chain_steps += len(est["seq"])
        chain_ups += est["seq"].count("D")
        legs += 1

    final = Mods(state["pos"][0], state["pos"][1], tuple(state["cargo"]), rig.tiers, rig.bit_active,
                 _dug_cells(state))
    ret = ctx.router.plan(kv, ctx.digest, final, geo.spawn, "fuel", True)
    recall_only = False
    if ret is None:
        if not ctx.recall_ok:
            return None
        recall_only = True
        ret_fuel_hi = 0
        walk_fuel = walk_ticks = None
        ticks += RECALL_BUY_USE_TICKS
    elif not fuel_ok(ctx.fuel - fuel_hi, ctx.k1, ret["est_fuel"]["hi"], ctx.k2):
        if legs and max_legs is None:
            return trip_estimate(ctx, cluster, max_legs=0)
        if not (ctx.seam_recall_ok and seam_cluster(ctx.geo, cluster) and ctx.fuel >= fuel_hi):
            return None
        # EX5-02: a sealed seam whose walk home the fuel reserve cannot cover is still
        # reached on a recall: the outbound fuel is aboard and the recall brings the rig home.
        recall_only = True
        ret_fuel_hi = 0
        walk_fuel = walk_ticks = None
        ticks += RECALL_BUY_USE_TICKS
    else:
        ret_fuel_hi = ret["est_fuel"]["hi"]
        walk_fuel, walk_ticks = ret["est_fuel"]["mid"], ret["est_ticks"]["hi"]
        # Return exposure on tiles still solid after the collection.
        tmp = dict(state, exposed=set(state["exposed"]), dug=set(state["dug"]), cargo=list(state["cargo"]),
                   collected=set(state["collected"]))
        _apply_route(tmp, state["pos"], ret, terrain, ore_k, ctx.pmap)
        state["hz"] = tmp["hz"]
        state["cargo"] = tmp["cargo"]
        fuel_mid += walk_fuel
        ticks += walk_ticks
    ticks += SERVICE_TICKS_TRIP
    sale = (sale_value(ctx.bel.price, state["cargo"], kv.sold_surface)
            - sale_value(ctx.bel.price, rig.cargo, kv.sold_surface))
    hz_hp = ctx.bel.hit_hp * state["hz"]
    v = (sale - fuel_mid / FUEL_VALUE_DIVISOR - HAZARD_WEIGHT * hz_hp) / ticks
    chunks = sum(state["cargo"]) - sum(rig.cargo)
    incidental = chunks - len(state["collected"] & set(cluster.tiles))
    return Trip(cluster, target, out, ticks, fuel_mid, fuel_hi, sale, hz_hp, walk_fuel, walk_ticks,
                ret_fuel_hi, recall_only, v, chunks, incidental)


def optimistic_value(ctx: TripContext, cluster: Cluster) -> float | None:
    """An optimistic v for ordering and pruning candidates (B2-03); None if provably ineligible.

    Ticks and fuel use lower bounds: the outbound route on current public terrain, a dig
    of a cluster tile per further chunk, and a unit-cost return (the return may use the
    tunnel the trip opens). The hazard term is dropped. Incidental pickups of other ore
    on the routes are not bounded."""
    kv, rig = ctx.kv, ctx.kv.rig
    mass0 = cargo_mass(rig.cargo)
    m = ORE_MASS[cluster.ore - 1]
    n_max = min(len(cluster.tiles), (ctx.cap - mass0) // m)
    if n_max <= 0 or sealed_cluster(ctx.geo, cluster, rig.tiers[SHIELD]):
        return None
    b = ctx.lower_bounds()
    def least(name):
        values = [int(b[name][y, x]) for x, y in cluster.tiles if b[name][y, x] >= 0]
        return min(values) if values else None
    out_t, out_f = least("out_ticks"), least("out_fuel")
    if out_t is None or out_f is None:
        return None
    ret_t, ret_f = least("ret_ticks"), least("ret_fuel")
    if ret_t is None or ret_f is None:
        if not ctx.recall_ok:
            return None
        ret_t, ret_f = RECALL_BUY_USE_TICKS, 0
    elif ctx.ret_rig is not None and not fuel_ok(ctx.fuel - out_f, ctx.k1, ret_f, ctx.k2):
        if not (ctx.seam_recall_ok and seam_cluster(ctx.geo, cluster) and ctx.fuel >= out_f):
            return None
        ret_t, ret_f = RECALL_BUY_USE_TICKS, 0      # EX5-02
    leg_t = min(int(b["entry_ticks"][y, x]) for x, y in cluster.tiles)
    leg_f = min(int(b["entry_fuel"][y, x]) for x, y in cluster.tiles)
    best = 0.0
    base = sale_value(ctx.bel.price, rig.cargo, kv.sold_surface)
    cargo = list(rig.cargo)
    for k in range(1, n_max + 1):
        cargo[cluster.ore - 1] += 1
        sale = sale_value(ctx.bel.price, cargo, kv.sold_surface) - base
        ticks = out_t + (k - 1) * leg_t + ret_t + SERVICE_TICKS_TRIP
        fuel = out_f + (k - 1) * leg_f + ret_f
        best = max(best, (sale - fuel / FUEL_VALUE_DIVISOR) / ticks)
    return best


def best_target(ctx: TripContext, clusters: list[Cluster], invalid=frozenset()) -> Trip | None:
    """Rule 8: the eligible cluster with the highest positive v, ties by cluster key."""
    scored = ((optimistic_value(ctx, c), c) for c in clusters if c.key not in invalid)
    order = sorted(((v, c) for v, c in scored if v is not None), key=lambda item: (-item[0], item[1].key))
    best = None
    for bound, cluster in order:
        if bound <= 0 or (best is not None and best.v > bound):
            break
        trip = trip_estimate(ctx, cluster)
        if trip is None or trip.v <= 0:
            continue
        if best is None or trip.v > best.v or (trip.v == best.v and cluster.key < best.cluster.key):
            best = trip
    return best


# ----------------------------------------------------------------------------------
# Last-leg estimate (§6.5 line 1971)
# ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class LastLeg:
    ticks: int                      # route upper ticks + switch + unpaid shield buy ticks
    fuel: int                       # route upper fuel
    heat: int                       # route upper heat damage
    bit: int                        # the owned bit giving the estimate
    credits: int                    # unpaid shield tier prices
    route_ticks: int
    by_bit: tuple                   # ((bit, ticks), ...) for every owned bit with a route
    costs: tuple = ()               # ((bit, ticks, upper fuel, upper heat), ...) for the same bits (EX6-15)


def last_leg(kv: KnowledgeView, digest: bytes, geo: Geometry, router: Router, shaft_x: int,
             at_base: bool) -> LastLeg | None:
    rig = kv.rig
    lo, hi = geo.prof.base_x
    start = (rig.x, rig.y) if at_base else (min(hi, max(lo, shaft_x)), 0)
    shield = max(rig.tiers[SHIELD], geo.mandatory)
    unpaid = range(rig.tiers[SHIELD] + 1, shield + 1)
    credits = sum(geo.prof.tier_price[SHIELD][k] for k in unpaid)
    tiers = tuple(shield if i == SHIELD else t for i, t in enumerate(rig.tiers))
    options = []
    for b in range(len(BITS)):
        if not rig.bits_owned & (1 << b):
            continue
        est = router.plan(kv, digest, Mods(start[0], start[1], rig.cargo, tiers, b),
                          (shaft_x, geo.prof.depot_row), "ticks", True)
        if est is None:
            continue
        ticks = est["est_ticks"]["hi"] + (SWITCH_TICKS if b != rig.bit_active else 0) + len(unpaid) * BUY_TICKS
        options.append((ticks, b, est))
    if not options:
        return None
    ticks, b, est = min(options, key=lambda o: (o[0], o[1]))
    return LastLeg(ticks, est["est_fuel"]["hi"], est["est_heat_dmg"]["hi"], b, credits,
                   est["est_ticks"]["hi"], tuple((o[1], o[0]) for o in options),
                   tuple((bit, t, e["est_fuel"]["hi"], e["est_heat_dmg"]["hi"]) for t, bit, e in options))


# ----------------------------------------------------------------------------------
# Endgame helpers (rule 5)
# ----------------------------------------------------------------------------------

def financing_sale(cargo, price, sold, need: int) -> tuple[int, ...]:
    """Rule 5.1: sell lowest (depot marginal - surface marginal) / mass first until need is met."""
    held = list(cargo)
    sel = [0] * len(cargo)
    proceeds = 0
    while proceeds < need and any(held):
        def score(o):
            depot = unit_price(price[o], held[o] - 1)
            surface = unit_price(price[o], sold[o] + sel[o])
            return (Fraction(depot - surface, ORE_MASS[o]), o)
        o = min((o for o in range(len(held)) if held[o]), key=score)
        proceeds += unit_price(price[o], sold[o] + sel[o])
        sel[o] += 1
        held[o] -= 1
    return tuple(sel)


# ----------------------------------------------------------------------------------
# Probe answers (§5.4, §6.5 line 1972)
# ----------------------------------------------------------------------------------

def _entry_fuel_est(kv: KnowledgeView, geo: Geometry, bel: Beliefs, x: int, y: int) -> int:
    t = int(kv.know.terrain_k[y, x])
    bit = kv.rig.bit_active
    if t in OPENISH or (t == UNKNOWN and y in (0, geo.prof.depot_row)):
        return OPEN_MOVE_FUEL
    codes = (t,) if t != UNKNOWN else geo.band_terrains(y)
    return max(dig_fuel(bel.burn[burn_slot(c)], c, bit) for c in codes) if codes else 0


def probe_answer(kv: KnowledgeView, geo: Geometry, bel: Beliefs, pmap: np.ndarray, seq: str) -> dict:
    rig = kv.rig
    # fuel_to_surface: the return route, costed at estimated burns, to the first base entry.
    if geo.at_base(rig.x, rig.y):
        fuel = 0
    else:
        route = plan_path(kv, geo.spawn, "fuel", True)
        if route is None:
            fuel = None
        else:
            fuel, mass, x, y = 0, cargo_mass(rig.cargo), rig.x, rig.y
            for d in route["seq"]:
                dx, dy = DIRS[d]
                x, y = x + dx, y + dy
                fuel += _entry_fuel_est(kv, geo, bel, x, y) + (lift_fuel(mass) if d == "U" else 0)
                t = int(kv.know.terrain_k[y, x])
                o = int(kv.know.ore_k[y, x]) if t != UNKNOWN else 0
                if o:
                    mass += ORE_MASS[o - 1]
                if geo.at_base(x, y):
                    break
    # p_hazard: trace seq geometrically, distinct eligible tiles.
    x, y = rig.x, rig.y
    seen = set()
    survive = 1.0
    for d in seq:
        dx, dy = DIRS[d]
        x, y = x + dx, y + dy
        if not (0 <= x < kv.width and 0 <= y < kv.height):
            break
        if (x, y) not in seen:
            seen.add((x, y))
            survive *= 1.0 - float(pmap[y, x])
    hold = sale_value(bel.price, rig.cargo, kv.sold_surface)
    return {"fuel_to_surface": fuel, "p_hazard": min(1.0, max(0.0, 1.0 - survive)), "hold_value": hold}
