"""DeepHaul v0 economics sanity check against the FINAL constants (docs/SPEC.md section 3).

This is an ABSTRACT trip-level model, not the game. It uses the expected world contents implied
by the generator parameters, band-average dig costs, a fixed detour per keel band and a greedy
trip chooser, so its Haul numbers are a LOWER bound on what a planner reaches. The claims it
asserts are inequalities with wide margins:

  (a) a pure dive fails;
  (b) a no-upgrade shallow farm cannot win Haul (and a gate-kit-only farm stays far below);
  (c) Sprint-optimal and Haul-optimal strategies differ (both cross-scores are low);
  (d) the fogged variant materially rewards exploration and scanning.

It also measures, for every hidden rule, which decision the rule moves and by how much.

Run:  .venv/bin/python -B docs/econ/econ_check.py
Exit status is non-zero if any assertion fails.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import ceil, comb, exp, factorial

import numpy as np

from v0_constants import *  # noqa: F401,F403

RESULTS: dict[str, float] = {}
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    CHECKS.append((name, bool(ok), detail))


def hr(title: str) -> None:
    print("=" * 96)
    print(title)


# --------------------------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------------------------
KR = {y for a, z in KEEL_BANDS for y in range(a, z + 1)}
DETOUR = 9                                    # mean extra lateral tiles to reach and pass a keel gap
MASS = {o: v[1] for o, v in ORES.items()}
PRIOR_P = {o: (lo + hi) / 2 for o, (_, _, (lo, hi)) in ORES.items()}
PRIOR_B = {t: (v[2][0] + v[2][1]) / 2 for t, v in TERRAIN.items() if v[2]}
PRIOR_B["rubble"] = PRIOR_B["snow"]
MEAN_HIT_HP = 0.6 * sum(GAS_DMG) / 2 + 0.4 * sum(CAVE_DMG) / 2      # ring mix: 60% gas, 40% cave-in
RING_TILES_TOUCHED = 6                        # 2 entering + ~4 working the blob edge
RECON_COST_CR = 120                           # detour, scan and heat damage of one reconnaissance dip


def band_of(y: int) -> str | None:
    for b, (a, z) in BAND_ROWS.items():
        if a <= y <= z:
            return b
    return None


def tile_cost(y: int, speed10: int, burn: dict) -> tuple[float, float]:
    """expected (fuel, ticks) to dig one tile at row y"""
    f = t = 0.0
    for ter, p in BAND_MIX[band_of(y)].items():
        f += p * burn[ter]
        t += p * dig_ticks(TERRAIN[ter][1], speed10)
    return f, t


def path_len(y: int) -> int:
    return y + sum(DETOUR for a, z in KEEL_BANDS if z < y)


def sale(price: float, n: int, sold: int = 0) -> float:
    if isinstance(price, int):
        return sum(price * mult_pct(k) // 100 for k in range(sold, sold + n))      # exact engine rule
    return sum(price * mult_pct(k) / 100 for k in range(sold, sold + n))           # belief (may be fractional)


def draw_rules(rng) -> tuple[dict, dict, dict]:
    P = {o: int(rng.integers(lo, hi + 1)) for o, (_, _, (lo, hi)) in ORES.items()}
    B = {t: int(rng.integers(v[2][0], v[2][1] + 1)) for t, v in TERRAIN.items() if v[2]}
    B["rubble"] = B["snow"]
    X = dict(gas_dmg=int(rng.integers(GAS_DMG[0], GAS_DMG[1] + 1)), cave_dmg=int(rng.integers(CAVE_DMG[0], CAVE_DMG[1] + 1)),
             gas_mult=int(rng.integers(HAZ_MULT_PCT[0], HAZ_MULT_PCT[1] + 1)),
             cave_mult=int(rng.integers(HAZ_MULT_PCT[0], HAZ_MULT_PCT[1] + 1)),
             heat_rate=int(rng.integers(HEAT_RATE[0], HEAT_RATE[1] + 1)))
    return P, B, X


PRIOR_X = dict(gas_dmg=sum(GAS_DMG) / 2, cave_dmg=sum(CAVE_DMG) / 2, gas_mult=100, cave_mult=100, heat_rate=sum(HEAT_RATE) / 2)


# --------------------------------------------------------------------------------------------
# 1. world value by band
# --------------------------------------------------------------------------------------------
def world_value() -> dict:
    hr("1. WORLD CONTENTS BY BAND (prior-mean prices, expected tile counts)")
    out = {}
    tot_v = tot_n = 0.0
    for b, (a, z) in BAND_ROWS.items():
        rows = [y for y in range(a, z + 1) if y not in KR]
        tiles = len(rows) * W
        sc = SCATTER_P[b] * tiles
        v_sc = sc * sum(p * PRIOR_P[o] for o, p in SCATTER_MIX.get(b, {}).items())
        n_v = v_v = 0.0
        for vb, cnt, (s0, s1), fill, mix, _ in VEINS:
            if vb == b:
                n = cnt * (s0 + s1) / 2 * fill
                n_v += n
                v_v += n * sum(p * PRIOR_P[o] for o, p in mix.items())
        out[b] = dict(tiles=tiles, scatter_n=sc, scatter_v=v_sc, vein_n=n_v, vein_v=v_v, density=(v_sc + v_v) / tiles)
        tot_v += v_sc + v_v
        tot_n += sc + n_v
        print(f"  {b:5s} rows {a:3d}-{z:3d} tiles {tiles:5d} | scatter {sc:5.1f} chunks {v_sc:6.0f} cr | veins {n_v:5.1f} chunks"
              f" {v_v:6.0f} cr | {(v_sc + v_v) / tiles:5.2f} cr/tile")
    lode_ore = sum(p * PRIOR_P[o] for o, p in VEINS[2][4].items())
    core_ore = sum(p * PRIOR_P[o] for o, p in SCATTER_MIX["core"].items())
    print(f"  total expected ore: {tot_n:.0f} chunks worth {tot_v:.0f} cr at prior-mean list prices")
    print(f"  value per ORE tile: lode veins {lode_ore:.1f} cr, core scatter {core_ore:.1f} cr;"
          f" value per GROUND tile: lode {out['lode']['density']:.2f}, core {out['core']['density']:.2f}")
    RESULTS.update(world_total_cr=tot_v, world_total_chunks=tot_n, lode_density=out["lode"]["density"],
                   core_density=out["core"]["density"], lode_per_ore=lode_ore, core_per_ore=core_ore,
                   **{f"value_{b}": out[b]["scatter_v"] + out[b]["vein_v"] for b in out})
    check("deep is gated but not richer (per ground tile)", out["core"]["density"] <= out["lode"]["density"],
          f"core {out['core']['density']:.2f} <= lode {out['lode']['density']:.2f} cr/tile")
    check("deep is not richer per ore tile", core_ore <= lode_ore, f"core {core_ore:.1f} <= lode {lode_ore:.1f} cr/ore tile")
    check("ore-tile invariant has headroom", tot_n * 1.15 <= MAX_ORE_TILES, f"expected {tot_n:.0f} ore tiles vs cap {MAX_ORE_TILES}")
    return out


# --------------------------------------------------------------------------------------------
# 2. (a) pure dive
# --------------------------------------------------------------------------------------------
def pure_dive() -> None:
    hr("2. (a) PURE DIVE from the start loadout (no upgrades)")
    lock_row = min(y for y, L in HEAT_LEVEL.items() if L - 0 >= 2)
    print(f"  heat lock: shield S0 is refused entry at row {lock_row} (level 2); S1 at row"
          f" {min(y for y, L in HEAT_LEVEL.items() if L - 1 >= 2)} (level 3). Minimum shield to cross = S2,"
          f" price S1+S2 = {GATE_KIT} cr vs start credits {START_CREDITS} cr.")
    for mode in ("min", "mean", "max"):
        burn = {t: {"min": v[2][0], "mean": (v[2][0] + v[2][1]) / 2, "max": v[2][1]}[mode] for t, v in TERRAIN.items() if v[2]}
        f = sum(tile_cost(y, 10, burn)[0] for y in range(1, lock_row) if y not in KR)
        t = sum(tile_cost(y, 10, burn)[1] for y in range(1, lock_row) if y not in KR)
        print(f"  straight column to row {lock_row - 1} ({mode} burns, keel rows excluded): {f:5.0f} fu, {t:4.0f} ticks"
              f"   (tank T0 {START_FUEL} fu; + 3 fuel cells bought with 330 of the 400 cr = {START_FUEL + 3 * FUEL_CELL_FU} fu)")
        RESULTS[f"dive_fuel_{mode}"] = f
    d0 = dig_ticks(TERRAIN["vent"][1], UPGRADES["drill"][0][0])
    lo, hi = 4 * d0 * HEAT_RATE[0], 4 * d0 * HEAT_RATE[1]
    print(f"  rows 70-73 at S0 (deficit 1): 4 rows x {d0} ticks x heat_rate {HEAT_RATE[0]}..{HEAT_RATE[1]} = {lo}..{hi} hp"
          f" vs start hull {START_HULL} hp")
    print(f"  keel bands: {len(KEEL_BANDS)} bands, gaps at least 6 columns from the spawn column, or a charge"
          f" ({CONSUMABLES['charge'][0]} cr each)")
    print("  => the dive stops at depth <= 73 (heat lock, or destroyed in rows 70-73, or stranded): outcome != arrived, Haul = 0")
    RESULTS.update(dive_max_depth=lock_row - 1, dive_heat_lo=lo, dive_heat_hi=hi)
    check("(a) pure dive cannot afford the gate kit", START_CREDITS < GATE_KIT, f"{START_CREDITS} < {GATE_KIT}")
    check("(a) pure dive is heat-locked above the floor", lock_row - 1 < FLOOR, f"max depth {lock_row - 1} < floor {FLOOR}")
    # S2 crossing damage table (rows 78-81 at deficit 1)
    print("  S2 crossing damage, rows 78-81 fresh dig (4 rows x vent dig ticks x heat_rate):")
    for d in range(5):
        tk = 4 * dig_ticks(TERRAIN["vent"][1], UPGRADES["drill"][d][0])
        print(f"    drill D{d}: {tk:2d} ticks -> {tk * HEAT_RATE[0]:3d}..{tk * HEAT_RATE[1]:3d} hp")
        RESULTS[f"s2_cross_d{d}_lo"] = tk * HEAT_RATE[0]
        RESULTS[f"s2_cross_d{d}_hi"] = tk * HEAT_RATE[1]
    # cheapest crossing at max roll: T0 hull, D0, kits used between rows (3 ticks each, charged heat while using)
    for rate in (HEAT_RATE[0], HEAT_RATE[1]):
        for kits in range(0, 4):
            ok = _cross_ok(START_HULL, d0, rate, kits)
            if ok:
                print(f"    heat_rate {rate}, hull T0, drill D0: survivable with {kits} repair kit(s) (best timing)")
                RESULTS[f"min_kits_rate{rate}"] = kits
                break
    check("max-roll heat crossing is survivable with start hull and <=3 kits", RESULTS.get(f"min_kits_rate{HEAT_RATE[1]}", 9) <= 3,
          f"kits needed at heat_rate {HEAT_RATE[1]}, D0, hull 100: {RESULTS.get(f'min_kits_rate{HEAT_RATE[1]}')}")


def _cross_ok(hull_cap: int, row_ticks: int, rate: int, kits: int) -> bool:
    """Can the rig dig 4 level-3 rows at deficit 1, using <=kits kits between rows (search over timings)?"""
    best = False

    def rec(row: int, hull: int, k: int) -> None:
        nonlocal best
        if best or hull <= 0:
            return
        if row == 4:
            best = True
            return
        rec(row + 1, hull - row_ticks * rate, k)
        if k > 0:
            h2 = hull - CONSUMABLES["repair_kit"][2] * rate
            if h2 > 0:
                rec(row, min(hull_cap, h2 + KIT_HP), k - 1)
    rec(0, hull_cap, kits)
    return best


# --------------------------------------------------------------------------------------------
# 3. abstract trip-level strategy model
# --------------------------------------------------------------------------------------------
class Source:
    def __init__(self, name, y, lateral, ores, overhead, vein):
        self.name, self.y, self.lateral, self.overhead, self.vein = name, y, lateral, overhead, vein
        self.left = dict(ores)
        self.opened = False


def world_sources() -> list[Source]:
    """Expected world: 12 veins plus per-band scatter pools (overhead = extra tiles dug per chunk)."""
    return [
        Source("crust-scatter", 9, 3, {"halvine": 11, "corrite": 5}, 2.5, False),
        Source("crust-vein-1", 6, 5, {"halvine": 5}, 0.4, True),
        Source("crust-vein-2", 10, 6, {"corrite": 5}, 0.4, True),
        Source("crust-vein-3", 14, 7, {"halvine": 3, "corrite": 3}, 0.4, True),
        Source("shelf-scatter", 33, 4, {"halvine": 7, "corrite": 11, "tessaline": 6}, 2.5, False),
        Source("shelf-vein-1", 24, 8, {"corrite": 10}, 0.4, True),
        Source("shelf-vein-2", 36, 9, {"tessaline": 10}, 0.4, True),
        Source("shelf-vein-3", 42, 10, {"corrite": 5, "tessaline": 6}, 0.4, True),
        Source("lode-scatter", 58, 4, {"corrite": 4, "tessaline": 6, "aurelith": 3, "quorzel": 2}, 2.5, False),
        Source("lode-vein-T", 50, 10, {"tessaline": 17}, 0.3, True),
        Source("lode-vein-A1", 54, 11, {"aurelith": 17}, 0.3, True),
        Source("lode-vein-Q1", 60, 12, {"quorzel": 17}, 0.3, True),
        Source("lode-vein-A2", 65, 11, {"aurelith": 13, "nyxshard": 4}, 0.3, True),
        Source("lode-vein-Q2", 48, 13, {"quorzel": 17}, 0.3, True),
        Source("lode-vein-N", 62, 9, {"nyxshard": 6, "tessaline": 8}, 0.3, True),
    ]


DEEP_POOL = {"nyxshard": 3, "quorzel": 6, "aurelith": 8, "tessaline": 11}     # expected core scatter (28 chunks)

# discovery cost per unopened vein (filled in by fog_discovery()): tier -> (scans, stub tiles) and tier -> blind tiles
DISC_SCAN: dict[int, tuple[float, float]] = {}
DISC_BLIND: dict[int, float] = {}


class Sim:
    def __init__(self, prices, burn, extra, *, fog=True, scan=True, belief="true", sources=None):
        self.p, self.burn, self.x = prices, burn, extra
        self.fog, self.scan, self.belief_mode = fog, scan, belief
        self.known: set[str] = set()
        self.t = dict(tank=0, hull=0, drill=0, hold=0, shield=0, scanner=0)
        self.credits = START_CREDITS
        self.tick = 0.0
        self.shaft = 0
        self.spent = 0
        self.sold = {o: 0 for o in ORES}
        self.src = sources() if sources else world_sources()
        self.log: list[str] = []
        self.fail = None
        self.trips = 0
        self.scans = 0.0

    def v(self, line):
        return UPGRADES[line][self.t[line]][0]

    def b(self, o):
        if self.belief_mode == "true" or o in self.known:
            return self.p[o]
        if self.belief_mode == "assay":
            lo, hi = ORES[o][2]
            a, z = assay_interval(self.p[o], lo, hi, SCANNER[self.t["scanner"]][4])
            return (a + z) / 2
        return PRIOR_P[o]                      # "prior" (never updates) and "learn" before the first sale

    def sell(self, cargo):
        g = 0
        for o, n in cargo.items():
            if self.belief_mode != "prior":
                self.known.add(o)
            g += sale(self.p[o], n, self.sold[o])
            self.sold[o] += n
        return g

    def ring(self, first_visit: bool) -> tuple[float, float]:
        """(expected hp lost, probability the trip is aborted to repair) when entering and working a guard ring"""
        q = ring_permille(self.x["gas_mult"], self.x["cave_mult"]) / 1000
        q *= SCANNER[self.t["scanner"]][2] / 1000 if self.scan else 1.0      # scanned: only false negatives are hit
        hit = 0.6 * self.x["gas_dmg"] + 0.4 * self.x["cave_dmg"]
        n = RING_TILES_TOUCHED if first_visit else 2
        k = max(1, ceil(0.6 * self.v("hull") / hit))                         # a prudent rig retreats after k hits
        p_abort = sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k, n + 1))
        return n * q * hit, p_abort

    def discovery(self, s: Source) -> tuple[float, float, float]:
        """(extra tiles dug, scan count, stub tiles) to find and enter an unopened vein"""
        if not s.vein or s.opened:
            return 0.0, 0.0, 0.0
        tier = self.t["scanner"]
        if self.fog and not self.scan:
            return DISC_BLIND[tier], 0.0, 0.0
        if self.fog and self.scan:
            sc, stub = DISC_SCAN[tier]
            return 0.0, sc + 1.0, stub          # locating scans + one ring scan
        return 0.0, (1.0 if self.scan else 0.0), 0.0       # full map: ring scan only

    def trip_cost(self, s: Source, cargo_mass: int, n_chunks: int):
        sp = self.v("drill")
        fuel = ticks = 0.0
        ex = min(s.y, self.shaft)
        fuel += path_len(ex)
        ticks += path_len(ex)
        for yy in range(self.shaft + 1, s.y + 1):
            if yy in KR:
                continue
            f, t = tile_cost(yy, sp, self.burn)
            fuel += f
            ticks += t
        for a, z in KEEL_BANDS:
            if self.shaft < z < s.y:
                f, t = tile_cost(a - 1, sp, self.burn)
                fuel += DETOUR * f
                ticks += DETOUR * t
        f, t = tile_cost(s.y, sp, self.burn)
        blind, scans, stub = self.discovery(s)
        if not s.opened:
            fuel += (s.lateral + blind + stub) * f
            ticks += (s.lateral + blind + stub) * t
        else:
            fuel += s.lateral
            ticks += s.lateral
        fuel += scans * SCAN_FUEL
        ticks += scans * SCAN_TICKS
        fuel += n_chunks * (1 + s.overhead) * f
        ticks += n_chunks * (1 + s.overhead) * t
        fuel += s.lateral
        ticks += s.lateral
        L = path_len(s.y)
        fuel += s.y * (1 + lift_fuel(cargo_mass)) + (L - s.y)
        ticks += s.y * (1 + lift_ticks(cargo_mass)) + (L - s.y)
        ticks += 8                                # sell 2 + refuel 2 + repair 2 + ~2 buys
        return fuel, ticks, scans

    def plan_fill(self, s: Source):
        cap = self.v("hold")
        m = 0
        cargo = {}
        for o in sorted(s.left, key=lambda o: -self.b(o) / MASS[o]):
            k = min(s.left[o], (cap - m) // MASS[o])
            if k > 0:
                cargo[o] = k
                m += k * MASS[o]
        return cargo, m

    def best_trip(self, horizon: float):
        best = None
        for s in self.src:
            if sum(s.left.values()) == 0:
                continue
            cargo, m = self.plan_fill(s)
            n = sum(cargo.values())
            if n == 0:
                continue
            fuel, ticks, scans = self.trip_cost(s, m, n)
            gross = sum(sale(self.b(o), c, self.sold[o]) for o, c in cargo.items())
            hp, p_abort = self.ring(not s.opened) if s.vein and s.y >= BAND_ROWS["shelf"][0] else (0.0, 0.0)
            fuel *= 1 + 0.5 * p_abort             # an aborted trip costs about half a trip more
            ticks *= 1 + 0.5 * p_abort
            cells = max(0, ceil((fuel - self.v("tank")) / FUEL_CELL_FU))      # fuel cells extend the range, at a price
            if cells > CONSUMABLES["fuel_cell"][1] or self.tick + ticks > horizon:
                continue
            cell_cr = cells * CONSUMABLES["fuel_cell"][0]
            if cell_cr > self.credits:
                continue
            net = gross - (fuel - cells * FUEL_CELL_FU) / REFUEL_FU_PER_CR - cell_cr - hp * REPAIR_CR_PER_HP
            rate = net / ticks
            if best is None or rate > best[0]:
                best = (rate, s, cargo, m, fuel, ticks, hp, scans, cells)
        return best

    def do_trip(self, b):
        _, s, cargo, m, fuel, ticks, hp, scans, cells = b
        for o, k in cargo.items():
            s.left[o] -= k
        s.opened = True
        self.tick += ticks
        self.shaft = max(self.shaft, s.y)
        g = self.sell(cargo)
        self.credits += (g - ceil((fuel - cells * FUEL_CELL_FU) / REFUEL_FU_PER_CR) - cells * CONSUMABLES["fuel_cell"][0]
                         - ceil(hp * REPAIR_CR_PER_HP))
        self.trips += 1
        self.scans += scans
        self.log.append(f"t={self.tick:5.0f} {s.name:14s} mass {m:3d}/{self.v('hold')} fuel {fuel:4.0f}/{self.v('tank')}"
                        f"{f' (+{cells} cells)' if cells else ''} gross {g:5.0f} credits {self.credits:6.0f}")

    def buy(self, line, tier):
        n = tier - self.t[line]
        c = sum(UPGRADES[line][k][1] for k in range(self.t[line] + 1, tier + 1))
        if n > 0 and c <= self.credits:
            self.credits -= c
            self.spent += c
            self.t[line] = tier
            self.tick += n                        # 1 tick per tier bought
            self.log.append(f"t={self.tick:5.0f}   buy {line}{tier} ({c})")
            return True
        return False

    def final_descent(self, deep_fill=True, shield=None, budget=HAUL_TICKS):
        """(fuel, ticks, heat hp, expected hazard hp, depot cargo) for the last leg from the surface"""
        sp = self.v("drill")
        sh = self.t["shield"] if shield is None else shield
        fuel = float(path_len(self.shaft))
        ticks = float(path_len(self.shaft))
        haz = 0.0
        hit = 0.6 * self.x["gas_dmg"] + 0.4 * self.x["cave_dmg"]
        fn = SCANNER[self.t["scanner"]][2] / 1000 if self.scan else 1.0
        fresh = 0
        for yy in range(self.shaft + 1, FLOOR):
            if yy in KR:
                continue
            f, t = tile_cost(yy, sp, self.burn)
            fuel += f
            ticks += t
            fresh += 1
            if band_of(yy) != "vent":
                haz += (gas_ppm(yy, self.x["gas_mult"]) + cave_ppm(yy, self.x["cave_mult"])) / 1e6 * hit * fn
        for a, z in KEEL_BANDS:
            if z > self.shaft:
                f, t = tile_cost(a - 1, sp, self.burn)
                fuel += DETOUR * f
                ticks += DETOUR * t
        if self.scan:                                     # one scan per scan-radius rows of fresh ground
            n = fresh / max(1, SCANNER[self.t["scanner"]][1])
            fuel += n * SCAN_FUEL
            ticks += n * SCAN_TICKS
        heat = 0.0
        if sh == 2:
            heat = 4 * dig_ticks(TERRAIN["vent"][1], sp) * self.x["heat_rate"]
        cargo = {}
        if deep_fill:        # pick deep scatter on the way: 3 extra tiles per chunk, stop when time runs short
            cap = self.v("hold")
            m = 0
            f, t = tile_cost(100, sp, self.burn)
            for o in sorted(DEEP_POOL, key=lambda o: -self.b(o) / MASS[o]):
                for _ in range(DEEP_POOL[o]):
                    if m + MASS[o] > cap or self.tick + ticks + 4 * t > budget - 5:
                        break
                    cargo[o] = cargo.get(o, 0) + 1
                    m += MASS[o]
                    fuel += 4 * f
                    ticks += 4 * t
        return fuel, ticks, heat, haz, cargo

    def depot_value(self, cargo):
        return sum(sale(self.p[o], n, 0) for o, n in cargo.items())       # depot counters start at 0


# The model's stand-in for a planner searches every prefix of a few upgrade orders (gate kit always last).
ORDERS = {
    "A": [("hold", 1), ("tank", 1), ("drill", 1), ("scanner", 1), ("tank", 2), ("hold", 2), ("scanner", 2), ("drill", 2), ("hull", 1)],
    "B": [("hold", 1), ("tank", 1), ("drill", 1), ("hold", 2), ("drill", 2), ("tank", 2), ("scanner", 1), ("hold", 3), ("hull", 1)],
    "C": [("tank", 1), ("hold", 1), ("hold", 2), ("drill", 1), ("scanner", 1), ("drill", 2), ("tank", 2), ("hull", 1), ("hold", 3)],
    "D": [("drill", 1), ("tank", 1), ("hold", 1), ("drill", 2), ("hold", 2), ("scanner", 1), ("drill", 3), ("tank", 2), ("hull", 1)],
}
PRIO_HAUL = ORDERS["A"]


def endgame_cost(S: Sim, fuel, heat, haz) -> tuple[int, int, int]:
    """consumables for the last leg: (fuel cells, repair kits, credits); limits are 3 of each"""
    cells = max(0, ceil((fuel - S.v("tank")) / FUEL_CELL_FU))
    kits = max(0, ceil((heat + haz + 30 - S.v("hull") + 1) / (KIT_HP - CONSUMABLES["repair_kit"][2] * S.x["heat_rate"])))
    return cells, kits, cells * CONSUMABLES["fuel_cell"][0] + kits * CONSUMABLES["repair_kit"][0]


def plan_endgame(S: Sim, deep_fill: bool, budget: int, commit: bool):
    """Buy the gate kit and the consumables for the last leg; fall back to hull/tank tiers when 3 items are not enough.
    Returns (ok, fuel, ticks, heat, haz, cargo, cells, kits) and sets S.fail on failure when commit is True."""
    snap = (S.credits, S.spent, dict(S.t), S.tick, list(S.log))
    fail = None
    g = sum(UPGRADES["shield"][k][1] for k in range(S.t["shield"] + 1, 3))
    if S.credits < g:
        fail = "no_shield"
    else:
        S.credits -= g
        S.spent += g
        S.t["shield"] = max(2, S.t["shield"])
    out = None
    if fail is None:
        for deep in ((True, False) if deep_fill else (False,)):
            for _ in range(4):
                fuel, ticks, heat, haz, cargo = S.final_descent(deep_fill=deep, budget=budget)
                cells, kits, cost = endgame_cost(S, fuel, heat, haz)
                if kits > 3 and S.t["hull"] < 4 and S.buy("hull", S.t["hull"] + 1):
                    continue
                if cells > 3 and S.t["tank"] < 4 and S.buy("tank", S.t["tank"] + 1):
                    continue
                break
            if cells > 3 or kits > 3:
                fail = "consumable_limit"
            elif S.credits < cost:
                fail = "credits"
            elif S.tick + ticks > budget:
                fail = "time"
            else:
                fail = None
                out = (fuel, ticks, heat, haz, cargo, cells, kits, cost)
                break
    if not commit or fail:
        S.credits, S.spent, S.t, S.tick, S.log = snap[0], snap[1], snap[2], snap[3], snap[4]
        if commit:
            S.fail = fail
        return (fail is None), out
    return True, out


def run(prices, burn, extra, priority, *, fog=True, scan=True, sprint=False, belief="true", sources=None,
        tick_budget=HAUL_TICKS, verbose=False):
    S = Sim(prices, burn, extra, fog=fog, scan=scan, belief=belief, sources=sources)
    while True:
        late = S.tick >= 0.45 * tick_budget       # from here on, keep the gate kit and its consumables in reserve
        for line, tier in priority:
            if S.t[line] >= tier:
                continue
            c = sum(UPGRADES[line][k][1] for k in range(S.t[line] + 1, tier + 1))
            if c + (GATE_KIT + 450 if late else 60) <= S.credits:
                S.buy(line, tier)
            else:
                break
        if sprint and plan_endgame(S, False, tick_budget, commit=False)[0]:
            break                                 # leave as soon as the last leg is affordable
        _, ticks_f, _, _, _ = S.final_descent(deep_fill=False, shield=2, budget=tick_budget)
        b = S.best_trip(horizon=tick_budget - ticks_f - 40)
        if b is None:
            break
        S.do_trip(b)
    ok, out = plan_endgame(S, not sprint, tick_budget, commit=True)
    haul = 0
    if ok:
        fuel, ticks, heat, haz, cargo, cells, kits, cost = out
        S.credits -= cost
        S.tick += ticks
        haul = S.credits + S.depot_value(cargo)
        S.log.append(f"t={S.tick:5.0f} FINAL leg fuel {fuel:.0f} (+{cells} cells) heat {heat:.0f} haz {haz:.0f} (+{kits} kits)"
                     f" depot cargo {cargo} -> HAUL {haul:.0f}; upgrades bought {S.spent}")
    else:
        S.log.append(f"t={S.tick:5.0f} FAILED: {S.fail} (credits {S.credits:.0f})")
    if verbose:
        print("\n".join("      " + l for l in S.log))
    return S, S.tick, haul


def best_run(prices, burn, extra, *, plan=None, **kw):
    """The model's stand-in for a planner: the best Haul over all prefixes of the upgrade orders (or one fixed plan)."""
    best = None
    cands = [plan] if plan is not None else [(o, k) for o in ORDERS for k in range(len(ORDERS[o]) + 1)]
    for o, k in cands:
        prio = [x for x in ORDERS[o][:k] if kw.get("scan", True) or x[0] != "scanner"]
        S, t, h = run(prices, burn, extra, prio, **kw)
        if best is None or h > best[2]:
            best = (S, t, h, (o, k))
    return best


FIXED_PLAN = ("A", 5)
SPRINT_PRIOS = [[("tank", 1)], [("tank", 1), ("hold", 1)], [("hold", 1), ("tank", 1)], [("tank", 1), ("drill", 1)],
                [("hold", 1), ("tank", 1), ("drill", 1)]]


def best_sprint(prices, burn, extra, **kw):
    best = None
    for prio in SPRINT_PRIOS:
        S, t, h = run(prices, burn, extra, prio, sprint=True, tick_budget=SPRINT_TICKS, **kw)
        if h > 0 and (best is None or t < best[1]):
            best = (S, t, h, prio)
    return best


def strategies() -> None:
    hr("3. (b) (c) TRIP-LEVEL STRATEGIES under prior-mean rules (abstract lower-bound model)")
    kw = dict(fog=True, scan=True)
    S, t, haul, k = best_run(PRIOR_P, PRIOR_B, PRIOR_X, **kw)
    print(f"  HAUL-oriented plan: best of {sum(len(v) + 1 for v in ORDERS.values())} upgrade plans is order {k[0]} prefix {k[1]}:"
          f" {[f'{l}{n}' for l, n in ORDERS[k[0]][:k[1]]]}, gate kit last:")
    print("\n".join("      " + l for l in S.log))
    calls = S.trips * 12 + 20
    print(f"    -> Haul {haul:.0f} at tick {t:.0f}; {S.trips} trips, about {S.scans:.0f} scans, about {calls} macro calls")
    S2, t2, h2, prio2 = best_sprint(PRIOR_P, PRIOR_B, PRIOR_X, **kw)
    print(f"  SPRINT-oriented plan (fastest of {len(SPRINT_PRIOS)} light upgrade orders: {[f'{l}{n}' for l, n in prio2]};"
          f" leaves as soon as the last leg is affordable):")
    print("\n".join("      " + l for l in S2.log))
    print(f"    -> arrives at tick {t2:.0f} with Haul {h2:.0f}; {S2.trips} trips, about {S2.trips * 12 + 20} macro calls")
    shallow = lambda: [s for s in world_sources() if s.y < BAND_ROWS["lode"][0]]
    print("  SHALLOW FARM variants (rows <= 45 only):")
    banked_noup = _farm_no_gate(shallow)
    print(f"    no upgrades at all, never buys a shield: banks {banked_noup:.0f} cr on the surface, heat-locked -> Haul 0")
    res = {}
    for label, prio in (("gate kit only", []), ("tank1 + gate kit", [("tank", 1)]), ("tank1 + hold1 + gate kit", [("tank", 1), ("hold", 1)])):
        S3, t3, h3 = run(PRIOR_P, PRIOR_B, PRIOR_X, prio, sources=shallow, **kw)
        res[label] = h3
        print(f"    shallow farm, {label:24s}: Haul {h3:.0f} ({'fails: ' + S3.fail if S3.fail else f'tick {t3:.0f}'})")
    print("  MINIMAL-KIT play with every source allowed:")
    mk = {}
    for label, prio in (("gate kit only", []), ("tank1 + gate kit", [("tank", 1)])):
        S4, t4, h4 = run(PRIOR_P, PRIOR_B, PRIOR_X, prio, **kw)
        mk[label] = h4
        print(f"    {label:24s}: Haul {h4:.0f} ({'fails: ' + S4.fail if S4.fail else f'tick {t4:.0f}'})")
    sprint_of_haul = min(1.15, t2 / t) ** 2
    print(f"  cross-scores: Sprint score of the Haul plan = min(1.15, {t2:.0f}/{t:.0f})^2 = {sprint_of_haul:.3f};"
          f" Haul of the Sprint plan = {h2:.0f} = {h2 / haul:.3f} of the Haul plan")
    global FIXED_PLAN
    FIXED_PLAN = k
    RESULTS.update(haul_plan=haul, haul_tick=t, haul_trips=S.trips, haul_calls=calls, haul_spent=S.spent, haul_n_upgrades=k[1],
                   sprint_tick=t2, sprint_haul=h2, sprint_calls=S2.trips * 12 + 20, sprint_of_haul=sprint_of_haul,
                   haul_of_sprint=h2 / haul, shallow_best=max(res.values()), minimal_kit=max(mk.values()),
                   shallow_banked_noup=banked_noup)
    lock_row = min(y for y, L in HEAT_LEVEL.items() if L >= 2)      # first row a shield-0 rig cannot enter
    check("(b) no-upgrade shallow farm scores 0", lock_row < FLOOR and UPGRADES["shield"][0][0] == 0,
          f"no shield => heat lock at row {lock_row} < floor {FLOOR} => never arrives => Haul 0")
    check("(b) shallow farm with any minimal kit stays below 0.25 of the Haul plan", max(res.values()) <= 0.25 * haul,
          f"best shallow variant {max(res.values()):.0f} vs Haul plan {haul:.0f} ({max(res.values()) / haul:.2f})")
    check("(b) minimal-kit play (any depth) stays below 0.65 of the Haul plan", max(mk.values()) <= 0.65 * haul,
          f"{max(mk.values()):.0f} vs {haul:.0f} ({max(mk.values()) / haul:.2f})")
    check("(c) Haul plan scores low on Sprint", sprint_of_haul <= 0.40, f"{sprint_of_haul:.3f} <= 0.40")
    check("(c) Sprint plan scores low on Haul", h2 / haul <= 0.35, f"{h2 / haul:.3f} <= 0.35")
    check("(c) the two plans arrive at very different times", t >= 1.6 * t2, f"{t:.0f} vs {t2:.0f}")
    check("Haul plan fits the tick budget and uses most of it", 0.85 * HAUL_TICKS <= t <= HAUL_TICKS, f"tick {t:.0f} of {HAUL_TICKS}")
    check("Haul call cap has >= 2x headroom over an efficient macro player", HAUL_CALLS >= 2 * calls, f"{HAUL_CALLS} vs about {calls}")
    check("Sprint budget has headroom", t2 <= 0.75 * SPRINT_TICKS and SPRINT_CALLS >= 1.5 * (S2.trips * 12 + 20),
          f"tick {t2:.0f} of {SPRINT_TICKS}; calls about {S2.trips * 12 + 20} of {SPRINT_CALLS}")


def _farm_no_gate(sources) -> float:
    """credits banked by farming shallow sources with no purchases at all until the budget ends"""
    S = Sim(PRIOR_P, PRIOR_B, PRIOR_X, sources=sources)
    while True:
        b = S.best_trip(horizon=HAUL_TICKS)
        if b is None:
            break
        S.do_trip(b)
    return S.credits


# --------------------------------------------------------------------------------------------
# 4. (d) fog: exploration and scanning
# --------------------------------------------------------------------------------------------
def fog_discovery(rng) -> None:
    hr("4a. (d) FOG: cost of finding veins, and exposure in guard rings (inputs to the strategy model)")
    rows = BAND_ROWS["lode"][1] - BAND_ROWS["lode"][0] + 1
    trials = 20000
    f1, t1 = tile_cost(57 + 1, UPGRADES["drill"][1][0], PRIOR_B)
    for tier in range(5):
        rp, rs = SCANNER[tier][0], SCANNER[tier][1]
        # blind: lateral exploratory tunnels at row spacing 2*r_p + 4, both sides, until the vein is in passive view
        spacing = 2 * rp + 4
        n_tunnels = ceil(rows / spacing)
        off = rng.integers(7, 15, trials)
        same_side = rng.random(trials) < .5
        tunnel_hit = rng.integers(0, n_tunnels, trials)
        reach = np.maximum(0, off - 2 - rp)
        blind = (tunnel_hit * 2 * 15 + np.where(same_side, reach, 15 + reach)).mean()
        # scanning: scans from the shaft every r_s rows, then a stub toward the vein if it lies beyond the scan radius
        scans = ceil(rows / max(1, rs)) / 6          # shaft scans are shared by the 6 lode veins
        stub = np.maximum(0, off - 2 - rs)
        scans += 1.0 + (stub > 0).mean()             # one locating scan at the vein row (+1 more from the stub end)
        DISC_BLIND[tier] = float(blind)
        DISC_SCAN[tier] = (float(scans), float(stub.mean()))
        print(f"  scanner R{tier} (r_p {rp}, r_s {rs:2d}): blind search digs {blind:5.1f} extra tiles per lode vein"
              f" ({blind * t1:4.0f} ticks, {blind * f1:4.0f} fu at D1) | scanning: {scans:3.1f} scans"
              f" ({scans * SCAN_TICKS:3.0f} ticks, {scans * SCAN_FUEL:3.0f} fu) + {stub.mean():3.1f} stub tiles")
    RESULTS.update(blind_tiles_r0=DISC_BLIND[0], blind_tiles_r1=DISC_BLIND[1], blind_ticks_r1=DISC_BLIND[1] * t1,
                   scan_count_r1=DISC_SCAN[1][0], scan_ticks_r1=DISC_SCAN[1][0] * SCAN_TICKS + DISC_SCAN[1][1] * t1)
    # hazard rings
    p = ring_permille(100, 100) / 1000
    print(f"  guard ring density at multipliers 100/100: {p:.2f}; at 40/40: {ring_permille(40, 40) / 1000:.2f};"
          f" at 200/200: {ring_permille(200, 200) / 1000:.2f} (cap)")
    for tier in (None, 0, 1, 2, 3, 4):
        fn = 1.0 if tier is None else SCANNER[tier][2] / 1000
        hits = RING_TILES_TOUCHED * p * fn
        print(f"    per-vein expected ring hits, {'no scan' if tier is None else f'scan R{tier}'}: {hits:4.2f}"
              f" -> {hits * MEAN_HIT_HP:5.1f} hp ({hits * MEAN_HIT_HP * REPAIR_CR_PER_HP:4.0f} cr repair)")
        RESULTS[f"ring_hits_{'none' if tier is None else tier}"] = hits
    for hull in (100, 160, 240):
        k = ceil(hull / GAS_DMG[1])
        for mult, label in ((100, "100/100"), (200, "200/200")):
            pr = ring_permille(mult, mult) / 1000
            pk = sum(comb(6, j) * pr ** j * (1 - pr) ** (6 - j) for j in range(k, 7))
            print(f"    hull {hull}: P(>= {k} hits among 6 unscanned ring tiles) = {pk:.3f} at multipliers {label}"
                  f" (lethal when the seed rolls max gas damage {GAS_DMG[1]})")
            RESULTS[f"ring_lethal_h{hull}_m{mult}"] = pk


def fog_value() -> None:
    print("  Haul of the Haul-oriented plan (best upgrade plan) under four information conditions (prior-mean rules):")
    out = {}
    for label, fog, scan in (("fog, scanning", True, True), ("fog, no scanning", True, False),
                             ("full map, scanning", False, True), ("full map, no scanning", False, False)):
        S, t, h, k = best_run(PRIOR_P, PRIOR_B, PRIOR_X, fog=fog, scan=scan)
        out[label] = h
        print(f"    {label:22s}: Haul {h:5.0f} at tick {t:4.0f} ({S.trips} trips, plan {k[0]}{k[1]}{', FAILED ' + S.fail if S.fail else ''})")
    fs, fn, us, un = out["fog, scanning"], out["fog, no scanning"], out["full map, scanning"], out["full map, no scanning"]
    print(f"    scanning decisions in fog:       no-scan / scan = {fn / fs:.2f}  (drop {1 - fn / fs:.0%})")
    print(f"    blind discovery alone (fog only): fog no-scan / full no-scan = {fn / un:.2f}  (drop {1 - fn / un:.0%})")
    print(f"    hazard scans alone (both variants): full no-scan / full scan = {un / us:.2f}  (drop {1 - un / us:.0%})")
    print(f"    cost of exploring by scanning:    fog scan / full scan = {fs / us:.2f}")
    RESULTS.update(fog_scan=fs, fog_noscan=fn, full_scan=us, full_noscan=un, fog_noscan_ratio=fn / fs,
                   blind_only_ratio=fn / un, hazscan_only_ratio=un / us, fog_vs_full_scan=fs / us)
    check("(d) in fog, playing without scans loses >= 15% of Haul", fn <= 0.85 * fs, f"{fn:.0f} vs {fs:.0f} ({fn / fs:.2f})")
    check("(d) blind vein discovery alone (fog-only effect) loses >= 10%", fn <= 0.90 * un, f"{fn:.0f} vs {un:.0f} ({fn / un:.2f})")
    check("(d) hazard scans matter in the full-map variant too (>= 3%)", un <= 0.97 * us, f"{un:.0f} vs {us:.0f} ({un / us:.2f})")
    check("(d) fog with scanning stays below full map with scanning", fs < us, f"{fs:.0f} < {us:.0f}")


# --------------------------------------------------------------------------------------------
# 5. hidden rules: which decision each one moves, and by how much
# --------------------------------------------------------------------------------------------
def price_flips(rng) -> None:
    hr("5. HIDDEN RULES: decision impact")
    N = 200_000
    P = {o: rng.integers(lo, hi + 1, N) for o, (_, _, (lo, hi)) in ORES.items()}
    vk = {o: P[o] / MASS[o] for o in ORES}
    print("  5.1 prices: rank flips against the prior-mean ranking (200k draws)")
    for a, b in (("tessaline", "aurelith"), ("quorzel", "nyxshard"), ("aurelith", "quorzel"), ("tessaline", "quorzel")):
        fk = np.mean((vk[a] > vk[b]) != (PRIOR_P[a] / MASS[a] > PRIOR_P[b] / MASS[b]))
        ft = np.mean((P[a] > P[b]) != (PRIOR_P[a] > PRIOR_P[b]))
        print(f"      {a:9s} vs {b:9s}: value/kg rank flips on {fk:.3f} of seeds; value/chunk rank flips on {ft:.3f}")
        RESULTS[f"flip_kg_{a[0]}{b[0]}"] = fk
        RESULTS[f"flip_tile_{a[0]}{b[0]}"] = ft
    mid = ["tessaline", "aurelith", "quorzel", "nyxshard"]
    best_prior = max(mid, key=lambda o: PRIOR_P[o] / MASS[o])
    best_true = np.array(mid)[np.argmax(np.stack([vk[o] for o in mid]), axis=0)]
    RESULTS["best_kg_differs"] = float(np.mean(best_true != best_prior))
    print(f"      best value/kg lode ore at prior means = {best_prior}; the true best differs on"
          f" {RESULTS['best_kg_differs']:.3f} of seeds")


def vein_portfolio(rng) -> None:
    """Choose which lode veins to harvest in a fixed window (exact subset enumeration) under different price beliefs."""
    HOLD, SPEED = UPGRADES["hold"][2][0], UPGRADES["drill"][2][0]
    mix = VEINS[2][4]
    types, probs = list(mix), np.array(list(mix.values()))
    dig = 0.2 * dig_ticks(25, SPEED) + 0.55 * dig_ticks(40, SPEED) + 0.25 * dig_ticks(60, SPEED)

    def vein_ticks(y, lateral, n, ore):
        per_trip = HOLD // MASS[ore]
        trips = ceil(n / per_trip)
        t, left = 0.0, n
        for k in range(trips):
            c = min(per_trip, left)
            left -= c
            m = c * MASS[ore]
            t += (y + 18) + lateral * (dig if k == 0 else 1) + c * 1.3 * dig + lateral + y * (1 + lift_ticks(m)) + 18 + 8 + 12 * (k == 0)
        return t

    def value(veins, S, price):
        pooled = {}
        for i in S:
            pooled[veins[i]["ore"]] = pooled.get(veins[i]["ore"], 0) + veins[i]["n"]
        return sum(sale(price[o], n) for o, n in pooled.items())

    def best_subset(veins, price, window):
        best, arg = -1, ()
        for r in range(len(veins) + 1):
            for S in combinations(range(len(veins)), r):
                if sum(veins[i]["ticks"] for i in S) > window:
                    continue
                v = value(veins, S, price)
                if v > best:
                    best, arg = v, S
        return arg

    N, WINDOW = 2000, 1100
    names = ["prior means", "assay R1 (2 buckets)", "assay R2 (4 buckets)", "assay R3 (8 buckets)"]
    reg = {k: [] for k in names}
    changed = {k: 0 for k in names}
    for _ in range(N):
        true = {o: int(rng.integers(lo, hi + 1)) for o, (_, _, (lo, hi)) in ORES.items()}
        veins = []
        for _k in range(6):
            ore = types[rng.choice(len(types), p=probs)]
            n = int(round(int(rng.integers(12, 25)) * 0.8))
            y = int(rng.integers(47, 69))
            lat = int(rng.integers(7, 15))
            veins.append(dict(ore=ore, n=n, y=y, ticks=vein_ticks(y, lat, n, ore)))
        A = best_subset(veins, true, WINDOW)
        vA = value(veins, A, true)
        if vA <= 0:
            continue
        assay = lambda b: {o: sum(assay_interval(true[o], *ORES[o][2], b)) / 2 for o in ORES}
        choices = {
            "prior means": best_subset(veins, PRIOR_P, WINDOW),
            "assay R1 (2 buckets)": best_subset(veins, assay(2), WINDOW),
            "assay R2 (4 buckets)": best_subset(veins, assay(4), WINDOW),
            "assay R3 (8 buckets)": best_subset(veins, assay(8), WINDOW),
        }
        for k, S in choices.items():
            reg[k].append(1 - value(veins, S, true) / vA)
            changed[k] += set(S) != set(A)
    print(f"  5.2 prices: which lode veins to harvest in a {WINDOW}-tick window (6 veins, exact enumeration, {N} seeds)")
    for k in names:
        r = np.array(reg[k])
        print(f"      {k:22s}: subset differs on {changed[k] / len(r):.2f} of seeds; regret mean {r.mean():.3f}"
              f" p90 {np.percentile(r, 90):.3f}; P(regret > 10%) {np.mean(r > .10):.2f}")
        key = k.split(" (")[0].replace(" ", "_")
        RESULTS[f"pf_regret_{key}"] = float(r.mean())
        RESULTS[f"pf_p90_{key}"] = float(np.percentile(r, 90))
        RESULTS[f"pf_changed_{key}"] = changed[k] / len(r)
    check("prices move the vein-selection decision (prior-mean regret >= 4%)", RESULTS["pf_regret_prior_means"] >= 0.04,
          f"mean regret {RESULTS['pf_regret_prior_means']:.3f}")
    check("paid assays recover most of that regret (R2 <= half of prior)", RESULTS["pf_regret_assay_R2"] <= 0.5 * RESULTS["pf_regret_prior_means"],
          f"R2 {RESULTS['pf_regret_assay_R2']:.3f} vs prior {RESULTS['pf_regret_prior_means']:.3f}")


def rule_draws(rng) -> None:
    res, fails, rp, rl, ra, pref, fixed = [], [], [], [], [], [], []
    n = 300
    for _ in range(n):
        P, B, X = draw_rules(rng)
        Sx, _, h_true, k = best_run(P, B, X)
        res.append(h_true)
        fails.append(Sx.fail)
        pref.append(k)
        fixed.append(run(P, B, X, ORDERS[FIXED_PLAN[0]][:FIXED_PLAN[1]])[2])
        if h_true > 0:                  # same upgrade prefix, different price beliefs for trip selection and hold fill
            rp.append(run(P, B, X, ORDERS[k[0]][:k[1]], belief="prior")[2] / h_true)
            rl.append(run(P, B, X, ORDERS[k[0]][:k[1]], belief="learn")[2] / h_true)
            ra.append(run(P, B, X, ORDERS[k[0]][:k[1]], belief="assay")[2] / h_true)
    res = np.array(res)
    print(f"  5.3 whole-episode plan (best upgrade plan, true-rule beliefs) over {n} hidden-rule draws on the same expected map:")
    print(f"      Haul mean {res.mean():.0f}, sd {res.std():.0f}, p10 {np.percentile(res, 10):.0f}, p90 {np.percentile(res, 90):.0f},"
          f" min {res.min():.0f}; arrival rate {np.mean(res > 0):.3f}; failures: {dict(Counter(f for f in fails if f))}")
    print(f"      number of upgrades in the best plan varies with the rules: {dict(sorted(Counter(k for _, k in pref).items()))};"
          f" best order: {dict(sorted(Counter(o for o, _ in pref).items()))}")
    for label, r in (("prices believed = prior means, never updated", rp), ("prices learned at first sale", rl),
                     ("prices from scan assays, then first sale", ra)):
        r = np.array(r)
        print(f"      {label:44s}: Haul / true-belief Haul mean {r.mean():.3f}, p10 {np.percentile(r, 10):.3f},"
              f" share of seeds losing > 10%: {np.mean(r < .9):.2f}")
    fixed = np.array(fixed)
    print(f"      one fixed upgrade plan for every seed (the prior-mean optimum {FIXED_PLAN[0]}{FIXED_PLAN[1]}): sum of Haul / sum of best-plan Haul"
          f" = {fixed.sum() / res.sum():.3f}; arrival rate {np.mean(fixed > 0):.3f}")
    RESULTS.update(fixed_prefix_ratio=float(fixed.sum() / res.sum()), fixed_prefix_arrive=float(np.mean(fixed > 0)))
    RESULTS.update(draw_mean=float(res.mean()), draw_sd=float(res.std()), draw_p10=float(np.percentile(res, 10)),
                   draw_p90=float(np.percentile(res, 90)), draw_min=float(res.min()), draw_arrive=float(np.mean(res > 0)),
                   greedy_prior=float(np.mean(rp)), greedy_learn=float(np.mean(rl)), greedy_assay=float(np.mean(ra)),
                   greedy_prior_lose10=float(np.mean(np.array(rp) < .9)), prefix_modes=len(set(pref)))
    check("the abstract plan arrives on >= 97% of hidden-rule draws", np.mean(res > 0) >= 0.97, f"arrival rate {np.mean(res > 0):.3f}")
    check("the best upgrade plan depends on the hidden rules (>= 5 distinct plans are optimal somewhere)", len(set(pref)) >= 5,
          f"{len(set(pref))} distinct plans")


def gate_insurance(rng) -> None:
    """The last leg is an irreversible commitment under unknown vent/core burn, heat rate and deep hazards."""
    print("  5.4 the gate: consumables for the final leg under each belief (the Haul-plan rig: tank T1 450 fu, drill D1, hull T0 100 hp, shield S2)")
    tank, sp, hull = UPGRADES["tank"][1][0], UPGRADES["drill"][1][0], UPGRADES["hull"][0][0]
    open_leg = path_len(69)                      # re-used shaft to the bottom of the lode zone
    fresh_core = (118 - 82 + 1 - 2) + DETOUR     # non-keel core rows + detour to the keel gap
    vent_ticks = 4 * dig_ticks(TERRAIN["vent"][1], sp)

    def need(bv, bc, bs, br, rate, haz_hp):
        fuel = open_leg + 12 * bv + fresh_core * (0.6 * bc + 0.4 * bs) + 2 * br
        cells = max(0, ceil((fuel - tank) / FUEL_CELL_FU))
        dmg = vent_ticks * rate + haz_hp
        kits = 0
        while not _kits_ok(hull, dmg, rate, kits) and kits < 9:
            kits += 1
        return fuel, cells, kits

    def _kits_ok(hull_cap, dmg, rate, kits):
        return hull_cap + kits * (KIT_HP - CONSUMABLES["repair_kit"][2] * rate) - dmg - 20 > 0   # 20 hp margin

    lo = lambda r: r[0]
    hi = lambda r: r[1]
    mid = lambda r: (r[0] + r[1]) / 2
    V, C, S_, R = TERRAIN["vent"][2], TERRAIN["core"][2], TERRAIN["slab"][2], TERRAIN["rock"][2]
    f_lo, f_mid, f_hi = need(lo(V), lo(C), lo(S_), lo(R), 0, 0)[0], need(mid(V), mid(C), mid(S_), mid(R), 0, 0)[0], need(hi(V), hi(C), hi(S_), hi(R), 0, 0)[0]
    print(f"      final-leg fuel from the surface: min {f_lo:.0f} / prior-mean {f_mid:.0f} / max {f_hi:.0f} fu vs tank {tank} fu")
    RESULTS.update(gate_fuel_min=f_lo, gate_fuel_mean=f_mid, gate_fuel_max=f_hi)
    N = 20000
    cost = {k: [] for k in ("clairvoyant", "max-roll insurance", "prior-mean beliefs", "recon dip + assay R2")}
    dead = {k: 0 for k in cost}
    cell_cr, kit_cr = CONSUMABLES["fuel_cell"][0], CONSUMABLES["repair_kit"][0]
    need_cells, need_kits = Counter(), Counter()
    for _ in range(N):
        bv, bc = (int(rng.integers(lo(r), hi(r) + 1)) for r in (V, C))
        bs, br = int(rng.integers(lo(S_), hi(S_) + 1)), int(rng.integers(lo(R), hi(R) + 1))   # slab/rock burn already learned above the gate
        rate = int(rng.integers(HEAT_RATE[0], HEAT_RATE[1] + 1))
        gm, cm = (int(rng.integers(HAZ_MULT_PCT[0], HAZ_MULT_PCT[1] + 1)) for _ in range(2))
        gd, cd = int(rng.integers(GAS_DMG[0], GAS_DMG[1] + 1)), int(rng.integers(CAVE_DMG[0], CAVE_DMG[1] + 1))
        # realised deep hazard hits on the fresh core column, scanned at R1 (FN 30%)
        fn = SCANNER[1][2] / 1000
        lam_g = sum(gas_ppm(y, gm) for y in range(82, 119)) / 1e6 * (fresh_core / 37) * fn
        lam_c = sum(cave_ppm(y, cm) for y in range(82, 119)) / 1e6 * (fresh_core / 37) * fn
        haz = rng.poisson(lam_g) * gd + rng.poisson(lam_c) * cd
        _, c_true, k_true = need(bv, bc, bs, br, rate, haz)
        need_cells[min(c_true, 4)] += 1
        need_kits[min(k_true, 4)] += 1
        exp_haz = (lam_g * gd + lam_c * cd)
        plans = {
            "clairvoyant": (c_true, k_true),
            # worst case for every unknown; hazards budgeted at two max-damage hits
            "max-roll insurance": need(hi(V), hi(C), bs, br, HEAT_RATE[1], 2 * GAS_DMG[1])[1:],
            "prior-mean beliefs": need(mid(V), mid(C), bs, br, mid(HEAT_RATE), mid(GAS_DMG) * 0.6)[1:],
            # reconnaissance with S2 bought one trip early: dig rows 70-77 unharmed (vent burn learned exactly), dig into
            # row 78 once (heat_rate learned), scan there with R2 (core-rock assay: a 4-bucket interval). Plan for the
            # interval's upper end and one extra hit. The vent rows are reused by the last leg; the detour from the lode
            # zone, the scan and the heat damage are costed at 120 cr.
            "recon dip + assay R2": need(bv, assay_interval(bc, *C, 4)[1], bs, br, rate, exp_haz + gd)[1:],
        }
        for k, (c, kk) in plans.items():
            c, kk = min(c, 3), min(kk, 3)
            cost[k].append(c * cell_cr + kk * kit_cr + (RECON_COST_CR if k.startswith("recon") else 0))
            if c < min(c_true, 3) or kk < min(k_true, 3) or c_true > 3 or k_true > 3:
                dead[k] += 1
    print(f"      clairvoyant needs: fuel cells {dict(sorted(need_cells.items()))}, repair kits {dict(sorted(need_kits.items()))} (of {N} draws)")
    base = RESULTS.get("haul_plan", 1.0)
    for k in cost:
        c = np.array(cost[k])
        print(f"      {k:22s}: mean spend {c.mean():5.0f} cr ({c.mean() / base:5.1%} of the Haul plan), run lost on {dead[k] / N:6.3f} of seeds")
        key = {"clairvoyant": "clairvoyant", "max-roll insurance": "max", "prior-mean beliefs": "prior", "recon dip + assay R2": "recon"}[k]
        RESULTS[f"gate_spend_{key}"] = float(c.mean())
        RESULTS[f"gate_dead_{key}"] = dead[k] / N
    RESULTS["gate_unsurvivable"] = dead["clairvoyant"] / N
    check("the gate decision has stakes: prior-mean insurance loses the run on >= 10% of seeds",
          RESULTS["gate_dead_prior"] >= 0.10, f"{RESULTS['gate_dead_prior']:.3f}")
    check("max-roll insurance costs materially more than clairvoyant purchases (>= 150 cr)",
          RESULTS["gate_spend_max"] - RESULTS["gate_spend_clairvoyant"] >= 150,
          f"{RESULTS['gate_spend_max']:.0f} vs {RESULTS['gate_spend_clairvoyant']:.0f}")
    check("paid reconnaissance beats max-roll insurance on spend and prior-mean on survival",
          RESULTS["gate_spend_recon"] < RESULTS["gate_spend_max"] and RESULTS["gate_dead_recon"] < 0.5 * RESULTS["gate_dead_prior"],
          f"recon spend {RESULTS['gate_spend_recon']:.0f}, lost {RESULTS['gate_dead_recon']:.3f}")
    check("this rig configuration can always be made safe (clairvoyant never exceeds item limits)",
          RESULTS["gate_unsurvivable"] <= 0.01, f"{RESULTS['gate_unsurvivable']:.4f}")


def hazard_multipliers() -> None:
    print("  5.5 hazard multipliers (hidden 40..200%): expected hits on a fresh full-depth column, and what a fixed hull faces")
    for mult in (40, 100, 200):
        lam = sum((gas_ppm(y, mult) + cave_ppm(y, mult)) for y in range(1, FLOOR) if band_of(y) != "vent" and y not in KR) / 1e6
        p3 = 1 - sum(exp(-lam) * lam ** k / factorial(k) for k in range(3))
        lam_s = lam * SCANNER[1][2] / 1000
        p3s = 1 - sum(exp(-lam_s) * lam_s ** k / factorial(k) for k in range(3))
        print(f"      multiplier {mult:3d}%: {lam:4.2f} expected hits unscanned (P(>=3 hits) {p3:.3f});"
              f" scanned at R1 {lam_s:4.2f} (P(>=3) {p3s:.3f})")
        RESULTS[f"col_hits_{mult}"] = lam
        RESULTS[f"col_p3_{mult}"] = p3
    check("hazard multiplier range changes risk by >= 4x", RESULTS["col_hits_200"] >= 4 * RESULTS["col_hits_40"],
          f"{RESULTS['col_hits_200']:.2f} vs {RESULTS['col_hits_40']:.2f}")


# --------------------------------------------------------------------------------------------
# 6. kill-test power and cost
# --------------------------------------------------------------------------------------------
def power_and_cost() -> None:
    hr("6. KILL-TEST POWER AND COST")
    for n, sd in ((96, .15), (96, .20), (192, .15), (192, .20)):
        hw = 1.96 * sd / np.sqrt(n)
        print(f"  clause 1, n = {n:3d} held-out seeds, per-seed SD {sd:.2f}: 95% CI half-width {hw:.3f}")
        RESULTS[f"ci_{n}_{int(sd * 100)}"] = hw
    for n, sd in ((8, .20), (8, .30), (16, .20), (16, .30)):
        mde = (1.645 + 0.842) * sd / np.sqrt(n)
        print(f"  clause 2, n = {n:2d} seeds, SD of paired differences {sd:.2f}: minimum detectable effect {mde:.3f}"
              f" (one-sided alpha .05, power .8)")
        RESULTS[f"mde_{n}_{int(sd * 100)}"] = mde
    for models, fog, full, calls in ((2, 8, 4, 220), (2, 8, 4, 400), (2, 16, 4, 220)):
        eps = models * (fog + full)
        tot = eps * calls * (1 + 1 / 20)
        print(f"  LLM step play: {models} models x ({fog} fog + {full} full) seeds = {eps} episodes x {calls} calls (+1 probe per 20)"
              f" = {tot:,.0f} CLI calls; {tot * 30 / 3600:,.0f} h serial at 30 s/call, {tot * 30 / 3600 / 8:,.1f} h at 8-way parallel")
        RESULTS[f"llm_calls_{fog}_{calls}"] = tot
    seeds, cpu_min, polish_min = 96, 10, 5
    total = (seeds * (2 * cpu_min + polish_min) + 16 * 2 * cpu_min) / 60
    print(f"  planners: {seeds} held-out seeds x (2 planners x {cpu_min} CPU-min + {polish_min} CPU-min polish pass) for Haul"
          f" + 16 seeds x 2 x {cpu_min} for Sprint = {total:.0f} CPU-h; 4x convergence rerun on 24 seeds = {24 * 2 * 4 * cpu_min / 60:.0f} CPU-h")
    RESULTS["planner_cpu_h"] = total
    RESULTS["planner_conv_cpu_h"] = 24 * 2 * 4 * cpu_min / 60


def main() -> int:
    rng = np.random.default_rng(20261117)
    world_value()
    pure_dive()
    fog_discovery(rng)          # fills the discovery tables used by the strategy model
    strategies()
    hr("4b. (d) FOG VALUE: the same plan under four information conditions")
    fog_value()
    price_flips(rng)
    vein_portfolio(rng)
    rule_draws(rng)
    gate_insurance(rng)
    hazard_multipliers()
    power_and_cost()
    hr("SUMMARY OF ASSERTED CLAIMS")
    bad = 0
    for name, ok, detail in CHECKS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        bad += not ok
    hr("KEY RESULTS (machine-readable; check_spec_numbers.py reads this block)")
    for k in sorted(RESULTS):
        v = RESULTS[k]
        print(f"  RESULT {k} = {v:.4f}" if isinstance(v, float) else f"  RESULT {k} = {v}")
    print(f"\n{len(CHECKS) - bad} of {len(CHECKS)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
