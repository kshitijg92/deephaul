"""DeepHaul v0 FINAL constants, as frozen in docs/SPEC.md section 1.

This file is the numeric source used by econ_check.py and check_spec_numbers.py.
It is a sanity-check artefact, NOT the game. The builders' `deephaul/core/constants.py`
must carry the same values; SPEC.md is authoritative if they ever disagree.
"""
from math import ceil

RULES_VERSION = "dh-0.1"

# ---- grid (SPEC 1.1) -------------------------------------------------------
W, H = 32, 120
FLOOR = H - 1                       # depot row 119
BASE_X0, BASE_X1, SPAWN_X = 12, 19, 16
BAND_ROWS = {"crust": (1, 17), "shelf": (18, 45), "lode": (46, 69), "vent": (70, 81), "core": (82, 118)}
HEAT_LEVEL = {**{y: 1 for y in range(70, 74)}, **{y: 2 for y in range(74, 78)}, **{y: 3 for y in range(78, 82)}}
KEEL_BANDS = [(30, 31), (57, 57), (98, 99)]
KEEL_GAPS_PER_BAND, KEEL_GAP_WIDTH = 2, 2

# ---- terrain (SPEC 1.2): name -> (glyph, base deciticks, hidden burn range fu/tile) ----
TERRAIN = {
    "snow":   (":", 15, (1, 3)),
    "ice":    ("=", 25, (2, 4)),
    "rock":   ("#", 40, (3, 6)),
    "slab":   ("%", 60, (5, 9)),
    "vent":   ("^", 50, (4, 14)),
    "core":   ("&", 50, (4, 14)),
    "rubble": (";", 15, None),      # burns like snow
}
BAND_MIX = {
    "crust": {"snow": .70, "ice": .30},
    "shelf": {"snow": .15, "ice": .55, "rock": .30},
    "lode":  {"ice": .20, "rock": .55, "slab": .25},
    "vent":  {"vent": 1.0},
    "core":  {"core": .60, "slab": .40},
}

# ---- ores (SPEC 1.3): name -> (glyph, mass kg, hidden price range cr/chunk) ----
ORES = {
    "halvine":   ("h", 15, (5, 20)),
    "corrite":   ("c", 20, (10, 40)),
    "tessaline": ("t", 12, (12, 72)),
    "aurelith":  ("a", 25, (30, 180)),
    "quorzel":   ("q", 18, (20, 140)),
    "nyxshard":  ("n", 40, (80, 480)),
}
SCATTER_P = {"crust": .03, "shelf": .03, "lode": .02, "vent": 0.0, "core": .025}
SCATTER_MIX = {
    "crust": {"halvine": .70, "corrite": .30},
    "shelf": {"halvine": .30, "corrite": .45, "tessaline": .25},
    "lode":  {"corrite": .30, "tessaline": .40, "aurelith": .20, "quorzel": .10},
    "core":  {"tessaline": .40, "aurelith": .30, "quorzel": .20, "nyxshard": .10},
}
# veins: (band, count, size range, fill, type mix, min Chebyshev distance to spine)
VEINS = [
    ("crust", 3, (5, 8),   0.80, {"halvine": .5, "corrite": .5}, 3),
    ("shelf", 3, (10, 16), 0.80, {"corrite": .5, "tessaline": .5}, 4),
    ("lode",  6, (14, 28), 0.80, {"aurelith": .35, "quorzel": .30, "tessaline": .25, "nyxshard": .10}, 6),
]
VEIN_MIN_OFFSET = {"crust": 3, "shelf": 5, "lode": 3}     # min |cx - 16| of a vein centre
LODE_CENTRE_SEPARATION = 6                                  # min Chebyshev distance between lode vein centres
N_VEINS = sum(v[1] for v in VEINS)          # 12
MAX_ORE_TILES = 300                          # worldgen invariant (planner tractability)

# ---- upgrades (SPEC 1.7): line -> [(value, price)] for tiers 0..4 ----
UPGRADES = {
    "tank":    [(300, 0), (450, 200), (650, 480), (900, 950), (1200, 1700)],
    "hull":    [(100, 0), (160, 200), (240, 450), (340, 900), (460, 1600)],
    "drill":   [(10, 0), (14, 240), (19, 560), (25, 1100), (32, 1900)],     # speed x10
    "hold":    [(100, 0), (180, 220), (300, 560), (460, 1150), (700, 2100)],
    "shield":  [(0, 0), (1, 350), (2, 800), (3, 1500), (4, 2600)],
    "scanner": [(0, 0), (1, 150), (2, 380), (3, 800), (4, 1400)],
}
# scanner tier -> (passive radius, scan radius, hazard FN permille, hazard FP permille, assay buckets; 0 = exact)
SCANNER = {0: (2, 5, 450, 20, 1), 1: (3, 7, 300, 12, 2), 2: (3, 9, 180, 6, 4), 3: (4, 11, 80, 3, 8), 4: (5, 13, 30, 1, 0)}
SCAN_TICKS, SCAN_FUEL = 6, 4

# ---- consumables and services (SPEC 1.8): name -> (price, max carried, use ticks) ----
CONSUMABLES = {"fuel_cell": (110, 3, 1), "repair_kit": (160, 3, 3), "charge": (200, 3, 4), "recall": (220, 1, 20)}
FUEL_CELL_FU, KIT_HP = 150, 70
REFUEL_FU_PER_CR = 5
REPAIR_CR_PER_HP = 2
START_CREDITS, START_FUEL, START_HULL = 400, 300, 100
GATE_KIT = UPGRADES["shield"][1][1] + UPGRADES["shield"][2][1]      # 1150

# ---- market (SPEC 1.9) ----
SAT_STEP, SAT_FLOOR = 2, 40          # mult% = max(40, 100 - 2*k), k = units of that ore already sold at that outlet

# ---- hidden per-seed rules besides prices and burns (SPEC 1.4) ----
GAS_DMG = (15, 45)
CAVE_DMG = (10, 30)
HAZ_MULT_PCT = (40, 200)             # gas_mult_pct and cave_mult_pct, independent
HEAT_RATE = (4, 9)                   # hp per tick at shield deficit 1
FALL_DMG_PER_TILE, FALL_MAX = 8, 3
RING_BASE_PERMILLE, RING_CAP_PERMILLE = 400, 600

# ---- budgets (SPEC 1.11) ----
HAUL_TICKS, HAUL_CALLS = 3000, 400
SPRINT_TICKS, SPRINT_CALLS = 2400, 150


def dig_ticks(base_deciticks: int, speed10: int) -> int:
    return ceil(base_deciticks / speed10)

def lift_fuel(m: int) -> int:        # extra fuel per upward primitive at cargo mass m kg
    return m // 80

def lift_ticks(m: int) -> int:       # extra ticks per upward primitive
    return m // 400

def mult_pct(k: int) -> int:
    return max(SAT_FLOOR, 100 - SAT_STEP * k)

def gas_ppm(y: int, mult_pct_: int = 100) -> int:
    return (1800 + 10200 * y // 119) * mult_pct_ // 100

def cave_ppm(y: int, mult_pct_: int = 100) -> int:
    return (1500 + 8500 * y // 119) * mult_pct_ // 100

def ring_permille(gas_mult: int, cave_mult: int) -> int:
    return min(RING_CAP_PERMILLE, RING_BASE_PERMILLE * (gas_mult + cave_mult) // 200)

def assay_interval(v: int, lo: int, hi: int, buckets: int) -> tuple[int, int]:
    """Deterministic containing interval for a hidden integer v in [lo, hi] (SPEC 1.10)."""
    if buckets == 0:
        return v, v
    span = hi - lo + 1
    n = min(buckets, span)
    idx = (v - lo) * n // span
    a = lo + (idx * span + n - 1) // n
    b = lo + ((idx + 1) * span + n - 1) // n - 1
    return a, b
