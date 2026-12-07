from dataclasses import replace

from .types import BITS, ITEMS, LINES, ORE_GLYPHS, TERRAIN_GLYPHS, RulesProfile

RULES_VERSION = "dh-0.2.1"
# dh-0.3: named rejection reasons, a goal sentence, and at most
# one recall use per game. dh-0.3-loop (coordinator, same day): dh-0.3's harness with the recall
# rule of dh-0.2.1 (no cap), for the loop-legal arm. dh-0.2.1 stays the default and is frozen as v0.
RULES_VERSIONS = ("dh-0.2.1", "dh-0.3", "dh-0.3-loop")
RECALL_USES_MAX = {"dh-0.3": 1}
BIT_TICKS = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6),
             (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))
BIT_FUEL_PCT = ((100, 100, 100, 100, 100, 100), (100, 75, 125, 150, 150, 150),
                (125, 125, 135, 135, 140, 140), (50, 50, 50, 50, 50, 50))
ARMOUR_PCT = (100, 90, 80, 70, 60)
FALL_DMG = 8
FALL_MAX = 3
RUBBLE_MAX = 2
ORE_MASS = (65, 20, 12, 25, 18, 40)
PRICE_RANGE = ((350, 1850), (10, 40), (12, 72), (30, 180), (20, 140), (80, 480))
BURN_RANGE = ((1, 3), (2, 4), (3, 6), (5, 9), (4, 14), (4, 14))
GAS_DMG_RANGE = (15, 45)
CAVE_DMG_RANGE = (10, 30)
MULT_RANGE = (40, 200)
HEAT_RATE_RANGE = (4, 9)
SCAN_TICKS = 3
SCAN_FUEL = 4
PASSIVE_R = (2, 3, 3, 4, 5)
SCAN_R = (7, 9, 11, 13, 15)
FN_PERMILLE = (50, 30, 20, 10, 5)
FP_PERMILLE = (20, 12, 6, 3, 1)
ASSAY_BUCKETS = (1, 2, 4, 8, 10**6)
CELL_FU = 150
KIT_HP = 70
USE_TICKS = (1, 3, 4, 20)
SELL_TICKS = 2
SERVICE_TICKS = 2
SWITCH_TICKS = 3
BUY_TICKS = 1
JETTISON_TICKS = 1
OPEN_MOVE_TICKS = 1
OPEN_MOVE_FUEL = 1
REFUEL_FU_PER_CREDIT = 5
REPAIR_CREDITS_PER_HP = 2
UP_FUEL_KG = 80
UP_TICKS_KG = 400
MARKET_FLOOR = 40
MARKET_STEP = 2
INVALID_STREAK_MAX = 10
MOVES_MAX = 64
EVENTS_PUBLIC_MAX = 40
CALL_CAP_MAX = 65535
NOTES_MAX = 2000
DEFAULT_VIEW_RADIUS = 5
CHARGE_RADIUS = 1
DIRECTION_OFFSETS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
ACTION_OPCODES = {name: index for index, name in enumerate((
    "move_to", "return_to_base", "moves", "scan", "sell", "buy", "use", "jettison",
    "end_run", "switch_bit"))}
TERRAIN_NAMES = ("unknown", "open", "snowpack", "blue ice", "silicate rock", "slab",
                 "vent glass", "core rock", "rubble", "keel rock", "base zone", "depot")
ORE_NAMES = ("Halvine", "Corrite", "Tessaline", "Aurelith", "Quorzel", "Nyxshard")
BIT_NAMES = ("Stock cutter", "Frazil comb", "Seam punch", "Metered auger")
# Rows of (terrain code, weight).
BAND_MIX = (((2,700),(3,300)), ((2,150),(3,550),(4,300)),
            ((3,200),(4,550),(5,250)), ((6,1000),), ((7,600),(5,400)))
KEEL_GAP_LEFT = (1,2,3,4,5,6,7,8,9,22,23,24,25,26,27,28,29)
KEEL_GAP_MIN_SEP = 8
KEEL_GAP_WIDTH = 2
POCKET_COUNT = (3,5,4,0,6)
POCKET_CENTRE_X = (1,30)
POCKET_HALF_W = (1,4)
POCKET_HALF_H = (1,3)
# (last excluded top row, keel-row margin, gap-row margin,
#  first excluded bottom row, (protected x lo, hi), last protected spawn row)
POCKET_EXCLUSIONS = (2,1,1,116,(15,17),6)
POCKET_ATTEMPTS = 20
# (band name, inclusive rows, count, inclusive size, ordered (ore id,weight),
#  minimum tile-to-spine distance, minimum centre-to-spawn-column offset)
VEIN_SPEC = (
    ("crust",(3,16),3,(5,8),((3,500),(2,500)),3,3),
    ("shelf",(18,45),3,(10,16),((2,500),(3,500)),4,5),
    ("lode",(46,69),6,(14,28),((4,350),(5,300),(3,250),(6,100)),6,3),
    ("upper core",(84,95),1,(10,18),((1,700),(6,300)),4,0),
    ("lower core",(102,115),1,(14,22),((1,1000),),5,0))
# Vent province (dh-0.3 R2c): drawn per seed on its own stream. The lode is lean, the core
# prospects are absent and two seams sit inside the level-3 heat rows.
PROVINCE_VENT_PERMILLE = 220
VEIN_SPEC_VENT = VEIN_SPEC[:2] + (
    ("lode",(46,69),6,(4,7),((4,350),(5,300),(3,250),(6,100)),6,3),
    ("vent seam",(78,81),1,(3,5),((1,1000),),3,0))
LODE_ORE_MIN, ORE_COUNT_RANGE = 60, (150, 340)
LODE_ORE_MIN_VENT, ORE_COUNT_RANGE_VENT = 12, (80, 340)
VEIN_FILL_PERMILLE = 800
VEIN_CENTRE_ATTEMPTS = 50
LODE_CENTRE_SEP = 6
LODE_MIN_TYPES = 3
LODE_TYPE_ATTEMPTS = 20
SCATTER_PERMILLE = (30,30,20,0,25)
SCATTER_PERMILLE_VENT = (30,30,20,0,0)
SCATTER_MIX = (((3,700),(2,300)), ((3,300),(2,450),(3,250)),
               ((2,300),(3,400),(4,200),(5,100)), (),
               ((3,400),(4,300),(5,200),(6,100)))
HAZARD_MIN_ROW = 4
RING_DIST = (1,2)
RING_GAS_PERMILLE = 600
SPINE_DIRECTIONS = ("D","L","R")
SPINE_POP_KEY = ("cost","steps","y","x")
SPINE_RELAX_KEY = ("cost","steps")

KEEL_GAP_COUNT = 2
POCKET_FIRST_ROW, POCKET_LAST_ROW = 3, 115
POCKET_SPAWN_COLS, POCKET_SPAWN_LAST_ROW = (15, 17), 6
SCATTER_FIRST_ROW = 3
GAS_PPM_BASE, GAS_PPM_DEPTH = 1800, 10200
CAVE_PPM_BASE, CAVE_PPM_DEPTH = 1500, 8500
RING_BASE, RING_MAX, SHELF_RING_DIVISOR = 500, 600, 2

DEFAULT = RulesProfile(
    "default", 32, 120, (16, 0), (12, 19), 119,
    (("crust", 1, 17), ("shelf", 18, 45), ("lode", 46, 69), ("vent", 70, 81), ("core", 82, 118)),
    ((2, 3), (2, 3, 4), (3, 4, 5), (6,), (5, 7)),
    ((30, 31), (57,), (98, 99)), ((70, 73, 1), (74, 77, 2), (78, 81, 3)),
    ((300, 390, 540, 780, 1100), (100, 130, 170, 225, 300), (100, 140, 420, 550, 680),
     (0, 1, 2, 3, 4), (0, 1, 2, 3, 4)),
    ((0, 160, 200, 280, 580), (0, 120, 160, 220, 340), (0, 360, 240, 330, 650),
     (0, 350, 700, 180, 220), (0, 260, 160, 180, 280)),
    (0, 165, 390, 210), (110, 160, 200, 220), (3, 3, 3, 1), 300, 100, 400,
    ((3000, 400), (2400, 150)),
)

MICRO_NAMES = (
    "straight", "surface", "two-columns", "dig-one", "single-pickup", "two-pickups",
    "sell-rounding", "lift-80", "partial-sale", "depot-cargo", "base-switch", "upgrade",
    "shield-two", "gas-odd", "cave-stop", "fuel-upper",
)
FEATURE_NAMES = (
    "late-upgrades", "lift-400", "saturation", "retained-cargo", "charge-gap", "elective-recall",
    "owned-bits", "armour", "hot-kit", "hot-recall", "tight-fuel", "gas-interrupt",
    "cave-fall", "ore-subsets", "scanner-assay", "return-from-core",
)
CHECKPOINT_NAMES = (
    "spent-fuel", "damaged-hull", "excavated", "cargo-aboard",
    "consumed-gas", "mid-episode-cash", "switched-bit", "hot-checkpoint",
)
SPARE_NAMES = tuple(f"spare-{i}" for i in range(1, 9))
TINY_NAMES = MICRO_NAMES + FEATURE_NAMES + CHECKPOINT_NAMES


def _tiny_profile(name: str, index: int) -> RulesProfile:
    micro = index < len(MICRO_NAMES)
    height = 5 if name == "charge-gap" else 6 if micro else 10
    width = 3 if micro or name == "charge-gap" else 4
    heat = name in {"shield-two", "hot-kit", "hot-recall", "hot-checkpoint", "return-from-core"}
    ticks = 48 if micro else 96
    budget = (5, 1) if name == "straight" else (ticks, 24)
    return RulesProfile(
        f"tiny-{name}", width, height, (1, 0), (1, 1), height - 1,
        (("shelf", 1, height - 2),) if not heat else
        (("shelf", 1, 1), ("vent", 2, 4), *([("core", 5, height - 2)] if height > 6 else [])),
        ((2, 3, 4),) if not heat else (((2, 3, 4), (6,), (5, 7)) if height > 6 else ((2, 3, 4), (6,))),
        (), ((2, 2, 1), (3, 3, 2), (4, 4, 3)) if heat else (),
        ((30, 45), (32, 48, 65, 80, 100), (100, 140, 230, 360, 560), (0, 1, 2), (0, 1)),
        ((0, 9), (0, 8, 9, 10, 11), (0, 10, 12, 14, 16), (0, 8, 10), (0, 8)),
        (0, 7, 11, 6), (5, 6, 8, 8), (1, 1, int(name == "charge-gap"), 1),
        30, 32, 24, (budget, budget),
    )


_A4_LIMITS = (2, 1, 1, 3, 1)
DEFAULT_A4 = replace(
    DEFAULT, name="default-a4",
    tier_price=tuple(row[:n] for row, n in zip(DEFAULT.tier_price, _A4_LIMITS)),
    tier_value=tuple(row[:n] for row, n in zip(DEFAULT.tier_value, _A4_LIMITS)),
    bit_price=(0, -1, -1, -1),
)
PROFILES: dict[str, RulesProfile] = {"default": DEFAULT, "default-a4": DEFAULT_A4, **{
    f"tiny-{name}": _tiny_profile(name, index)
    for index, name in enumerate(TINY_NAMES + SPARE_NAMES)
}}
for _name, _width, _height, _spawn in (
    ("stub", 5, 6, (2, 0)), ("route-merge", 5, 6, (1, 0)), ("long-macro", 3, 67, (1, 0)),
    ("receipt-example", 10, 45, (7, 0)),
):
    PROFILES[f"tiny-{_name}"] = RulesProfile(
        f"tiny-{_name}", _width, _height, _spawn, (_spawn[0], _spawn[0]), _height - 1,
        (("shelf", 1, _height - 2),), ((2, 3, 4),), (), (),
        DEFAULT.tier_value, DEFAULT.tier_price, DEFAULT.bit_price, DEFAULT.item_price, DEFAULT.item_max,
        DEFAULT.start_fuel, DEFAULT.start_hull, DEFAULT.start_credits, DEFAULT.budgets,
    )


def profile(name: str) -> RulesProfile:
    if not isinstance(name, str):
        raise ValueError("profile name must be a string")
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown rules profile {name!r}") from None


def burn_slot(terrain_code: int) -> int:
    if terrain_code == 8:
        return 0
    if not 2 <= terrain_code <= 7:
        raise ValueError(f"not diggable: terrain {terrain_code}")
    return terrain_code - 2


def dig_ticks(terrain_code: int, bit: int) -> int:
    return BIT_TICKS[bit][burn_slot(terrain_code)]


def dig_fuel(burn: int, terrain_code: int, bit: int) -> int:
    return (burn * BIT_FUEL_PCT[bit][burn_slot(terrain_code)] + 99) // 100


def lift_fuel(mass: int) -> int:
    return mass // UP_FUEL_KG


def lift_ticks(mass: int) -> int:
    return mass // UP_TICKS_KG


def heat_level(y: int, prof: RulesProfile) -> int:
    return next((level for lo, hi, level in prof.heat_bands if lo <= y <= hi), 0)


def ore_sealed(y: int, shield_tier: int, prof: RulesProfile) -> bool:
    """Ore in a heat row is fused in. It is cut free only at a shield tier of at least the row's level."""
    return heat_level(y, prof) > shield_tier


def armour(raw: int, hull_tier: int) -> int:
    return (raw * ARMOUR_PCT[hull_tier] + 99) // 100


def gas_after_shield(raw: int, shield_tier: int) -> int:
    return (raw + 1) // 2 if shield_tier == 4 else raw


def gas_ppm(y: int, gas_mult_pct: int, height: int) -> int:
    return (GAS_PPM_BASE + GAS_PPM_DEPTH * y // (height - 1)) * gas_mult_pct // 100


def cave_ppm(y: int, cave_mult_pct: int, height: int) -> int:
    return (CAVE_PPM_BASE + CAVE_PPM_DEPTH * y // (height - 1)) * cave_mult_pct // 100


def ring_permille(gas_mult_pct: int, cave_mult_pct: int) -> int:
    return min(RING_MAX, RING_BASE * (gas_mult_pct + cave_mult_pct) // 200)


def assay_interval(value: int, lo: int, hi: int, buckets: int) -> tuple[int, int]:
    if buckets == ASSAY_BUCKETS[-1]:
        return value, value
    span = hi - lo + 1
    n = min(buckets, span)
    idx = (value - lo) * n // span
    return (lo + (idx * span + n - 1) // n, lo + ((idx + 1) * span + n - 1) // n - 1)


def cargo_mass(cargo: tuple[int, ...]) -> int:
    return sum(count * mass for count, mass in zip(cargo, ORE_MASS))


def unit_price(price: int, sold: int) -> int:
    return price * max(MARKET_FLOOR, 100 - MARKET_STEP * sold) // 100


def mandatory_shield_tier(prof: RulesProfile) -> int:
    return max(0, max((level for _, _, level in prof.heat_bands), default=0) - 1)


def recall_cap(rules_version: str) -> int | None:
    """Recall uses allowed per game under a rules version; None means unlimited (dh-0.2.1)."""
    return RECALL_USES_MAX.get(rules_version)
