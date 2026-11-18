from .types import RulesProfile, BITS, ITEMS, LINES, ORE_GLYPHS, TERRAIN_GLYPHS

ACTION_OPCODES = {'move_to': 0, 'return_to_base': 1, 'moves': 2, 'scan': 3, 'sell': 4, 'buy': 5, 'use': 6, 'jettison': 7, 'end_run': 8, 'switch_bit': 9}

ARMOUR_PCT = (100, 90, 80, 70, 60)

ASSAY_BUCKETS = (1, 2, 4, 8, 1000000)

BAND_MIX = (((2, 700), (3, 300)), ((2, 150), (3, 550), (4, 300)), ((3, 200), (4, 550), (5, 250)), ((6, 1000),), ((7, 600), (5, 400)))

BITS = ('stock', 'comb', 'punch', 'auger')

BIT_FUEL_PCT = ((100, 100, 100, 100, 100, 100), (100, 75, 125, 150, 150, 150), (125, 125, 135, 135, 140, 140), (50, 50, 50, 50, 50, 50))

BIT_NAMES = ('Stock cutter', 'Frazil comb', 'Seam punch', 'Metered auger')

BIT_TICKS = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6), (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))

BURN_RANGE = ((1, 3), (2, 4), (3, 6), (5, 9), (4, 14), (4, 14))

BUY_TICKS = 1

CALL_CAP_MAX = 65535

CAVE_DMG_RANGE = (10, 30)

CAVE_PPM_BASE = 1500

CAVE_PPM_DEPTH = 8500

CELL_FU = 150

CHARGE_RADIUS = 1

DEFAULT_VIEW_RADIUS = 5

DIRECTION_OFFSETS = {'U': (0, -1), 'D': (0, 1), 'L': (-1, 0), 'R': (1, 0)}

EVENTS_PUBLIC_MAX = 40

FALL_DMG = 8

FALL_MAX = 3

FN_PERMILLE = (450, 300, 180, 80, 30)

FP_PERMILLE = (20, 12, 6, 3, 1)

GAS_DMG_RANGE = (15, 45)

GAS_PPM_BASE = 1800

GAS_PPM_DEPTH = 10200

HAZARD_MIN_ROW = 4

HEAT_RATE_RANGE = (4, 9)

INVALID_STREAK_MAX = 10

ITEMS = ('fuel_cell', 'repair_kit', 'charge', 'recall')

JETTISON_TICKS = 1

KEEL_GAP_COUNT = 2

KEEL_GAP_LEFT = (1, 2, 3, 4, 5, 6, 7, 8, 9, 22, 23, 24, 25, 26, 27, 28, 29)

KEEL_GAP_MIN_SEP = 8

KEEL_GAP_WIDTH = 2

KIT_HP = 70

LINES = ('tank', 'hull', 'hold', 'shield', 'scanner')

LODE_CENTRE_SEP = 6

LODE_MIN_TYPES = 3

LODE_TYPE_ATTEMPTS = 20

MARKET_FLOOR = 40

MARKET_STEP = 2

MOVES_MAX = 64

MULT_RANGE = (40, 200)

NOTES_MAX = 2000

OPEN_MOVE_FUEL = 1

OPEN_MOVE_TICKS = 1

ORE_GLYPHS = 'hctaqn'

ORE_MASS = (15, 20, 12, 25, 18, 40)

ORE_NAMES = ('Halvine', 'Corrite', 'Tessaline', 'Aurelith', 'Quorzel', 'Nyxshard')

PASSIVE_R = (2, 3, 3, 4, 5)

POCKET_ATTEMPTS = 20

POCKET_CENTRE_X = (1, 30)

POCKET_COUNT = (3, 5, 4, 0, 6)

POCKET_EXCLUSIONS = (2, 1, 1, 116, (15, 17), 6)

POCKET_FIRST_ROW = 3

POCKET_HALF_H = (1, 3)

POCKET_HALF_W = (1, 4)

POCKET_LAST_ROW = 115

POCKET_SPAWN_COLS = (15, 17)

POCKET_SPAWN_LAST_ROW = 6

PRICE_RANGE = ((5, 20), (10, 40), (12, 72), (30, 180), (20, 140), (80, 480))

REFUEL_FU_PER_CREDIT = 5

REPAIR_CREDITS_PER_HP = 2

RING_BASE = 400

RING_DIST = (1, 2)

RING_GAS_PERMILLE = 600

RING_MAX = 600

RUBBLE_MAX = 2

RULES_VERSION = 'dh-0.2.1'

SCAN_FUEL = 4

SCAN_R = (5, 7, 9, 11, 13)

SCAN_TICKS = 6

SCATTER_FIRST_ROW = 3

SCATTER_MIX = (((1, 700), (2, 300)), ((1, 300), (2, 450), (3, 250)), ((2, 300), (3, 400), (4, 200), (5, 100)), (), ((3, 400), (4, 300), (5, 200), (6, 100)))

SCATTER_PERMILLE = (30, 30, 20, 0, 25)

SELL_TICKS = 2

SERVICE_TICKS = 2

SHELF_RING_DIVISOR = 2

SPINE_DIRECTIONS = ('D', 'L', 'R')

SPINE_POP_KEY = ('cost', 'steps', 'y', 'x')

SPINE_RELAX_KEY = ('cost', 'steps')

SWITCH_TICKS = 3

TERRAIN_GLYPHS = '~.:=#%^&;X$_'

TERRAIN_NAMES = ('unknown', 'open', 'snowpack', 'blue ice', 'silicate rock', 'slab', 'vent glass', 'core rock', 'rubble', 'keel rock', 'base zone', 'depot')

UP_FUEL_KG = 80

UP_TICKS_KG = 400

USE_TICKS = (1, 3, 4, 20)

VEIN_CENTRE_ATTEMPTS = 50

VEIN_FILL_PERMILLE = 800

VEIN_SPEC = (('crust', (3, 16), 3, (5, 8), ((1, 500), (2, 500)), 3, 3), ('shelf', (18, 45), 3, (10, 16), ((2, 500), (3, 500)), 4, 5), ('lode', (46, 69), 6, (14, 28), ((4, 350), (5, 300), (3, 250), (6, 100)), 6, 3))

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

_PROFILE_0 = RulesProfile(name='default', width=32, height=120, spawn=(16, 0), base_x=(12, 19), depot_row=119, bands=(('crust', 1, 17), ('shelf', 18, 45), ('lode', 46, 69), ('vent', 70, 81), ('core', 82, 118)), band_terrains=((2, 3), (2, 3, 4), (3, 4, 5), (6,), (5, 7)), keel_rows=((30, 31), (57,), (98, 99)), heat_bands=((70, 73, 1), (74, 77, 2), (78, 81, 3)), tier_value=((300, 390, 540, 780, 1100), (100, 130, 170, 225, 300), (100, 140, 230, 360, 560), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4)), tier_price=((0, 160, 200, 280, 580), (0, 120, 160, 220, 340), (0, 600, 240, 330, 650), (0, 350, 800, 180, 220), (0, 260, 160, 180, 280)), bit_price=(0, 165, 390, 210), item_price=(110, 160, 200, 220), item_max=(3, 3, 3, 1), start_fuel=300, start_hull=100, start_credits=400, budgets=((3000, 400), (2400, 150)))

_PROFILE_1 = RulesProfile(name='tiny-stub', width=5, height=6, spawn=(2, 0), base_x=(2, 2), depot_row=5, bands=(('shelf', 1, 4),), band_terrains=((2, 3, 4),), keel_rows=(), heat_bands=(), tier_value=((300, 390, 540, 780, 1100), (100, 130, 170, 225, 300), (100, 140, 230, 360, 560), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4)), tier_price=((0, 160, 200, 280, 580), (0, 120, 160, 220, 340), (0, 600, 240, 330, 650), (0, 350, 800, 180, 220), (0, 260, 160, 180, 280)), bit_price=(0, 165, 390, 210), item_price=(110, 160, 200, 220), item_max=(3, 3, 3, 1), start_fuel=300, start_hull=100, start_credits=400, budgets=((3000, 400), (2400, 150)))

def profile(name: str) -> RulesProfile:
    if name == 'default':
        return _PROFILE_0
    if name == 'tiny-stub':
        return _PROFILE_1
    raise ValueError(f'unknown rules profile {name!r}')
