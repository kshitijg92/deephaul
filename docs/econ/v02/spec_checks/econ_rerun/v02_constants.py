"""D7 economy candidate. Unchanged constants come from the local, frozen v0 copy.

Prices are incremental per tier, with no resale. Expected-map coefficients live
in the model, not here: they are not proposed engine rules.
"""
from v0_constants import *  # noqa: F403

RULES_VERSION = "dh-0.2"
TERRAINS = ("snow", "ice", "rock", "slab", "vent", "core")
# Replaces the entire speed ladder. Rubble uses the snow entry.
# name: (purchase price, ticks in TERRAINS order, fuel percentages).
BITS = {
    "stock": (0, (2, 3, 4, 6, 5, 5), (100, 100, 100, 100, 100, 100)),
    "frazil": (165, (1, 1, 5, 7, 6, 6), (100, 75, 125, 150, 150, 150)),
    "seam": (390, (3, 4, 2, 3, 2, 2), (125, 125, 135, 135, 140, 140)),
    "metered": (210, (3, 4, 5, 6, 6, 6), (50, 50, 50, 50, 50, 50)),
}
BIT_NAMES = dict(stock="Stock cutter", frazil="Frazil comb", seam="Seam punch", metered="Metered auger")
BIT_SWITCH_TICKS = 3  # Base only, for an already-owned inactive bit; no credit cost.
BIT_BUY_TICKS = 1     # First purchase equips; cannot buy duplicates.
ARMOUR_PCT = (100, 90, 80, 70, 60)  # D7; apply to each damage event, including heat ticks.
UPGRADES = {
    # More modest early tank, cheaper upper steps: range competes with fuel efficiency.
    "tank": [(300, 0), (390, 160), (540, 200), (780, 280), (1100, 580)],
    # Cap purchases still add no current hp; armour competes with scans and repair.
    "hull": [(100, 0), (130, 120), (170, 160), (225, 220), (300, 340)],
    # Smaller opening increment and shorter upper ladder, with heavy-ascent tradeoffs.
    "hold": [(100, 0), (140, 600), (230, 240), (360, 330), (560, 650)],
    # Keep sequential S1/S2 access cost; make heat immunity and gas protection options.
    "shield": [(0, 0), (1, 350), (2, 800), (3, 180), (4, 220)],
    # R1 less automatic; upper information investments can amortise in rich runs.
    "scanner": [(0, 0), (1, 260), (2, 160), (3, 180), (4, 280)],
}
GATE_KIT = sum(UPGRADES["shield"][k][1] for k in (1, 2))
# Consumables, services, starts, scanner effects and both budgets are unchanged.
# No refund/salvage for tiers, bits or unused consumables, at either outlet.
RESALE_PCT = 0


def bit_ticks(bit, terrain):
    return BITS[bit][1][TERRAINS.index("snow" if terrain == "rubble" else terrain)]


def bit_fuel(bit, terrain, hidden_burn):
    pct = BITS[bit][2][TERRAINS.index("snow" if terrain == "rubble" else terrain)]
    return ceil(hidden_burn * pct / 100)


def damage(raw, hull_tier, *, gas=False, shield_tier=0):
    """Shield4 gas halving first, then armour; ceiling at each stage."""
    if gas and shield_tier == 4:
        raw = ceil(raw / 2)
    return ceil(raw * ARMOUR_PCT[hull_tier] / 100)
