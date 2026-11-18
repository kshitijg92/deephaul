"""Spec v0.2 spot-checks for SPEC 1.2, 1.5, 1.6, 3.2 (derived tables; no constant is changed).

Uses docs/econ/v02/v02_constants.py as the numeric source.
Run:  .venv/bin/python -B gate_and_bits.py
"""
import sys, pathlib, itertools
from math import ceil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from v02_constants import (BITS, TERRAINS, ARMOUR_PCT, UPGRADES, TERRAIN, HEAT_RATE, GATE_KIT, BAND_MIX, BAND_ROWS,
                           KEEL_BANDS, bit_ticks, bit_fuel, damage, lift_fuel, lift_ticks, START_FUEL, START_HULL,
                           CONSUMABLES, FUEL_CELL_FU, KIT_HP)

print("== dig ticks / dig fuel range per bit and terrain (fuel at min..max hidden burn)")
for b in BITS:
    row = []
    for t in TERRAINS:
        lo, hi = TERRAIN[t][2]
        row.append(f"{t}:{bit_ticks(b,t)}t {bit_fuel(b,t,lo)}-{bit_fuel(b,t,hi)}fu")
    print(f"  {b:8s}", "  ".join(row))

print("== S2 crossing, rows 78-81 (4 fresh vent tiles dug downward): ticks and heat damage min..max by hull tier")
for b in BITS:
    ticks = 4 * bit_ticks(b, "vent")
    cells = []
    for h in range(5):
        lo = ticks * damage(HEAT_RATE[0], h); hi = ticks * damage(HEAT_RATE[1], h)
        cells.append(f"H{h}:{lo}-{hi}")
    print(f"  {b:8s} ticks {ticks:2d}  ", "  ".join(cells))
print("  per-tick heat after armour, heat_rate 4..9:",
      {h: [damage(r, h) for r in range(HEAT_RATE[0], HEAT_RATE[1] + 1)] for h in range(5)})

def min_kits(bit, hull_tier, rate, hull0=None, hull_cap=None):
    """Fewest repair kits for a rig at shield S2 to dig rows 78..81 downward (heat BEFORE effect, SPEC 1.5)."""
    cap = UPGRADES["hull"][hull_tier][0] if hull_cap is None else hull_cap
    hp0 = cap if hull0 is None else hull0
    per = damage(rate, hull_tier); t = bit_ticks(bit, "vent")
    best = None
    # state: rows done (0..4), hp, kits used; a kit may be used after any hot row (while standing in it)
    frontier = {(0, hp0): 0}
    for row in range(4):
        nxt = {}
        for (r, hp), k in frontier.items():
            hp2 = hp - per * t
            if hp2 <= 0:
                continue
            # zero or more kits while standing in this hot row
            kk, h = k, hp2
            while True:
                key = (row + 1, h)
                if key not in nxt or nxt[key] > kk:
                    nxt[key] = kk
                if kk - k >= 3 or h >= cap:
                    break
                h_after_heat = h - per * 3
                if h_after_heat <= 0:
                    break
                h = min(cap, h_after_heat + KIT_HP); kk += 1
        frontier = nxt
    vals = [k for (_, hp), k in frontier.items()]
    return min(vals) if vals else None

print("== minimum kits to cross rows 78-81 at S2 from a FULL hull (None = impossible with <= 3 kits per row)")
for b in BITS:
    print(f"  {b:8s}", {f"H{h}": [min_kits(b, h, r) for r in (4, 6, 9)] for h in range(5)}, "(heat_rate 4, 6, 9)")
# residual hp for the stock/H0/rate-9 schedule quoted in SPEC 1.6
hp = 100
sched = []
for row in (78, 79, 80, 81):
    hp -= 9 * 5; sched.append((row, "dig", hp))
    if row in (78, 79):
        hp -= 9 * 3; assert hp > 0; hp = min(100, hp + 70); sched.append((row, "kit", hp))
print("  stock, H0, heat_rate 9 schedule:", sched)

print("== S0 heat sample at row 70 and S1 sample at row 74 (one dig, stock cutter) by hull tier: min..max hp")
for b in ("stock", "seam"):
    t = bit_ticks(b, "vent")
    print(f"  {b}: one vent dig = {t} ticks ->", {f"H{h}": (t*damage(4,h), t*damage(9,h)) for h in range(3)})
print("  hot ascent through 4 OPEN rows (1 tick each, m<400 kg):", {f"H{h}": (4*damage(4,h), 4*damage(9,h)) for h in range(3)})

print("== (a) pure dive: straight column rows 1..73, stock cutter, keel rows skipped (fuel) and S0 heat rows 70-73")
def col(kind):
    tot = 0.0
    keel = {y for a, z in KEEL_BANDS for y in range(a, z + 1)}
    for band in ("crust", "shelf", "lode", "vent"):
        a, z = BAND_ROWS[band]
        for y in range(a, min(z, 73) + 1):
            if y in keel:
                continue
            for ter, p in BAND_MIX[band].items():
                lo, hi = TERRAIN[ter][2]
                tot += p * {"min": lo, "mean": (lo + hi) / 2, "max": hi}[kind]
    return tot
print("  fuel to row 73 at min/mean/max burns:", [round(col(k)) for k in ("min", "mean", "max")], "vs tank", START_FUEL)
print("  S0 heat rows 70-73 with stock cutter:", 4*5*4, "to", 4*5*9, "hp vs hull", START_HULL, "; gate kit", GATE_KIT, "cr vs start 400 cr")

print("== lift examples, 60-row open ascent (fuel, ticks) at new hold caps")
for m in (0, 100, 140, 230, 360, 560):
    print(f"  {m:3d} kg: {60*(1+lift_fuel(m))} fu, {60*(1+lift_ticks(m))} ticks")

print("== elective recall break-even, 60-row open return: walk fuel/ticks vs recall 220 cr + 20 ticks (+1 buy tick)")
for m in (140, 230, 360, 560):
    wf, wt = 60*(1+lift_fuel(m)), 60*(1+lift_ticks(m))
    print(f"  {m} kg: walk {wf} fu ({ceil(wf/5)} cr) {wt} ticks; recall saves {wt-21} ticks for {220-ceil(wf/5)} cr net")

print("== ladder totals")
for line, tiers in UPGRADES.items():
    print(f"  {line}: values {[v for v,_ in tiers]} prices {[p for _,p in tiers]} cumulative {list(itertools.accumulate(p for _,p in tiers))}")
print("  bits:", {b: BITS[b][0] for b in BITS}, "all three paid bits:", sum(BITS[b][0] for b in BITS))
print("  consumables:", CONSUMABLES, "cell", FUEL_CELL_FU, "kit", KIT_HP)
print("  T1 tank + 3 cells =", UPGRADES['tank'][1][0] + 3*FUEL_CELL_FU, "fu;  T0 + 3 cells =", 300 + 3*FUEL_CELL_FU)
