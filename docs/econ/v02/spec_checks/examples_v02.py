"""Spec v0.2 worked-example checks (SPEC 1.2, 1.5, 1.6, 1.9, 1.10, 3.7, 4.3-4.5, 9.2). No constant is changed.
Run:  .venv/bin/python -B examples_v02.py
"""
import sys, pathlib
from math import ceil
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from v02_constants import BITS, TERRAINS, ARMOUR_PCT, UPGRADES, bit_ticks, bit_fuel, damage, lift_fuel, lift_ticks

def assay(v, lo, hi, buckets):
    span = hi - lo + 1; n = min(buckets, span)
    if buckets >= 10**6: return (v, v)
    idx = (v - lo) * n // span
    return (lo + (idx * span + n - 1) // n, lo + ((idx + 1) * span + n - 1) // n - 1)
assert assay(137, 30, 180, 2) == (106, 180) and assay(137, 30, 180, 4) == (106, 143) and assay(137, 30, 180, 8) == (125, 143)
assert assay(11, 4, 14, 2) == (10, 14) and assay(11, 4, 14, 4) == (10, 12)
assert assay(100, 20, 140, 2) == (81, 140)
print("assay examples ok: aurelith 137, core 11, quorzel 100 ->", assay(100, 20, 140, 2))

# 4.3 preview example: rig (24,55), 122 kg, stock cutter, rock burn 5, slab burn 7
m = 122
uurr_fuel = (bit_fuel("stock", "rock", 5) + lift_fuel(m)) + (bit_fuel("stock", "slab", 7) + lift_fuel(m)) + 5 + 5
uurr_ticks = bit_ticks("stock", "rock") + bit_ticks("stock", "slab") + 2 * bit_ticks("stock", "rock")
rruu_fuel = 5 + 5 + (5 + lift_fuel(m)) + (5 + lift_fuel(m + 25))
rruu_ticks = 4 * bit_ticks("stock", "rock")
print("preview UURR:", uurr_fuel, "fu", uurr_ticks, "ticks; RRUU:", rruu_fuel, "fu", rruu_ticks, "ticks; mass after UURR", m + 25)
assert (uurr_fuel, uurr_ticks, rruu_fuel) == (24, 18, 22)
print("lead(fuel objective): UURR", 1000 * uurr_fuel + uurr_ticks, " RRUU with 1 flagged", 1000 * (rruu_fuel + 50) + rruu_ticks)

# 4.4 receipt example: moves 'DD'-like, ice (burn 3) then rock (burn 5), stock cutter, gas 27 at hull tier 0
print("receipt example: ticks", bit_ticks("stock", "ice") + bit_ticks("stock", "rock"), "fuel", 3 + 5, "gas applied", damage(27, 0))
# armour / shield-4 examples
print("gas raw 27: hull T1 ->", damage(27, 1), "; shield 4 + hull T1 ->", damage(27, 1, gas=True, shield_tier=4),
      "; raw 15 and 16 at S4/H0 ->", damage(15, 0, gas=True, shield_tier=4), damage(16, 0, gas=True, shield_tier=4))
print("heat per tick after armour (rate 9):", [damage(9, h) for h in range(5)], " fall tile 8 hp:", [damage(8, h) for h in range(5)])
# market
mult = [max(40, 100 - 2 * k) for k in range(30)]
print("first-30 multiplier mean", sum(mult) / 30, "; price 5 first 30 pay", sum(5 * x // 100 for x in mult), "; price 20:", sum(20 * x // 100 for x in mult) / (20 * 30))
print("4 Nyxshard at 280 fresh:", [280 * max(40, 100 - 2 * k) // 100 for k in range(4)], sum(280 * max(40, 100 - 2 * k) // 100 for k in range(4)), "; at 40%:", 4 * (280 * 40 // 100))
print("tessaline 41, first 6 units:", [41 * max(40, 100 - 2 * k) // 100 for k in range(6)], sum(41 * max(40, 100 - 2 * k) // 100 for k in range(6)))
print("surface_market_pct for sold 5,2,8:", [max(40, 100 - 2 * k) for k in (5, 2, 8)])
# hazards
gas = lambda y, mlt=100: (1800 + 10200 * y // 119) * mlt // 100
cave = lambda y, mlt=100: (1500 + 8500 * y // 119) * mlt // 100
for y in (5, 57, 110):
    print(f"y={y}: gas {gas(y)/1e4:.2f}% cave {cave(y)/1e4:.2f}%")
elig = [y for y in range(4, 119) if not (70 <= y <= 81) and y not in (30, 31, 57, 98, 99)]
for mlt in (40, 100, 200):
    print(f"mult {mlt}: expected hazards on a fresh full-depth column {sum(gas(y, mlt) + cave(y, mlt) for y in elig)/1e6:.2f}")
print("ring_permille 40/100/200:", [min(600, 400 * (a + a) // 200) for a in (40, 100, 200)])
from math import comb
for p in (0.4, 0.6):
    print(f"P(>=3 of 6 ring tiles hazardous) at {p}:", round(sum(comb(6, k) * p**k * (1 - p)**(6 - k) for k in range(3, 7)), 5))
# scan disks
for r in (5, 7, 9, 11, 13):
    print("disk", r, sum(1 for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r), end="; ")
print()
# knowledge-based refusal example (1.5): fuel 8, unlearned vent glass [4,14]
for b in BITS:
    print(f"  refusal threshold into unlearned vent glass, {b}: fuel < {bit_fuel(b, 'vent', 14)} (+ lift)")
# fuel certificate budget and LLM calls
print("T1 tank + 3 cells:", UPGRADES["tank"][1][0] + 450, "fu")
print("stage B: 52 x 230 =", 52 * 230, "; +108 =", 52 * 230 + 108, "; hard max 52 x 421 + 108 =", 52 * 421 + 108)
# sprint examples
print("sprint cross-score bound for a 2,980-tick Haul plan with a_ref 1714:", round(0.25 * (1714 / 2400) ** 2, 4), "(timeout credit ceiling, max_depth 119)")
# elective recall rule 220 + 21 v < walk_fuel/5 + walk_ticks v
for mkg in (140, 230, 360, 560):
    wf, wt = 60 * (1 + lift_fuel(mkg)), 60 * (1 + lift_ticks(mkg))
    v = (220 - wf / 5) / (wt - 21)
    print(f"  60-row return at {mkg} kg: recall pays when v > {v:.2f} cr/tick")
# 1.10 "reading the numbers": R2 disk at y = 57, multipliers 100/100, every disk tile taken as eligible
tiles = 253; h = (gas(57) + cave(57)) / 1e6
print(f"R2 disk at y=57: true hazards {tiles*h:.1f}, flagged {tiles*h*(1-0.18):.1f}, false flags {(tiles - tiles*h)*0.006:.1f}")
# 3.1 split of the expected 232 chunks (docs/econ/econ_results.txt lines 3-8)
print("lode-vein / other-vein / scatter chunks:", 100.8, round(15.6 + 31.2, 1), round(16.3 + 25.0 + 14.7 + 28.0, 1))
# 3.7: interval widths, 97.5% two-look (1.25/98.75) against 95%
from statistics import NormalDist
print("z(0.9875)/z(0.975) =", round(NormalDist().inv_cdf(0.9875) / NormalDist().inv_cdf(0.975), 3))
print("stage A forecast CPU-h: random", round(1536/3600, 2), "; dive+greedy+expert", round(576/3600, 2), "-", round(5760/3600, 2), "; oracle", round(384/3600, 2), "-", round(3840/3600, 2))
print("stage B per vendor:", 5980, "calls")
