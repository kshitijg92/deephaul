"""Consistency check: every number that docs/SPEC.md quotes must match v0_constants.py and econ_results.txt.

Run after econ_check.py:
    .venv/bin/python -B docs/econ/check_spec_numbers.py
Exit status is non-zero if any expected string is missing from SPEC.md or an example payload is inconsistent.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

from v0_constants import *  # noqa: F401,F403

HERE = pathlib.Path(__file__).resolve().parent
SPEC = (HERE.parent / "SPEC.md").read_text()
RES = {m.group(1): float(m.group(2)) for m in re.finditer(r"RESULT (\w+) = ([-\d.]+)",
                                                           (HERE / "econ_results.txt").read_text() + (HERE / "worldgen_results.txt").read_text())}
FAIL: list[str] = []
N = 0


def need(text: str, why: str) -> None:
    """SPEC.md must contain `text` verbatim."""
    global N
    N += 1
    if text not in SPEC:
        FAIL.append(f"missing [{why}]: {text!r}")


def eq(a, b, why: str) -> None:
    global N
    N += 1
    if a != b:
        FAIL.append(f"mismatch [{why}]: {a!r} != {b!r}")


def n(x: float) -> str:
    return f"{round(x):,}"


# ---- section 1: rule tables -----------------------------------------------------------------
need(f"**{W} wide × {H} deep**", "grid")
need(f"| {FLOOR} | Floor Depot |", "floor row")
for band, (a, z) in BAND_ROWS.items():
    need(f"| {a}–{z} |", f"band rows {band}")
need(f"Base zone x ∈ [{BASE_X0}, {BASE_X1}]. Spawn ({SPAWN_X}, 0)", "base zone")
speeds = [v for v, _ in UPGRADES["drill"]]
for name, (glyph, deci, burn) in TERRAIN.items():
    ticks = "/".join(str(dig_ticks(deci, sp)) for sp in speeds)
    if burn:
        need(f"| `{glyph}` |", f"terrain glyph {name}")
        need(f"| {deci} | {ticks} | {burn[0]}–{burn[1]} |", f"terrain row {name}")
    else:
        need(f"| {deci} | {ticks} | same as snowpack |", "rubble row")
for i, (name, (glyph, mass, (lo, hi))) in enumerate(ORES.items(), 1):
    mean = (lo + hi) / 2
    mean_s = f"{mean:g}"
    need(f"| {i} | `{glyph}` | {name.capitalize()} | {mass} | {lo}–{hi} | {mean_s} | {lo / mass:.2f}–{hi / mass:.2f} |", f"ore row {name}")
need(f"| `gas_dmg` | {GAS_DMG[0]}–{GAS_DMG[1]} hp |", "gas dmg")
need(f"| `cave_dmg` | {CAVE_DMG[0]}–{CAVE_DMG[1]} hp |", "cave dmg")
need(f"| `gas_mult_pct`, `cave_mult_pct` | {HAZ_MULT_PCT[0]}–{HAZ_MULT_PCT[1]}, independent |", "multipliers")
need(f"| `heat_rate` | {HEAT_RATE[0]}–{HEAT_RATE[1]} hp per tick |", "heat rate")
need("`lift_fuel(m) = m // 80` and `lift_ticks(m) = m // 400`", "lift formulas")
eq((lift_fuel(180), lift_ticks(180), lift_fuel(460), lift_ticks(460)), (2, 0, 5, 1), "lift functions")
asc = lambda m: (60 * (1 + lift_fuel(m)), 60 * (1 + lift_ticks(m)))
need(f"costs {asc(0)[0]} fu and {asc(0)[1]} ticks empty; {asc(180)[0]} fu and {asc(180)[1]} ticks at 180 kg; {asc(300)[0]} fu and"
     f" {asc(300)[1]} ticks at 300 kg; {asc(460)[0]} fu and {asc(460)[1]} ticks at 460 kg; {asc(700)[0]} fu and {asc(700)[1]} ticks at 700 kg", "ascent example")
need(f"| `scan` | {SCAN_TICKS} | {SCAN_FUEL} |", "scan cost")
need(f"`gas_ppm(y) = (1800 + 10200·y // 119) · gas_mult_pct // 100`", "gas ppm")
need(f"`cave_ppm(y) = (1500 + 8500·y // 119) · cave_mult_pct // 100`", "cave ppm")
pc = lambda y: (f"{gas_ppm(y) / 1e4:.2f}%", f"{cave_ppm(y) / 1e4:.2f}%")
need(f"{pc(5)[0]} / {pc(5)[1]} at y = 5, {pc(57)[0]} / {pc(57)[1]} at y = 57 and {pc(110)[0]} / {pc(110)[1]} at y = 110", "hazard rates")
need(f"`ring_permille = min({RING_CAP_PERMILLE}, {RING_BASE_PERMILLE} · (gas_mult_pct + cave_mult_pct) // 200)`", "ring formula")
need(f"{ring_permille(40, 40) / 1000:.2f} at multipliers 40/40, {ring_permille(100, 100) / 1000:.2f} at 100/100, {ring_permille(200, 200) / 1000:.2f} at 200/200", "ring values")
need(f"Each tile fallen costs 1 tick, 0 fuel and **{FALL_DMG_PER_TILE} hp**", "fall damage")
need(f"at most {FALL_MAX}. Each tile fallen", "fall max")
vent = TERRAIN["vent"][1]
for d, label in ((0, "D0"), (1, "D1"), (2, "D2")):
    tk = 4 * dig_ticks(vent, speeds[d])
    need(f"| {label} | {tk} | {tk * HEAT_RATE[0]}–{tk * HEAT_RATE[1]} hp |", f"S2 crossing {label}")
tk = 4 * dig_ticks(vent, speeds[3])
eq(tk, 4 * dig_ticks(vent, speeds[4]), "D3 == D4 vent ticks")
need(f"| D3, D4 | {tk} | {tk * HEAT_RATE[0]}–{tk * HEAT_RATE[1]} hp |", "S2 crossing D3/D4")
need(f"survives the crossing with {int(RES['min_kits_rate9'])} repair kits", "max-roll kits")
labels = {"tank": "Tank (fu)", "hull": "Hull (hp)", "drill": "Drill (speed ×10)", "hold": "Hold (kg)", "shield": "Heat shield (tier)", "scanner": "Scanner (tier)"}
for line, tiers in UPGRADES.items():
    total = sum(p for _, p in tiers)
    cells = [f"{tiers[0][0]:,}"] + [f"{v:,} / {p:,}" for v, p in tiers[1:]]
    row = f"| {labels[line]} | {cells[0]} | {cells[1]}{' cr' if line == 'tank' else ''} | {cells[2]} | {cells[3]} | {cells[4]}"
    need(row, f"upgrade row {line}")
    need(f"| {total:,} |", f"upgrade total {line}")
need(f"shield T1 + T2 = **{GATE_KIT:,} cr**", "gate kit")
for item, (price, mx, ticks) in CONSUMABLES.items():
    need(f"| `{item}` | {price} | {mx} |", f"consumable {item}")
need(f"+{FUEL_CELL_FU} fu, capped at the tank. 1 tick", "fuel cell effect")
need(f"+{KIT_HP} hp, capped at the hull. 3 ticks", "kit effect")
need(f"| `use` fuel_cell / repair_kit / charge / recall | {CONSUMABLES['fuel_cell'][2]} / {CONSUMABLES['repair_kit'][2]} / {CONSUMABLES['charge'][2]} / {CONSUMABLES['recall'][2]} | 0 |", "use ticks")
need(f"1 cr per {REFUEL_FU_PER_CR} fu", "refuel price")
need(f"{REPAIR_CR_PER_HP} cr per hp", "repair price")
need(f"fuel {START_FUEL}; hull {START_HULL}; {START_CREDITS} cr", "start state")
need(f"`mult = max({SAT_FLOOR}, 100 − {SAT_STEP}·k_o)`", "saturation rule")
avg30 = sum(mult_pct(k) for k in range(30)) / 30
need(f"The first 30 units of one ore average {avg30:.0f}% of list; later units sell at {SAT_FLOOR}%", "saturation average")
disk = lambda r: sum(1 for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r)
for tier, (rp, rs, fn, fp, buckets) in SCANNER.items():
    b = {1: "1 (no information)", 0: "exact"}.get(buckets, str(buckets))
    need(f"| R{tier} | {rp} | {rs} ({disk(rs)}) | {fn / 10:.1f}% | {fp / 10:.1f}% | {b} |", f"scanner row R{tier}")
a = assay_interval(137, *ORES["aurelith"][2], 2), assay_interval(137, *ORES["aurelith"][2], 4), assay_interval(137, *ORES["aurelith"][2], 8)
need(f"Aurelith priced 137 assays as [{a[0][0]}, {a[0][1]}] at R1, [{a[1][0]}, {a[1][1]}] at R2 and [{a[2][0]}, {a[2][1]}] at R3", "assay example price")
c = assay_interval(11, *TERRAIN["core"][2], 2), assay_interval(11, *TERRAIN["core"][2], 4)
need(f"Core rock with burn 11 assays as [{c[0][0]}, {c[0][1]}] at R1 and [{c[1][0]}, {c[1][1]}] at R2", "assay example burn")
need(f"| Tick budget | **{HAUL_TICKS:,}** | **{SPRINT_TICKS:,}** |", "tick budgets")
need(f"| Action-call cap | **{HAUL_CALLS}** | **{SPRINT_CALLS}** |", "call caps")
need(f"tick_budget: int = {HAUL_TICKS}", "Config tick default")
need(f"call_cap: int = {HAUL_CALLS}", "Config call default")
need(f"`Sprint = 0.25 · (a_ref / {SPRINT_TICKS})² · (max_depth / {FLOOR})²`", "sprint failure formula")

# ---- section 2: worldgen ---------------------------------------------------------------------
for band, cnt, (s0, s1), fill, mix, dist in VEINS:
    mix_s = ", ".join(f"{o} {round(p_ * 100)}%" for o, p_ in mix.items())
    off = VEIN_MIN_OFFSET[band]
    if band == "lode":
        need(f"| **{cnt}** | **{s0}–{s1}** | {mix_s} | **{dist}** | {off} |", "vein row lode")
    else:
        need(f"| {cnt} | {s0}–{s1} | {mix_s} | {dist} | {off} |", f"vein row {band}")
need(f"Lode centres are pairwise at Chebyshev distance ≥ {LODE_CENTRE_SEPARATION}", "lode centre separation")
need(f"on {int(RES['wg_seeds'])} seeds (`docs/econ/worldgen_feasibility.py`, output in `worldgen_results.txt`) had no failed attempt: "
     f"{int(RES['wg_ore_min'])}–{int(RES['wg_ore_max'])} ore tiles per map (median {int(RES['wg_ore_median'])}), at least {int(RES['wg_lode_min'])} ore tiles in lode veins,"
     f" and at most {int(RES['wg_fuel_max'])} fu", "worldgen feasibility numbers")
eq((RES["wg_fail_rate"], RES["wg_unsolved"]), (0.0, 0.0), "worldgen feasibility: no failed attempt")
eq(RES["wg_ore_max"] <= MAX_ORE_TILES and RES["wg_ore_min"] >= 150 and RES["wg_lode_min"] >= 60 and RES["wg_fuel_max"] <= 800, True, "worldgen limits hold")
need(f"between 150 and **{MAX_ORE_TILES}** ore tiles", "ore tile cap")
need(f"exactly {N_VEINS} vein blobs", "vein count")
need("crust 3.0%, shelf 3.0%, lode 2.0%, core 2.5%", "scatter rates")
eq((SCATTER_P["crust"], SCATTER_P["shelf"], SCATTER_P["lode"], SCATTER_P["core"]), (.03, .03, .02, .025), "scatter constants")

# ---- section 3: econ results -----------------------------------------------------------------
R = RES
need(f"Total: about {round(R['world_total_chunks'])} chunks worth {n(R['world_total_cr'])} cr", "world total")
need(f"{R['lode_density']:.2f} cr in the lode zone against {R['core_density']:.2f} cr in the core strata; per ore tile, {R['lode_per_ore']:.1f} cr against {R['core_per_ore']:.1f} cr", "density")
need(f"needs {round(R['dive_fuel_min'])} / {round(R['dive_fuel_mean'])} / {round(R['dive_fuel_max'])} fu at min / mean / max burns", "dive fuel")
need(f"Rows 70–73 at S0 cost {int(R['dive_heat_lo'])}–{int(R['dive_heat_hi'])} hp", "dive heat")
need(f"| **{n(R['haul_plan'])}** | arrives at tick {n(R['haul_tick'])}; {int(R['haul_trips'])} trips |", "haul plan row")
need(f"banks {n(R['shallow_banked_noup'])} cr on the surface", "shallow banked")
eq(R["shallow_best"], 0.0, "shallow farm variants score 0")
need(f"tank 1 + gate kit | {n(R['minimal_kit'])} ({R['minimal_kit'] / R['haul_plan']:.2f} of the plan)", "minimal kit")
need(f"arrives at **tick {n(R['sprint_tick'])} with Haul {round(R['sprint_haul'])}**", "sprint plan")
need(f"`min(1.15, {round(R['sprint_tick'])}/{round(R['haul_tick'])})² = {R['sprint_of_haul']:.2f}`", "sprint of haul")
need(f"**{R['haul_of_sprint'] * 100:.1f}%** of the Haul plan", "haul of sprint")
need(f"| Fog, scanning | {n(R['fog_scan'])} | 1.00 |", "fog scan")
need(f"| Fog, no scanning (blind discovery, unscanned rings) | {n(R['fog_noscan'])} | **{R['fog_noscan_ratio']:.2f}** |", "fog noscan")
need(f"| Full map, scanning | {n(R['full_scan'])} | {R['full_scan'] / R['fog_scan']:.2f} |", "full scan")
need(f"| Full map, no scanning | {n(R['full_noscan'])} | {R['full_noscan'] / R['fog_scan']:.2f} |", "full noscan")
need(f"worth **{(1 - R['fog_noscan_ratio']) * 100:.0f}%** of Haul", "scan value in fog")
need(f"costs **{(1 - R['blind_only_ratio']) * 100:.0f}%** (fog without scans", "blind-only")
need(f"worth **{(1 - R['hazscan_only_ratio']) * 100:.0f}%** even on the full map", "hazard scans alone")
need(f"Exploring by scanning costs {(1 - R['fog_vs_full_scan']) * 100:.0f}%", "fog vs full")
need(f"| No scan | {R['ring_hits_none']:.2f} |", "ring hits none")
need(f"| {R['ring_hits_0']:.2f} / {R['ring_hits_1']:.2f} / {R['ring_hits_2']:.2f} / {R['ring_hits_3']:.2f} |", "ring hits scanned")
need(f"with probability {R['ring_lethal_h100_m100']:.2f} ({R['ring_lethal_h100_m200']:.2f} at multipliers 200/200)", "ring lethal")
need(f"on {R['pf_changed_prior_means'] * 100:.0f}% of seeds. Mean regret **{R['pf_regret_prior_means'] * 100:.1f}%**, 90th percentile {R['pf_p90_prior_means'] * 100:.1f}%."
     f" With an R1 assay {R['pf_regret_assay_R1'] * 100:.1f}%; R2 {R['pf_regret_assay_R2'] * 100:.1f}%; R3 {R['pf_regret_assay_R3'] * 100:.1f}%", "portfolio regret")
need(f"loses **{(1 - R['greedy_prior']) * 100:.1f}%** on average ({R['greedy_prior_lose10'] * 100:.0f}% of seeds lose more than 10%)."
     f" Learning each price at its first sale still loses {(1 - R['greedy_learn']) * 100:.1f}%", "price beliefs")
need(f"{int(R['prefix_modes'])} distinct plans are optimal somewhere in 300 rule draws. One fixed plan for every seed earns **{R['fixed_prefix_ratio']:.2f}**", "fixed plan")
need(f"fuel need {round(R['gate_fuel_min'])} / {round(R['gate_fuel_mean'])} / {round(R['gate_fuel_max'])} fu at min / mean / max", "gate fuel")
need(f"Clairvoyant purchases cost {round(R['gate_spend_clairvoyant'])} cr on average. Insuring against the worst roll costs {round(R['gate_spend_max'])} cr"
     f" (**+{round(R['gate_spend_max']) - round(R['gate_spend_clairvoyant'])} cr, {(R['gate_spend_max'] - R['gate_spend_clairvoyant']) / R['haul_plan'] * 100:.0f}% of Haul**)", "gate insurance")
need(f"loses the run on **{R['gate_dead_prior'] * 100:.0f}%** of seeds. A reconnaissance dip plus an R2 assay costs {round(R['gate_spend_recon'])} cr and loses {R['gate_dead_recon'] * 100:.1f}%", "gate recon")
need(f"{R['col_hits_40']:.2f} / {R['col_hits_100']:.2f} / {R['col_hits_200']:.2f} hazards at multipliers 40 / 100 / 200; the chance of 3 or more is"
     f" {R['col_p3_40'] * 100:.0f}% / {R['col_p3_100'] * 100:.0f}% / {R['col_p3_200'] * 100:.0f}%", "column hits")
need(f"differs from the prior favourite on {R['best_kg_differs'] * 100:.0f}% of seeds", "best ore differs")
need(f"flips between Aurelith and Quorzel on {R['flip_kg_aq'] * 100:.0f}% of seeds", "a/q flip")
need(f"half-width of {R['ci_96_15']:.3f}–{R['ci_96_20']:.3f}; with the 96-seed extension, {R['ci_192_15']:.3f}–{R['ci_192_20']:.3f}", "clause-1 CI")
need(f"detects effects of {R['mde_8_20']:.2f}–{R['mde_8_30']:.2f} (one-sided α = 0.05, power 0.8); with 16 seeds, {R['mde_16_20']:.2f}–{R['mde_16_30']:.2f}", "clause-2 MDE")
need(f"about {round(R['planner_cpu_h'])} CPU-hours. The 4× convergence rerun on 24 seeds adds {round(R['planner_conv_cpu_h'])} CPU-hours", "planner cost")
need(f"about {int(R['haul_calls'])} calls. The cap of {HAUL_CALLS} leaves {HAUL_CALLS / R['haul_calls']:.1f}×", "call cap justification")
need(f"The Sprint plan needs about {int(R['sprint_calls'])} calls against a cap of {SPRINT_CALLS}", "sprint calls")
need(f"the plan uses {n(R['haul_tick'])} of {HAUL_TICKS:,} ticks", "tick use")
eq(int(RES["haul_trips"]), 11, "haul trips quoted as 11 in section 1.11")

# ---- section 4: example payloads --------------------------------------------------------------
m = re.search(r'\{"schema": "deephaul\.obs/0\.1", "mode": "haul".*?\n "hz": \[\[25, 54, 2, 2\], \[26, 55, 1, 3\]\]\}', SPEC, re.S)
if not m:
    FAIL.append("observation example not found")
else:
    obs = json.loads(m.group(0))
    st = obs["status"]
    glyph_mass = {g: mass for g, mass, _ in ORES.values()}
    eq(st["cargo_mass"], sum(glyph_mass[g] * k for g, k in st["cargo"].items()), "obs cargo_mass")
    eq(st["fuel_cap"], UPGRADES["tank"][st["tiers"]["tank"]][0], "obs fuel_cap")
    eq(st["hull_cap"], UPGRADES["hull"][st["tiers"]["hull"]][0], "obs hull_cap")
    eq(st["cargo_cap"], UPGRADES["hold"][st["tiers"]["hold"]][0], "obs cargo_cap")
    eq(st["surface_market_pct"], {g: mult_pct(k) for g, k in st["sold_surface"].items()}, "obs surface_market_pct")
    eq((st["tick_budget"], st["call_cap"]), (HAUL_TICKS, HAUL_CALLS), "obs budgets")
    eq(st["depth"], st["pos"][1], "obs depth")
    for (g, mass, (lo, hi)) in ORES.values():
        a_, b_ = st["prices"][g]
        eq(lo <= a_ <= b_ <= hi, True, f"obs price interval {g}")
    eq(tuple(st["prices"]["a"]), assay_interval(137, *ORES["aurelith"][2], SCANNER[st["tiers"]["scanner"]][4]), "obs aurelith assay at the rig's scanner tier")
    for name, (g, _, burn) in TERRAIN.items():
        if burn:
            a_, b_ = st["burn"][g]
            eq(burn[0] <= a_ <= b_ <= burn[1], True, f"obs burn interval {g}")
    eq(all(len(r) == W for r in obs["known_terrain"][:2]), True, "obs known_terrain row width")
    eq(all(len(v) == W for v in obs["scan_tot"].values()), True, "obs scan_tot row width")
    eq(st["hull"] <= st["hull_cap"] and st["fuel"] <= st["fuel_cap"] and st["cargo_mass"] <= st["cargo_cap"], True, "obs within caps")
    # the preview example is computed from this observation: route UURR from (24, 55)
    rock, slab = st["burn"]["#"][0], st["burn"]["%"][0]
    sp = UPGRADES["drill"][st["tiers"]["drill"]][0]
    fuel = (rock + lift_fuel(st["cargo_mass"])) + (slab + lift_fuel(st["cargo_mass"])) + rock + rock
    ticks = dig_ticks(TERRAIN["rock"][1], sp) * 3 + dig_ticks(TERRAIN["slab"][1], sp)
    need(f'"est_ticks": {{"lo": {ticks}, "hi": {ticks}}}, "est_fuel": {{"lo": {fuel}, "mid": {fuel}, "hi": {fuel}}}', "preview example costs")
    need(f'"ore_on_path": {{"a": 1}}, "mass_after": {st["cargo_mass"] + glyph_mass["a"]}', "preview example mass")
m = re.search(r"VIEW center=\(24,55\).*?\n060[^\n]*", SPEC, re.S)
if not m:
    FAIL.append("ASCII example not found")
else:
    lines = m.group(0).split("\n")
    eq(len(lines), 13, "ASCII example has header, column line and 11 rows")
    for ln in lines[2:]:
        cells = [ln[5 + 4 * j: 8 + 4 * j] for j in range(11)]
        eq(all(len(c_) == 3 for c_ in cells), True, f"ASCII row {ln[:3]} has 11 three-character cells")
    eq(lines[7][5 + 4 * 5], "@", "rig glyph at the centre cell")
# receipts: fuel deltas equal the sum of event fuel
m = re.search(r'"action": "moves", "executed": 2.*?"error": null\}', SPEC, re.S)
if not m:
    FAIL.append("receipt example not found")
else:
    txt = m.group(0)
    d_fuel = int(re.search(r'"fuel": (-?\d+), "hull"', txt).group(1))
    ev_fuel = sum(int(x) for x in re.findall(r'"ticks": \d+, "fuel": (\d+)\}', txt))
    d_ticks = int(re.search(r'"d": \{"ticks": (\d+)', txt).group(1))
    ev_ticks = sum(int(x) for x in re.findall(r'"ticks": (\d+), "fuel": \d+\}', txt))
    eq(-d_fuel, ev_fuel, "receipt fuel delta equals event sum")
    eq(d_ticks, ev_ticks, "receipt tick delta equals event sum")

# ---- section 9: episode arithmetic ------------------------------------------------------------
k1 = 96
need(f"| A | random (8 rollouts), dive, greedy, expert | K1 (+ K1x if needed) | full, fog | {k1 * 2 * 11:,} |", "stage A scripted episodes")
need(f"| clairvoyant | {k1 * 2 + 16 * 2} |", "planner episodes")
need(f"= 4 frozen policies | K1 | full, fog | {4 * k1 * 2} |", "controller episodes")
need(f"| Gap-decomposition diagnostics (§6.5) | K1 | full, fog | {2 * k1 * 2} |", "diagnostic episodes")
need("| fog, full | 24 |", "LLM episodes")
need(f"about {round(RES['llm_calls_8_220'], -2):,.0f} CLI calls", "LLM calls typical")
need(f"at most {round(RES['llm_calls_8_400'], -2):,.0f}", "LLM calls max")

# ---- originality: forbidden names must not appear ---------------------------------------------
for bad in ("Motherload", "Mars", "Ironium", "Bronzium", "Silverium", "Goldium", "Platinum", "Einsteinium", "Emerald", "Ruby",
            "Diamond", "Amazonite", "devil", "demon"):
    N += 1
    if re.search(rf"\b{bad}\b", SPEC, re.I):
        FAIL.append(f"forbidden name present: {bad}")
# ---- the spec must stand alone: no references to the drafts -----------------------------------
for bad in (r"\bopus\b", r"\bastra\b", r"\bsol2?\b", r"SPEC_DRAFT", r"\bdrafts?\b(?! 2020-12)"):
    N += 1
    if re.search(bad, SPEC, re.I):
        FAIL.append(f"draft reference present: {bad!r}")

print(f"{N - len(FAIL)} of {N} consistency checks passed")
for f in FAIL:
    print("  FAIL", f)
sys.exit(1 if FAIL else 0)
