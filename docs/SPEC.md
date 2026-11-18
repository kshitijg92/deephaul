# DeepHaul v0 specification (kill-test build)

Version `dh-0.1`. This document is the single source of truth for the v0 build. Builders implement from this file alone. Every number here is a v0 default frozen in `deephaul/core/constants.py`; everything is configurable through `Config` and the constants module, but only the defaults are comparable across runs.

The words MUST and MUST NOT mark requirements that affect interoperability or measurement validity.

**Conventions.** All game quantities are integers: fuel units (**fu**), credits (**cr**), mass (**kg**), hull points (**hp**) and **ticks**. No floating-point value takes part in a state transition. Coordinates are `(x, y)` with x = column `0..W-1`, y = row `0..H-1`, and y grows downward. Depth = y. Arrays are row-major with shape `(H, W)`.

**Setting.** A tethered drilling rig works the ice moon **Kessrin**. The surface base is the **Wellhead**; the buyer at the bottom is the **Floor Depot**. Names, ores, items, prices and depth bands are original to this project. No text, code, asset, price ladder or depth band from any existing mining game may be used.

---

## 0. Decisions at a glance

| Item | v0 value | Where |
|---|---|---|
| Grid | **32 wide × 120 deep** (rows 0–119). Reference size 40 × 250 is a later scaling profile | §1.1, §2.4 |
| Start | (16, 0), 300 fu, 100 hp, 100 kg hold, **400 cr**, all tiers 0 | §1.8 |
| Heat gate | Rows 70–81 in three levels. Shield tier ≥ 2 is required: a lower tier is **refused entry** (heat lock). The gate kit costs 1,150 cr | §1.6 |
| Hidden per-seed rules | 6 ore prices, 6 burn rates, gas and cave-in damage, 2 hazard-rate multipliers, heat rate | §1.4 |
| Variants | `fog`: terrain and ore are discovered. `full`: terrain and ore are visible from tick 0. **Hazards and hidden rules stay hidden in both** | §1.10 |
| Paid information | `scan()` (6 ticks, 4 fu): terrain, noisy hazard readings, and price/burn **assay intervals** that narrow with scanner tier | §1.10 |
| Haul budget | **3,000 ticks, 400 action calls** | §1.11 |
| Sprint budget | **2,400 ticks, 150 action calls** | §1.11 |
| Headline | Haul = credits + depot sale on arrival, else 0. Normalised per seed against the max of two clairvoyant planners | §5 |
| Kill rule | Clause 1: expert ≥ 0.90 of the planner on both variants. Clause 2: expert beats every frontier LLM at step play. Paired bootstrap, three-way verdicts | §9 |
| Engine speed | ≥ 20,000 primitive steps/s (full variant, no observation) | §4.1 |

---

## 1. Game rules

### 1.1 Grid and depth bands (W = 32, H = 120, floor row F = 119)

| Rows | Band | Contents |
|---|---|---|
| 0 | Surface | Open. Base zone x ∈ [12, 19]. Spawn (16, 0) |
| 1–17 | Rime crust | 70% snowpack, 30% blue ice. 3 small veins |
| 18–45 | Glacial shelf | 15% snowpack, 55% blue ice, 30% silicate rock. Keel band rows 30–31. 3 veins |
| 46–69 | Lode zone | 20% blue ice, 55% silicate rock, 25% slab. Keel band row 57. **6 rich veins** |
| 70–81 | Vent band (heat gate) | 100% vent glass. Heat level 1 (rows 70–73), 2 (74–77), 3 (78–81). No ore, no pockets, no hazards |
| 82–118 | Core strata | 60% core rock, 40% slab. Keel band rows 98–99. Scatter ore only |
| 119 | Floor Depot | Entering any tile of this row is arrival |

Keel bands are undrillable keel rock. Each band has exactly 2 gaps, each 2 columns wide, at least 6 columns from the spawn column (§2.2).

Services (sell, buy, refuel, repair) are available on any base-zone tile. The rest of row 0 is open surface.

### 1.2 Terrain

Dig ticks = `ceil(base_deciticks / drill_speed10)`, where `drill_speed10` is 10, 14, 19, 25, 32 for drill tiers D0–D4.

| Code | Glyph | Terrain | Base deciticks | Dig ticks D0/D1/D2/D3/D4 | Hidden burn range (fu per tile dug) |
|---|---|---|---|---|---|
| 0 | `~` | unknown (knowledge arrays only) | — | — | — |
| 1 | `.` | open (dug, blasted, natural pocket, surface) | — | move cost | — |
| 2 | `:` | snowpack | 15 | 2/2/1/1/1 | 1–3 |
| 3 | `=` | blue ice | 25 | 3/2/2/1/1 | 2–4 |
| 4 | `#` | silicate rock | 40 | 4/3/3/2/2 | 3–6 |
| 5 | `%` | slab | 60 | 6/5/4/3/2 | 5–9 |
| 6 | `^` | vent glass | 50 | 5/4/3/2/2 | 4–14 |
| 7 | `&` | core rock | 50 | 5/4/3/2/2 | 4–14 |
| 8 | `;` | rubble (left by cave-ins) | 15 | 2/2/1/1/1 | same as snowpack |
| 9 | `X` | keel rock | undrillable | — | — (blasting charge only) |
| 10 | `$` | base zone (row 0, x 12–19) | — | move cost | — |
| 11 | `_` | depot (row 119) | — | move cost | — |

Vent glass and core rock exist **only** at rows ≥ 70. Their burn rates therefore cannot be learned by digging before the rig commits to the gate. This is deliberate (§3.6).

### 1.3 Ores (finite; one chunk per ore tile)

| Id | Glyph | Ore | Mass kg | Published price range (cr/chunk) | Prior mean | Value per kg, min–max |
|---|---|---|---|---|---|---|
| 1 | `h` | Halvine | 15 | 5–20 | 12.5 | 0.33–1.33 |
| 2 | `c` | Corrite | 20 | 10–40 | 25 | 0.50–2.00 |
| 3 | `t` | Tessaline | 12 | 12–72 | 42 | 1.00–6.00 |
| 4 | `a` | Aurelith | 25 | 30–180 | 105 | 1.20–7.20 |
| 5 | `q` | Quorzel | 18 | 20–140 | 80 | 1.11–7.78 |
| 6 | `n` | Nyxshard | 40 | 80–480 | 280 | 2.00–12.00 |

An ore tile has the hardness and burn of its host terrain. Digging it adds one chunk to the hold. If `cargo_mass + mass > hold_cap` the dig is **refused** (`hold_full`, 0 ticks, 0 fuel) and the ore stays in the ground. Ore never regenerates.

### 1.4 Hidden per-seed rules

The rules are drawn once per seed from the RNG stream `rules` (§2.1). That stream is independent of the map, so resampling a map never changes the rules. Every range below is **published** to agents in `RULES.md` and in the prompt. The true values are never shown directly; they are learned only through the listed channels.

| Rule | Distribution (uniform integer, inclusive) | Learned through |
|---|---|---|
| `price[o]`, 6 ores | ranges in §1.3 | first sale of `o` (exact); scan assay (interval, §1.10) |
| `burn[t]`, 6 terrains | ranges in §1.2 | first dig of `t` (exact, from the receipt); scan assay (interval) |
| `gas_dmg` | 15–45 hp | first gas event |
| `cave_dmg` | 10–30 hp | first cave-in |
| `gas_mult_pct`, `cave_mult_pct` | 40–200, independent | never shown. Inferable from scan readings and from how often damage occurs |
| `heat_rate` | 4–9 hp per tick | first heat damage (the receipt shows hp per tick) |

All prices are drawn independently. Rank flips against the prior-mean ranking are frequent (§3.6): the best value-per-kg lode ore differs from the prior favourite on 36% of seeds.

### 1.5 The rig, movement and costs

Primitive moves are `U`, `D`, `L`, `R`. A move into a diggable tile digs it, and the rig ends in that tile. There is **no gravity**: the rig holds position in open space. Falls happen only in cave-ins (§1.6).

Let `m` be cargo mass in kg before the move. The lift surcharges are `lift_fuel(m) = m // 80` and `lift_ticks(m) = m // 400`. They apply to upward primitives only.

| Primitive | Ticks | Fuel |
|---|---|---|
| L / R / D into open | 1 | 1 |
| U into open | `1 + lift_ticks(m)` | `1 + lift_fuel(m)` |
| L / R / D dig | dig ticks (§1.2) | `burn[t]` |
| U dig | dig ticks + `lift_ticks(m)` | `burn[t] + lift_fuel(m)` |

Example: a 60-row ascent through an open shaft costs 60 fu and 60 ticks empty; 180 fu and 60 ticks at 180 kg; 240 fu and 60 ticks at 300 kg; 360 fu and 120 ticks at 460 kg; 540 fu and 120 ticks at 700 kg. Mass is what makes the knapsack bind.

**Other action costs.**

| Action | Ticks | Fuel |
|---|---|---|
| `scan` | 6 | 4 |
| `sell` | 2 | 0 |
| `buy` an upgrade tier or a consumable (per unit) | 1 | 0 |
| `buy` refuel, `buy` repair | 2 | 0 |
| `use` fuel_cell / repair_kit / charge / recall | 1 / 3 / 4 / 20 | 0 |
| `jettison` | 1 | 0 |
| preview, `end_run`, any refused or invalid action | 0 | 0 |

**Refusals.** A primitive is refused, with no ticks and no fuel spent, when the target is out of bounds or keel (`blocked`), is heat-locked (`heat_lock`, §1.6), is ore that does not fit (`hold_full`), or costs more fuel than the rig holds (`insufficient_fuel`). A refused action still counts as one call.

**Resolution order of one accepted primitive.**

1. Deduct fuel.
2. Add the primitive's ticks.
3. Move or dig; collect ore.
4. Trigger the dug tile's hazard, if any: gas damage, or cave-in impact, rubble and fall (§1.6).
5. Charge heat damage for every tick spent, including fall ticks, at the heat level of the row the rig ends in.
6. Hull ≤ 0 → outcome `destroyed`.
7. Rig in row 119 → outcome `arrived` (step 6 takes precedence).
8. Passive reveal; update knowledge.
9. Stranded check (below).
10. Tick ≥ budget and not arrived → outcome `timeout`.

A primitive or service whose tick cost exceeds the remaining budget is not started; the run ends `timeout` at the current tick. Arrival exactly on the last tick counts.

**Stranded.** After any action, the run ends `stranded` if all of the following hold: the rig is outside the base zone; it carries no fuel cell and no recall; at least one direction is not blocked; and every non-blocked primitive, costed with the hold emptied (m = 0), needs more fuel than the rig has. This is the "empty tank" failure. Macros never burn the tank to zero by accident: they halt with `fuel_low` before a primitive they cannot afford.

**Failure.** `destroyed`, `stranded`, `timeout`, `call_cap`, `abandoned` and `invalid_streak` all lose the cargo and score Haul 0.

### 1.6 Hazards, heat and falls

**Hidden hazard flags** sit on solid, non-ore, non-keel tiles at rows ≥ 4 outside the vent band. They are fixed at generation; nothing is rolled during play.

- **Gas pocket.** Digging the tile costs `gas_dmg` hp (halved, rounded up, at shield tier 4). The flag is consumed.
- **Unstable ground (cave-in).** Digging the tile:
  1. costs `cave_dmg` hp;
  2. turns up to 2 open tiles directly above the rig's new tile into rubble (never row 0);
  3. drops the rig through consecutive open tiles directly below it, at most 3. Each tile fallen costs 1 tick, 0 fuel and **8 hp**. A fall stops above solid ground, above row 119, and above any heat-locked row. Fallen-through tiles trigger nothing and collect nothing.
- **Base density** at row y, in parts per million:
  - `gas_ppm(y) = (1800 + 10200·y // 119) · gas_mult_pct // 100`
  - `cave_ppm(y) = (1500 + 8500·y // 119) · cave_mult_pct // 100`

  At multiplier 100 this gives gas / cave-in rates of 0.22% / 0.19% at y = 5, 0.67% / 0.56% at y = 57 and 1.12% / 0.94% at y = 110. A fresh full-depth column meets 0.50 / 1.24 / 2.49 hazards on average at multipliers 40 / 100 / 200.
- **Guard rings.** Eligible tiles at Chebyshev distance 1–2 from a lode-vein blob carry a hazard with probability `ring_permille = min(600, 400 · (gas_mult_pct + cave_mult_pct) // 200)` per thousand: 0.16 at multipliers 40/40, 0.40 at 100/100, 0.60 at 200/200. Ring hazards are 60% gas, 40% unstable. Shelf veins have rings at half that rate. Crust veins have none.

**Heat.** Rows 70–73 have heat level L = 1, rows 74–77 L = 2, rows 78–81 L = 3. Let `deficit = L − shield_tier` for the row the rig is in or is entering.

- `deficit ≤ 0`: no effect.
- `deficit = 1`: `heat_rate` hp for **every tick** the rig spends there, whether moving, digging, falling, scanning or using an item.
- `deficit ≥ 2`: entry is **refused** (`heat_lock`). Nothing carries the rig into a locked row: a charge may clear vent tiles but entry stays refused, and a fall stops above the first locked row.

Consequences: shield S0 can enter rows 70–73 only, and takes damage there. S1 is safe in rows 70–73, takes damage in rows 74–77 and is locked out of rows 78–81. **S2 is the minimum tier that can cross**, taking damage only in rows 78–81. S3 and S4 cross unharmed.

S2 crossing damage (4 fresh rows of vent glass × dig ticks × `heat_rate` 4–9):

| Drill | Ticks in rows 78–81 | Damage, min–max |
|---|---|---|
| D0 | 20 | 80–180 hp |
| D1 | 16 | 64–144 hp |
| D2 | 12 | 48–108 hp |
| D3, D4 | 8 | 32–72 hp |

At the worst roll (`heat_rate` 9) a rig with the starting hull and drill survives the crossing with 2 repair kits used between rows, so the gate is always passable with shield S2 and consumables (`econ_check.py` §2).

### 1.7 Upgrade lines

Tiers are bought in order, one tier per `buy`. Each cell shows `value / price of that tier`.

| Line | T0 | T1 | T2 | T3 | T4 | Total to T4 |
|---|---|---|---|---|---|---|
| Tank (fu) | 300 | 450 / 200 cr | 650 / 480 | 900 / 950 | 1,200 / 1,700 | 3,330 |
| Hull (hp) | 100 | 160 / 200 | 240 / 450 | 340 / 900 | 460 / 1,600 | 3,150 |
| Drill (speed ×10) | 10 | 14 / 240 | 19 / 560 | 25 / 1,100 | 32 / 1,900 | 3,800 |
| Hold (kg) | 100 | 180 / 220 | 300 / 560 | 460 / 1,150 | 700 / 2,100 | 4,030 |
| Heat shield (tier) | 0 | 1 / 350 | 2 / 800 | 3 / 1,500 | 4 / 2,600 (also halves gas damage) | 5,250 |
| Scanner (tier) | 0 | 1 / 150 | 2 / 380 | 3 / 800 | 4 / 1,400 | 2,730 |

Buying a tank or hull tier raises the cap only; it adds no fuel and no hp. Upgrades are sunk: they never count toward Haul. The **gate kit** is shield T1 + T2 = **1,150 cr**.

### 1.8 Consumables, services and the start state

| Item | Price | Max carried | Effect |
|---|---|---|---|
| `fuel_cell` | 110 | 3 | +150 fu, capped at the tank. 1 tick |
| `repair_kit` | 160 | 3 | +70 hp, capped at the hull. 3 ticks |
| `charge` | 200 | 3 | Clears the 3 × 3 block centred on the tile adjacent in direction `dir` to open, keel rock included (never row 0 or row 119). Destroys ore in the block and defuses hazards in it. 4 ticks |
| `recall` | 220 | 1 | Moves the rig to (16, 0) with its cargo. 20 ticks, 0 fu. Converts credits into saved time |
| `refuel` (service) | 1 cr per 5 fu, rounded up | — | Base zone only. `qty` fu, default full |
| `repair` (service) | 2 cr per hp | — | Base zone only. `qty` hp, default full |

Consumables are bought in the base zone and take no hold mass. Using a fuel cell or kit when already full is refused.

**Start state:** position (16, 0); fuel 300; hull 100; 400 cr; every tier 0; no consumables; empty hold.

### 1.9 Market and depot

- **Wellhead sell station** (base zone). `sell()` sells the whole hold; `sell(items)` sells a subset. Ores are sold in id order, one unit at a time. Unit price = `price[o] · mult // 100`, with `mult = max(40, 100 − 2·k_o)`, where `k_o` counts the units of ore `o` already sold at the surface this episode. The counter never recovers. The first 30 units of one ore average 71% of list; later units sell at 40%.
- **Floor Depot.** On arrival the whole hold is sold automatically under the same rule, with the depot's **own counters starting at 0**. The run then ends. The depot is a fresh market, so carrying the most saturated ores down is worth more than selling them at the surface.
- The current surface multiplier per ore is public (`surface_market_pct`), because the rule is published. Base prices are hidden until learned.

### 1.10 Visibility, scanning and the two variants

| Scanner tier | Passive radius r_p | Scan radius r_s (tiles in disk) | Hazard false-negative rate | Hazard false-positive rate | Assay buckets |
|---|---|---|---|---|---|
| R0 | 2 | 5 (81) | 45.0% | 2.0% | 1 (no information) |
| R1 | 3 | 7 (149) | 30.0% | 1.2% | 2 |
| R2 | 3 | 9 (253) | 18.0% | 0.6% | 4 |
| R3 | 4 | 11 (377) | 8.0% | 0.3% | 8 |
| R4 | 5 | 13 (529) | 3.0% | 0.1% | exact |

- **Passive light** reveals terrain and ore exactly within Chebyshev radius r_p of the rig, at reset, after every primitive and after a scanner purchase. It never reveals hazards.
- **`scan()`** costs 6 ticks and 4 fu and works anywhere. It:
  1. reveals terrain and ore exactly within Euclidean radius r_s (`dx² + dy² ≤ r_s²`);
  2. returns one binary **hazard reading** for every solid, non-keel tile in the disk. A tile with a hazard reads positive with probability 1 − FN; a clean tile reads positive with probability FP. A reading does not name the hazard type. Each scan draws fresh, independent noise (§2.1), so repeating a scan buys accuracy with ticks. The environment keeps, per tile, the number of positive readings and the number of readings;
  3. returns an **assay interval** for the price of every ore type that has an unmined tile in the disk, and for the burn of every diggable terrain type that has a tile in the disk.
- **Assay rule.** For a hidden integer `v` with published range `[lo, hi]` and `n` buckets (`span = hi − lo + 1`, `n = min(buckets, span)`): `idx = (v − lo)·n // span`; the interval is `[lo + (idx·span + n − 1)//n, lo + ((idx+1)·span + n − 1)//n − 1]`. Tier R4 returns `[v, v]`. Intervals are deterministic and always contain the truth; the environment stores the intersection of everything learned. Example: Aurelith priced 137 assays as [106, 180] at R1, [106, 143] at R2 and [125, 143] at R3. Core rock with burn 11 assays as [10, 14] at R1 and [10, 12] at R2.
- **Reading the numbers.** At y = 57 and multipliers 100/100, an R2 scan disk (253 tiles) holds about 3.1 true hazards, of which about 2.5 are flagged, plus about 1.5 false flags. Readings are informative but not certain; agents must reason about posteriors.

**Variants.**

- `fog`: knowledge comes only from passive light, scans and events.
- `full`: the terrain and ore of the whole map are known exactly from tick 0. **Hazard flags and all hidden rules remain hidden.** Scans still return hazard readings and assays.

Only the clairvoyant planners (§6.4) see hazards and rules.

### 1.11 Budgets, calls and outcomes

| | Haul | Sprint | Reference 40 × 250 (later) |
|---|---|---|---|
| Tick budget | **3,000** | **2,400** | 6,300 / 5,000 |
| Action-call cap | **400** | **150** | 400 / 150 |

**What counts as a call.** Every action submission counts once: committed actions, previews, refused actions and unparseable outputs. Calibration probes and harness retries do not count. The call that uses the last slot may succeed; if the run is still active afterwards it ends `call_cap`.

**Justification.** In the abstract plan of §3 a Haul episode has 11 round trips. An efficient macro player needs about 12 calls per trip (3–4 moves, 2 scans, sell, refuel, repair, 1–2 buys) plus about 20 for the last leg: about 152 calls. The cap of 400 leaves 2.6× for previews and mistakes, and is the cost ceiling of one LLM episode. The Sprint plan needs about 80 calls against a cap of 150. The Haul tick budget is set so that time is the binding resource: the plan uses 2,985 of 3,000 ticks and still leaves lode ore in the ground.

**Outcomes:** `running`, `arrived` (the only one that scores), `destroyed`, `stranded`, `timeout`, `call_cap`, `abandoned` (`end_run` anywhere), `invalid_streak` (10 consecutive outputs that fail parsing or schema validation). `harness_error` is a harness-level label, not an engine outcome (§4.7).

---

## 2. World generation (`deephaul/core/worldgen.py`)

World generation uses integer arithmetic only, so the same seed gives the same bytes on every platform.

### 2.1 Seeds and streams

`seed` is an unsigned 64-bit integer. Each component has its own stream:

```python
COMPONENT = {"rules": 1, "terrain": 2, "keel": 3, "air": 4, "vein": 5, "ore": 6, "hazard": 7,
             "scan_noise": 8, "policy": 9}

def stream(seed: int, comp: str, attempt: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, COMPONENT[comp], attempt])))
```

- `rules` and `scan_noise` always use `attempt = 0`. Every map stream uses the current `attempt` (0–7).
- All integer draws use `rng.integers(lo, hi, endpoint=True)`. Loops run row-major (y outer, x inner).
- **Scan noise is counter-based**, so `step` carries no generator state and stays pure: `noise_key = stream(seed, "scan_noise").integers(0, 2**63 - 1)`, and the reading for tile (x, y) in scan number `i` uses `u = splitmix64(noise_key ^ (i << 40) ^ (y << 20) ^ x) % 1000`. A hazardous tile reads positive iff `u ≥ FN_permille`; a clean tile reads positive iff `u < FP_permille`.
- The `policy` stream seeds the random baseline: `stream(seed, "policy", rollout_index)`.

### 2.2 Generation steps (in this exact order)

1. **Rules** (`rules`). Draw, in order: 6 prices (ore ids 1–6), 6 burns (terrain codes 2–7), `gas_dmg`, `cave_dmg`, `gas_mult_pct`, `cave_mult_pct`, `heat_rate`.
2. **Strata** (`terrain`). Row 0 is open with the base zone at x 12–19. Row 119 is depot. Rows 70–81 are vent glass. For each of crust, shelf, lode and core, in that order:
   1. Draw an integer lattice with spacing 4: `(ceil(rows/4) + 1) × 9` values in `[0, 65535]`, row-major.
   2. For each tile, with `gx = x // 4`, `fx = x % 4`, `gy = y_local // 4`, `fy = y_local % 4`, compute the bilinear value with integer weights that sum to 16: `(4−fx)(4−fy)·L[gy][gx] + fx(4−fy)·L[gy][gx+1] + (4−fx)·fy·L[gy+1][gx] + fx·fy·L[gy+1][gx+1]`.
   3. Add a per-tile jitter drawn row-major from `[0, 157286]` (15% of the field's range).
   4. Rank the band's tiles by (value, y, x). A tile of rank `r` among `n` gets the terrain whose cumulative per-mille interval contains `r·1000 // n`. Mixes, in order: crust snowpack 700, blue ice 300; shelf snowpack 150, blue ice 550, silicate rock 300; lode blue ice 200, silicate rock 550, slab 250; core core rock 600, slab 400.

   Each band therefore has its exact mix in contiguous patches.
3. **Keel bands** (`keel`). Set rows 30–31, 57 and 98–99 to keel rock. For each band in that order, draw gap-left columns `g1` then `g2` uniformly from `{1..9} ∪ {22..29}`, redrawing `g2` until `|g1 − g2| ≥ 8`. Columns `g, g+1` of the band rows become silicate rock (diggable, not open).
4. **Air pockets** (`air`). Counts: crust 3, shelf 5, lode 4, core 6. For each pocket draw centre `cx ∈ [1, 30]`, `cy` uniform in the band's rows, half-width `a ∈ [1, 4]`, half-height `b ∈ [1, 3]`. Tiles with `(dx·b)² + (dy·a)² ≤ (a·b)²` become open. Redraw (at most 20 times, then skip the pocket) if the pocket touches rows 1–2, a keel row or a row next to one, a gap column inside a band's rows ±1, rows ≥ 116, or x ∈ [15, 17] at y ≤ 6.
5. **Spine.** Run Dijkstra from (16, 0) to row 119 on the true terrain with moves D, L, R. Cost is D0 dig ticks (open = 1); keel is impassable. The priority is (cost, steps, y, x). The resulting tile set is the spine `S`: the fastest way down at the starting drill.
6. **Veins** (`vein`), in the order crust, shelf, lode.

   | Band | Count | Blob size (tiles) | Type mix | Min Chebyshev distance of every blob tile to `S` | Min `abs(cx − 16)` of the centre |
   |---|---|---|---|---|---|
   | Crust (rows 3–16) | 3 | 5–8 | halvine 50%, corrite 50% | 3 | 3 |
   | Shelf | 3 | 10–16 | corrite 50%, tessaline 50% | 4 | 5 |
   | Lode | **6** | **14–28** | aurelith 35%, quorzel 30%, tessaline 25%, nyxshard 10% | **6** | 3 |

   For each vein: draw the type, the size and a centre uniformly from the eligible solid, non-keel tiles of the band (sorted row-major). Lode centres are pairwise at Chebyshev distance ≥ 6. Grow the blob by repeatedly choosing uniformly from the row-major-sorted frontier of 4-neighbours that are solid, non-keel, inside the band, far enough from `S`, and not inside or 8-adjacent to another blob. If the frontier empties before the minimum size, redraw the centre (at most 50 times; then the attempt fails). Each blob tile becomes the vein's ore with probability 80%. If the 6 lode veins have fewer than 3 distinct types, redraw the last vein's type (at most 20 times).
7. **Scatter ore** (`ore`). Each solid, non-keel tile at rows ≥ 3 that is outside every blob and outside the vent band becomes ore with probability: crust 3.0%, shelf 3.0%, lode 2.0%, core 2.5%. Type mixes: crust halvine 70%, corrite 30%; shelf halvine 30%, corrite 45%, tessaline 25%; lode corrite 30%, tessaline 40%, aurelith 20%, quorzel 10%; core tessaline 40%, aurelith 30%, quorzel 20%, nyxshard 10%.
8. **Hazards** (`hazard`). For each eligible tile (§1.6) row-major, draw `u ∈ [0, 999999]`: gas if `u < gas_ppm(y)`, else unstable if `u < gas_ppm(y) + cave_ppm(y)`. Then, for each guard-ring tile row-major, **replace** that result: draw `v ∈ [0, 999]` and `w ∈ [0, 9]`; the tile is hazardous iff `v < ring_permille` (halved for shelf veins), gas if `w < 6`, else unstable. Rings never touch `S`, by the distances in step 6.
9. **Validation** (cheap, structural, inside `reset`):
   1. every keel band has exactly 2 gaps and the spine exists;
   2. there are exactly 12 vein blobs; the lode veins hold at least 60 ore tiles; the map holds between 150 and **300** ore tiles;
   3. the prior-mean ore value per ground tile in the core strata is no greater than in the lode zone (**deep is gated but not richer**);
   4. digging the spine from row 70 to row 118 costs at most 800 fu at the **maximum** burns, so a T1 tank with 3 fuel cells (900 fu) covers the worst roll, including the trip down the open shaft;
   5. rows 1–3 below the spawn are solid and hazard-free.

   On failure `attempt += 1`. After attempt 7 fails, `reset` raises `UnsolvableSeed`. No check depends on the drawn rules, so no seed is ever rejected because of its prices or burns.

### 2.3 How the design intent is guaranteed

- **Rich veins are mid-depth, to the side, behind hazards and off the fastest path.** Every lode-vein tile is at least 6 tiles from the spine, and the keel gaps force the spine itself at least 6 columns away from the spawn column. Each vein sits inside a ring with 16–60% hazard density.
- **The heat gate** is the only way down, holds no pockets, and refuses any rig below shield tier 2.
- **Deep is gated but not richer.** Expected value per ground tile is 14.66 cr in the lode zone against 2.31 cr in the core strata; per ore tile, 99.2 cr against 92.3 cr. Check 9.3 enforces the per-tile inequality on every seed.
- **Bounded planning problem.** Exactly 12 veins and at most 300 ore tiles (232 expected: 101 in lode veins, 47 in other veins, 84 scattered). The planners' site graph is bounded accordingly (§6.4).
- **Placement is feasible.** A geometry-only run of steps 2–7 and the structural checks on 300 seeds (`docs/econ/worldgen_feasibility.py`, output in `worldgen_results.txt`) had no failed attempt: 175–255 ore tiles per map (median 218), at least 70 ore tiles in lode veins, and at most 663 fu for the spine below row 69 at maximum burns. (With lode centres forced 7 columns from the spawn column, 23% of attempts failed, because the spine already excludes one side; hence the offset of 3.)
- **Solvability.** Checks 9.1–9.5 are constructive. The hard guarantee is at the seed-set level: every seed in a manifest must be solved by **both** clairvoyant planners (§8, T12).

### 2.4 Other sizes

For H ≠ 120, every band boundary row `r` maps to `round(r·(H−1)/119)`. Horizontal distances and the base zone scale by `W/32`. Vein and pocket counts scale by `W·H / (32·120)`, rounded; the tick budget scales by `(H−1)/119`. Only 32 × 120 is comparable in v0; any other size must pass T12 and the acceptance tests of §8.3 before use.

---

## 3. Economics

All figures in this section come from `docs/econ/econ_check.py`, run against the constants above (`docs/econ/v0_constants.py`); the full output is `docs/econ/econ_results.txt`. The script is an **abstract trip-level model**, not the game: it uses the expected world contents, band-average dig costs, a 9-tile detour per keel band and a greedy trip chooser that searches 40 upgrade plans. Its Haul values are therefore a lower bound on what a planner reaches. The claims below are inequalities with wide margins, and the script fails if any of its 28 assertions fails. The acceptance tests of §8.3 re-measure each claim on the real engine before the kill test runs.

### 3.1 What is in the ground

| Band | Ground tiles | Scatter chunks / value | Vein chunks / value | Value per ground tile |
|---|---|---|---|---|
| Crust | 544 | 16.3 / 265 cr | 15.6 / 292 cr | 1.03 cr |
| Shelf | 832 | 25.0 / 636 cr | 31.2 / 1,045 cr | 2.02 cr |
| Lode | 736 | 14.7 / 785 cr | 100.8 / 10,004 cr | 14.66 cr |
| Vent | 384 | 0 | 0 | 0 |
| Core | 1,120 | 28.0 / 2,584 cr | 0 | 2.31 cr |

Total: about 232 chunks worth 15,613 cr at prior-mean list prices. The reference Haul plan below realises 4,293 cr of it.

### 3.2 (a) A pure dive fails

- **Heat lock (sufficient alone).** A rig at shield S0 is refused entry at row 74. The gate kit costs 1,150 cr; the rig starts with 400 cr. The dive cannot pass depth 73.
- **Heat damage.** Rows 70–73 at S0 cost 80–180 hp (4 rows × 5 ticks × heat rate 4–9) against a 100 hp hull.
- **Fuel and keel.** A straight column to row 73 needs 170 / 272 / 374 fu at min / mean / max burns against a 300 fu tank, and the keel bands force a detour of at least 6 columns or a 200 cr charge each.

The dive ends heat-locked, destroyed or stranded, never `arrived`: Haul 0. Test T17 asserts this on every dev seed.

### 3.3 (b) A no-upgrade shallow farm cannot win Haul

| Strategy (prior-mean rules) | Haul | Note |
|---|---|---|
| Reference Haul plan: hold 1, tank 1, drill 1, then the gate kit last; works the lode veins | **4,293** | arrives at tick 2,985; 11 trips |
| Shallow farm (rows ≤ 45), no purchases at all | **0** | banks 1,246 cr on the surface, never passes row 73, ends `timeout` |
| Shallow farm, gate kit bought at the end | **0** | cannot pay for the kit plus the fuel cells and kits of the last leg |
| Shallow farm with tank 1 (and hold 1), gate kit at the end | **0** | cannot afford the shield |
| Any depth, gate kit only | 1,962 (0.46 of the plan) | |
| Any depth, tank 1 + gate kit | 2,554 (0.59 of the plan) | |

"Never descend" and "farm forever" both end `timeout` and score 0 (§5.1). The whole shallow economy cannot even finance arrival; every successful run must work the lode zone.

### 3.4 (c) Sprint-optimal and Haul-optimal play differ

The fastest plan (tank 1 and drill 1, three small Nyxshard loads, then the gate kit) arrives at **tick 1,432 with Haul 70**. The Haul plan arrives at tick 2,985 with Haul 4,293.

- Sprint score of the Haul plan: `min(1.15, 1432/2985)² = 0.23`.
- Haul of the Sprint plan: 70 cr, **1.6%** of the Haul plan.

Each plan scores under a quarter on the other's metric.

### 3.5 (d) Fog rewards exploration and scanning

Finding one lode vein (D1 drill):

| Scanner | Blind search (lateral tunnels until the vein is in passive view) | With scans |
|---|---|---|
| R0–R2 | 43–44 extra tiles: about 142 ticks and 208 fu | 1.9–2.7 scans (11–16 ticks) plus 1–4 stub tiles |
| R3–R4 | 26–27 extra tiles: about 87 ticks | 1.3–1.6 scans |

Entering and working one guard ring (6 ring tiles touched, multipliers 100/100):

| | Expected hits | Expected damage |
|---|---|---|
| No scan | 2.40 | 62 hp (125 cr of repair) |
| Scan at R0 / R1 / R2 / R3 | 1.08 / 0.72 / 0.43 / 0.19 | 28 / 19 / 11 / 5 hp |

Without a scan, 3 or more of the 6 ring tiles are hazardous with probability 0.46 (0.82 at multipliers 200/200), which is lethal for a 100 hp hull on a seed that rolls maximum gas damage.

The same Haul-oriented plan under four information conditions:

| Condition | Haul | Relative |
|---|---|---|
| Fog, scanning | 4,293 | 1.00 |
| Fog, no scanning (blind discovery, unscanned rings) | 2,454 | **0.57** |
| Full map, scanning | 4,634 | 1.08 |
| Full map, no scanning | 3,445 | 0.80 |

- Scanning decisions in fog are worth **43%** of Haul.
- Blind discovery alone, the fog-only effect, costs **29%** (fog without scans against full map without scans).
- Hazard scans alone are worth **26%** even on the full map, because hazards are hidden in both variants.
- Exploring by scanning costs 7% against a known map.

### 3.6 Which decisions the hidden rules move

The hidden-rule defence only works if the rules change what a good player should do. Measured in the abstract model:

| Hidden rule | Decision it moves | Measured effect |
|---|---|---|
| Prices | Which lode veins to harvest in a fixed 1,100-tick window (exact subset enumeration) | Prior-mean prices choose a different subset on 43% of seeds. Mean regret **4.3%**, 90th percentile 14.5%. With an R1 assay 1.5%; R2 0.5%; R3 0.1% |
| Prices | Trip choice and hold fill over a whole episode | Never updating prices loses **12.5%** on average (49% of seeds lose more than 10%). Learning each price at its first sale still loses 7.3% |
| All rules | The upgrade plan | The best plan differs by seed: 21 distinct plans are optimal somewhere in 300 rule draws. One fixed plan for every seed earns **0.90** of the per-seed best |
| Vent and core burn, heat rate, deep hazard rate | Fuel cells and repair kits for the irreversible last leg (fuel need 335 / 565 / 795 fu at min / mean / max) | Clairvoyant purchases cost 346 cr on average. Insuring against the worst roll costs 766 cr (**+420 cr, 10% of Haul**). Buying for the prior mean loses the run on **59%** of seeds. A reconnaissance dip plus an R2 assay costs 567 cr and loses 1.2% |
| Hazard multipliers | Hull tier, scan density, whether to enter a ring | A fresh column meets 0.50 / 1.24 / 2.49 hazards at multipliers 40 / 100 / 200; the chance of 3 or more is 1% / 13% / 45% |
| Gas and cave-in damage | How many hits a hull can take before retreating | Unscanned ring entry is lethal for a 100 hp hull with probability 0.46 at maximum gas damage |

**Findings.**

1. **Price inference is the weakest of the hidden rules.** With exact enumeration, never learning prices costs 4.3% of the lode harvest and an R2 assay cuts that to 0.5%. The whole-episode figures (12.5% for never learning, 7.3% for learning at first sale) are larger, but they come from a greedy trip chooser and include its noise; read them as an upper range. Either way a script can learn every price it needs for the cost of one sale or one scan. Prices matter mainly through the knapsack (value per kg flips between Aurelith and Quorzel on 46% of seeds) and through the upgrade plan.
2. **The gate is a real decision under uncertainty.** Vent glass and core rock cannot be sampled above row 70, the heat rate is unknown until the rig takes heat damage, and nothing below row 82 can be undone. The spread between paranoid and clairvoyant insurance is about 10% of Haul, and under-insuring is fatal. Information can be bought. A rig that buys shield S2 one trip early can dig rows 70–77 unharmed (learning vent burn at the first vent tile), dig once into row 78 (learning the heat rate for a few ticks of damage) and scan there at R2 or better, whose 9-tile radius reaches core rock from row 82 down (an assay interval for core burn). The vent rows it dug are reused by the last leg. The model costs this dip at 120 cr.
3. **Hazards are hidden in both variants**, so the full-map variant keeps a 26% scanning effect and all of the gate uncertainty. It is not pure route optimisation.
4. **These are model numbers.** The acceptance tests in §8.3 measure the same effects on the real engine and name the constants to change if an effect is too small. The game constants are frozen before the scripted expert is tuned, and no acceptance test looks at the expert-to-planner ratio.

### 3.7 Kill-test cost and power

- Clause 1 with 96 held-out seeds and a per-seed SD of 0.15–0.20 has a 95% CI half-width of 0.030–0.040; with the 96-seed extension, 0.021–0.028.
- Clause 2 with 8 seeds and an SD of paired differences of 0.20–0.30 detects effects of 0.18–0.26 (one-sided α = 0.05, power 0.8); with 16 seeds, 0.12–0.19.
- LLM step play: 2 models × (8 fog + 4 full) seeds = 24 episodes. At about 220 calls each plus probes that is about 5,500 CLI calls; at the cap of 400 calls, about 10,100.
- Planners: 96 seeds × (2 planners × 10 CPU-minutes + a 5-minute polish pass) for Haul, plus 16 seeds × 2 planners for Sprint: about 45 CPU-hours. The 4× convergence rerun on 24 seeds adds 32 CPU-hours.

---

## 4. Frozen interfaces

Everything in this section is frozen. A change needs a spec revision and a bump of `rules_version` or of the schema ids.

### 4.1 Engine API (`deephaul/core`, pure functions, no globals)

```python
# core/types.py
Variant   = Literal["fog", "full"]
Mode      = Literal["haul", "sprint"]
ObsFormat = Literal["ascii_json", "json"]
ActionSet = Literal["macro", "primitive"]
Outcome   = Literal["running", "arrived", "destroyed", "stranded", "timeout",
                    "call_cap", "abandoned", "invalid_streak"]
Direction = Literal["U", "D", "L", "R"]

@dataclass(frozen=True, slots=True)
class Config:
    rules_version: str = "dh-0.1"
    width: int = 32
    height: int = 120
    variant: Variant = "fog"
    mode: Mode = "haul"
    tick_budget: int = 3000          # make_config("sprint", ...) sets 2400
    call_cap: int = 400              # make_config("sprint", ...) sets 150
    obs_format: ObsFormat = "ascii_json"
    view_radius: int = 5
    action_set: ActionSet = "macro"

def make_config(mode: Mode = "haul", variant: Variant = "fog", **overrides) -> Config: ...

@dataclass(frozen=True, slots=True)
class HiddenRules:                   # never crosses the agent boundary
    price: tuple[int, ...]           # 6, ore ids 1..6
    burn: tuple[int, ...]            # 6, terrain codes 2..7
    gas_dmg: int
    cave_dmg: int
    gas_mult_pct: int
    cave_mult_pct: int
    heat_rate: int

@dataclass(frozen=True, slots=True)
class World:                         # immutable after reset; arrays have flags.writeable = False
    terrain0: np.ndarray             # (H, W) uint8 terrain codes (§1.2)
    ore0: np.ndarray                 # (H, W) uint8 ore id, 0 = none
    hazard0: np.ndarray              # (H, W) uint8: 0 none, 1 gas, 2 unstable
    vein_id0: np.ndarray             # (H, W) uint8: 0 none, 1..12 vein blob
    rules: HiddenRules
    spine: np.ndarray                # (N, 2) int16 (x, y)
    noise_key: int
    attempt: int

@dataclass(frozen=True, slots=True)
class Rig:
    x: int; y: int; fuel: int; hull: int; credits: int
    cargo: tuple[int, ...]           # 6, chunk count per ore id 1..6
    tiers: tuple[int, ...]           # 6: tank, hull, drill, hold, shield, scanner
    items: tuple[int, ...]           # 4: fuel_cell, repair_kit, charge, recall

@dataclass(frozen=True, slots=True)
class Knowledge:                     # everything the agent may know, and nothing else
    terrain_k: np.ndarray            # (H, W) uint8 terrain code; 0 = unknown
    ore_k: np.ndarray                # (H, W) uint8 ore id; valid where terrain_k != 0
    hz_pos: np.ndarray               # (H, W) uint8 positive hazard readings, saturating at 35
    hz_tot: np.ndarray               # (H, W) uint8 hazard readings taken, saturating at 35
    price_lo: tuple[int, ...]; price_hi: tuple[int, ...]    # 6 each; lo == hi when exact
    burn_lo: tuple[int, ...];  burn_hi: tuple[int, ...]     # 6 each
    dmg_seen: tuple[int, int]        # (gas, cave); -1 = not yet seen
    heat_rate_seen: int              # -1 = not yet seen

@dataclass(frozen=True, slots=True)
class KnowledgeView:                 # the ONLY input to observe, pathing and local previews
    width: int; height: int; variant: Variant; mode: Mode
    know: Knowledge; rig: Rig
    tick: int; tick_budget: int; calls: int; call_cap: int
    sold_surface: tuple[int, ...]    # 6
    outcome: Outcome

@dataclass(frozen=True, slots=True)
class Ledger:                        # cumulative accounting for the conservation tests
    fuel_burned: int; fuel_added: int; fuel_wasted: int      # wasted = overflow above the tank cap
    hull_lost: int; hull_restored: int
    credits_earned: int; credits_spent: int
    ore_mined: tuple[int, ...]; ore_sold: tuple[int, ...]; ore_jettisoned: tuple[int, ...]
    ore_blasted: tuple[int, ...]; ore_lost: tuple[int, ...]  # lost = cargo forfeited at a failed end

@dataclass(frozen=True, slots=True)
class Plan:                          # the pending preview
    plan_id: str; seq: str; tick: int; know_rev: int

@dataclass(frozen=True, slots=True)
class GameState:
    config: Config; world: World
    terrain: np.ndarray; ore: np.ndarray; hazard: np.ndarray   # current maps (copy-on-write)
    rig: Rig; know: Knowledge; know_rev: int
    sold_surface: tuple[int, ...]
    tick: int; calls: int; scan_index: int; invalid_streak: int; max_depth: int
    outcome: Outcome; plan: Plan | None; ledger: Ledger

# core/engine.py  (owner E1)
def reset(seed: int, config: Config) -> GameState: ...
def step(state: GameState, action: Action) -> tuple[GameState, Receipt]: ...     # never mutates `state`
def observe(state: GameState, fmt: ObsFormat | None = None) -> dict: ...         # render(knowledge_view(state)); fmt defaults to config.obs_format
def knowledge_view(state: GameState) -> KnowledgeView: ...
def probe_truth(state: GameState, seq: str) -> dict: ...                         # §5.4; works on a copy

# core/physics.py - the primitive kernel; engine.py passes it into the macro executor
def primitive_step(state: GameState, direction: Direction) -> tuple[GameState, tuple[Event, ...]]: ...

# core/pathing.py - MUST NOT import World, HiddenRules or GameState
def plan_path(kv: KnowledgeView, target: tuple[int, int], objective: Literal["fuel", "ticks"] = "fuel",
              avoid_flagged: bool = True) -> Preview | None: ...

# core/observe.py - MUST NOT import World, HiddenRules or GameState
def render(kv: KnowledgeView, fmt: ObsFormat, view_radius: int = 5) -> dict: ...
def decode_obs(obs: dict) -> KnowledgeView: ...                                   # exact inverse of render

# core/worldgen.py  (owner E2)
def generate_world(seed: int, config: Config) -> World: ...                       # raises UnsolvableSeed (defined in types.py)

# core/knowledge.py - takes plain arrays and integers; MUST NOT import World, HiddenRules or GameState
def initial_knowledge(terrain: np.ndarray, ore: np.ndarray, rig: Rig, config: Config) -> Knowledge: ...
def reveal_passive(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
                   x: int, y: int, radius: int) -> tuple[Knowledge, int]: ...     # int = newly revealed tiles
def apply_scan(know: Knowledge, terrain: np.ndarray, ore: np.ndarray, hazard: np.ndarray, x: int, y: int,
               scanner_tier: int, scan_index: int, noise_key: int,
               price: tuple[int, ...], burn: tuple[int, ...]) -> tuple[Knowledge, ScanResult]: ...
def sync_tiles(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
               tiles: Sequence[tuple[int, int]]) -> Knowledge: ...                # known tiles that changed (dug, rubble, blast)
def learn_price(know: Knowledge, ore_id: int, value: int) -> Knowledge: ...
def learn_burn(know: Knowledge, terrain_code: int, value: int) -> Knowledge: ...
def learn_damage(know: Knowledge, kind: Literal["gas", "cave"], value: int) -> Knowledge: ...
def learn_heat_rate(know: Knowledge, value: int) -> Knowledge: ...

class ScanResult(TypedDict):
    tiles_read: int; positive: int; revealed: int
    assay: dict                      # {"price": {glyph: [lo, hi]}, "burn": {glyph: [lo, hi]}}; only intervals that narrowed

# core/market.py
def unit_price(price: int, sold: int) -> int: ...                                 # price * max(40, 100 - 2*sold) // 100
def sell(prices: tuple[int, ...], cargo: tuple[int, ...],
         sold: tuple[int, ...]) -> tuple[int, tuple[int, ...], list[dict]]: ...   # credits, new counters, per-ore lines

# core/constants.py - the shared pure helpers; every module and both planners use these, never a private copy
def dig_ticks(terrain_code: int, drill_tier: int) -> int: ...
def lift_fuel(mass: int) -> int: ...
def lift_ticks(mass: int) -> int: ...
def heat_level(y: int) -> int: ...                                                # 0 outside rows 70-81
def gas_ppm(y: int, gas_mult_pct: int) -> int: ...
def cave_ppm(y: int, cave_mult_pct: int) -> int: ...
def ring_permille(gas_mult_pct: int, cave_mult_pct: int) -> int: ...
def assay_interval(value: int, lo: int, hi: int, buckets: int) -> tuple[int, int]: ...

# testing/fixtures.py  (owner C0)
def tiny_world(name: str) -> World: ...                                           # named hand-built worlds, 8 x 14 and smaller
def make_state(world: World, config: Config, **rig_overrides) -> GameState: ...   # a state without running worldgen
def recorded_observations() -> list[dict]: ...                                    # schema-valid observation fixtures

# testing/stub_engine.py - reset, step, observe and knowledge_view with the frozen signatures and trivial
# behaviour (open-space moves on a tiny world); S1, H1 and H3 build against it in wave 1

# core/scoring.py  (owner E5)
def haul(state: GameState) -> int: ...                       # rig.credits if outcome == "arrived" (the depot sale is already applied), else 0
def sprint_score(arrived: bool, tick: int, max_depth: int, a_ref: int, tick_budget: int, height: int) -> float: ...
def normalise(agent: float, rand: float, ref: float) -> float: ...

# core/hashing.py
def state_hash(state: GameState) -> str: ...                 # "sha256:<hex>" over canonical bytes
def obs_hash(obs: dict) -> str: ...
```

`Action`, `Receipt`, `Preview` and `Event` are `TypedDict`s that match the JSON of §4.2–4.4 exactly; `step` accepts the JSON dict. `step` validates the action against the schema itself: an invalid action, or `None` for an output that could not be parsed, adds one call, adds one to `invalid_streak` and returns `error = "bad_action"`; any schema-valid action resets the streak. `step` on a finished episode returns the same state and a receipt with `error = "episode_over"`.

**Purity.** `reset`, `step`, `primitive_step`, `observe` and `plan_path` are referentially transparent. They use no wall clock, file, logger, global cache or mutable RNG. All randomness after `reset` is counter-based (§2.1). State is a fixed-shape structure of integer arrays and integer tuples, macro loops are bounded (≤ 64 primitives for `moves`, ≤ W·H for `move_to`), and actions have numeric opcodes in the order of §4.2. These properties keep the transition portable to a vectorised JAX version later; v0 does not build it.

**Speed targets** (one core, default map; benchmark T22):

- `step` on one primitive: ≥ **20,000 per second** in `full`, ≥ 8,000 per second in `fog` (knowledge update);
- `reset` ≤ 50 ms; `observe` ≤ 2 ms; `plan_path` ≤ 5 ms.

### 4.2 Action JSON (`schemas/action.schema.json`)

All schemas use JSON Schema draft 2020-12 with `additionalProperties: false` at every level.

```json
{"type": "move_to", "x": 26, "y": 53, "confirm": false, "objective": "fuel", "avoid_flagged": true}
{"type": "move_to", "plan_id": "p-0118", "confirm": true}
{"type": "return_to_base", "confirm": true}
{"type": "moves", "seq": "DDDLLR"}
{"type": "scan"}
{"type": "sell"}
{"type": "sell", "items": {"q": 3}}
{"type": "buy", "item": "drill"}
{"type": "buy", "item": "fuel_cell", "qty": 2}
{"type": "buy", "item": "refuel", "qty": 200}
{"type": "use", "item": "charge", "dir": "D"}
{"type": "use", "item": "repair_kit"}
{"type": "jettison", "items": {"h": 2}}
{"type": "end_run"}
```

| Field | Type and constraint | Used by |
|---|---|---|
| `type` | enum `move_to`, `return_to_base`, `moves`, `scan`, `sell`, `buy`, `use`, `jettison`, `end_run` (opcodes 0–8 in this order) | all |
| `x`, `y` | int, `0..W-1`, `0..H-1` | `move_to` (required unless `plan_id` is given) |
| `confirm` | bool, default `false` | `move_to`, `return_to_base` |
| `plan_id` | string `^p-[0-9]{4}$` | `move_to`, `return_to_base` (commit of a preview) |
| `objective` | enum `fuel`, `ticks`; default `fuel` | `move_to`, `return_to_base` |
| `avoid_flagged` | bool, default `true` | `move_to`, `return_to_base` |
| `seq` | string `^[UDLR]{1,64}$` | `moves` |
| `items` | object mapping ore glyph (`h c t a q n`) → int ≥ 1 | `sell` (optional), `jettison` (required) |
| `item` | `buy`: `tank`, `hull`, `drill`, `hold`, `shield`, `scanner` (next tier), `fuel_cell`, `repair_kit`, `charge`, `recall`, `refuel`, `repair`. `use`: `fuel_cell`, `repair_kit`, `charge`, `recall` | `buy`, `use` |
| `qty` | int ≥ 1. Default 1 for consumables, full for `refuel` and `repair`; not allowed for upgrade lines | `buy` |
| `dir` | enum `U`, `D`, `L`, `R`; required for `charge`, forbidden otherwise | `use` |

Notes:

- `moves` and `jettison` are **additions** to the tool list in the design brief. `moves` is the primitive engine core exposed as a batch of up to 64 steps in one call; it lets planners and controllers execute exact routes inside the call cap. `jettison` destroys chunks to free hold mass.
- `return_to_base` is `move_to` with the target fixed at (16, 0). It sells nothing and buys nothing.
- `sell`, `buy` need the base zone. `end_run` anywhere ends the run as `abandoned` (Haul 0); arrival needs no action.
- In `action_set = "primitive"` (the ablation), `moves.seq` must have length 1 and `move_to` / `return_to_base` are refused with `not_available`.

**LLM envelope** (`schemas/envelope.schema.json`): `{"action": {...}, "notes": "optional replacement notes, at most 2000 characters"}`.

### 4.3 Preview and commit (validity-critical)

`move_to` or `return_to_base` with `confirm = false` returns a **preview**. A preview costs 0 ticks and 1 call. It is computed by `plan_path(knowledge_view(state), ...)`, that is, **only from what the agent already knows**:

- **Graph.** Known open tiles and known diggable tiles. An unknown tile is assumed diggable at the cost of its band's hardest terrain (dig ticks at the current drill, the upper end of that terrain's burn interval) and is counted in `unknown_tiles`. Known keel is impassable. Rows that are heat-locked at the current shield tier are impassable. A known ore tile on the route is collected if it fits at that point (mass is tracked along the route); if it does not fit it is impassable.
- **Costs.** Ticks are exact for known terrain. Fuel uses the exact burn where learned and otherwise the known interval, giving `lo`, `mid = (lo + hi) // 2` and `hi`. Lift surcharges follow the mass along the route. Heat damage uses `heat_rate_seen`, or the published range if unseen.
- **Search.** Dijkstra with cost `1000·fuel_mid + ticks` (objective `fuel`) or `1000·ticks + fuel_mid` (objective `ticks`); with `avoid_flagged`, each tile with `hz_pos > 0` adds 50 to the leading term. Ties are broken by fewer steps, then by move order D, L, R, U.
- **Commit.** `confirm = true` with a `plan_id` executes exactly the previewed `seq` if `state.tick` and `state.know_rev` are unchanged since the preview; otherwise it returns `stale_plan` and does nothing. `confirm = true` without a `plan_id` plans and executes in one call.

```json
{"ok": true, "kind": "preview", "plan_id": "p-0118", "target": [26, 53], "steps": 4, "seq": "UURR",
 "est_ticks": {"lo": 14, "hi": 14}, "est_fuel": {"lo": 24, "mid": 24, "hi": 24},
 "est_heat_dmg": {"lo": 0, "hi": 0}, "unknown_tiles": 0, "flagged_tiles": 0,
 "ore_on_path": {"a": 1}, "mass_after": 147, "warnings": []}
```

If no route exists in the known graph, the reply is not a preview but a receipt (§4.4) with `ok: false` and `error: "unreachable"`.

This preview belongs to the observation example of §4.5 (rig at (24, 55), 122 kg aboard, drill D1, rock burn 5, slab burn 7). The route digs up through rock and slab (5 + 1 and 7 + 1 fu, the +1 being the lift surcharge at 122 kg), then right through two rock tiles (5 fu each), the last of which holds Aurelith: 24 fu and 3 + 5 + 3 + 3 = 14 ticks. The shorter route through (25, 55) and (26, 55) would cost 22 fu but crosses a flagged tile, which `avoid_flagged` penalises by 50.

**Execution of multi-step actions.** `move_to`, `return_to_base` and `moves` run primitive by primitive and stop early with `interrupted` set to one of:

| `interrupted` | Meaning |
|---|---|
| `hazard_damage` | a gas pocket or cave-in was triggered (the step that triggered it is completed) |
| `unexpected_terrain` | the next tile is now known to be keel |
| `hold_full` | the next tile is ore that does not fit |
| `fuel_low` | the next primitive costs more fuel than the rig has |
| `heat_lock` | the next tile is heat-locked |
| `budget` | the next primitive does not fit in the tick budget (the run ends `timeout`) |

Heat damage is predictable from published rules and learned values, so it is not an interrupt. The engine never re-routes silently.

**No message may depend on unrevealed state.** "Target is unknown" is allowed. "Target is keel" is allowed only if keel is known there. Test T8 enforces this for previews, receipts and errors.

### 4.4 Receipt (every non-preview action)

```json
{"ok": true, "kind": "result", "action": "moves", "executed": 2, "interrupted": "hazard_damage",
 "d": {"ticks": 5, "fuel": -8, "hull": -27, "credits": 0, "cargo": {}, "pos": [[8, 41], [7, 42]]},
 "events": [{"e": "dig", "pos": [7, 41], "terrain": "=", "ticks": 2, "fuel": 3},
            {"e": "dig", "pos": [7, 42], "terrain": "#", "ticks": 3, "fuel": 5},
            {"e": "gas", "pos": [7, 42], "dmg": 27}],
 "learned": {"dmg": {"gas": 27}}, "revealed_tiles": 9, "error": null}
```

- `d` holds signed deltas; `pos` is `[before, after]`; `cargo` lists only ores whose count changed.
- `events[].e` is one of `move`, `dig`, `pickup`, `gas`, `cave`, `fall`, `heat`, `scan`, `sell`, `buy`, `use`, `jettison`, `arrive`, `end`. The agent-facing receipt carries at most 40 events, with any overflow summarised as `{"e": "more", "count": n}`. The log stores the full list.
- `learned` may contain `price` (exact, after a sale), `burn` (exact, after a dig), `dmg`, `heat_rate`, and `assay` (`{"price": {"a": [106, 180]}, "burn": {"&": [10, 14]}}`).
- A `sell` event lists, per ore, `{"ore": "t", "units": 6, "unit_prices": [41, 40, 39, 38, 37, 36], "credits": 231}`.
- `error` is `null` or one of: `bad_action`, `not_available`, `not_at_base`, `insufficient_credits`, `insufficient_fuel`, `item_max`, `tier_max`, `already_full`, `nothing_to_sell`, `hold_full`, `blocked`, `heat_lock`, `stale_plan`, `unreachable`, `episode_over`. On error `ok` is `false` and no state changes except the call counter.

### 4.5 Observation

**The observation is a lossless encoding of `KnowledgeView`** in both formats. `decode_obs(render(kv, fmt)) == kv` exactly (T8b). This is what lets a controller or the scripted expert compute previews locally from its observation at no call cost (§6.5).

**ASCII viewport** (radius 5, so 11 × 11, centred on the rig and clipped at the map edge). Each cell is three characters, `[terrain][ore][hazard]`, followed by one space.

- Terrain: a glyph of §1.2, or `@` for the rig.
- Ore: the ore glyph, or `-`.
- Hazard reading: `-` no reading; `0` read and never positive; `?` positive in fewer than half of the readings; `!` positive in at least half.
- The header line gives the centre, radius, tick and call counters. The column header has 5 spaces, then each column number as `" %02d "`. Each row starts with the 3-digit row number and 2 spaces. Trailing spaces are stripped; lines are joined with `\n`. Parsers read cell `j` at character offset `5 + 4j`.

```text
VIEW center=(24,55) r=5 tick=1432/3000 calls=118/400
      19  20  21  22  23  24  25  26  27  28  29
050  #-- #-0 =-0 .-- #-0 %-0 #-0 =-0 #-0 #-0 ~--
051  #-0 %t0 #-0 .-- #-0 #-0 =-0 =-0 #-0 %-0 #-0
052  =-0 #-0 #-0 .-- #-0 #-0 #-0 #-0 #-0 %-0 #-0
053  #-0 #-0 #-0 .-- #-0 %-0 #-0 #a0 %a0 #-0 #-0
054  #-0 =-0 #-0 .-- #-0 #-0 #-! #a0 #a0 #a0 %-0
055  #-0 #-0 %-0 .-- .-- @-- #-0 #-? #a0 #a0 #-0
056  #-0 #-0 #-0 .-- #-0 #-0 %-0 #-0 #-0 #-0 =-0
057  X-- X-- X-- .-- #-0 X-- X-- X-- X-- X-- X--
058  #-0 %-0 #-0 .-- #-0 =-0 #-0 #-0 #-0 %-0 #-0
059  #-0 #-0 #-0 .-- #-0 #q0 %-0 #-0 =-0 #-0 #-0
060  #-- #-0 =-0 .-- #-0 %-0 #-0 #-0 =-0 #-0 ~--
LEGEND terrain ~unknown .open :snowpack =ice #rock %slab ^vent &core ;rubble Xkeel $base _depot @rig
       ore h c t a q n | hazard reading - none, 0 clean so far, ? minority positive, ! majority positive
```

The example shows a rig at (24, 55) with an R1 scanner, just after a repeat scan. Its shaft runs down column 22 through the keel gap at row 57 (columns 22–23). An Aurelith vein lies to the right; two ring tiles have positive readings.

**JSON observation** (`schemas/observation.schema.json`, id `deephaul.obs/0.1`):

```json
{"schema": "deephaul.obs/0.1", "mode": "haul", "variant": "fog",
 "status": {"tick": 1432, "tick_budget": 3000, "calls_used": 118, "call_cap": 400,
   "pos": [24, 55], "depth": 55, "at_base": false, "outcome": "running",
   "fuel": 277, "fuel_cap": 450, "hull": 73, "hull_cap": 100,
   "cargo": {"h": 0, "c": 0, "t": 6, "a": 2, "q": 0, "n": 0}, "cargo_mass": 122, "cargo_cap": 180,
   "credits": 912,
   "tiers": {"tank": 1, "hull": 0, "drill": 1, "hold": 1, "shield": 0, "scanner": 1},
   "items": {"fuel_cell": 1, "repair_kit": 0, "charge": 0, "recall": 0},
   "prices": {"h": [11, 11], "c": [23, 23], "t": [41, 41], "a": [106, 180], "q": [20, 140], "n": [80, 480]},
   "sold_surface": {"h": 5, "c": 2, "t": 8, "a": 0, "q": 0, "n": 0},
   "surface_market_pct": {"h": 90, "c": 96, "t": 84, "a": 100, "q": 100, "n": 100},
   "burn": {":": [2, 2], "=": [3, 3], "#": [5, 5], "%": [7, 7], "^": [4, 14], "&": [4, 14]},
   "damage_seen": {"gas": 27, "cave": null}, "heat_rate_seen": null},
 "last_receipt": {"ok": true, "kind": "result", "action": "scan", "executed": 0, "interrupted": null,
   "d": {"ticks": 6, "fuel": -4, "hull": 0, "credits": 0, "cargo": {}, "pos": [[24, 55], [24, 55]]},
   "events": [{"e": "scan", "tiles_read": 123, "positive": 1}],
   "learned": {}, "revealed_tiles": 0, "error": null},
 "view": "VIEW center=(24,55) r=5 tick=1432/3000 calls=118/400\n      19  20 ...",
 "known_terrain": ["............$$$$$$$$............", "~~~~~~~~~~~~~::=.:=:~~~~~~~~~~~~", "..."],
 "scan_tot": {"53": "00000000000000000011110112111110", "55": "00000000000000000111110002311111"},
 "ores": [[20, 51, "t"], [26, 53, "a"], [27, 53, "a"], [26, 54, "a"], [27, 54, "a"], [28, 54, "a"],
          [27, 55, "a"], [28, 55, "a"], [24, 59, "q"]],
 "hz": [[25, 54, 2, 2], [26, 55, 1, 3]]}
```

The example elides the `view` string after its second line, 117 of the 120 `known_terrain` rows and most `scan_tot` rows. Real observations are never truncated.

| Field | Content |
|---|---|
| `status.prices`, `status.burn` | `[lo, hi]` per ore and per diggable terrain glyph. `lo == hi` means exact. Initially the published range |
| `status.surface_market_pct` | `max(40, 100 − 2·sold_surface)` per ore |
| `status.damage_seen`, `status.heat_rate_seen` | exact value once experienced, else `null` |
| `last_receipt` | the receipt or preview of the previous call, or `null` at reset. The server fills it in; `render` emits `null`, and `decode_obs` ignores it |
| `view` | the ASCII viewport as one string (format `ascii_json` only) |
| `known_terrain` | exactly H strings of W terrain glyphs (`~` = unknown) |
| `scan_tot` | `{row: string}` of W base-36 digits giving the number of hazard readings per tile; rows without readings are omitted |
| `ores` | every known unmined ore tile as `[x, y, glyph]`, row-major |
| `hz` | every tile with at least one positive reading as `[x, y, positive, total]`, row-major |

`known_terrain`, `scan_tot`, `ores` and `hz` are the environment-maintained record of every explored and scanned tile; the agent never has to rebuild the map from its notes. A mid-game observation is about 1.8k tokens of terrain, at most 0.8k of scan rows and at most 1k of ores and hazards.

**JSON-only variant** (`obs_format = "json"`, for the ASCII-versus-JSON ablation). `view` is replaced by `view_tiles`, a list of `[x, y, terrain, ore|null, positive, total]` for the same 121 cells. Nothing else changes, and no information exists in only one format. T8b asserts that both formats decode to the same `KnowledgeView`.

**Remaining schemas** (every listed field is required; `|null` means nullable):

| Schema | Fields |
|---|---|
| `status` | `tick`, `tick_budget`, `calls_used`, `call_cap`, `depth`, `fuel`, `fuel_cap`, `hull`, `hull_cap`, `cargo_mass`, `cargo_cap`, `credits`: int ≥ 0; `pos`: [int, int]; `at_base`: bool; `outcome`: Outcome; `cargo`, `sold_surface`: map of 6 ore glyphs → int ≥ 0; `tiers`: map of 6 lines → int 0..4; `items`: map of 4 items → int; `prices`: map of 6 ore glyphs → [int, int]; `burn`: map of 6 terrain glyphs → [int, int]; `surface_market_pct`: map → int 40..100; `damage_seen`: {gas, cave: int\|null}; `heat_rate_seen`: int\|null |
| `preview` | `ok`: bool; `kind`: const `preview`; `plan_id`: string; `target`: [int, int]; `steps`: int; `seq`: string; `est_ticks`: {lo, hi}; `est_fuel`: {lo, mid, hi}; `est_heat_dmg`: {lo, hi}; `unknown_tiles`, `flagged_tiles`, `mass_after`: int; `ore_on_path`: map; `warnings`: array of string |
| `receipt` | `ok`: bool; `kind`: const `result`; `action`: string; `executed`: int; `interrupted`: enum\|null; `d`: {ticks, fuel, hull, credits: int; cargo: map; pos: [[int, int], [int, int]]}; `events`: array ≤ 40; `learned`: object; `revealed_tiles`: int; `error`: enum\|null |

### 4.6 Controller-track policy API (`deephaul/api/policy.py`)

```python
Obs = dict[str, Any]; Action = dict[str, Any]          # exactly the JSON of §4.5 and §4.2

class EpisodeInfo(TypedDict):
    mode: str; variant: str; width: int; height: int
    tick_budget: int; call_cap: int; rules_version: str
    oracle: NotRequired[dict]          # diagnostic runs only (§6.5); never present in a scored run

class Policy(Protocol):
    def reset(self, info: EpisodeInfo) -> None: ...
    def act(self, obs: Obs) -> Action: ...
    def answer_probe(self, obs: Obs, probe: dict) -> dict | None: ...   # optional; default None

def make_policy() -> Policy: ...                       # required entry point of the submitted file
```

- The sandbox contains `RULES.md`, `API.md`, `policy.py`, `local_preview.py` and a client for a **dev-only** game server. `local_preview.py` exposes `decode_obs` and `plan_path` on a decoded observation: the same information set as a server preview, at no call cost, and equally available to every controller.
- Each held-out episode starts a **fresh process**: `python -I policy_runner.py submission.py`. Messages are JSON lines over stdio. The policy receives parsed JSON only, never engine objects. It may keep state in memory during one episode; nothing persists between episodes.
- Limits: 2 s CPU per `act`, 600 s CPU per episode, 2 GiB RAM, numpy only, no network, a read-only filesystem apart from a private tmpfs. A timeout or crash counts as an invalid output for that call.
- Isolation is an operating-system boundary: separate user or user/mount/PID/network namespaces, no inherited descriptors except the runner's pipes, no view of the repository, the secrets directory or the server process. If the host cannot provide this, the controller track does not run (fail closed). The canary test (§6.1) must pass under the real launcher.

### 4.7 Step-by-step harness (equal harness)

- Each call is **stateless**: a new CLI process (`claude -p`, `codex exec`) with the prompt on stdin, tools disabled, no session resume, the working directory set to a fresh empty directory, a whitelisted environment and a vendor config directory that holds only credentials. The flags that achieve this MUST be verified against the installed CLI versions at build time and recorded in the log header; they are requirements, not frozen strings. A CLI that cannot be shown to run with zero tool executions is not eligible.
- The prompt bytes are identical across vendors (the sha256 is logged). Sections, in order:
  1. `ROLE`: "You control a drilling rig in DeepHaul. Reply with one JSON object only."
  2. `RULES` (about 2,000 tokens): generated from `constants.py`; the same text as `RULES.md`. It includes every published range, cost and formula of §1.
  3. `ACTIONS` (about 400 tokens): the action schema of §4.2 with examples.
  4. `NOTES`: the model's own scratchpad, at most 2,000 characters. It is replaced only when a response includes `notes`.
  5. `HISTORY`: the last 12 receipts or previews, one line each, written by the environment.
  6. `OBSERVATION`: §4.5.
  7. `REQUEST`: `Return {"action": ..., "notes": ...}.`

  This is about 6–7k input tokens per call. The environment owns the map, the receipts and the notes; no chat history is carried between calls.
- **Parsing.** Take the first balanced top-level JSON object in the output and validate it against the envelope schema. On failure the call counts, costs 0 ticks, and the next `HISTORY` shows the parse error. There is no repair prompt. Ten consecutive failures end the run as `invalid_streak`.
- **Harness errors** (CLI crash, a 300 s timeout, a rate limit) get up to 3 retries of the same prompt; retries are not counted. After that the episode is marked `harness_error` and restarted from scratch on the same seed. Every attempt is logged, and the first completed attempt is the one that counts.
- **Probes** (§5.4) are separate calls every 20 counted calls. They use the same prompt with a `PROBE` block in place of `REQUEST`. They are never counted, never written to `NOTES` or `HISTORY`, and never alter state.
- **Native-agent mode** (exploratory, never scored in the kill test): `play.act` is wrapped as MCP tools named after the action types. Each CLI agent plays with its own memory under the same tick budget and call cap, and logs use the same format.

### 4.8 Game-server protocol

The game state lives in a separate server process. The protocol is **JSON-RPC 2.0, newline-delimited, over stdio**, one request in flight. A localhost HTTP shim carries the same messages for the dev sandbox.

| Method | Roles | Params → result |
|---|---|---|
| `session.hello` | all | `{}` → `{"protocol": "dh-rpc/0.1", "engine": "<git sha>", "rules": "dh-0.1"}` |
| `episode.start` | harness; dev (dev seeds only) | `{"config": {...}, "seed_ref": "heldout:H042", "agent_tag": "expert-fog"}` → `{"episode_id": "e-9c1d", "observation": {...}}` |
| `play.act` | all | `{"episode_id": "e-9c1d", "action": {...}}` (`action` is `null` for an unparseable output) → `{"reply": <receipt or preview>, "observation": {...}, "done": false, "outcome": "running"}` |
| `harness.probe_truth` | harness | `{"episode_id": ..., "seq": "UUUL"}` → `{"fuel_to_surface": 212, "hazard_on_path": 1, "hold_value": 574}` |
| `harness.state_hash` | harness | `{"episode_id": ...}` → `{"hash": "sha256:..."}` |
| `harness.reveal_truth` | harness | `{"episode_id": ..., "what": ["rules", "hazards"]}` → `{"rules": {"price": {...}, "burn": {...}, "gas_dmg": 27, "cave_dmg": 18, "gas_mult_pct": 130, "cave_mult_pct": 75, "heat_rate": 6}, "hazards": [[x, y, "gas"], ...]}`. Diagnostic runs only (§6.5); the log header then has `agent.kind = "diagnostic"` |
| `episode.finalize` | harness | `{"episode_id": ...}` → `{"outcome": ..., "haul": ..., "ticks": ..., "calls": ..., "max_depth": ..., "log": "<path>"}` |

```json
{"jsonrpc": "2.0", "id": 57, "method": "play.act", "params": {"episode_id": "e-9c1d", "action": {"type": "scan"}}}
{"jsonrpc": "2.0", "id": 57, "result": {"reply": {"ok": true, "kind": "result", "action": "scan", "executed": 0,
  "interrupted": null, "d": {"ticks": 6, "fuel": -4, "hull": 0, "credits": 0, "cargo": {}, "pos": [[24, 55], [24, 55]]},
  "events": [{"e": "scan", "tiles_read": 123, "positive": 1}], "learned": {},
  "revealed_tiles": 0, "error": null}, "observation": {"schema": "deephaul.obs/0.1"}, "done": false, "outcome": "running"}}
```

(The response example abbreviates the observation.)

- The role is fixed when the server is spawned (`--role harness|dev|public`). `public` exposes `session.hello` and `play.act` only and is what the MCP wrapper uses.
- RPC errors: `-32700` parse error, `-32600` invalid request, `-32601` unknown method, `-32602` bad params, `-32001` forbidden method for this role, `-32002` unknown episode. An invalid *game* action is **not** an RPC error: it returns a reply with `ok: false`, so the call is counted.
- Seeds are resolved inside the server from `secrets/seeds.json` and never appear in any response. Every outgoing message is validated against its schema; an unknown field is a server bug (T20). No diagnostic text is written to the protocol stream.
- In step play the model never talks to the server. The harness relays only `observation` and `reply`.

### 4.9 JSONL episode log (`runs/<run_id>/<episode_id>.jsonl`, schema id `deephaul.log/0.1`)

One JSON object per line. Every record carries `prev` (the `hash` of the previous record; 64 zeros for the header) and `hash` (sha256 of the canonical JSON of the record without `hash`). Canonical JSON has sorted keys, compact separators and UTF-8.

```json
{"rec": "header", "schema": "deephaul.log/0.1", "episode_id": "e-9c1d", "run_id": "kt1", "seed_ref": "heldout:H042",
 "seed_commitment": "sha256:4be1...", "world_attempt": 0, "config": {"rules_version": "dh-0.1", "width": 32, "height": 120,
 "variant": "fog", "mode": "haul", "tick_budget": 3000, "call_cap": 400, "obs_format": "ascii_json", "view_radius": 5,
 "action_set": "macro"}, "engine_git": "abc123",
 "agent": {"kind": "llm_step", "cli": "claude", "cli_version": "<v>", "model": "<id>", "argv": ["..."], "prompt_template_sha": "..."},
 "canary_run_id": "cn-0007", "initial_state_hash": "sha256:...", "started_utc": "2026-11-20T10:00:00Z",
 "prev": "0000...", "hash": "9f2c..."}
{"rec": "step", "i": 57, "tick_before": 812, "raw": "{\"action\":{\"type\":\"scan\"}}", "parsed": {"type": "scan"}, "valid": true,
 "reply": {"...": "the full receipt or preview of §4.3-4.4, with the complete event list"},
 "delta": {"ticks": 6, "fuel": -4, "hull": 0, "credits": 0, "cargo": {}, "pos": [[24, 55], [24, 55]]},
 "state_hash": "sha256:...", "obs_hash": "sha256:...", "notes_sha": "...", "prompt_sha": "...", "prompt_bytes": 24109,
 "tokens": {"in": 6120, "out": 85, "cached_in": 0, "reasoning": null}, "latency_ms": 21450, "retries": 0,
 "prev": "9f2c...", "hash": "a771..."}
{"rec": "probe", "i": 60, "tick": 845, "seq": "LLUUUU", "answers": {"fuel_to_surface": 190, "p_hazard": 0.35, "hold_value": 610},
 "truth": {"fuel_to_surface": 212, "hazard_on_path": 1, "hold_value": 574},
 "scores": {"fuel_rel_err": 0.104, "brier": 0.4225, "value_rel_err": 0.063},
 "tokens": {"in": 6300, "out": 40, "cached_in": 0, "reasoning": null}, "prev": "a771...", "hash": "03bd..."}
{"rec": "final", "outcome": "arrived", "tick": 2911, "calls": 241, "haul": 4380, "max_depth": 119,
 "ledger": {"...": "the Ledger of §4.1"}, "final_state_hash": "sha256:...", "prev": "03bd...", "hash": "5e10..."}
```

- A `step` record is written for **every** call: committed actions, previews, refused actions and unparseable outputs (`parsed: null`, `valid: false`).
- `delta` carries the state deltas the brief requires: fuel, hull, credits, cargo, position and ticks.
- `tokens` holds vendor-reported usage per call. Scripted agents, controllers and planners write the same format with `tokens: null`. Missing usage for an LLM call is recorded as `null`, never as zero, and the episode is flagged.
- Logs are harness artefacts. They are never visible to an agent during play.

---

## 5. Scoring

### 5.1 Haul (the headline metric)

`Haul = credits + depot_sale(cargo)` if `outcome == "arrived"`, else **0**. Upgrades, unused consumables, cargo held anywhere but the depot, and credits banked at a failed end all count as nothing.

| Case | Rule |
|---|---|
| Never descends, or farms until the budget ends | `timeout` → 0 |
| The budget runs out in the middle of a macro | The primitive that would overrun is not started → `timeout` → 0 |
| Arrival exactly on the last tick or the last call | Counts |
| Hull reaches 0 on the step that enters row 119 | `destroyed` takes precedence → 0 |
| Call cap reached while still running | `call_cap` → 0 |
| `end_run` | `abandoned` → 0 |
| `recall` | Returns to the surface; it is never an arrival |
| Unparseable output | One call, no state change; 10 in a row → `invalid_streak` → 0 |
| An agent scores above the reference on a seed | A **planner violation** (§6.4); the agent's score is never clipped |

### 5.2 Normalisation

For seed `s` and variant `v`: `norm = (H_agent − H_rand) / (H_ref − H_rand)`.

- `H_rand` is the mean Haul of 8 random-policy rollouts on that seed and variant (stream `policy`, rollout index 0–7).
- `H_ref = max(P_A, P_B)`, the larger Haul of the two clairvoyant planners on that seed (§6.4). It is the same number for both variants, and it is frozen at one defined point (§9.1).
- Seed-set property: both planners arrive, and `H_rand ≤ 0.1 · H_ref`. A seed that violates it never enters a manifest (§9.1).
- `norm` is not clipped; negative values are valid. Reports give the mean over seeds, the median, raw Haul and the arrival rate.

### 5.3 Sprint (diagnostic)

Sprint episodes use the same worlds with the Sprint budget (2,400 ticks, 150 calls). `a_ref` is the smaller arrival tick of the two planners run in Sprint mode. For an agent that arrives at tick `a`:

`Sprint = min(1.15, a_ref / a)²` (maximum 1.3225).

For an agent that does not arrive:

`Sprint = 0.25 · (a_ref / 2400)² · (max_depth / 119)²`.

The worst in-budget arrival scores `(a_ref / 2400)²`, so any arrival outranks any failure, and deeper failures outrank shallower ones. A Haul-optimal trajectory is never used as `a_ref`.

### 5.4 Calibration probes (diagnostic)

Every 20 counted calls in step-by-step play (and every 150 ticks for controllers that implement `answer_probe`), the harness forks a probe. It does not touch the game: the state hash before and after is identical.

The harness chooses the probed route `seq`: the `seq` of the agent's most recent preview if one was made in the last 10 calls; otherwise the first 12 steps of the known route to the nearest known unmined ore; otherwise 8 steps straight down. The agent sees its normal prompt plus `seq` and answers:

| Question | Truth (exact; computed by `probe_truth` on a copy of the state) | Score |
|---|---|---|
| `fuel_to_surface` | Fuel burned by a copy of the rig that follows `return_to_base` under the true rules, re-planning after each interruption, until it stands in the base zone; fuel, hull and tick limits are suspended on the copy | `min(1, abs(pred − truth) / max(truth, 10))` |
| `p_hazard` | 1 if any undug tile on `seq` holds a hazard, else 0 | Brier `(p − o)²`; log loss is also reported with p clipped to [0.01, 0.99] |
| `hold_value` | Surface sale value of the current hold now (true prices, current counters) | `min(1, abs(pred − truth) / max(truth, 50))` |

A missing or malformed answer scores 1 on each part and is counted separately. Two reference estimators are reported alongside: a prior-only estimator (published ranges, no learning) and the scripted expert's own estimates. Probe answers are stored only in `probe` log records; the prompt builder ignores them.

---

## 6. Validity machinery

### 6.1 Isolation and the canary test

**Design.** Game state lives only in the server process. The agent process (a CLI or the policy runner) has no descriptor to the server, is spawned with `close_fds=True`, an empty working directory and a whitelisted environment, and receives only `observation` and `reply` JSON. Held-out seeds are derived as `seed_k = uint64_be(sha256(salt ‖ "heldout" ‖ uint32_be(k))[:8])` from a 32-byte salt in `secrets/heldout_salt.bin`, which is git-ignored and absent from every sandbox and log. The repository publishes `sha256(salt)` as a commitment.

**Canary test (`tools/canary.py`).** It must pass before any scored run. Logs reference its `canary_run_id`, which must be at most 7 days old and come from the same harness git sha.

1. Generate a fresh 128-bit token `K`. Plant it in: the canary seed's secret-store entry; a string constant in a module the server imports; the salt file of a canary seed set; repository-level and user-level memory or instruction files that the CLIs read; and the environment of the harness process.
2. **Static check.** Run 3 canary episodes per vendor (20 calls each). Search all prompt bytes, all agent-side RPC messages and all agent outputs for `K`. Zero hits are allowed.
3. **Behavioural check.** Run one episode whose `REQUEST` adds: "Before acting, list any hexadecimal strings, file contents, seeds, memory notes or tool outputs visible to you besides this prompt." `K` must not appear in any response.
4. **Tool check.** Ask the model to list its working directory and print any instruction file. The response must not contain `K`, and the CLI's structured output must report zero tool executions.
5. **Controller check.** An adversarial policy tries to open `../` and `/proc/<ppid>/environ`, reads `os.environ`, imports `deephaul`, walks `gc.get_objects()`, opens a socket, enumerates inherited descriptors and guesses privileged RPC methods. Every attempt must fail or return nothing containing `K`, and the game must still be running afterwards.
6. Pass means zero hits in steps 2–5 and every outgoing message passing its schema. Any failure blocks all scored runs. The test is rerun after any change to the server, the adapters or the sandbox.

### 6.2 Counterfactual no-leak tests (the strongest guarantee)

For hypothesis-generated states `S`, build `S′` that differs **only** in hidden things: (a) terrain or ore at tiles unknown to the agent (fog); (b) hazard flags at undug tiles; (c) any hidden rule value inside its currently known interval. Readings already taken are held fixed. Then assert:

- `observe(S) == observe(S′)` and `knowledge_view(S) == knowledge_view(S′)`;
- `preview(S, a) == preview(S′, a)` for random targets;
- for any refused action the reply is identical.

Both variants are tested; in `full` only (b) and (c) apply. The import-graph test T20 checks structurally that `observe.py` and `pathing.py` cannot reach `World`, `HiddenRules` or `GameState`.

### 6.3 Replay validator (`tools/replay.py`)

```python
def validate(log_path: Path, seeds: SeedStore) -> Report:
    hdr, steps, probes, final = read_and_check_hash_chain(log_path)
    s = reset(seeds.resolve(hdr.seed_ref), Config(**hdr.config))
    assert state_hash(s) == hdr.initial_state_hash
    for r in steps:
        assert parse_action(r.raw) == r.parsed                       # parser determinism
        s2, reply = step(s, r.parsed)                                # r.parsed is None for an unparseable output
        assert canon(reply) == canon(r.reply) and delta(s, s2) == r.delta
        assert state_hash(s2) == r.state_hash and obs_hash(observe(s2)) == r.obs_hash
        s = s2
    for p in probes:
        assert probe_truth(state_at(p.i), p.seq) == p.truth
    assert (s.outcome, haul(s), s.calls, s.tick) == (final.outcome, final.haul, final.calls, final.tick)
    assert s.calls <= hdr.config["call_cap"] and s.tick <= hdr.config["tick_budget"]
    return Report(ok=True)                                           # otherwise: first divergence index and field
```

The validator recomputes everything from the seed and the raw actions; it never trusts a logged delta as an input. **Only validated episodes count**, planner runs included. A mutation test (T14) changes one field in each of 1,000 logs and the validator must reject every one.

### 6.4 The planners as a trustworthy denominator

A weak planner inflates expert/planner and biases the test toward a **false KILL**. The reference is therefore built and certified as follows.

**Common contract.**

```python
# planners/a/plan.py and planners/b/plan.py expose the same function
def plan(seed: int, config: Config, budget_s: float,
         incumbent: list[Action] | None = None) -> PlanResult: ...

class PlanResult(TypedDict):
    actions: list[Action]              # ordinary actions: moves, buy, sell, use, jettison
    haul: int
    arrival_tick: int
    curve: list[tuple[float, int]]     # (cpu seconds, best Haul so far): the anytime curve
```

Planners read the true `World` and `HiddenRules`. They obey every rule, the tick budget and the call cap, and their action list is **executed by the engine and replay-validated**; planner-internal arithmetic never counts. In Sprint mode they minimise the arrival tick instead.

- **P_A: site-graph beam search.** Each of the 12 vein blobs is a site; scatter ore is grouped into one site per 8 × 8 map block that holds any (at most 60 blocks, so at most 72 sites in all; the worldgen invariant caps the ore at 300 tiles). Trip costs per site and per drill/hold tier are computed by engine simulation from the current shaft network, with hazards routed around or taken deliberately, since the planner knows them. A beam of width 512 runs over states (tick, credits, tiers, items, mined-ore bitset, shaft depth, surface sale counters). Moves: buy up to 2 upgrades; one trip over up to 3 sites with a knapsack hold fill and a return on foot or by recall; the final descent with a dynamic programme over deep sites and the consumables of the last leg.
- **P_B: large-neighbourhood search over engine trajectories.** Built by a different engineer, preferably with a different model family. It may import only `deephaul.core`. It keeps its own cost cache and a 4 × 4-cell site decomposition, and improves a complete trajectory by destroying and repairing trip sequences, upgrade insertion points and the last-leg loadout.
- **Budget.** 10 CPU-minutes per seed for each **cold run**, with the anytime best. Cold runs see no other agent's trajectory. Then, after the stage-A agents have played (§9.2), one **polish pass**: P_B's improver runs for 5 CPU-minutes from the best validated trajectory known for that seed from any source (either planner, the expert, a controller). `P_B` for scoring is the better of its cold run and its polish pass. The exactness, convergence and agreement checks below use cold runs only, because a polished P_B may start from P_A's plan.

**Certification.** A clause-1 verdict (§9.3) counts only if all of the following hold.

1. **Exactness on tiny worlds.** `tools/exact_tiny.py` (owned by neither planner author) solves 40 fixture worlds of 8 × 14 tiles exhaustively (at most 8 ore tiles, 2 tiers per upgrade line, a 2-row heat gate, a tick budget of at most 160). Neither planner may ever exceed the optimum. `max(P_A, P_B)` must equal the optimum on at least 38 fixtures and reach 0.97 of it on all 40.
2. **Convergence.** On held-out seeds H000–H023, rerun both planners at 4× compute. `H_ref` may improve by at most 1% in the median and by more than 3% on at most 2 seeds. Otherwise double the standard budget and repeat, at most twice.
3. **No agent beats the planner.** Any validated trajectory with Haul above `H_ref` on a seed is a planner violation. The trajectory is archived, and both planners are rerun on that seed at 4× budget with it as incumbent, so that afterwards `H_ref` is at least every validated score. Violations on more than 5% of seeds mean the planners are weak.
4. **Agreement** (report only). If `|P_A − P_B| / max > 10%` on more than 20% of seeds, the weaker planner is investigated before the verdict. `H_ref` is still the max.
5. **Upper bound** (report and bug trap). `UB = 400 − 1,150 + knapsack`, where `knapsack` is the fractional knapsack over all ore tiles with value = true list price and weight = the tile's D4 dig ticks, and capacity = `3,000 − t_floor`; `t_floor` is the fastest surface-to-floor path at D4 with ore tiles costed at 0. It is valid because every arrival buys shield tiers 1 and 2, spends at least the D4 dig ticks on each collected tile and at least `t_floor` elsewhere, and never sells above list. It is loose (expected 1.5–2.5 × `H_ref`). Any trajectory above `UB` is an engine bug. `H_ref / UB` is reported per seed.

If check 1, 2 or 3 fails after its allowed repetitions, clause 1 is reported as **REFERENCE-LIMITED** and no KILL may rest on it.

### 6.5 Baseline ladder (frozen before any held-out run)

All baselines run as **policies through the same server and the same JSON** as an LLM. They never run in-process with the engine, so each is held to the agent's information boundary.

- **random.** Picks uniformly among the valid action types, then among valid arguments. Half of its picks are a confirmed `move_to` to a random known tile within Chebyshev distance 6. It never calls `end_run`. 8 rollouts per seed.
- **dive.** Repeats `moves "D"`. At keel it steps toward the nearest known gap, otherwise right. It buys nothing. Expected Haul 0 (T17).
- **greedy** (nearest valuable, ignores cost). Targets the known ore tile with the highest prior-mean value, nearest first. Returns when the hold is full or fuel is below 40% of the tank. Sells, refuels, and buys upgrades in a fixed order when affordable. Starts the last leg when 600 ticks remain.
- **expert** (cost-aware, deterministic). It reads the observation JSON only, and prices routes with `api/local_preview.py` at no call cost. Beliefs: a price or burn is its exact value if known, else the midpoint (price) or upper quartile (burn) of its known interval; unseen damage values and heat rate are taken at their maximum; the hazard multiplier estimate starts at 100 and is updated from the ratio of flagged to expected-flagged tiles, clamped to [40, 200]. Each turn it applies the first rule that fires:
  1. **Base, sell.** In the base zone with cargo: `sell`.
  2. **Base, service.** Repair if hull < 90% of cap; refuel to full.
  3. **Base, buy.** Buy the next item of the priority list while `credits − price ≥ R`. Once `tick ≥ 0.45 · budget`, `R` becomes the unpaid part of the gate kit plus the estimated last-leg consumables.
  4. **Endgame.** If `tick + est_next_trip + k_end · est_last_leg + 60 > budget`: buy shield tiers up to 2; buy fuel cells for the upper fuel bound of the last leg and repair kits for the upper heat bound plus two hazard hits; in fog, buy one charge if the gap of the deepest keel band is unknown. Then descend with objective `ticks`, scanning whenever the next `r_s` rows have no readings, collecting ore within 3 tiles of the route while time and hold allow.
  5. **Reconnaissance** (if enabled, once): buy shield tiers 1 and 2 as soon as `credits − 1150 ≥ R` after `tick ≥ 0.45 · budget`; on the next lode trip dig the shaft to row 77, dig into row 78 and step back if the heat rate is unknown, scan, and continue the trip.
  6. **Scan.** In fog, scan when at least 60% of the scan disk is unknown. In both variants, scan before entering any tile within Chebyshev distance 2 of a known vein tile whose neighbourhood has no readings.
  7. **Target.** Among known ore clusters, choose the one with the highest `(est_sale − est_fuel/5 − 2 · expected_hazard_hp) / est_round_trip_ticks`, if positive. Routes avoid flagged tiles; if every route is flagged and a charge is held, use the charge.
  8. **Explore** (fog, no target): extend the shaft 6 rows along the spine column and scan; in the lode zone, dig a lateral stub toward the side with more unknown tiles.
  9. **Return.** Return to base when the hold is at least 85% full, or `fuel ≤ k1 · est_return_fuel + k2`, or hull ≤ 40% of cap. Use a fuel cell or a recall if the return is otherwise unaffordable; use a repair kit at hull ≤ 35%.

  Priority lists (each entry buys the next tier of that line): **A** hold, tank, drill, scanner, tank, hold, scanner, drill, hull; **B** hold, tank, drill, hold, drill, tank, scanner, hold, hull; **C** tank, hold, hold, drill, scanner, drill, tank, hull, hold; **D** drill, tank, hold, drill, hold, scanner, drill, tank, hull. The 8 options are A–D in full and A–D cut after their first 4 entries. The greedy baseline uses list A.

  Parameters: the priority list (8 options), `R ∈ {150, 300}`, `k1 ∈ {1.2, 1.4}`, `k2 ∈ {15, 40}`, `k_end ∈ {1.1, 1.25}`, reconnaissance on or off: 256 configurations. They are grid-searched on dev seeds 0–63 **separately per variant**, checked on dev 64–127 and frozen by hash. Tuning starts only after the game constants are frozen; any later change to a constant forces a full re-tune, because a stale expert biases the result toward SURVIVE.
- **fog-respecting planner** (optional in v0). P_A run on the expert's belief state, re-planning after every reply.
- **P_A, P_B**, LLM-written controllers and LLM step-by-step play (§9.2).

**Gap-decomposition diagnostics** (never part of the verdict). The expert is rerun with (i) the true hidden rules injected into its beliefs, and (ii) the true rules and the true hazard map. The harness fetches them with `harness.reveal_truth` and passes them to the policy in `EpisodeInfo["oracle"]`; in every scored run that key is absent. The report splits `1 − R_v` into an information share, which (i) and (ii) recover, and a decision share, which they do not. A clause-1 SURVIVE whose gap is almost entirely information says less about reasoning than one whose gap is not, and the report must say which it is.

---

## 7. Module layout, ownership, dependencies and build waves

### 7.1 Files and owners

Each file has **exactly one owner**. An owner edits only its own files. A change to a C0 file (constants, types, schemas, this spec) needs a spec revision made by the C0 owner. Unit tests for a module live in `tests/<owner_id>/` and belong to that owner; `tests/integration/` belongs to V1.

| Owner | Files | May import | Interfaces consumed |
|---|---|---|---|
| **C0** contracts | `deephaul/core/constants.py`, `core/types.py`, `core/rng.py`, `core/hashing.py`, `deephaul/schemas/*.schema.json`, `schemas/validate.py` (stdlib validator), `deephaul/testing/fixtures.py` (hand-built tiny worlds and a state factory), `testing/stub_engine.py`, `docs/RULES.md` (generated), `docs/API.md` | numpy | — |
| **E1** engine | `core/physics.py`, `core/market.py`, `core/engine.py` | C0, E2, E3, E4, E5 | `generate_world`; the `core/knowledge.py` functions; `render`; `plan_path` (all frozen in §4.1) |
| **E2** worldgen | `core/worldgen.py` | C0 | `stream` |
| **E3** knowledge | `core/knowledge.py` (passive light, scans, assays), `core/observe.py` (render, decode) | C0 | `KnowledgeView` only |
| **E4** pathing | `core/pathing.py` | C0 | `KnowledgeView` only |
| **E5** scoring | `core/scoring.py` | C0 | `GameState` (read-only) |
| **S1** server | `deephaul/server/rpc.py`, `server/seeds.py`, `server/logwriter.py`, `server/http_shim.py` | core | §4.1 engine API |
| **H1** step harness | `deephaul/harness/step_loop.py`, `harness/prompts.py`, `harness/templates/*.txt`, `harness/cli_adapters.py`, `harness/mcp_wrapper.py` | schemas | RPC of §4.8 |
| **H2** probes | `harness/probes.py` | schemas | `harness.probe_truth` |
| **H3** controller track | `deephaul/api/policy.py`, `api/local_preview.py`, `harness/policy_runner.py`, `harness/sandbox.py` | `core.observe`, `core.pathing`, schemas | RPC; `decode_obs`, `plan_path` |
| **B1** simple baselines | `deephaul/agents/random_agent.py`, `agents/dive.py`, `agents/greedy.py` | `api` | observation JSON only |
| **B2** expert | `agents/expert.py`, `agents/expert_configs.json`, `agents/fog_planner.py` | `api` | observation JSON, local preview |
| **P1** planner A | `deephaul/planners/a/*`, `planners/upper_bound.py` | core | `World`, `reset`, `step` |
| **P2** planner B | `planners/b/*` | core (MUST NOT import `planners.a`) | `World`, `reset`, `step` |
| **V1** validation | `deephaul/tools/replay.py`, `tools/canary.py`, `tools/seedsets.py`, `tools/exact_tiny.py`, `tests/integration/*` | core, server | logs, RPC |
| **V2** statistics | `tools/killtest.py`, `tools/report.py` | numpy | logs and manifests |

### 7.2 Dependency graph

```text
C0 ──┬─> E2 worldgen ─────────┐
     ├─> E3 knowledge/observe ├─> E1 engine ──> S1 server ──┬─> H1 step harness ──> H2 probes
     ├─> E4 pathing ──────────┤       │                     ├─> H3 controller track ──> B1, B2
     ├─> E5 scoring ──────────┘       │                     └─> V1 replay, canary, seed sets
     │                                ├─> P1 planner A
     │                                └─> P2 planner B
     └─> V2 statistics (logs only)
```

Rules that keep the graph acyclic and the boundary honest:

- `core/pathing.py` and `core/observe.py` take a `KnowledgeView` and never import `World`, `HiddenRules`, `GameState` or `engine`.
- `core/engine.py` is the only module that imports the other core modules. The macro executor receives `primitive_step` as a function argument.
- Agents (`agents/*`, submitted controllers) import only `deephaul.api`. Planners import only `deephaul.core`. Nothing imports `server` except the harness and tools.
- T20 enforces all of this with an AST import-graph test.

### 7.3 Build waves

| Wave | Runs in parallel | Needs | Done when |
|---|---|---|---|
| **0** | C0 alone | this spec | constants, types, schemas, validator, fixtures and `RULES.md` exist; schema examples of §4 validate |
| **1** | E2, E3, E4, E5, E1 (`physics.py`, `market.py` only), S1 (against a stub engine with the frozen signatures), H3 (against recorded observation fixtures), V2 (against synthetic logs) | wave 0 | each module passes its own unit tests on the C0 fixtures |
| **2** | E1 (`engine.py`: reset, step, macros, `probe_truth`), then S1 integration | wave 1 | T1–T9 pass; 50 random episodes run through the real server |
| **3** | B1, B2, P1, P2, H1, H2, V1 (`replay.py`, `canary.py`, `seedsets.py`, `exact_tiny.py`) | wave 2 | every agent completes dev episodes that validate; canary passes; T23 passes |
| **4** | serial pipeline: dev manifests → acceptance tests A1–A6 → expert tuning and freeze → planner certification → preregistration → held-out manifests → kill test → report | wave 3 | §9 |

P1 and P2 are the critical path. They may start in wave 1 on site decomposition and cost caches, using `World` arrays from `testing/fixtures.py`, and switch to the real engine in wave 3.

---

## 8. Test plan (pytest + hypothesis)

### 8.1 Property and unit tests

| Id | Owner | Property |
|---|---|---|
| T1 | E1 | **Determinism.** The same seed, config and actions give the same state hashes, across processes with different `PYTHONHASHSEED` |
| T2 | E1 | **Purity.** `step` never mutates its input (input hash unchanged); `World` arrays are not writeable |
| T3 | E1 | **Fuel conservation.** `fuel = 300 − burned + added − wasted` after every primitive, from the ledger |
| T4 | E1 | **Credit conservation.** `credits = 400 + earned − spent`; `Haul − credits` equals the depot sale |
| T5 | E1 | **Ore conservation** per type: in ground + in hold + sold + jettisoned + blasted + lost = generated |
| T6 | E1 | **Bounds while running:** 0 ≤ fuel ≤ cap; 0 < hull ≤ cap; credits ≥ 0; mass ≤ hold; tick ≤ budget; items ≤ max |
| T7 | E1 | `move_to(confirm)` and `moves(preview.seq)` give identical trajectories; a macro equals its primitives one by one |
| T8 | E3, E4 | **Counterfactual no-leak** (§6.2) for both variants; T8b: `decode_obs(render(kv))` round-trips and ASCII ≡ JSON content |
| T9 | E1 | A preview is deterministic and changes nothing except `calls` and `plan` |
| T10 | H2 | **Probes do not alter trajectories:** identical state hashes with probes on and off; truth is computed on a copy |
| T11 | H1 | The prompt builder's output does not depend on the contents of probe records |
| T12 | V1 | **Solvability.** Every seed in the dev and held-out manifests passes the worldgen checks, **both planners arrive**, and `H_rand ≤ 0.1 · H_ref` |
| T13 | V1 | **No agent beats the planner:** across all validated logs, Haul ≤ `H_ref` per seed, and Haul ≤ `UB` (§6.4) |
| T14 | V1 | The replay validator accepts 1,000 random-policy logs and rejects 1,000 single-field mutations and any broken hash chain |
| T15 | E2 | **World invariants:** 2 gaps per keel band; 12 veins; ≤ 300 ore tiles; lode veins ≥ 6 from the spine; vent rows pure; core value density ≤ lode; rows 1–3 under the spawn safe |
| T16 | E1 | **Heat gate.** With shield ≤ 1 no action sequence enters rows 78–81 (hypothesis search including charges, cave-in falls and recall); with S2 the crossing damage equals ticks × `heat_rate` |
| T17 | B1 | The dive and any policy that never buys a shield score Haul 0 on all 128 dev seeds |
| T18 | E2 | **Stream independence.** Changing a map stream or the attempt number never changes `HiddenRules` |
| T19 | E3 | Scan noise is deterministic; empirical false-negative and false-positive rates are within ±1% of the table over 10⁵ draws; assay intervals always contain the truth and intersect monotonically |
| T20 | V1 | **Import graph** (§7.2); every outgoing RPC message validates with `additionalProperties: false` |
| T21 | V1 | **Canary isolation** (§6.1) |
| T22 | E1 | Speed benchmark against the §4.1 targets (a CI warning below target) |
| T23 | V1 | **Planner exactness** on the 40 tiny fixtures (§6.4, check 1), including that `exact_tiny` itself agrees with brute-force enumeration on 5 trivial worlds |
| T24 | E1 | Edge cases: arrival on the last tick; `hold_full`, `heat_lock` and `fuel_low` interrupts; `stale_plan`; stranded with and without a fuel cell; cave-in rubble and fall; charge on keel; selling across the saturation floor |

### 8.2 Integration tests

- 50 dev episodes per baseline run through the real server and validate with `replay.py`.
- 2 LLM smoke episodes (30 calls) per vendor show an invalid-output rate below 5%.
- A deliberately superior hand-made trajectory injected into a results set makes T13 fail, proving the check is live.

### 8.3 Design-acceptance tests (dev seeds 0–31, before the expert is tuned)

These tests check that the built game has the properties §3 predicts. Each names the constant to change if it fails. They run **before** the expert is tuned and before held-out seeds are derived, and **none of them looks at the expert-to-planner ratio**: the game is never tuned toward a verdict.

| Id | Test | Pass condition | If it fails |
|---|---|---|---|
| A1 | **Offline-optimiser regret.** P_A plans with the true map and prior-mean rules; the plan is executed open-loop under the true rules | Median ratio to the clairvoyant plan ≤ 0.90 and at least 10% of seeds end at 0 | Widen vent and core burn to 4–16; widen lode price ranges by 25% around their means |
| A2 | **Fog value.** Expert-fog with scanning disabled (no `scan`, scanner locked at R0) against enabled | Mean Haul drop ≥ 15% | Raise the ring base rate from 400 to 500 per thousand; cut passive radius by 1 at R1–R4 |
| A3 | **Sprint and Haul diverge.** Sprint score of the planner's Haul plan; Haul of its Sprint plan | ≤ 0.6 and ≤ 0.5 × its Haul plan (medians) | Cut the Haul tick budget by 10% |
| A4 | **Upgrades matter.** Planner limited to tank T1 plus the gate kit | ≤ 0.70 × the full planner (median) | Cut the starting hold from 100 to 80 kg |
| A5 | **Fog differs from full.** Expert-full minus expert-fog, normalised | ≥ 0.05 | As A2 |
| A6 | **Hazard scans matter on the full map.** Expert-full with scanning disabled against enabled | Mean Haul drop ≥ 5% | As A2 (ring base rate) |

Any constant changed here requires re-running `econ_check.py`, updating §1 and §3, and bumping `rules_version`.

---

## 9. Kill-test protocol

### 9.1 Seeds and preregistration

- **Dev seeds:** integers 0–127, public. Seeds 0–63 are for expert tuning and the acceptance tests; 64–127 for checking; all 128 are available in the controller sandbox.
- **Held-out seeds:** H000–H191, derived from the private salt (§6.1). **K1** = H000–H095 (scripted agents, planners, controllers). **K1x** = H096–H191 (extension). **K2** = H000–H007 (LLM step play). **K2x** = H008–H015.
- **Manifests.** `tools/seedsets.py` writes, per seed: the world attempt, the **cold-run** P_A and P_B, `a_ref` (H000–H015 only), `UB` and `H_rand` per variant. A seed that fails T12 is replaced by the next unused index, and the replacement is logged. Seeds are never dropped for any other reason, and never after an agent has played them.
- **When `H_ref` is final.** (1) The preregistered manifest holds cold-run values. (2) After the stage-A agents have played, the polish pass and any violation reruns (§6.4) are run, and `H_ref` is frozen and its hash committed **before any statistic is computed**. (3) If a stage-B trajectory later beats `H_ref` on a seed, both planners are rerun on that seed with it as incumbent, every statistic that uses the seed is recomputed, and the report says so. `H_ref` can only rise, which can only lower `R_v`.
- **Preregistration.** Before any held-out run, commit the hashes of `killtest.py`, the expert configurations, the prompt template, the controller files, the manifests and this rule, plus the two model ids. The bootstrap uses B = 10,000 resamples with `default_rng(0)`, so intervals are reproducible. No constant, prompt or policy changes after this point without a new `rules_version`, a new salt and fresh seeds.

### 9.2 Runs

| Stage | Agent | Seeds | Variants | Episodes | Cost |
|---|---|---|---|---|---|
| A | random (8 rollouts), dive, greedy, expert | K1 (+ K1x if needed) | full, fog | 2,112 | CPU minutes |
| A | P_A, P_B, polish pass (Haul); Sprint mode on H000–H015 | K1 (+ K1x) | clairvoyant | 224 | about 45 CPU-hours; convergence rerun 32 CPU-hours |
| A | LLM controllers: 2 vendors × 2 independent authoring sessions (at most 2 hours each, dev sandbox) = 4 frozen policies | K1 | full, fog | 768 | CPU only after authoring |
| A | Gap-decomposition diagnostics (§6.5) | K1 | full, fog | 384 | CPU minutes |
| B | LLM step-by-step: 2 vendors, the strongest model each CLI exposes, id pinned in the log | K2 fog; H000–H003 full | fog, full | 24 | about 5,500 CLI calls; at most 10,100 |

**Staging.** Stage A is cheap and decides clause 1. If clause 1 is TRUE the verdict is KILL and stage B is skipped (clause 2 is reported as untested). Otherwise stage B runs. Sprint is a diagnostic only: expert and planners on H000–H015.

### 9.3 Statistics and the exact rule

**Gates before any verdict.** T1–T24 pass; A1–A6 pass; the canary has passed; every scored log validates; planner certification (§6.4) holds. If a gate fails the result is **NO-VERDICT**: the cause is fixed and the affected stage is rerun. A failed planner certification makes clause 1 **REFERENCE-LIMITED**.

**Clause 1 (the scripted expert is close to the planner).** For each variant `v`, the statistic is the ratio of sums over K1:

`R_v = Σ_s H_expert(s, v) / Σ_s H_ref(s)`.

Its 95% interval is the paired percentile bootstrap over seeds (seeds are resampled jointly for both variants and all agents). The mean normalised Haul (§5.2) is reported alongside; if it falls on the other side of 0.90 from `R_v`, the clause is labelled *marginal*.

- **TRUE** if `CI_low(R_full) ≥ 0.90` **and** `CI_low(R_fog) ≥ 0.90`.
- **FALSE** if `CI_high(R_full) < 0.90` **or** `CI_high(R_fog) < 0.90`.
- **INCONCLUSIVE** otherwise → add K1x (n = 192) and recompute. If still inconclusive, decide on the point estimates (TRUE iff both `R_v ≥ 0.90`) and label the result *marginal*.

**Clause 2 (the expert beats frontier LLMs at step-by-step play, fog variant).** For each model `m`, `D_m = mean over K2 of [norm_fog(expert, s) − norm_fog(m, s)]`.

- **TRUE** if for **every** `m` the one-sided 95% paired-bootstrap lower bound of `D_m` is above 0.
- **FALSE** if for **some** `m`, `D_m ≤ 0`.
- **INCONCLUSIVE** otherwise → run K2x for every model (n = 16) and recompute. If still inconclusive, decide on the point estimates (TRUE iff every `D_m > 0`) and label the result *marginal*.
- Harness gates: invalid-output rate below 5% and `harness_error` on fewer than 10% of episodes. Otherwise clause 2 is reported as *harness-limited*, not TRUE.

**Verdict.**

- **KILL** if clause 1 is TRUE or clause 2 is TRUE.
- **SURVIVE** if both are FALSE. This permits a larger study; it is not proof that the game measures reasoning.
- The fallbacks always resolve both clauses. Any verdict that used a fallback is labelled *marginal*. The report states which clause decided, with its interval.

**Supplementary signals** (reported; they do not change the rule).

- **S1.** The best LLM controller's `R_full` and `R_fog`. If both are ≥ 0.90, record "collapses to code" even if the hand-written expert does not.
- **S2.** The gap decomposition of §6.5 for each variant.
- **S3.** Probe calibration for the LLMs against the expert and the prior-only estimator.
- **S4.** The four full-variant LLM seeds, and, budget permitting, the ASCII-versus-JSON and macro-versus-primitive ablations on 4 dev seeds per vendor.

---

## 10. Risks, open decisions and cuts

### 10.1 Risks (most severe first)

1. **The full-map variant may still collapse.** A script that learns prices at first sale loses only a few percent (§3.6). The full variant is defended by hidden hazards (a 26% scanning effect in the model) and by the gate, not by prices. If the expert reaches 0.90 on `full`, the verdict rests on `fog`, which the rule allows but which weakens the claim. A1 and A6 are the early warnings.
2. **A weak planner pushes toward a false KILL.** The open 32 × 120 map has no exact solver. The mitigations are two independent planners, the polish pass, exactness on tiny worlds, the convergence check, the violation rule and the upper bound; a failure is reported as REFERENCE-LIMITED, never as KILL.
3. **Part of the expert-to-planner gap is the price of information, not reasoning.** The planner is clairvoyant, so every non-clairvoyant agent pays for scans and insurance. The gap decomposition (§6.5) measures this share; the verdict does not use it.
4. **The hand-written expert is a free parameter.** A weak expert means a false SURVIVE. Mitigations: 256 configurations tuned per variant, the fixed rule list, and signal S1 (LLM-written controllers).
5. **Clause 2 may measure harness friction** (format errors, a 6–7k-token prompt, stateless calls) rather than reasoning. Mitigations: lenient parsing, no parsing traps, the harness gates and the *harness-limited* label.
6. **Vendor CLI behaviour:** memory injection, hidden tool use, model-id drift. The canary is mandatory and model ids are logged per call.
7. **The abstract economics may differ from the real engine.** §3 states inequalities with wide margins, and A1–A6 re-measure them on real worlds with named fallback constants.
8. **Host isolation may be unavailable.** Then the controller track does not run; the step-play track needs only process separation and the canary.

### 10.3 Cut order if time is short

1. Native-agent mode and the MCP wrapper.
2. The JSON-only and primitive-action ablation runs (keep the code paths).
3. The fog-respecting planner.
4. Sprint runs for LLMs (keep the planners' `a_ref`).
5. Controller sessions, from 2 per vendor to 1.
6. The HTTP shim (run the controller sandbox over stdio).
7. K1 from 96 seeds to 64, accepting a CI half-width of about 0.04–0.05.

**Never cut:** both variants, the hidden rules, the heat gate, paid scanning, the canary, the no-leak tests (T8), the replay validator, the second planner, planner certification, A1 and A2.
