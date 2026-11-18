"""Generate the policy-visible rules and their source-line index."""
import argparse
import json
from pathlib import Path

from deephaul.core import constants as C

ROOT = Path(__file__).resolve().parents[2]


def render_rules() -> tuple[str, dict]:
    d = C.DEFAULT
    lines = [f"# DeepHaul public rules ({C.RULES_VERSION})", ""]
    manifest = {"RULES_VERSION": 1}
    def add(line, *constants):
        if line.startswith("## ") and lines[-1]:
            lines.append("")
        lines.append(line)
        for constant in constants:
            manifest[constant] = len(lines)
    add("## Map")
    add("On the ice moon Kessrin, the Wellhead serves the surface and the Floor Depot buys the final cargo.")
    add(f"The grid is {d.width} × {d.height}. Coordinates (x, y) count from zero, with y increasing downward. "
        f"The rig starts at {d.spawn}. Base services occupy columns {d.base_x[0]}–{d.base_x[1]} of row 0. "
        f"Entering any tile in row {d.depot_row} triggers arrival.", "DEFAULT", "profile", "DEFAULT.name", "DEFAULT.width", "DEFAULT.height", "DEFAULT.spawn",
        "DEFAULT.base_x", "DEFAULT.depot_row")
    add(f"Bands (name, first row, last row) are {d.bands}. Natural terrain codes by band are {d.band_terrains}. Keel bands are {d.keel_rows}.",
        "RulesProfile", "DEFAULT.band_terrains", "DEFAULT.bands", "DEFAULT.keel_rows")
    add(f"Terrain glyphs in code order are {', '.join(C.TERRAIN_GLYPHS)}. Their names are "
        f"{', '.join(C.TERRAIN_NAMES)}. Open, base and depot are traversable. Keel requires a charge. "
        "Rubble uses the snowpack burn and bit column.", "TERRAIN_GLYPHS", "TERRAIN_NAMES", "burn_slot")
    add(f"Published burn ranges in diggable terrain order are {C.BURN_RANGE}.", "BURN_RANGE")
    add(f"Ore glyphs {tuple(C.ORE_GLYPHS)} name {C.ORE_NAMES}, with masses {C.ORE_MASS} kg and "
        f"inclusive price ranges {C.PRICE_RANGE}. Each ore tile contains one chunk. A dig that would overflow the hold is refused.",
        "ORE_GLYPHS", "ORE_NAMES", "ORE_MASS", "PRICE_RANGE", "cargo_mass")
    add("")
    add("Prices, burns, raw damage, the two hazard multipliers and heat rate are independent uniform integers over their inclusive published ranges.")
    add("## Movement and rigs")
    add(f"Directions U, D, L, R move one tile. Moving into solid diggable terrain digs it. "
        f"Open movement costs {C.OPEN_MOVE_TICKS} tick and {C.OPEN_MOVE_FUEL} fu. "
        f"An upward primitive adds cargo mass divided by {C.UP_FUEL_KG} fu and by {C.UP_TICKS_KG} ticks, rounding down. "
        "There is no gravity outside cave-ins.", "DIRECTION_OFFSETS", "OPEN_MOVE_TICKS", "OPEN_MOVE_FUEL",
        "UP_FUEL_KG", "UP_TICKS_KG", "lift_fuel", "lift_ticks")
    add(f"Bits {C.BITS} are {C.BIT_NAMES}, priced {d.bit_price}. The columns below are snowpack, blue ice, "
        "silicate rock, slab, vent glass and core rock. Digs spend the hidden base burn times the bit percentage, "
        "rounded up, plus the upward surcharge. Dig and assay evidence gives base burn.", "BITS", "BIT_NAMES", "DEFAULT.bit_price")
    add(f"Dig ticks are {C.BIT_TICKS}. Dig fuel percentages are {C.BIT_FUEL_PCT}.",
        "BIT_TICKS", "BIT_FUEL_PCT", "dig_ticks", "dig_fuel")
    add("Primitive checks in order are bounds, keel, heat lock, hold capacity, fuel and tick budget. "
        "For admission use the known upper burn bound and lift surcharge. The actual dig spends true fuel. "
        "Collect the ore before gas, cave-in or heat. Each damage event can destroy the rig immediately.")
    add(f"The rig starts at tier 0 on every line, with {d.start_fuel} fu, {d.start_hull} hp, {d.start_credits} cr, "
        "an empty hold, the active Stock cutter and no items. Buy upgrades one tier at a time. "
        "Tank and hull purchases raise caps without filling them. Buying a bit equips it. "
        f"Switching to an owned bit at base takes {C.SWITCH_TICKS} ticks.", "SWITCH_TICKS", "DEFAULT.start_fuel", "DEFAULT.start_hull", "DEFAULT.start_credits")
    add(f"Lines {C.LINES} have tier values {d.tier_value} and tier prices {d.tier_price}. "
        f"An upgrade or bit purchase takes {C.BUY_TICKS} tick. Equipment and unused items have zero salvage.",
        "LINES", "BUY_TICKS", "DEFAULT.tier_price", "DEFAULT.tier_value")
    add("")
    add("## Hazards and heat")
    add(f"Raw gas damage is in {C.GAS_DMG_RANGE} hp, cave damage in {C.CAVE_DMG_RANGE} hp, "
        f"heat rate in {C.HEAT_RATE_RANGE} hp/tick and independent hazard multipliers in {C.MULT_RANGE} percent. "
        "Gas and cave damage and heat rate are learned from damage events.",
        "GAS_DMG_RANGE", "CAVE_DMG_RANGE", "HEAT_RATE_RANGE", "MULT_RANGE")
    add(f"Armour percentages are {C.ARMOUR_PCT}. Shield 4 halves gas damage with ceiling first. "
        "Apply armour with a ceiling separately per event, including each fall and heat tick.",
        "ARMOUR_PCT", "armour", "gas_after_shield")
    add(f"A cave-in replaces up to {C.RUBBLE_MAX} consecutive open tiles above the rig with rubble, stopping before row 0. "
        f"It can then drop through at most {C.FALL_MAX} consecutive open tiles at one tick and {C.FALL_DMG} raw hp per tile and zero fuel. "
        "A fall stops before solid ground, heat lock, depot or an unavailable tick. It collects nothing.",
        "RUBBLE_MAX", "FALL_MAX", "FALL_DMG")
    add(f"Heat bands (first row, last row, level) are {d.heat_bands}. A level at least two above shield tier locks entry. "
        "A deficit of one deals the heat rate per tick at that row. Shield 2 can cross the gate and shield 3 crosses unharmed. "
        "Ascending and recalling from below the gate are legal.", "heat_level", "mandatory_shield_tier", "DEFAULT.heat_bands")
    add("")
    add("## Base, depot and consumables")
    add(f"Items {C.ITEMS} cost {d.item_price}, have carry limits {d.item_max} and take {C.USE_TICKS} ticks to use. "
        f"A fuel cell restores up to {C.CELL_FU} fu. A repair kit restores up to {C.KIT_HP} hp. "
        "Both are refused when full. A recall returns to the spawn with cargo. "
        f"A charge clears a radius-{C.CHARGE_RADIUS} square centred on an adjacent tile. Neither surface nor depot is affected. "
        "The centre must be in bounds and outside those rows. Blast clears keel and consumes ore and hazards.",
        "ITEMS", "USE_TICKS", "CELL_FU", "KIT_HP", "CHARGE_RADIUS", "DEFAULT.item_price", "DEFAULT.item_max")
    add(f"At base, refuel costs one credit per {C.REFUEL_FU_PER_CREDIT} fu rounded up and repair costs "
        f"{C.REPAIR_CREDITS_PER_HP} credits per hp. Both take {C.SERVICE_TICKS} ticks, fill by default, and "
        "clip a requested amount to what is missing before charging. Buy consumables in any positive quantity that fits "
        "the carry limit and budget, one tick per unit. Purchases and partial sales are atomic.",
        "REFUEL_FU_PER_CREDIT", "REPAIR_CREDITS_PER_HP", "SERVICE_TICKS")
    add(f"Sell all cargo or an exact subset at the base in {C.SELL_TICKS} ticks. "
        f"For each ore, each unit is paid at true price × max({C.MARKET_FLOOR}, 100 − {C.MARKET_STEP} × prior units sold) "
        "divided by 100, rounding down per unit. Counters never recover. The depot automatically sells all cargo with "
        f"fresh counters. Jettison an exact subset anywhere in {C.JETTISON_TICKS} tick for zero credits.", "SELL_TICKS", "MARKET_FLOOR",
        "MARKET_STEP", "JETTISON_TICKS", "unit_price")
    add("Non-movement actions other than scanning cost zero fuel. A non-movement action must fit its full tick cost. Items, credits and scan fuel are deducted at start. "
        "Heat acts at the departure row before any effect, including before healing or recall. On death the entire reserved cost is charged and the effect is suppressed. Refusals take zero ticks.")
    add("")
    add("## Knowledge")
    add(f"Passive Chebyshev radii by scanner tier are {C.PASSIVE_R}. "
        f"A scan costs {C.SCAN_TICKS} ticks and {C.SCAN_FUEL} fu. Its Euclidean radii by tier are {C.SCAN_R}. "
        f"False-negative rates per thousand are {C.FN_PERMILLE} and false-positive rates are {C.FP_PERMILLE}. "
        "Each fresh scan obtains a binary reading for solid non-keel tiles in its disk. "
        "Fog reveals terrain and ore by passive light, scanning and actions. Full reveals both immediately. "
        "Hazards and hidden rules remain hidden in both.",
        "PASSIVE_R", "SCAN_TICKS", "SCAN_FUEL", "SCAN_R", "FN_PERMILLE", "FP_PERMILLE")
    add(f"Assay bucket counts are {C.ASSAY_BUCKETS[:4]} and exact at tier 4. A scan assays each ore and burn type "
        "present. For span = hi − lo + 1 and n = min(buckets, span), idx = (value − lo) × n // span. "
        "The bounds are lo + ceil(idx × span / n) and lo + ceil((idx + 1) × span / n) − 1. "
        "Intersect each assay with prior knowledge. A first dig or sale gives the exact base coefficient or price.",
        "ASSAY_BUCKETS", "assay_interval")
    add("Digging, blasting or adding rubble clears readings on those tiles. Map changes update already known tiles. "
        "A receipt shows only publicly known ore destroyed.")
    add("")
    add("## Public world structure")
    add(f"Band terrain codes and weights per thousand are {C.BAND_MIX}.", "BAND_MIX")
    add(f"Each keel band has {C.KEEL_GAP_COUNT} gaps of width {C.KEEL_GAP_WIDTH}, with left columns drawn from "
        f"{C.KEEL_GAP_LEFT}. Choose the first uniformly and the second uniformly from columns at least "
        f"{C.KEEL_GAP_MIN_SEP} away. Each gap occupies g and g+1. Gap tiles are silicate rock.",
        "KEEL_GAP_COUNT", "KEEL_GAP_WIDTH", "KEEL_GAP_LEFT", "KEEL_GAP_MIN_SEP")
    add(f"Open pocket counts in crust, shelf, lode, vent and core order are {C.POCKET_COUNT}, with centre columns {C.POCKET_CENTRE_X}, centre rows "
        f"uniform in the band, half-width {C.POCKET_HALF_W} and half-height {C.POCKET_HALF_H}. "
        f"Reject the complete ellipse if outside its band or map, outside rows {C.POCKET_FIRST_ROW}–{C.POCKET_LAST_ROW}, "
        f"in or next to keel rows, in a gap column within one row of its band, or in columns "
        f"{C.POCKET_SPAWN_COLS} at rows up to {C.POCKET_SPAWN_LAST_ROW}. "
        f"Draw centre and axes uniformly. The full footprint satisfies (dx b)² + (dy a)² ≤ (ab)². "
        f"Pockets may overlap. Accept the first valid candidate or skip after {C.POCKET_ATTEMPTS} failures.",
        "POCKET_EXCLUSIONS",
        "POCKET_COUNT", "POCKET_CENTRE_X", "POCKET_HALF_W", "POCKET_HALF_H", "POCKET_FIRST_ROW",
        "POCKET_LAST_ROW", "POCKET_SPAWN_COLS", "POCKET_SPAWN_LAST_ROW", "POCKET_ATTEMPTS")
    add(f"The spine is the minimum Stock-cutter tick path from spawn to any depot tile, with directions "
        f"{C.SPINE_DIRECTIONS}. Keel is impassable. Pop by (cost, steps, y, x), retain first predecessor on a tie "
        "and stop at the first nonstale depot pop. Relax only on improvement of (cost, steps).", "SPINE_DIRECTIONS", "SPINE_POP_KEY", "SPINE_RELAX_KEY")
    add(f"Vein bands (rows, count, size, ore-id weights per thousand, minimum Chebyshev spine distance, "
        f"minimum centre column offset) are {C.VEIN_SPEC}. Draw size uniformly once. Start at a uniformly "
        "chosen eligible centre satisfying the column offset from spawn and lode separation. Each tile is solid (codes 2–7), inside the band's rows, at least the listed distance from every spine tile, "
        "and outside every earlier blob and its eight-neighbour border. Grow by uniformly choosing from the "
        "distinct eligible four-neighbours of the growing blob. Accept at target size or when growth stalls at or "
        "above the minimum size. Otherwise retry with a fresh centre. "
        f"Each blob tile is filled with ore independently at {C.VEIN_FILL_PERMILLE} per thousand. Lode centres are separated "
        f"by Chebyshev distance ≥ {C.LODE_CENTRE_SEP}. Draw one type per accepted blob. For lode, "
        f"draw a complete six-type tuple and require ≥ {C.LODE_MIN_TYPES} types among occupied blobs. "
        "Retry types without changing occupancy. Exhausting either cap rejects this map. "
        f"Centre and lode-type draw caps are {C.VEIN_CENTRE_ATTEMPTS} and {C.LODE_TYPE_ATTEMPTS}.",
        "VEIN_SPEC", "VEIN_FILL_PERMILLE", "LODE_CENTRE_SEP", "LODE_MIN_TYPES", "VEIN_CENTRE_ATTEMPTS", "LODE_TYPE_ATTEMPTS")
    add(f"Scatter starts at row {C.SCATTER_FIRST_ROW} on solid non-keel tiles outside blobs and vent, with "
        f"crust, shelf, lode, vent and core presence weights per thousand {C.SCATTER_PERMILLE}. On presence draw from ore-id weights {C.SCATTER_MIX}.",
        "SCATTER_PERMILLE", "SCATTER_MIX", "SCATTER_FIRST_ROW")
    add(f"Hazards can occur starting at row {C.HAZARD_MIN_ROW} on solid non-ore, non-keel tiles outside vent and depot. "
        f"Gas rate per million is ({C.GAS_PPM_BASE} + {C.GAS_PPM_DEPTH} × y // (H−1)) × multiplier // 100. "
        f"The cave rate uses {C.CAVE_PPM_BASE} and {C.CAVE_PPM_DEPTH}. See ring replacement below. "
        "Hazards are fixed and consumed when dug or blasted.",
        "HAZARD_MIN_ROW", "GAS_PPM_BASE", "GAS_PPM_DEPTH", "CAVE_PPM_BASE", "CAVE_PPM_DEPTH", "gas_ppm", "cave_ppm")
    add(f"Eligible tiles outside all blobs at Chebyshev distances {C.RING_DIST} of a lode blob use "
        f"min({C.RING_MAX}, {C.RING_BASE} × (gas multiplier + cave multiplier) // 200) per thousand instead. "
        f"Shelf rings use that rate divided by {C.SHELF_RING_DIVISOR} rounded down. Use the larger if both apply. "
        f"Ring hazards are {C.RING_GAS_PERMILLE} per thousand gas and otherwise cave-in. Consume the replacement and hazard-kind draws for each eligible ring tile. Crust blobs have no rings.",
        "RING_DIST", "RING_MAX", "RING_BASE", "SHELF_RING_DIVISOR", "RING_GAS_PERMILLE", "ring_permille")
    add("")
    add("## Budgets and scoring")
    add(f"Haul and Sprint budgets (ticks, calls) are {d.budgets}. Previews and refusals count as calls. "
        "Arrival on the final tick or call counts. A failure forfeits cargo and scores zero Haul.", "DEFAULT.budgets")
    add(f"The configuration call cap is at most {C.CALL_CAP_MAX}. Public receipts expose all events up to "
        f"{C.EVENTS_PUBLIC_MAX}, or the first {C.EVENTS_PUBLIC_MAX - 1} plus an omitted-event count.",
        "CALL_CAP_MAX", "EVENTS_PUBLIC_MAX")
    add(f"Moves accept 1–{C.MOVES_MAX} direction letters. In the primitive action set only one letter is allowed per "
        "call, and route planning actions are refused. A preview spends one call and zero ticks. "
        "Route macros halt on hazards, a refusal or a terminal outcome.", "MOVES_MAX")
    add(f"Action types in opcode order are {tuple(C.ACTION_OPCODES)}.", "ACTION_OPCODES")
    add(f"Outcome precedence is destroyed, arrived, abandoned, {C.INVALID_STREAK_MAX} consecutive invalid calls, "
        "stranded, timeout, then call cap. Outside base without a fuel cell or recall, a rig with candidate moves "
        "but insufficient fuel for all of them even at empty-hold costs is stranded. Haul is credits after the depot sale.",
        "INVALID_STREAK_MAX")
    add(f"The default display radius is {C.DEFAULT_VIEW_RADIUS}. Optional model notes have a maximum of "
        f"{C.NOTES_MAX} Unicode code points.", "DEFAULT_VIEW_RADIUS", "NOTES_MAX")
    return "\n".join(lines) + "\n", manifest


API_DOCUMENT = """# DeepHaul controller API

Supply a `policy.py` file exporting `make_policy()`. The runner creates one policy per episode. Implement
`reset(info)` to start the episode and `act(obs)` to return an action object at each call. You may implement
`answer_probe(obs, probe)` to return optional probe answers. A probe runs in a discarded copy of the policy process.

Import the controller-facing types from `dh_api.policy`. `EpisodeInfo` gives the mode, variant, profile, dimensions,
action set, tick budget, call cap and rules version. Only the trusted random baseline receives a baseline RNG state, and only
diagnostic episodes receive an oracle.

```python
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path

class Policy:
    def reset(self, info):
        self.info = info

    def act(self, obs):
        kv = decode_obs(obs)
        target = (kv.rig.x, min(kv.height - 1, kv.rig.y + 1))
        estimate = plan_path(kv, target, objective="fuel", avoid_flagged=True)
        if estimate and estimate["seq"]:
            return {"type": "moves", "seq": estimate["seq"][:1]}
        return {"type": "scan"}

def make_policy():
    return Policy()
```

Observations contain the rig status, public reply from the last call, terrain and ore knowledge, and cumulative
hazard readings. The ASCII and JSON-only views preserve the same data. `plan_path` operates on the decoded
`KnowledgeView` using only that data and costs no game calls. It returns a `PlanEstimate` or `None`.
`dh_api.public_rules` exports the public constants, helpers and rules document hash.

Submit one action dictionary per call. For example, `{"type":"moves","seq":"D"}` moves down one tile.
Use `move_to` with coordinates to request a preview and `confirm: true` with its plan ID to commit it.
A primitive-mode episode accepts single-direction movement batches. Other action families are scan, buy,
sell, switch_bit, use, jettison and end_run. A terminal preview carries both end and cargo_lost. Each policy call may use up to 2 CPU-seconds, with 600 CPU-seconds and
2 GiB of RAM per episode. NumPy is available. A policy can keep memory during its own episode. Its filesystem is
read-only apart from a private temporary filesystem, and it has no network access.
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, nargs="?", const=ROOT / "docs", default=ROOT / "docs")
    args = parser.parse_args(argv)
    rules, manifest = render_rules()
    args.docs.mkdir(parents=True, exist_ok=True)
    (args.docs / "API.md").write_bytes(API_DOCUMENT.encode("utf-8"))
    (args.docs / "RULES.md").write_text(rules, encoding="utf-8", newline="\n")
    (args.docs / "rules_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
