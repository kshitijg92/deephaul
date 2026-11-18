"""Independently read frozen numbers. Never import the archived packages."""
import ast
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys

from deephaul.core import constants as C
from deephaul.tools.check_spec_numbers import counts


ROOT = Path(__file__).resolve().parents[2]
SPEC = (ROOT / "docs/SPEC.md").read_text()
ECON = ROOT / "docs/econ/v02"


def literal_tables(path):
    # The economy files have executable dependencies. Read literal data alone.
    tables = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    tables[target.id] = value
                elif isinstance(target, ast.Tuple):
                    tables.update((name.id, v) for name, v in zip(target.elts, value))
    return tables


def numbers(row):
    return tuple(int(n) for n in re.findall(r"[0-9]+", row))


def test_published_tables_against_frozen_python_and_economy_inputs():
    section = SPEC.split("# core/constants.py (owner C0)", 1)[1].split("BAND_MIX;", 1)[0]
    assignments = [line.split("#")[0] for line in section.splitlines() if re.match(r"^[A-Z_]+ =", line)]
    checked = set()
    for node in ast.parse("\n".join(assignments)).body:
        # Arithmetic here is limited to the frozen 10**6 sentinel.
        value = ast.literal_eval(ast.unparse(node.value).replace("10 ** 6", "1000000"))
        name = node.targets[0].id
        assert getattr(C, name) == value, name
        checked.add(name)
    assert {"BIT_TICKS", "PRICE_RANGE", "ASSAY_BUCKETS", "EVENTS_PUBLIC_MAX"} - checked == {"BIT_TICKS"}

    base = literal_tables(ECON / "v0_constants.py")
    v2 = literal_tables(ECON / "v02_constants.py")
    d = C.DEFAULT
    assert (d.width, d.height, d.depot_row) == (base["W"], base["H"], base["H"]-1)
    assert (d.spawn, d.base_x) == ((base["SPAWN_X"], 0), (base["BASE_X0"], base["BASE_X1"]))
    assert d.bands == tuple((k, *v) for k,v in base["BAND_ROWS"].items())
    assert d.keel_rows == tuple(tuple(range(a,b+1)) for a,b in base["KEEL_BANDS"])
    assert d.heat_bands == ((70,73,1), (74,77,2), (78,81,3))
    assert "((70,73,1),(74,77,2),(78,81,3))" in SPEC.replace(" ", "")
    assert d.tier_price == tuple(tuple(price for _,price in v2["UPGRADES"][k]) for k in C.LINES)
    assert d.tier_value == tuple(tuple(cap for cap,_ in v2["UPGRADES"][k]) for k in C.LINES)
    assert d.item_max == tuple(r[1] for r in base["CONSUMABLES"].values())
    assert d.item_price == tuple(r[0] for r in base["CONSUMABLES"].values())
    assert (d.start_fuel, d.start_hull, d.start_credits) == tuple(base[k] for k in ("START_FUEL", "START_HULL", "START_CREDITS"))
    assert d.budgets == ((base["HAUL_TICKS"], base["HAUL_CALLS"]), (base["SPRINT_TICKS"], base["SPRINT_CALLS"]))
    # Bit values come directly from the published matrix, not the D7 proposal.
    matrix = re.findall(r"^\| [0-3] \| `(?:stock|comb|punch|auger)` .*?$", SPEC, re.M)
    assert len(matrix) == 4
    for i, row in enumerate(matrix):
        cells = row.strip("|").split("|")
        assert (d.bit_price[i], C.BIT_TICKS[i], C.BIT_FUEL_PCT[i]) == (
            numbers(cells[4])[0], numbers(cells[5]), numbers(cells[6]))
    assert C.ARMOUR_PCT == v2["ARMOUR_PCT"]
    sensor = tuple(zip(*base["SCANNER"].values()))
    assert (C.PASSIVE_R, C.SCAN_R, C.FN_PERMILLE, C.FP_PERMILLE) == sensor[:4]
    assert C.ASSAY_BUCKETS == tuple(n or 10**6 for n in sensor[4])
    assert (C.BUY_TICKS, C.REFUEL_FU_PER_CREDIT, C.REPAIR_CREDITS_PER_HP) == (
        v2["BIT_BUY_TICKS"], base["REFUEL_FU_PER_CR"], base["REPAIR_CR_PER_HP"])
    assert (C.RING_BASE, C.RING_MAX) == (base["RING_BASE_PERMILLE"], base["RING_CAP_PERMILLE"])
    assert (C.KEEL_GAP_COUNT, C.KEEL_GAP_WIDTH) == (base["KEEL_GAPS_PER_BAND"], base["KEEL_GAP_WIDTH"])
    codes = {name:i for i,name in enumerate(v2["TERRAINS"], 2)}
    ores = {name:i for i,name in enumerate(base["ORES"], 1)}
    def distribution(raw, ids):
        return tuple((ids[k], round(1000 * v)) for k,v in raw.items())
    assert C.BAND_MIX == {k:distribution(v,codes) for k,v in base["BAND_MIX"].items()}
    assert C.SCATTER_MIX == {k:distribution(v,ores) for k,v in base["SCATTER_MIX"].items()}
    assert C.SCATTER_PERMILLE == tuple(round(1000*base["SCATTER_P"][k]) for k in C.SCATTER_MIX)
    for band, count, size, fill, weights, distance in base["VEINS"]:
        rows = (3, 16) if band == "crust" else base["BAND_ROWS"][band]
        assert C.VEIN_SPEC[band] == (rows, count, size, distribution(weights, ores), distance, base["VEIN_MIN_OFFSET"][band])
        assert C.VEIN_FILL_PERMILLE == round(fill*1000)
    assert C.LODE_CENTRE_SEP == base["LODE_CENTRE_SEPARATION"]


def test_placement_and_action_constants_in_spec_text():
    def assert_capture(pattern, actual):
        match = re.search(pattern, SPEC)
        assert match is not None, pattern
        values = tuple(int(x.replace(",", "")) for x in match.groups())
        assert values == actual, pattern
    assert_capture(r"gap-left columns .*?\[(\d+)\.\.(\d+)\] \+ \[(\d+)\.\.(\d+)\].*?≥ (\d+)", (
        C.KEEL_GAP_LEFT[0], C.KEEL_GAP_LEFT[8], C.KEEL_GAP_LEFT[9], C.KEEL_GAP_LEFT[-1], C.KEEL_GAP_MIN_SEP))
    assert C.KEEL_GAP_LEFT == (*range(1,10), *range(22,30))
    assert_capture(r"this order: crust (\d+), shelf (\d+), lode (\d+), core (\d+)", C.POCKET_COUNT)
    assert_capture(r"centre `cx ∈ \[(\d+), (\d+)\]", C.POCKET_CENTER_X)
    assert_capture(r"half-width `a ∈ \[(\d+), (\d+)\]", C.POCKET_HALF_W)
    assert_capture(r"half-height `b ∈ \[(\d+), (\d+)\]", C.POCKET_HALF_H)
    assert_capture(r"in rows (\d+)–(\d+), in a keel", (1, C.POCKET_FIRST_ROW-1))
    assert_capture(r"in rows ≥ (\d+), or in x ∈ \[(\d+), (\d+)\] at y ≤ (\d+)",
                   (C.POCKET_LAST_ROW+1, *C.POCKET_SPAWN_COLS, C.POCKET_SPAWN_LAST_ROW))
    assert C.POCKET_EXCLUSIONS == dict(allowed_rows=(3,115), keel_row_margin=1, gap_band_margin=1,
                                       spawn_columns=(15,17), spawn_last_row=6)
    assert_capture(r"at most \*\*(\d+) candidate draws in total", (C.POCKET_TRIES,))
    assert_capture(r"Up to \*\*(\d+) centre draws", (C.VEIN_CENTRE_TRIES,))
    assert_capture(r"count is at least (\d+)\..*?at most (\d+) complete tuples", (C.LODE_MIN_TYPES,C.LODE_TYPE_TRIES))
    assert_capture(r"non-keel tile at rows ≥ (\d+) that is outside every blob", (C.SCATTER_FIRST_ROW,))
    assert_capture(r"hazard-eligible.*?at rows (\d+)–", (C.HAZARD_MIN_ROW,))
    assert_capture(r"Ring hazards are (\d+)% gas", (C.RING_GAS_PERMILLE//10,))
    assert_capture(r"Chebyshev distance (\d+)–(\d+) from a lode-vein", C.RING_DIST)
    assert_capture(r"Shelf veins have rings at `ring_permille // (\d+)", (C.SHELF_RING_DIVISOR,))
    assert_capture(r"gas_ppm\(y\) = \((\d+) \+ (\d+)·y", (C.GAS_PPM_BASE,C.GAS_PPM_DEPTH))
    assert_capture(r"cave_ppm\(y\) = \((\d+) \+ (\d+)·y", (C.CAVE_PPM_BASE,C.CAVE_PPM_DEPTH))
    assert_capture(r"lift_fuel\(m\) = m // (\d+).*?lift_ticks\(m\) = m // (\d+)", (C.UP_FUEL_KG, C.UP_TICKS_KG))
    assert_capture(r"L / R / D into open, base or depot \| (\d+) \| (\d+)", (C.OPEN_MOVE_TICKS,C.OPEN_MOVE_FUEL))
    assert_capture(r"`jettison` \| (\d+) \|", (C.JETTISON_TICKS,))
    assert_capture(r"Clears the (\d+) × (\d+) block", (2*C.CHARGE_RADIUS+1,)*2)
    assert_capture(r"at most (2,000) Unicode code points", (C.NOTES_MAX,))
    assert_capture(r"call_cap: int = 400.*?<= (\d+)", (C.CALL_CAP_MAX,))
    assert_capture(r"view_radius: int = (\d+)", (C.DEFAULT_VIEW_RADIUS,))
    assert C.DIRECTION_OFFSETS == {"D":(0,1),"L":(-1,0),"R":(1,0),"U":(0,-1)}
    assert C.SPINE_DIRECTIONS == ("D","L","R")
    names = re.search(r"opcodes 0–9 in the order (.*?)\.", SPEC).group(1)
    assert C.ACTION_OPCODES == {name:i for i,name in enumerate(re.findall(r"`([a-z_]+)`", names))}
    assert C.RULES_VERSION in SPEC.splitlines()[2]
    expected = asdict(C.DEFAULT)
    expected.update(name="default-a4", bit_price=(0,-1,-1,-1))
    for key in ("tier_value","tier_price"):
        expected[key] = tuple(row[:n] for row,n in zip(expected[key], (2,1,1,3,1)))
    assert asdict(C.profile("default-a4")) == expected


def test_t59_rows_and_totals():
    result = subprocess.check_output([sys.executable, "-m", "deephaul", "check-spec-numbers"], cwd=ROOT)
    assert json.loads(result) == counts()
    section = SPEC.split("### 9.2 Runs", 1)[1].split("### 9.3", 1)[0]
    rows = [r.split("|")[5].strip() for r in section.splitlines() if re.match(r"^\| (?:2|A|B)", r)]
    keys = ("haul_cold", "sprint_cold", "convergence", "random_k1", "simple_policies", "frp",
            "controllers", "oracle", "polish", "expert_sprint", "k1x_trajectories", "stage_b_episodes")
    assert [counts()[k] for k in keys] == [int(x.replace(",", "")) for x in rows]
    extension = re.search(r"K1x: cold planners ([0-9,]+), polish ([0-9,]+), random ([0-9,]+), the selected clause-1 script ([0-9,]+), FRP ([0-9,]+), oracle runs ([0-9,]+) ", section)
    assert tuple(counts()[f"k1x_{k}"] for k in ("haul_cold","polish","random","selected_script","frp","oracle")) == tuple(int(n.replace(",","")) for n in extension.groups())
    totals = {"planner_trajectories_excluding_audit":320, "stage_a_non_sprint_policy_trajectories":1920,
              "k1_non_sprint_policy_trajectories_including_phase_2_random":3456,
              "stage_b_expected_excluding_shared":11960, "stage_b_hard_max":22000, "a7_max":896,
              "frp_ladder_and_checks":1536, "expert_grid":49152}
    for key,value in totals.items():
        assert counts()[key] == value and f"{value:,}" in section


def test_published_rng_words_and_public_id_orders():
    from deephaul.core import rng
    # Read the actual §2.1 literals as data, independently of the implementation.
    block = SPEC.split("# core/rng.py (owner C0)", 1)[1].split("```",1)[0]
    tree = ast.parse(block)
    words = next(n.value for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id == "COMPONENT")
    assert rng.COMPONENT == ast.literal_eval(words)
    assert "MASK64 = (1 << 64) - 1" in block and rng.MASK64 == 2**64-1
    mix = block.split("def splitmix64",1)[1]
    add, mul1, mul2 = (int(n,16) for n in re.findall(r"0x[0-9A-F]+",mix))
    a,b,c = (int(n) for n in re.findall(r">> (\d+)",mix))
    for seed in (0,1,0xffff_ffff,2**63+1,2**64-1):
        x = (seed + add) % 2**64
        x = ((x ^ (x >> a)) * mul1) % 2**64
        x = ((x ^ (x >> b)) * mul2) % 2**64
        assert rng.splitmix64(seed) == x ^ (x >> c)
    types = SPEC.split("**Public types**",1)[1].split("```python",1)[1].split("```",1)[0]
    for node in ast.parse(types).body:
        if isinstance(node,ast.Assign) and node.targets[0].id in ("LINES","BITS","ITEMS","ORE_GLYPHS","TERRAIN_GLYPHS"):
            assert getattr(C,node.targets[0].id) == ast.literal_eval(node.value)
