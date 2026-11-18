from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush
import json
import os
from pathlib import Path
import subprocess
import sys

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from deephaul.core import constants as C
from deephaul.core.pathing import plan_path
from deephaul.core.types import Knowledge, KnowledgeView, Rig
from deephaul.core.wire import knowledge_view_equal
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine
from deephaul.testing.fixtures import corpus, recorded_observations, recorded_views


DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
EMPTY_CARGO = (0,) * len(C.ORE_MASS)


@lru_cache(maxsize=1)
def _recorded():
    return recorded_observations(), recorded_views()


def _case_estimate(case):
    observations, views = _recorded()
    inputs = case["input"]
    kv = views[observations.index(inputs["observation"])]
    estimate = plan_path(kv, tuple(inputs["target"]), inputs.get("objective", "fuel"))
    assert estimate is not None
    validate("plan_estimate", estimate)
    return estimate


@pytest.mark.parametrize("case", corpus("route_merge"), ids=lambda case: case["id"])
def test_route_merge_corpus(case):
    estimate = _case_estimate(case)
    expected = case["expected"]["expected"]
    assert (estimate["seq"], estimate["est_fuel"]["mid"]) == (expected["seq"], expected["fuel"])


@pytest.mark.parametrize("case", corpus("path"), ids=lambda case: case["id"])
def test_path_corpus(case):
    estimate = _case_estimate(case)
    expected = case["expected"]
    if "fuel" in expected:
        assert estimate["seq"] == expected["seq"]
        assert estimate["est_fuel"]["mid"] == expected["fuel"]
    else:
        assert estimate == expected
        assert 1000 * estimate["est_fuel"]["mid"] + estimate["est_ticks"]["hi"] == 24_018


def test_public_path_pairs():
    _, views = _recorded()
    for row in json.loads((DATA / "public_paths.json").read_bytes()):
        assert plan_path(views[row["index"]], tuple(row["target"]),
                         row["objective"], row["avoid_flagged"]) == row["expected"]


@pytest.mark.parametrize("row", json.loads((DATA / "band_paths.json").read_bytes()),
                         ids=lambda row: row["name"])
def test_unknown_band_bounds(row):
    kv = stub_engine.decode_obs(row["observation"])
    assert plan_path(kv, tuple(row["target"])) == row["expected"]


def _view(rows, start, *, profile="tiny-route-merge", cargo=EMPTY_CARGO, bit=0, hull=0, hold=0,
          shield=0, ores=None, flagged=(), fuel=30, tick=0, budget=48, heat=-1, burn=C.BURN_RANGE):
    prof = C.profile(profile)
    terrain = np.array([[C.TERRAIN_GLYPHS.index(code) for code in row] for row in rows], dtype=np.uint8)
    assert terrain.shape == (prof.height, prof.width)
    ore = np.zeros_like(terrain)
    for (x, y), ore_id in (ores or {}).items():
        ore[y, x] = ore_id
    positives = np.zeros_like(terrain, dtype=np.uint16)
    for x, y in flagged:
        positives[y, x] = 1
    know = Knowledge(terrain, ore, positives, positives * 3, *zip(*C.PRICE_RANGE), *zip(*burn),
                     (-1, -1), heat)
    rig = Rig(*start, fuel, prof.start_hull, prof.start_credits, cargo, (0, hull, hold, shield, 0),
              1 | (1 << bit), bit, (0, 0, 0, 0))
    return KnowledgeView(profile, prof.width, prof.height, "fog" if 0 in terrain else "full", "haul",
                         know, rig, tick, budget, len(flagged) * 3, 24, EMPTY_CARGO, "running")


def test_active_profile_unknown_bounds_and_edge_rounding(monkeypatch):
    prof = replace(C.profile("tiny-straight"), name="tiny-e4", band_terrains=((2, 7),),
                   keel_rows=((0, 3, 5),))
    monkeypatch.setitem(C.PROFILES, prof.name, prof)
    rows = ("X~X", "X.X", "X~X", "X~X", "X~X", "X~X")
    kv = _view(rows, (1, 1), profile=prof.name, bit=2)
    assert plan_path(kv, (1, 0))["unknown_tiles"] == 0
    result = plan_path(kv, (1, 5))
    assert result["seq"] == "DDDD"
    assert result["unknown_tiles"] == 3
    assert result["est_ticks"] == {"lo": 7, "hi": 9}
    # (2,11,20) for the unknown band, (5,7,9) for the unknown keel, then open depot.
    assert result["est_fuel"] == {"lo": 10, "mid": 30, "hi": 50}


def test_per_edge_fuel_midpoint():
    kv = _view(("X$XXX", "X.XXX", "X=XXX", "X=XXX", "XXXXX", "_____"), (1, 1),
               burn=((1, 3), (2, 3), *C.BURN_RANGE[2:]))
    assert plan_path(kv, (1, 3))["est_fuel"] == {"lo": 4, "mid": 4, "hi": 6}


@pytest.mark.parametrize("objective", ["fuel", "ticks"])
def test_equal_lead_steps_before_mass(objective):
    kv = _view(("XXXXX", "X.=..", "X...X", "XXXXX", "XXXXX", "_____"), (1, 1),
               ores={(2, 1): 1}, burn=((1, 3), (3, 3), *C.BURN_RANGE[2:]))
    # RR with a pickup and DRRU without one both reach (3, 1) at 4 ticks and 4 fuel.
    estimate = plan_path(kv, (4, 1), objective)
    assert estimate["seq"] == "RRR"
    assert estimate["mass_after"] == 15


@pytest.mark.parametrize("objective", ["fuel", "ticks"])
def test_equal_lead_and_steps_sequence_before_mass(objective):
    kv = _view(("XXXXX", "XX..X", "XX:.X", "XXXXX", "XXXXX", "_____"), (2, 1), bit=1,
               ores={(2, 2): 1}, burn=((1, 1), *C.BURN_RANGE[1:]))
    estimate = plan_path(kv, (3, 2), objective)
    assert estimate["seq"] == "DR"
    assert estimate["mass_after"] == 15


def test_lift_charged_before_pickup_and_rubble_uses_snowpack_slot():
    kv = _view((".$...", "X.XXX", "X;XXX", "X.XXX", "XXXXX", "_____"), (1, 3),
               cargo=(0, 1, 0, 15, 0, 0), bit=2, hold=4, ores={(1, 2): 1},
               burn=((2, 3), *C.BURN_RANGE[1:]))
    estimate = plan_path(kv, (1, 1))
    assert estimate["seq"] == "UU"
    assert estimate["est_ticks"] == {"lo": 5, "hi": 5}
    assert estimate["est_fuel"] == {"lo": 13, "mid": 13, "hi": 14}
    assert estimate["ore_on_path"] == {"h": 1}
    assert estimate["mass_after"] == 410


def test_capacity_and_unreachable_targets():
    kv = _view((".$...", "X.XXX", "X:XXX", "XXXXX", "XXXXX", "_____"), (1, 1),
               cargo=(0, 3, 0, 1, 0, 0), ores={(1, 2): 1})
    assert plan_path(kv, (1, 2))["mass_after"] == 100
    full = replace(kv, rig=replace(kv.rig, cargo=(1, 3, 1, 0, 0, 0)))
    assert plan_path(full, (1, 2)) is None
    for target in ((-1, 0), (5, 1), (0, 6), (2, 1), (1, 5)):
        assert plan_path(kv, target) is None


def test_heat_bounds_and_warning_order():
    kv = _view((".$.", "X.X", "X~^", "X^X", "XXX", "___"), (1, 1), profile="tiny-shield-two",
               hull=2, flagged=((2, 2),), fuel=1, tick=47)
    result = plan_path(kv, (2, 2), avoid_flagged=False)
    assert result["seq"] == "DR"
    assert result["est_heat_dmg"] == {"lo": 40, "hi": 80}
    assert result["warnings"] == ["unknown_ore", "flagged", "heat", "fuel_upper_exceeds_current", "budget"]
    assert plan_path(kv, (2, 2), avoid_flagged=True) == result
    assert plan_path(kv, (1, 3)) is None
    exact = replace(kv, know=replace(kv.know, heat_rate_seen=6))
    assert plan_path(exact, (2, 2))["est_heat_dmg"] == {"lo": 50, "hi": 50}


@pytest.mark.parametrize("objective", ["fuel", "ticks"])
def test_flagged_penalty_changes_route_only_when_enabled(objective):
    kv = _view((".$...", "XX.:.", "XX...", "XXXXX", "XXXXX", "_____"), (2, 1), bit=1,
               flagged=((3, 1),), burn=((1, 1), *C.BURN_RANGE[1:]))
    avoided = plan_path(kv, (4, 1), objective)
    assert avoided["seq"] == "DRRU"
    assert avoided["flagged_tiles"] == 0
    allowed = plan_path(kv, (4, 1), objective, avoid_flagged=False)
    assert allowed["seq"] == "RR"
    assert allowed["flagged_tiles"] == 1
    assert allowed["warnings"] == ["flagged"]


def test_depot_is_passable_in_preview_graph():
    kv = _view((".$...", "XXXXX", "XXXXX", "XXXXX", "X.X.X", "_____"), (1, 4))
    assert plan_path(kv, (3, 4))["seq"] == "DRRU"


def test_current_position_at_fuel_and_tick_limits():
    kv = _view((".$...", "X.XXX", "XXXXX", "XXXXX", "XXXXX", "_____"), (1, 1),
               cargo=(1, 0, 0, 0, 0, 0), fuel=0, tick=48)
    estimate = plan_path(kv, (1, 1))
    assert estimate == {"target": [1, 1], "seq": "", "steps": 0,
                        "est_ticks": {"lo": 0, "hi": 0}, "est_fuel": {"lo": 0, "mid": 0, "hi": 0},
                        "est_heat_dmg": {"lo": 0, "hi": 0}, "unknown_tiles": 0, "flagged_tiles": 0,
                        "ore_on_path": {}, "mass_after": 15, "warnings": []}


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_t8_hidden_counterfactuals(variant):
    config = stub_engine.make_config(variant=variant)
    world = stub_engine.generate_world(0, config)
    terrain, ore, hazard = (a.copy() for a in (world.terrain0, world.ore0, world.hazard0))
    terrain[2, 16] = 2
    first = replace(world, terrain0=terrain, rules=replace(world.rules, burn=tuple(lo for lo, _ in C.BURN_RANGE)))
    terrain = terrain.copy()
    if variant == "fog":
        terrain[4, 16], ore[4, 16] = 3, 2
    hazard[2, 16] = 1
    second = replace(world, terrain0=terrain, ore0=ore, hazard0=hazard,
                     rules=replace(world.rules, burn=tuple(hi for _, hi in C.BURN_RANGE), heat_rate=9))
    states = tuple(stub_engine.initial_state(w, config) for w in (first, second))
    prefix = [stub_engine.primitive_step(s, "D") for s in states]
    assert prefix[0][1:] == prefix[1][1:] and prefix[0][2] is None
    for pair in (states, tuple(next_state for next_state, _, _ in prefix)):
        a, b = map(stub_engine.knowledge_view, pair)
        assert knowledge_view_equal(a, b)
        for target in ((16, 2), (16, 4), (18, 4), (0, 0)):
            for objective in ("fuel", "ticks"):
                assert plan_path(a, target, objective) == plan_path(b, target, objective)
    assert plan_path(b, (16, 2))["est_fuel"] == {"lo": 1, "mid": 2, "hi": 3}
    assert b.know.terrain_k[3, 16] == 1


def test_t31_hash_seed_and_isolated_source(tmp_path):
    from deephaul.tools.build_dh_api import build

    package = build(tmp_path, active_profile="tiny-route-merge")
    case = corpus("route_merge")[0]
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
case = json.load(sys.stdin)
kv = decode_obs(case['observation'])
estimate = plan_path(kv, tuple(case['target']), case['objective'])
assert not any(name.split('.')[0] == 'deephaul' for name in sys.modules)
print(json.dumps(estimate))
"""
    outputs = [subprocess.check_output([sys.executable, "-B", "-c", code, str(package.parent)],
                                       env={**os.environ, "PYTHONHASHSEED": seed}, cwd=tmp_path,
                                       input=json.dumps(case["input"]).encode()) for seed in ("1", "800")]
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0]) == _case_estimate(case)


def _edge(kv, pos, move, mass, objective, avoid_flagged):
    dx, dy = C.DIRECTION_OFFSETS[move]
    x, y = pos[0] + dx, pos[1] + dy
    if not (0 <= x < kv.width and 0 <= y < kv.height):
        return None
    pos = (x, y)
    terrain = int(kv.know.terrain_k[y, x])
    prof = C.profile(kv.profile)
    if terrain == 9 or any(lo <= y <= hi and level >= kv.rig.tiers[3] + 2
                           for lo, hi, level in prof.heat_bands):
        return None
    bit = kv.rig.bit_active
    if terrain in (1, 10, 11):
        ticks, fuel = 1, 1
    else:
        slot = 0 if terrain == 8 else terrain - 2
        ticks = C.BIT_TICKS[bit][slot]
        pct = C.BIT_FUEL_PCT[bit][slot]
        fuel = ((kv.know.burn_lo[slot] * pct + 99) // 100 +
                (kv.know.burn_hi[slot] * pct + 99) // 100) // 2
    if move == "U":
        fuel += mass // 80
        ticks += mass // 400
    ore = int(kv.know.ore_k[y, x])
    new_mass = mass + (C.ORE_MASS[ore - 1] if ore else 0)
    if new_mass > prof.tier_value[2][kv.rig.tiers[2]]:
        return None
    penalty = 50_000 if avoid_flagged and kv.know.hz_pos[y, x] else 0
    lead = (1000 * fuel + ticks if objective == "fuel" else 1000 * ticks + fuel) + penalty
    return pos, new_mass, lead


def _brute_force(kv, target, objective, avoid_flagged):
    """Dijkstra over simple paths, with no mass dominance or tile-level pruning."""
    start = (kv.rig.x, kv.rig.y)
    queue = [((0, 0, ""), start, C.cargo_mass(kv.rig.cargo), frozenset({start}))]
    while queue:
        key, pos, mass, seen = heappop(queue)
        if pos == target:
            return key
        for move in "UDLR":
            edge = _edge(kv, pos, move, mass, objective, avoid_flagged)
            if edge is None:
                continue
            dest, next_mass, lead = edge
            if dest not in seen:
                heappush(queue, ((key[0] + lead, key[1] + 1, key[2] + move), dest, next_mass, seen | {dest}))
    return None


@st.composite
def _small_known_grid(draw):
    tiles = draw(st.lists(st.sampled_from("..:=#%^&;X"), min_size=12, max_size=12))
    start = draw(st.sampled_from([(x, y) for y in range(5) for x in range(3)]))
    rows = [".$.", *("".join(tiles[i:i + 3]) for i in range(0, 12, 3)), "___"]
    if rows[start[1]][start[0]] not in ".$":
        row = rows[start[1]]
        rows[start[1]] = row[:start[0]] + "." + row[start[0] + 1:]
    eligible = [(x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile in ":=#%^&;"]
    ore_ids = draw(st.lists(st.integers(0, 6), min_size=len(eligible), max_size=len(eligible)))
    flags = draw(st.lists(st.booleans(), min_size=len(eligible), max_size=len(eligible)))
    burn = tuple((draw(st.integers(lo, hi)), hi) for lo, hi in C.BURN_RANGE)
    return _view(rows, start, profile="tiny-shield-two", bit=draw(st.integers(0, 3)),
                 cargo=(0, 0, 0, 0, 0, draw(st.integers(0, 12))), hold=4,
                 shield=draw(st.integers(0, 2)), burn=burn,
                 ores=dict(zip(eligible, ore_ids)), flagged=tuple(pos for pos, flag in zip(eligible, flags) if flag))


@settings(max_examples=250, derandomize=True, database=None, deadline=None)
@given(kv=_small_known_grid(), target=st.tuples(st.integers(0, 2), st.integers(0, 5)),
       objective=st.sampled_from(("fuel", "ticks")), avoid_flagged=st.booleans())
def test_known_routes_are_legal_and_optimal(kv, target, objective, avoid_flagged):
    expected = _brute_force(kv, target, objective, avoid_flagged)
    estimate = plan_path(kv, target, objective, avoid_flagged)
    if expected is None:
        assert estimate is None
        return
    assert estimate is not None
    pos = kv.rig.x, kv.rig.y
    mass = C.cargo_mass(kv.rig.cargo)
    seen = {pos}
    lead = 0
    for move in estimate["seq"]:
        edge = _edge(kv, pos, move, mass, objective, avoid_flagged)
        assert edge is not None
        pos, mass, cost = edge
        assert pos not in seen
        seen.add(pos)
        lead += cost
    assert pos == target
    assert mass == estimate["mass_after"]
    assert (lead, estimate["steps"], estimate["seq"]) == expected
