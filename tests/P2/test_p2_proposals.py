"""P_B's router, partial-state bound and SKU enumeration on fixture arrays."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from deephaul.core import constants as C
from deephaul.core.types import Config
from deephaul.planners.b.bound import _revenue, market_bound, sprint_bound, unpaid_shield
from deephaul.planners.b.macros import Ctx, _blast_tree
from deephaul.planners.b.model import CELL, SHIELD, Sim
from deephaul.planners.b.quantities import base_choices, consumable_buys, sells, service_buys, submaps
from deephaul.planners.b.routes import PREFS, Router, build, depot_tiles, nearest
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import _load, tiny_world_cases

ROOT = Path(__file__).resolve().parents[2]
CASES = dict(tiny_world_cases(backend=E))


def route(sim, pref=0):
    tr = build(sim, PREFS[pref], depot_tiles(sim))
    goal = nearest(tr, depot_tiles(sim))
    return tr, goal


def test_route_to_the_depot_matches_model_execution():
    sim = Sim.of(CASES["dig-one"])
    tr, goal = route(sim)
    seq = tr.seq(goal)
    assert seq == "DDDDD"
    probe = sim.clone()
    probe.moves(seq)
    assert probe.outcome == "arrived" and probe.tick - sim.tick == tr.ticks[goal]
    assert sim.fuel - probe.fuel == tr.fuel[goal]


def test_heat_lock_closes_the_route_until_the_shield_is_bought():
    sim = Sim.of(CASES["shield-two"])
    assert route(sim)[1] is None
    sim.tiers[SHIELD], sim.fuel = 2, 10 ** 6
    assert route(sim)[1] is not None


def test_knowledge_based_affordability_cuts_the_first_dig():
    sim = Sim.of(CASES["tight-fuel"])
    tr, goal = route(sim)
    assert goal is None and not tr.reached(sim.w + sim.x)


def test_keel_needs_a_charge_and_the_blast_route_finds_one():
    s = CASES["charge-gap"]
    sim = Sim.of(s)
    assert route(sim)[1] is None
    ctx = Ctx(None, Router(), None, s)
    tr = _blast_tree(ctx, sim, PREFS[0], depot_tiles(sim))
    assert nearest(tr, depot_tiles(sim)) is not None


def test_cave_in_falls_are_modelled_in_the_cave_tolerant_route():
    sim = Sim.of(CASES["cave-fall"])
    sim.hull = 10 ** 4
    assert route(sim, 0)[1] is None
    tr, goal = route(sim, 5)
    assert goal is not None
    probe = sim.clone()
    probe.moves(tr.seq(goal))
    assert probe.outcome == "running" and probe.y > 4          # stopped by the cave-in, after the fall
    executed, _ = probe.moves(tr.seq(goal)[probe_steps_to_cave(sim, tr.seq(goal)):])
    assert probe.outcome == "arrived"


def probe_steps_to_cave(sim, seq):
    p = sim.clone()
    for k, d in enumerate(seq):
        p.prim(d)
        if p.hit:
            return k + 1
    return len(seq)


def test_router_cache_hits_equal_recomputation_and_miss_on_map_change():
    sim = Sim.of(CASES["two-pickups"])
    router = Router()
    a = router.tree(sim, PREFS[0])
    assert router.tree(sim, PREFS[0]) is a and router.hits == 1
    b = build(sim, PREFS[0])
    assert a.cost == b.cost and a.par == b.par
    changed = sim.clone()
    changed.t[2 * sim.w + 1] = 1
    assert router.tree(changed, PREFS[0]) is not a and router.misses == 2


def test_routes_are_identical_across_hash_seeds():
    code = ("import json;from deephaul.testing import stub_engine as E;"
            "from deephaul.testing.fixtures import tiny_world_cases;"
            "from deephaul.planners.b.model import Sim;from deephaul.planners.b.routes import PREFS,build;"
            "out={n:[build(Sim.of(s),p).par for p in PREFS[:4]] for n,s in tiny_world_cases(backend=E)};"
            "print(json.dumps(out,sort_keys=True))")
    outs = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(ROOT))).stdout
            for seed in (0, 1)]
    assert outs[0] == outs[1] and outs[0]


# ---- the partial-state market bound -------------------------------------------------------

def brute_revenue(prices, counts, sold, cap):
    best = 0
    for d in product(*(range(n + 1) for n in counts)):
        if sum(C.ORE_MASS[o] * k for o, k in enumerate(d)) > cap:
            continue
        total = 0
        for o, (p, n, k) in enumerate(zip(prices, counts, sold)):
            total += sum(C.unit_price(p, k + j) for j in range(n - d[o])) + sum(C.unit_price(p, j) for j in range(d[o]))
        best = max(best, total)
    return best


@settings(max_examples=64, deadline=None)
@given(st.lists(st.integers(0, 4), min_size=6, max_size=6), st.lists(st.integers(5, 480), min_size=6, max_size=6),
       st.lists(st.integers(0, 40), min_size=6, max_size=6), st.integers(0, 140))
def test_market_dp_equals_exhaustive_enumeration(counts, prices, sold, cap):
    assert _revenue(prices, counts, sold, cap) == brute_revenue(prices, counts, sold, cap)


@pytest.mark.parametrize("vector", _load("reference_vectors")["bounds"], ids=lambda v: f"y{v['y']}")
def test_checkpoint_relative_bound_matches_the_e016_vectors(vector):
    inputs, start = vector["inputs"], vector["inputs"]["start"]
    w = E.generate_world(vector["world_seed"], Config())
    rig = E.initial_state(w, Config()).rig
    t, o = w.terrain0.copy(), w.ore0.copy()
    for x, y, terrain, ore in vector["map_ore"]:
        t[y, x], o[y, x] = terrain, ore
    s = E.initial_state(w, Config(), rig=replace(rig, y=start["y"], credits=start["credits"], cargo=tuple(start["cargo"]),
                        tiers=(0, 0, start["hold_tier"], start["shield_tier"], 0)), terrain=t, ore=o,
                        sold_surface=tuple(start["sold_surface"]))
    s = replace(s, world=replace(s.world, rules=replace(s.world.rules, price=tuple(inputs["prices"]))))
    assert unpaid_shield(C.DEFAULT, start["y"], start["shield_tier"]) == vector["unpaid_shield"]
    assert market_bound(s) == vector["ub_market"]


def test_sprint_bound_is_tick_plus_rows_to_the_depot():
    s = CASES["return-from-core"]
    assert sprint_bound(s) == s.tick + C.profile(s.config.profile).depot_row - s.rig.y


# ---- SKU and quantity enumeration -----------------------------------------------------------

def test_consumable_quantities_are_every_affordable_unit_count():
    sim = Sim.of(E.reset(0, E.make_config()))
    got = [(a["item"], a.get("qty", 1)) for a in consumable_buys(sim)]
    assert got == [("fuel_cell", 1), ("fuel_cell", 2), ("fuel_cell", 3), ("repair_kit", 1), ("repair_kit", 2),
                   ("charge", 1), ("charge", 2), ("recall", 1)]
    assert all("qty" not in a for a in consumable_buys(sim) if a.get("qty", 1) == 1)


def test_service_quantities_are_distinct_and_clipped():
    sim = Sim.of(E.reset(0, E.make_config()))
    sim.fuel = 290
    options = service_buys(sim, "refuel")
    assert [a.get("qty") for a in options] == list(range(1, 10)) + [None]   # the fill omits qty
    assert service_buys(sim, "repair") == []


def test_sale_submaps_and_every_base_choice_is_legal():
    sim = Sim.of(E.reset(0, E.make_config()))
    sim.cargo = [2, 1, 0, 0, 0, 0]
    assert len(submaps(sim.cargo)) == 3 * 2 - 1
    assert sells(sim)[-1] == {"type": "sell"}
    for action in base_choices(sim):
        trial = sim.clone()
        assert trial.act(action)[0] is None, action
    sim.items[CELL] = 3
    assert not any(a.get("item") == "fuel_cell" for a in consumable_buys(sim))
