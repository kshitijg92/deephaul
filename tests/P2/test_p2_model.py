"""P_B's own integer model against C0's literal vectors and against the real engine."""
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from deephaul.core import constants as C
from deephaul.planners.b.model import CELL, HULL, KIT, RECALL, SHIELD, Sim
from deephaul.core import engine as E
from deephaul.testing.fixtures import _load, corpus, materialize, tiny_world


def open_default_state():
    """Default geometry with every interior tile open (literal vectors place their own tiles)."""
    cfg = E.make_config()
    world = E.generate_world(0, cfg)
    terrain = np.ones_like(world.terrain0)
    terrain[0, 12:20], terrain[119, :] = 10, 11
    empty = np.zeros_like(world.ore0)
    return E.initial_state(world, cfg, terrain=terrain, ore=empty, hazard=empty.copy())


def default_sim(**rig):
    s = Sim.of(open_default_state())
    for k, v in rig.items():
        setattr(s, k, v)
    return s


def put(s, x, y, terrain, hazard=0, ore=0):
    i = y * s.w + x
    s.t[i], s.z[i], s.o[i] = terrain, hazard, ore


def test_long_macro_matches_the_corpus_receipt():
    case = corpus("long_macro")[0]
    inp, full = case["input"], case["expected"]["full"]
    cfg = E.make_config("haul", inp["config"]["variant"], profile=inp["config"]["profile"])
    rig = E.initial_state(tiny_world(inp["world"]), cfg).rig
    rig = replace(rig, **{k: tuple(v) if isinstance(v, list) else v for k, v in inp["rig"].items()})
    sim = Sim.of(E.initial_state(tiny_world(inp["world"]), cfg, rig=rig))
    before = (sim.tick, sim.fuel, sim.hull, list(sim.cargo))
    err, executed, interrupt = sim.act(inp["action"])
    d = full["d"]
    assert (err, executed, interrupt) == (full["error"], full["executed"], full["interrupted"])
    assert sim.tick - before[0] == d["ticks"] and sim.fuel - before[1] == d["fuel"]
    assert sim.hull - before[2] == d["hull"]
    assert {g: b - a for g, a, b in zip(C.ORE_GLYPHS, before[3], sim.cargo) if a != b} == d["cargo"]
    assert [sim.x, sim.y] == d["pos"][1]
    learned = full["learned"]["burn"]
    for glyph, value in learned.items():
        slot = C.burn_slot(C.TERRAIN_GLYPHS.index(glyph))
        assert sim.blo[slot] == sim.bhi[slot] == value


@pytest.mark.parametrize("case", [c for c in corpus("regressions") if c["id"].startswith("shield-4-gas")],
                         ids=lambda c: c["id"])
def test_shield_four_gas_rounding(case):
    inp = case["input"]
    s = default_sim(x=16, y=10, gas=inp["raw"])
    s.tiers[HULL], s.tiers[SHIELD] = inp["hull_tier"], inp["shield_tier"]
    put(s, 16, 11, 4, hazard=1)
    hull = s.hull
    assert s.prim("D") is None and s.hit
    assert hull - s.hull == case["expected"]["damage"]


def test_heat_order_kit_destroys_before_healing():
    inp = next(c for c in corpus("regressions") if c["id"] == "heat-order-0")["input"]
    s = default_sim(x=16, y=inp["row"], hull=inp["hull"], heat=inp["raw_heat"])
    s.tiers[SHIELD] = inp["shield"]
    s.items[KIT] = 1
    s.act({"type": "use", "item": "repair_kit"})
    assert s.outcome == "destroyed" and s.hull == 0 and s.items[KIT] == 0


def test_heat_order_hot_recall_pays_twenty_ticks_then_relocates():
    case = next(c for c in corpus("regressions") if c["id"] == "heat-order-1")
    inp = case["input"]
    s = default_sim(x=16, y=inp["row"], hull=inp["hull"], heat=inp["raw_heat"])
    s.tiers[SHIELD] = inp["shield"]
    s.items[RECALL] = 1
    assert s.act({"type": "use", "item": "recall"})[0] is None
    assert inp["hull"] - s.hull == case["expected"]["expected_heat"]
    assert [s.x, s.y] == case["expected"]["expected_pos"]


@pytest.mark.parametrize("burn", next(c for c in corpus("regressions") if c["id"] == "fuel-refusal-0")
                         ["input"]["burn_values"])
def test_knowledge_based_fuel_refusal_is_identical_for_every_burn(burn):
    inp = next(c for c in corpus("regressions") if c["id"] == "fuel-refusal-0")["input"]
    s = default_sim(x=16, y=69, fuel=inp["fuel"])
    s.burn = s.burn[:4] + (burn, s.burn[5])
    s.bhi[4] = inp["burn_hi"]
    put(s, 16, 70, C.TERRAIN_GLYPHS.index(inp["tile"]))
    assert s.act({"type": "moves", "seq": "D"}) == (None, 0, "fuel_low")
    assert (s.x, s.y, s.fuel, s.tick) == (16, 69, inp["fuel"], 0)


@pytest.mark.parametrize("case", [c for c in corpus("regressions") if c["id"].startswith("fall-budget")],
                         ids=lambda c: c["id"])
def test_fall_budget(case):
    inp, exp = case["input"], case["expected"]
    s = default_sim(x=16, y=10)
    put(s, 16, 11, 4, hazard=2)
    for k in range(inp["open_below"]):
        put(s, 16, 12 + k, 1)
    put(s, 16, 12 + inp["open_below"], 4)
    s.tick = s.budget - C.dig_ticks(4, 0) - inp["remaining"]
    s.act({"type": "moves", "seq": "D"})
    assert s.y - 11 == exp["expected_falls"]
    assert (s.tick == s.budget) == exp["end_if_exhausted"]
    assert (s.outcome == "timeout") == exp["end_if_exhausted"]


def test_consumable_and_service_boundaries():
    rows = {c["input"]["name"]: c for c in corpus("boundaries") if c["id"].startswith("consumables")}
    s = default_sim()
    s.items[CELL] = rows["atomic-quantity"]["input"]["carried"]
    assert s.act(rows["atomic-quantity"]["input"]["action"])[0] == rows["atomic-quantity"]["expected"]["error"]
    s = default_sim(fuel=rows["cell-overflow"]["input"]["fuel"])
    s.items[CELL] = 1
    s.act(rows["cell-overflow"]["input"]["action"])
    assert s.fuel - rows["cell-overflow"]["input"]["fuel"] == rows["cell-overflow"]["expected"]["expected_gained"]
    s = default_sim(fuel=rows["refuel-clamp"]["input"]["fuel"])
    credits = s.credits
    s.act(rows["refuel-clamp"]["input"]["action"])
    assert s.fuel - rows["refuel-clamp"]["input"]["fuel"] == rows["refuel-clamp"]["expected"]["expected_gained"]
    assert credits - s.credits == rows["refuel-clamp"]["expected"]["expected_cost"]
    s = default_sim(hull=rows["kit-overflow"]["input"]["hull"])
    s.items[KIT] = 1
    s.act(rows["kit-overflow"]["input"]["action"])
    assert s.hull - rows["kit-overflow"]["input"]["hull"] == rows["kit-overflow"]["expected"]["expected_gained"]


PORTABLE = [v for v in _load("transition_vectors")["transitions"]
            if all(a["type"] not in ("move_to", "return_to_base") for a in v["actions"])]


def test_portable_transition_vectors_exist():
    assert PORTABLE                       # previews are outside P_B's alphabet and are skipped


@pytest.mark.parametrize("vector", PORTABLE, ids=lambda v: v["case"]["name"])
def test_transition_vectors(vector):
    state = materialize(vector["case"], backend=E)
    s = Sim.of(state)
    for action, exp in zip(vector["actions"], vector["expected"]):
        before = (s.tick, s.fuel, s.hull, s.credits, list(s.cargo), [s.x, s.y])
        err, executed, interrupt = s.act(action)
        assert (err, executed, interrupt) == (exp["error"], exp["executed"], exp["interrupted"])
        d = exp["d"]
        assert [s.tick - before[0], s.fuel - before[1], s.hull - before[2], s.credits - before[3]] == \
               [d["ticks"], d["fuel"], d["hull"], d["credits"]]
        assert {g: b - a for g, a, b in zip(C.ORE_GLYPHS, before[4], s.cargo) if a != b} == d["cargo"]
        assert [before[5], [s.x, s.y]] == d["pos"]


@settings(max_examples=150, deadline=None)
@given(st.integers(0, 4), st.integers(0, 4), st.text("UDLR", min_size=1, max_size=12),
       st.integers(0, 6), st.integers(14, 20))
def test_open_space_moves_agree_with_the_real_engine(x, y, seq, fuel, budget):
    cfg = E.make_config("haul", "full", profile="tiny-stub", tick_budget=budget, call_cap=10)
    world = tiny_world("stub")
    start = E.initial_state(world, cfg, rig=replace(E.initial_state(world, cfg).rig, x=x, y=y, fuel=fuel))
    after, reply = E.step(start, {"type": "moves", "seq": seq})
    s = Sim.of(start)
    err, executed, interrupt = s.act({"type": "moves", "seq": seq})
    assert (executed, interrupt) == (reply["executed"], reply["interrupted"])
    assert (s.x, s.y, s.fuel, s.tick, s.credits, s.outcome) == (
        after.rig.x, after.rig.y, after.rig.fuel, after.tick, after.rig.credits, after.outcome)


# ---- differential checks against core.engine (mismatch classes are reported in ISSUES) ----------

def test_model_agrees_with_the_engine_on_random_play_from_every_fixture():
    from p2_diff import fuzz
    from deephaul.testing.fixtures import tiny_world_cases
    states = [s for _, s in tiny_world_cases(backend=E)]
    assert fuzz(states, 8, 12, seed=11) == []


def test_model_agrees_with_the_engine_on_generated_worlds_and_deep_openings():
    from p2_diff import compare, random_actions
    rng = np.random.Generator(np.random.PCG64(3))
    found = []
    for seed in range(3):
        for variant in ("fog", "full"):
            cfg = E.make_config("haul", variant)
            w = E.generate_world(seed, cfg)
            base = E.initial_state(w, cfg)
            found += [m for m in (compare(base, random_actions(rng, 25)) for _ in range(6)) if m]
            for y in (29, 56, 69, 72, 76, 80, 97, 116):
                x = int(rng.integers(0, 32))
                t, o, z = w.terrain0.copy(), w.ore0.copy(), w.hazard0.copy()
                t[y, x], o[y, x], z[y, x] = 1, 0, 0
                rig = replace(base.rig, x=x, y=y, fuel=int(rng.integers(5, 300)), hull=int(rng.integers(5, 101)),
                              tiers=tuple(int(rng.integers(0, 5)) for _ in range(5)),
                              items=tuple(int(rng.integers(0, 2)) for _ in range(4)),
                              cargo=tuple(int(rng.integers(0, 3)) for _ in range(6)))
                s = E.initial_state(w, cfg, rig=rig, terrain=t, ore=o, hazard=z, tick=int(rng.integers(0, 2990)))
                found += [m for m in (compare(s, random_actions(rng, 15, at_base_bias=0.05)) for _ in range(4)) if m]
    assert found == []


def test_model_agrees_with_the_engine_along_planner_trajectories():
    from p2_diff import snapshot_engine, snapshot_model
    from deephaul.planners.b.plan import plan_state_with_backend

    class Checked:
        checks, bad = 0, []

        def step(self, state, action):
            out, reply = E.step(state, action)
            if state.outcome == "running":
                sim = Sim.of(state)
                got = sim.act(action)
                if out.outcome not in ("running", "arrived"):
                    sim.cargo = [0] * 6
                Checked.checks += 1
                if got != (reply["error"], reply["executed"], reply["interrupted"]) or \
                        snapshot_engine(out) != snapshot_model(sim):
                    Checked.bad.append(action)
            return out, reply
        initial_state, haul = staticmethod(E.initial_state), staticmethod(E.haul)

    r = plan_state_with_backend(E.reset(4, E.make_config("haul", "fog")), 120, backend=Checked(),
                                stop_after_units=1500)
    assert r["arrived"] and Checked.checks > 1000 and Checked.bad == []
