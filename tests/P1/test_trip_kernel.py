"""Literal physics vectors and C0's public trip ABI."""
import ast
from dataclasses import asdict, fields, replace
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Literal

import numpy as np
import pytest

from deephaul.core import constants as C, engine
from deephaul.core.types import ActionSet, Rig
from deephaul.harness.bundle import build_bundle
from deephaul.planners.a import trip_kernel as K
from deephaul.testing.fixtures import corpus, tiny_world
from deephaul.tools.build_dh_api import build


def inputs(name="stub", **overrides):
    cfg = engine.make_config(profile=f"tiny-{name}", **overrides)
    state = engine.initial_state(tiny_world(name), cfg)
    r = state.world.rules
    scn = K.Scenario(cfg.profile, state.terrain, state.ore, state.hazard, r.price, r.burn,
                     r.gas_dmg, r.cave_dmg, r.heat_rate)
    rs = K.RigState(state.rig, state.tick, state.calls, cfg.tick_budget, cfg.call_cap,
                    cfg.action_set, state.sold_surface, state.know.burn_hi)
    return scn, rs, state


def synthetic(name="tiny-stub", **rig_fields):
    p = C.profile(name)
    scn, rs, _ = inputs()
    t = np.ones((p.height, p.width), np.uint8)
    t[0, p.base_x[0]:p.base_x[1] + 1], t[p.depot_row] = 10, 11
    r = replace(rs.rig, **({"x": p.spawn[0], "y": 0} | rig_fields))
    return replace(scn, profile=name, terrain=t, ore=np.zeros_like(t), hazard=np.zeros_like(t)), replace(rs, rig=r)


def walk(scn, rs):
    return K._Walk(scn, rs, K._Work(1000))


def physical_opening(scn, rs):
    config = engine.make_config(profile=scn.profile, tick_budget=rs.tick_budget,
                                call_cap=rs.call_cap, action_set=rs.action_set)
    world = engine.generate_world(0, config) if scn.profile == "default" else tiny_world(scn.profile)
    world = replace(world, rules=replace(world.rules, price=scn.price, burn=scn.burn, gas_dmg=scn.gas_dmg,
                                         cave_dmg=scn.cave_dmg, heat_rate=scn.heat_rate))
    state = engine.initial_state(world, config, rig=rs.rig, tick=rs.tick, sold_surface=rs.sold_surface,
                                 terrain=scn.terrain.copy(), ore=scn.ore.copy(), hazard=scn.hazard.copy())
    return replace(state, calls=rs.calls, know=replace(state.know, burn_hi=rs.burn_hi))


def assert_real_prefix(w):
    w.close()
    state = physical_opening(w.scn, w.rs)
    for action in w.actions:
        state, receipt = engine.step(state, action)
        assert receipt["ok"] and receipt["executed"] == len(action.get("seq", ""))
    assert (w.rig, w.tick, w.calls, w.outcome) == (state.rig, state.tick, state.calls, state.outcome)
    assert (w.hi, w.sold) == (state.know.burn_hi, state.sold_surface)
    for field in ("terrain", "ore", "hazard"):
        np.testing.assert_array_equal(getattr(w, field), getattr(state, field))


def proposals(scn, rs, **kw):
    return K.propose(scn, rs, **(dict(objective="haul", work_units=500, max_plans=64,
                                     route_alts=2, seed=1) | kw))


def episodes(scn, rs, **kw):
    return K.complete(scn, rs, **(dict(objective="haul", work_units=200, max_plans=4,
                                      max_trips=3, beam=4, seed=1) | kw))


def test_frozen_kernel_abi():
    ints = tuple[int, ...]
    records = {
        K.Scenario: dict(profile=str, terrain=np.ndarray, ore=np.ndarray, hazard=np.ndarray,
                         price=ints, burn=ints, gas_dmg=int, cave_dmg=int, heat_rate=int),
        K.RigState: dict(rig=Rig, tick=int, calls=int, tick_budget=int, call_cap=int,
                         action_set=ActionSet, sold_surface=ints, burn_hi=ints),
        K.TripPlan: dict(actions=tuple[dict, ...], ends=Literal["base", "arrival"], est_tick=int,
                         est_calls=int, est_credits=int, est_haul=int | None),
        K.EpisodePlan: dict(trips=tuple[K.TripPlan, ...], arrival_tick=int, calls=int, haul=int),
    }
    for cls, expected in records.items():
        assert cls.__dataclass_params__.frozen and cls.__slots__ == tuple(expected)
        assert [(f.name, f.type) for f in fields(cls)] == list(expected.items())
    for fn, options in ((K.propose, ("max_plans", "route_alts")), (K.complete, ("beam", "max_trips", "max_plans"))):
        params = inspect.signature(fn).parameters
        assert tuple(params) == ("scn", "rs", "objective", *options, "work_units", "seed")
        for name, param in params.items():
            kind = param.POSITIONAL_OR_KEYWORD if name in ("scn", "rs") else param.KEYWORD_ONLY
            assert param.kind == kind and param.default is param.empty


@pytest.mark.parametrize("action_set", ["macro", "primitive"])
def test_direct_and_nested_completions_replay(action_set):
    scn, rs, initial = inputs(action_set=action_set)
    rs = replace(rs, tick_budget=20, call_cap=10)
    kw = dict(objective="haul", beam=2, max_trips=2, max_plans=2, work_units=12, seed=1)
    result = K.complete(scn, rs, **kw)
    assert len(K.complete(scn, rs, **(kw | {"work_units": 11}))) == 1
    assert [tuple(t.ends for t in p.trips) for p in result] == [("arrival",), ("base", "arrival")]
    for p in result:
        state = initial
        for trip in p.trips:
            for a in trip.actions:
                state, reply = engine.step(state, a)
                assert reply["ok"] and reply["interrupted"] is None
            assert (state.tick, state.calls, state.rig.credits) == (trip.est_tick, trip.est_calls, trip.est_credits)
        assert (state.outcome, engine.haul(state)) == ("arrived", p.haul)


@pytest.mark.parametrize("steps,batch,available,expected", [
    (65, "macro", 2, [64, 1]), (65, "macro", 1, []), (64, "macro", 1, [64]),
    (2, "macro", 1, [2]), (2, "primitive", 2, [1, 1]), (2, "primitive", 1, []),
])
def test_packing_on_last_call_and_tick(steps, batch, available, expected):
    scn, rs = synthetic("tiny-long-macro", y=66 - steps)
    rs = replace(rs, calls=400-available, call_cap=400, tick=3000-steps, tick_budget=3000, action_set=batch)
    result = episodes(scn, rs, work_units=steps, max_trips=1)
    assert [len(a["seq"]) for p in result for a in p.trips[0].actions] == expected
    if expected:
        assert (result[0].arrival_tick, result[0].calls) == (3000, 400)
        assert not episodes(scn, rs, work_units=steps-1, max_trips=1)
        state = physical_opening(scn, rs)
        for action in result[0].trips[0].actions:
            state, reply = engine.step(state, action)
            assert reply["executed"] == len(action["seq"])
        assert (state.outcome, state.tick, state.calls, state.rig.credits) == ("arrived", 3000, 400, result[0].haul)


@pytest.mark.parametrize("case", corpus("regressions")[:16], ids=lambda c: c["id"])
def test_literal_physics_regressions(case):
    src, exp = case["input"], case["expected"]
    if case["id"].startswith("shield"):
        scn, rs = synthetic(tiers=(0, src["hull_tier"], 0, src["shield_tier"], 0))
        scn.terrain[1, 2], scn.hazard[1, 2] = 4, 1
        w = walk(replace(scn, gas_dmg=src["raw"]), rs)
        assert w.move("D") is None
        assert rs.rig.hull - w.rig.hull == exp["damage"]
        assert w.packing == 0 and not w.hazard[1, 2] and scn.hazard[1, 2] == 1
    elif case["id"].startswith("heat"):
        scn, rs = synthetic("default", y=src["row"], hull=src["hull"],
                            tiers=(0, 0, 0, src["shield"], 0), items=(0, 1, 0, 1))
        w = walk(replace(scn, heat_rate=src["raw_heat"]), rs)
        w.transaction({"type": "use", "item": src["item"]})
        assert w.tick == C.USE_TICKS[C.ITEMS.index(src["item"])]
        if "outcome" in exp:
            assert (w.outcome, w.rig.hull, w.rig.items[1]) == (exp["outcome"], 0, 0)
        else:
            assert list((w.rig.x, w.rig.y)) == exp["expected_pos"]
            assert w.rig.hull == rs.rig.hull - exp["expected_heat"]
    elif case["id"].startswith("fuel"):
        for true in src["burn_values"]:
            scn, rs = synthetic(fuel=src["fuel"])
            scn.terrain[1, 2] = C.TERRAIN_GLYPHS.index(src["tile"])
            scn = replace(scn, burn=scn.burn[:4] + (true,) + scn.burn[5:])
            w = walk(scn, replace(rs, burn_hi=rs.burn_hi[:4] + (src["burn_hi"],) + rs.burn_hi[5:]))
            assert w.move("D") == "insufficient_fuel" and w.tick == 0 and w.rig == rs.rig
            state, receipt = engine.step(physical_opening(scn, w.rs), {"type": "moves", "seq": "D"})
            assert receipt["interrupted"] == exp["interrupt"] and receipt["executed"] == 0
            assert state.rig == w.rig and state.tick == w.tick and state.calls == w.calls + 1
    else:
        scn, rs = synthetic("tiny-long-macro", y=4, hull=100)
        scn.terrain[5, 1], scn.hazard[5, 1] = 2, 2
        scn.terrain[9, 1] = 2
        w = walk(scn, replace(rs, tick_budget=2 + src["remaining"]))
        assert w.move("D") is None
        assert w.rig.y == 5 + exp["expected_falls"]
        assert w.tick == 2 + exp["expected_falls"]
        assert (w.outcome == "timeout") == exp["end_if_exhausted"]
        assert list(w.terrain[2:5, 1]) == [1, 8, 8]
    assert_real_prefix(w)


@pytest.mark.parametrize("tile", range(2, 9))
@pytest.mark.parametrize("bit", range(4))
def test_dig_and_learn_true_base_burn_for_readmission(tile, bit):
    scn, rs = synthetic(bit_active=bit, bits_owned=15)
    slot = C.burn_slot(tile)
    lo, hi = C.BURN_RANGE[slot]
    burn = K._slot(scn.burn, slot, lo)
    scn = replace(scn, burn=burn)
    scn.terrain[1:3, 2] = tile
    cost = C.dig_fuel(lo, tile, bit)
    start_fuel = max(C.dig_fuel(hi, tile, bit), 2 * cost)
    w = walk(scn, replace(rs, rig=replace(rs.rig, fuel=start_fuel)))
    for y in (1, 2):
        assert w.move("D") is None
        assert w.tick == y * C.dig_ticks(tile, bit)
        assert w.rig.fuel == start_fuel - y * cost and w.hi[slot] == lo
        assert scn.terrain[y, 2] == tile and w.terrain[y, 2] == 1
    assert_real_prefix(w)


def test_lethal_cave_skips_rubble_and_falls_and_heat_is_not_a_batch_interrupt():
    scn, rs = synthetic("default", y=69, hull=4)
    scn.terrain[70, 16], scn.hazard[70, 16] = 2, 2
    w = walk(scn, rs)
    assert w.move("D") is None and w.outcome == "destroyed"
    assert (w.rig.y, w.rig.hull, w.tick, w.terrain[69, 16], w.hazard[70, 16]) == (70, 0, 2, 1, 0)
    assert_real_prefix(w)
    scn.hazard[70, 16] = 0
    w = walk(scn, replace(rs, rig=replace(rs.rig, hull=100)))
    assert w.move("D") is None and w.move("D") is None
    assert w.actions == ({"type": "moves", "seq": "DD"},)
    assert w.rig.hull == 100 - 3 * scn.heat_rate
    assert_real_prefix(w)


def test_cave_replans_at_fallen_position_and_splits_call():
    scn, rs = synthetic("tiny-long-macro", y=60)
    scn.terrain[1:66, 0] = scn.terrain[1:66, 2] = 9
    scn.terrain[61, 1], scn.hazard[61, 1] = 2, 2
    p, = episodes(scn, rs, max_plans=1, work_units=3)
    assert p.trips[0].actions == ({"type": "moves", "seq": "D"}, {"type": "moves", "seq": "DD"})
    assert (p.arrival_tick, p.calls) == (7, 2)
    assert not episodes(scn, replace(rs, call_cap=1), max_trips=1)


def test_stranded_before_field_charge_but_not_inside_open_macro():
    scn, rs = synthetic(fuel=1, items=(0, 0, 1, 0))
    w = walk(scn, rs)
    assert w.move("D") is None and w.packing == 1
    assert not w.transaction({"type": "use", "item": "charge", "dir": "D"})
    assert w.outcome == "stranded" and w.calls == 1
    assert_real_prefix(w)


def test_charge_at_profile_edge_preserves_surface_and_depot_and_branches():
    scn, rs = synthetic(x=0, y=1, items=(0, 0, 1, 0))
    scn.terrain[1:3, :2], scn.ore[1, 1], scn.hazard[2, 1] = 9, 2, 1
    w = walk(scn, rs)
    other = w.fork()
    assert not other.transaction({"type": "use", "item": "charge", "dir": "U"})
    assert w.transaction({"type": "use", "item": "charge", "dir": "R"})
    assert w.rig.items[2] == 0 and w.tick == 4 and not w.ore.any() and not w.hazard.any()
    assert (w.terrain[1:3, :2] == 1).all() and (other.terrain[1:3, :2] == 9).all()
    assert np.array_equal(w.terrain[[0, -1]], scn.terrain[[0, -1]])
    assert_real_prefix(w)


def test_partial_sale_and_retained_cargo_fresh_depot_on_return():
    scn, rs = synthetic(cargo=(4, 0, 0, 0, 0, 0))
    w = walk(replace(scn, price=(5,) * 6), replace(rs, sold_surface=(29,) * 6))
    assert w.transaction({"type": "sell", "items": {"h": 2}})
    assert (w.rig.credits, w.sold[0], w.rig.cargo[0]) == (404, 31, 2)
    assert K._navigate(w, "depot", 0)
    assert (w.rig.credits, w.rig.cargo, w.sold[0]) == (413, (0,) * 6, 31)
    assert_real_prefix(w)


def test_all_affordable_service_and_consumable_quantities_switch_and_jettison():
    scn, rs = synthetic(fuel=277, hull=98, credits=5, bits_owned=3, cargo=(2, 1, 0, 0, 0, 0))
    w = walk(scn, rs)
    acts = list(K._base_actions(w))
    assert {a["qty"] for a in acts if a.get("item") == "refuel"} == set(range(1, 24))
    assert {a["qty"] for a in acts if a.get("item") == "repair"} == {1, 2}
    assert sum(a["type"] == "jettison" for a in acts) == 5
    assert w.transaction({"type": "switch_bit", "bit": "comb"})
    assert w.transaction({"type": "buy", "item": "refuel", "qty": 200})
    assert (w.rig.fuel, w.rig.credits, w.rig.bit_active) == (300, 0, 1)
    assert_real_prefix(w)
    w = walk(scn, replace(rs, rig=replace(rs.rig, credits=330)))
    assert {a["qty"] for a in K._base_actions(w) if a.get("item") == "fuel_cell"} == {1, 2, 3}
    assert w.transaction({"type": "buy", "item": "fuel_cell", "qty": 3})
    assert w.transaction({"type": "use", "item": "fuel_cell"})
    assert (w.rig.fuel, w.rig.credits, w.rig.items[0], w.tick) == (300, 0, 2, 4)
    assert_real_prefix(w)


def test_core_return_by_foot_or_recall_and_four_site_partial_harvests():
    scn, rs = synthetic("default", y=82, tiers=(0, 0, 0, 3, 0), items=(0, 0, 0, 1))
    plans = proposals(scn, rs, work_units=200, route_alts=1)
    assert any(p.ends == "base" and p.actions[0]["type"] == "moves" for p in plans)
    assert any(p.ends == "base" and p.actions[0].get("item") == "recall" for p in plans)
    scn, rs = synthetic("tiny-long-macro")
    for y in (1, 9, 17, 25, 33, 41, 49):
        scn.terrain[y, 1], scn.ore[y, 1] = 2, 1
    plans = proposals(scn, rs, work_units=4000, max_plans=200)
    lengths = {sum(len(a["seq"]) for a in p.actions) for p in plans
               if p.ends == "base" and all(a["type"] == "moves" for a in p.actions)}
    assert {2, 18, 34, 50, 66, 82} <= lengths


def test_kernel_uses_only_vendored_public_imports(tmp_path):
    path = Path(K.__file__)
    source = path.read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("deephaul"):
            assert node.module in {"deephaul.core.types", "deephaul.core.constants"}
    api = build(tmp_path, active_profile="tiny-stub")
    policy = tmp_path / "submission"
    policy.mkdir()
    (policy / "policy.py").write_text("from trip_kernel import complete, propose\n")
    docs = Path(__file__).resolve().parents[2] / "docs"
    root = build_bundle(tmp_path / "bundle", submission=policy, api=api, kernel=path,
                        rules=docs / "RULES.md", api_doc=docs / "API.md").root
    program = """
import json, sys
from dataclasses import asdict
sys.path[:0] = sys.argv[1:3]
import trip_kernel as k
from dh_api.types import Rig
import numpy as np
a=np.ones((6,5),dtype='u1')
s=k.Scenario('tiny-stub',a,a*0,a*0,(1,)*6,(1,)*6,15,10,4)
r=k.RigState(Rig(2,0,300,100,400,(0,)*6,(0,)*5,1,0,(0,)*4),0,0,20,10,'macro',(0,)*6,(14,)*6)
kw=dict(objective='haul',max_plans=2,work_units=12,seed=1)
plans=k.propose(s,r,route_alts=2,**kw)
episodes=k.complete(s,r,beam=2,max_trips=2,**kw)
print(json.dumps([[asdict(p) for p in group] for group in (plans,episodes)],sort_keys=True))
assert not any(n.startswith('deephaul') for n in sys.modules)
"""
    out = subprocess.check_output([sys.executable, "-I", "-B", "-c", program, str(root / "submission"), str(root)])
    scn, rs, _ = inputs()
    rs = replace(rs, tick_budget=20, call_cap=10)
    options = dict(max_plans=2, work_units=12)
    groups = (proposals(scn, rs, **options), episodes(scn, rs, beam=2, max_trips=2, **options))
    assert json.loads(out) == json.loads(json.dumps([[asdict(p) for p in group] for group in groups]))


@pytest.mark.parametrize("cargo,up_ticks,up_fuel", [
    ((1,0,2,0,0,1),1,1),  # 79 kg
    ((0,0,0,0,0,2),1,2),  # 80 kg
    ((1,0,2,0,0,9),1,5),  # 399 kg
    ((0,0,0,0,0,10),2,6), # 400 kg
])
@pytest.mark.parametrize("tile", [1,8])
def test_upward_cost_uses_mass_before_the_pickup(cargo,up_ticks,up_fuel,tile):
    scn, rs = synthetic(y=3, tiers=(0,0,4,0,0), cargo=cargo)
    scn.terrain[2,2] = tile
    if tile == 8:
        scn.ore[2,2] = 5
        up_ticks += C.dig_ticks(8,0)-1
        up_fuel += C.dig_fuel(scn.burn[0],8,0)-1
    w = walk(scn,rs)
    assert w.move("U") is None
    assert w.tick == up_ticks and w.rig.fuel == rs.rig.fuel-up_fuel
    assert w.rig.cargo[4] == int(tile==8)
    assert_real_prefix(w)


def test_hold_full_release_and_heat_lock_refuse_before_fuel():
    scn, rs = synthetic("default", y=73, fuel=0, cargo=(0,0,0,4,0,0))
    scn.terrain[74,16], scn.ore[74,16] = 6, 1
    w = walk(scn,rs)
    assert w.move("D") == "heat_lock"
    w.rig = replace(w.rig, tiers=(0,0,0,1,0))
    assert w.move("D") == "hold_full"
    assert w.tick == 0 and w.calls == 0 and w.ore[74,16] == 1
    w.rig = replace(w.rig, fuel=100)
    assert w.transaction({"type":"jettison","items":{"a":1}})
    assert w.move("D") is None and w.rig.cargo == (1,0,0,3,0,0)


@pytest.mark.parametrize("direction,tile,ore,row,fuel,ticks,reason,interrupt", [
    ("U", 1, 0, 0, 10, 10, "out_of_bounds", "blocked"),
    ("D", 9, 0, 0, 10, 10, "keel", "unexpected_terrain"),
    ("D", 6, 0, 73, 10, 10, "heat_lock", "heat_lock"),
    ("D", 2, 1, 0, 0, 10, "hold_full", "hold_full"),
    ("D", 6, 0, 0, 13, 10, "insufficient_fuel", "fuel_low"),
    ("D", 2, 0, 0, 10, 1, "budget", "budget"),
])
def test_refused_speculation_matches_engine_interrupt(direction, tile, ore, row, fuel, ticks, reason, interrupt):
    scn, rs = synthetic("default", y=row, fuel=fuel, cargo=(0, 0, 0, 4, 0, 0))
    scn.terrain[row + 1, rs.rig.x], scn.ore[row + 1, rs.rig.x] = tile, ore
    w = walk(scn, replace(rs, tick_budget=ticks))
    assert w.move(direction) == reason and w.actions == ()
    assert (w.rig, w.tick, w.calls) == (rs.rig, rs.tick, rs.calls)
    end, reply = engine.step(physical_opening(scn, w.rs), {"type": "moves", "seq": direction})
    assert reply["interrupted"] == interrupt and reply["executed"] == 0
    assert end.tick == w.tick and end.rig.fuel == w.rig.fuel and end.calls == w.calls + 1
    assert end.outcome == ("timeout" if reason == "budget" else "running")


def test_hot_kit_applies_heat_before_successful_clipped_heal():
    scn, rs = synthetic("default", y=78, hull=35, tiers=(0,0,0,2,0), items=(0,1,0,0))
    w = walk(replace(scn, heat_rate=9),rs)
    assert w.transaction({"type":"use","item":"repair_kit"})
    assert (w.rig.hull, w.rig.items[1], w.tick) == (78,0,3)
    assert_real_prefix(w)


def test_elective_charge_bypasses_known_lethal_hazard():
    scn, rs = synthetic(y=3, hull=5, items=(0,0,1,0))
    scn.terrain[1:5, :2] = scn.terrain[1:5, 3:] = 9
    scn.terrain[4, 2], scn.hazard[4,2] = 4,1
    plans = proposals(scn,rs,route_alts=3)
    assert any(p.ends == "arrival" and p.actions[0] == {"type":"use","item":"charge","dir":"D"} for p in plans)


def test_haul_and_sprint_rank_a_profitable_detour_differently():
    scn, rs = synthetic()
    scn.terrain[2,1], scn.ore[2,1] = 3,6
    kw = dict(max_plans=1, max_trips=1, work_units=200)
    rich, = episodes(scn,rs,**kw)
    fast, = episodes(scn,rs,objective="sprint",**kw)
    assert rich.haul == rs.rig.credits + scn.price[-1]
    assert fast.haul == rs.rig.credits and fast.arrival_tick == 5 < rich.arrival_tick


@pytest.mark.parametrize("solver", [proposals, episodes])
@pytest.mark.parametrize("units", [0,1,5,15,100])
def test_actual_transition_quota_determinism_and_input_purity(monkeypatch,solver,units):
    scn, rs, state = inputs(name="single-pickup")
    maps = [a.copy() for a in (scn.terrain,scn.ore,scn.hazard)]
    spent = []
    spend = K._Work.spend
    def count(w):
        spend(w)
        spent.append(w.left)
    monkeypatch.setattr(K._Work,"spend",count)
    result = solver(scn,rs,work_units=units)
    assert len(spent) <= units
    spent.clear()
    assert solver(scn,rs,work_units=units) == result and len(spent) <= units
    assert all(np.array_equal(a,b) for a,b in zip(maps,(state.terrain,state.ore,state.hazard)))


def test_long_macro_physical_delta_from_c0_corpus():
    case, = corpus("long_macro")
    src, receipt = case["input"], case["expected"]["full"]
    scn, rs, _ = inputs(src["world"], variant=src["config"]["variant"])
    r = K.Rig(**{k: tuple(v) if isinstance(v,list) else v for k,v in src["rig"].items()})
    w = walk(scn, replace(rs,rig=r))
    for d in src["action"]["seq"]:
        assert w.move(d) is None
    delta = receipt["d"]
    assert (w.tick, w.calls, w.rig.fuel-r.fuel, w.rig.hull-r.hull) == (delta["ticks"],1,delta["fuel"],delta["hull"])
    assert list((w.rig.x,w.rig.y)) == delta["pos"][1]
    assert w.actions == (src["action"],) and w.rig.cargo[0] == delta["cargo"]["h"]


def test_stock_s2_worst_roll_uses_kits_while_survivable():
    scn, rs = synthetic("default", y=77, tiers=(0,0,0,2,0), items=(0,2,0,0))
    scn.terrain[78:82] = 6
    w = walk(replace(scn,heat_rate=9),rs)
    assert K._navigate(w,"depot",0)
    assert w.rig.hull == 6 and w.rig.items[1] == 0 and w.outcome == "arrived"
    assert w.actions[:4] == ({"type":"moves","seq":"D"},{"type":"use","item":"repair_kit"},
                             {"type":"moves","seq":"D"},{"type":"use","item":"repair_kit"})


def test_two_single_trip_alternatives_are_distinct_episodes():
    scn, rs = synthetic()
    scn.terrain[2,1], scn.ore[2,1] = 2,6
    a,b = episodes(scn,rs,max_trips=1,max_plans=2)
    assert a.haul > b.haul
    assert [t.ends for t in a.trips] == [t.ends for t in b.trips] == ["arrival"]
    assert a.trips[0].actions != b.trips[0].actions


def test_continuous_batch_can_cross_base_on_the_last_call():
    scn, rs = synthetic(x=2,y=1)
    scn.terrain[1:5, :4] = 9
    scn.terrain[1,2] = 1
    rs = replace(rs, calls=399, call_cap=400, tick_budget=8)
    p, = episodes(scn,rs,work_units=8,max_trips=1,max_plans=1)
    assert p.trips[0].actions == ({"type":"moves","seq":"URRDDDDD"},)
    assert (p.arrival_tick,p.calls) == (8,400)
