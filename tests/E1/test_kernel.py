from dataclasses import replace
from unittest.mock import Mock

import pytest

from deephaul.core import constants as C, macros, market, physics
from deephaul.core.hashing import state_hash
from deephaul.schemas.validate import validate
from deephaul.testing import fixtures, stub_engine, stub_knowledge, stub_market
from e1_cases import action_result, opening, primitive, vectors


@pytest.mark.parametrize("vector", vectors()["callbacks"], ids=lambda v: v["case"]["name"])
def test_injected_callback_order_and_arguments(vector):
    state = fixtures.materialize(vector["case"], backend=stub_engine)
    spy = Mock()
    knowledge = Mock(wraps=stub_knowledge)
    settle = Mock(wraps=stub_market.sell)
    spy.attach_mock(knowledge, "knowledge")
    spy.attach_mock(settle, "sell")
    after, events, refusal = physics.make_primitive(knowledge, settle)(state, vector["direction"])
    names = [c[0].split(".")[-1] for c in spy.mock_calls]
    assert refusal is None
    expected = vector["expected"]
    assert (after.outcome, after.rig.credits) == (expected["outcome"], expected["credits"])
    if "ordered" in vector:
        assert names == vector["ordered"]
        settle.assert_called_once_with(*(tuple(x) for x in vector["settle_args"]))
        assert list(after.rig.cargo) == expected["cargo"]
        assert list(after.sold_surface) == expected["sold_surface"]
        assert knowledge.learn_price.call_args.args[1:] == (1, state.world.rules.price[0])
        assert knowledge.reveal_passive.call_args.args[3:] == (after.rig.x, after.rig.y, 2)
        assert [e["e"] for e in events] == ["move", "arrive", "sell"]
    else:
        assert names == [*vector["before_damage"], "learn_damage"]
        assert not set(names).intersection(vector["forbidden_after"])
        assert knowledge.learn_burn.call_args.args[1:] == (4, state.world.rules.burn[2])
        assert knowledge.sync_tiles.call_args.args[3:] == ([(2, 4)], True)
        assert list(knowledge.learn_damage.call_args.args[1:]) == vector["damage_args"]
        assert (after.rig.hull, after.ledger.hull_lost, after.hazard[4, 2]) == (0, 1, 0)
        assert after.know.terrain_k[4, 2] == 1
    for event in events:
        validate("event", event)
    with pytest.raises(ValueError):
        primitive(after, "U")


def test_ordinary_binding(monkeypatch):
    monkeypatch.setattr(physics, "_bound_knowledge", lambda: stub_knowledge)
    start = opening("single-pickup")
    after, events, refusal = physics.primitive_step(start, "D")
    assert refusal is None and events[0]["e"] == "dig"
    assert state_hash(after) == state_hash(primitive(start, "D")[0])


@pytest.mark.parametrize("bit", range(4))
@pytest.mark.parametrize("tile", range(2, 9))
def test_t25_bit_tables_and_all_burn_coefficients(bit, tile):
    slot = 0 if tile == 8 else tile - 2
    for burn in range(C.BURN_RANGE[slot][0], C.BURN_RANGE[slot][1] + 1):
        coeffs = list(fixtures.tiny_world("stub").rules.burn)
        coeffs[slot] = burn
        start = opening(bit_active=bit, bits_owned=1 | (1 << bit), cells=[(2, 1, tile, 1, 0)],
                        rules={"burn": tuple(coeffs)})
        after, reply = action_result(start, dict(type="moves", seq="D"))
        fuel = (burn * C.BIT_FUEL_PCT[bit][slot] + 99) // 100
        ticks = C.BIT_TICKS[bit][slot]
        assert reply["events"] == [
            dict(e="dig", pos=[2, 1], terrain=C.TERRAIN_GLYPHS[tile], fuel=fuel, ticks=ticks, burn=burn),
            dict(e="pickup", pos=[2, 1], ore="h", mass=15)]
        assert reply["learned"] == {"burn": {C.TERRAIN_GLYPHS[2 + slot]: burn}}
        assert after.rig.fuel == start.rig.fuel - fuel and after.tick == ticks
        assert after.ore[1, 2] == 0 and after.rig.cargo == after.ledger.ore_mined == (1, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("direction", ["D", "L", "R", "U"])
@pytest.mark.parametrize("tile", [1, 2])
@pytest.mark.parametrize("mass,cargo", [(79, (1, 2, 2, 0, 0, 0)), (80, (0, 0, 0, 0, 0, 2)),
                                        (399, (1, 2, 2, 0, 0, 8)), (400, (0, 0, 0, 0, 0, 10))])
def test_t53_pre_pickup_lift(direction, tile, mass, cargo):
    dx, dy = C.DIRECTION_OFFSETS[direction]
    x, y = 2 + dx, 2 + dy
    start = opening(y=2, cargo=cargo, tiers=(0, 0, 4, 0, 0), cells=[(x, y, tile, 1 if tile == 2 else 0, 0)])
    after, events, refusal = primitive(start, direction)
    assert refusal is None and C.cargo_mass(cargo) == mass
    assert [after.rig.x, after.rig.y] == events[0]["pos"] == [x, y]
    assert events[0]["fuel"] == 1 + ((mass // 80) if direction == "U" else 0)
    assert after.tick == (2 if tile == 2 else 1) + ((mass // 400) if direction == "U" else 0)


@pytest.mark.parametrize("case", [c for c in fixtures.corpus("regressions") if c["id"].startswith("shield-")],
                         ids=lambda c: c["id"])
def test_t26_first_gas(case):
    spec, expected = case["input"], case["expected"]
    start = opening(tiers=(0, spec["hull_tier"], 0, spec["shield_tier"], 0),
                    cells=[(2, 1, 3, 0, 1)], rules={"gas_dmg": spec["raw"]})
    after, r = action_result(start, dict(type="moves", seq="DUD"))
    assert (r["interrupted"], r["executed"]) == ("hazard_damage", 1)
    assert r["events"][-1] == dict(e="gas", pos=[2, 1], raw_dmg=spec["raw"], dmg=expected["damage"])
    assert r["learned"]["dmg"] == {"gas": spec["raw"]}
    assert after.know.dmg_seen == (spec["raw"], -1)
    assert after.ledger.hull_lost == expected["damage"]
    again, events, stop, executed = macros.execute(after, "UD", primitive)
    assert (stop, executed, again.ledger.hull_lost) == (None, 2, expected["damage"])
    assert [e["e"] for e in events] == ["move", "move"]


@pytest.mark.parametrize("above", [0, 1, 2])
@pytest.mark.parametrize("tier", range(5))
def test_t24_t26_rubble_impacts_and_profile_depot(above, tier):
    cells = [(2, 3, 2, 0, 2)] + [(2, 2-i, 1 if i < above else 4, 0, 0) for i in range(2)]
    start = opening(x=1, y=3, cells=cells, tiers=(0, tier, 0, 0, 0))
    after, events, _ = primitive(start, "R")
    cave, fall = events[1:]
    assert cave["rubble"] == [[2, 2-i] for i in range(above)]
    for x, y in cave["rubble"]:
        assert after.terrain[y, x] == after.know.terrain_k[y, x] == 8
    loss = (start.world.rules.cave_dmg * C.ARMOUR_PCT[tier] + 99) // 100
    assert cave["dmg"] == loss and after.know.dmg_seen == (-1, start.world.rules.cave_dmg)
    assert fall == dict(e="fall", pos=[2, 4], dmg=(8 * C.ARMOUR_PCT[tier] + 99) // 100)
    assert after.ledger.hull_lost == loss + fall["dmg"]
    assert after.outcome == "running" and after.max_depth == after.rig.y == 4
    arrived, events, _ = primitive(after, "D")
    assert arrived.outcome == "arrived" and events[-1] == dict(e="sell", market="depot", lines=[], credits=0)


@pytest.mark.parametrize("case", [c for c in fixtures.corpus("regressions") if c["id"].startswith("fall-")],
                         ids=lambda c: c["id"])
def test_t30_falls_stop_at_remaining_budget(case):
    remaining = case["input"]["remaining"]
    start = opening("default", x=15, y=5, cells=[(16, 5, 2, 0, 2)], config={"tick_budget": 2+remaining})
    after, reply = action_result(start, dict(type="moves", seq="RD"))
    falls = [e for e in reply["events"] if e["e"] == "fall"]
    assert len(falls) == case["expected"]["expected_falls"]
    assert after.max_depth == 5 + len(falls)
    assert reply["executed"] == 1 and reply["interrupted"] == "hazard_damage"
    assert (after.outcome == "timeout") == case["expected"]["end_if_exhausted"]
    if remaining:
        hp = start.world.rules.cave_dmg + 8 * min(remaining, 3)
        fatal = replace(start, rig=replace(start.rig, hull=hp))
        end, r = action_result(fatal, dict(type="moves", seq="R"))
        assert end.outcome == "destroyed" and end.ledger.hull_lost == hp
        assert r["interrupted"] == "hazard_damage" and end.tick == 2 + min(remaining, 3)


@pytest.mark.parametrize("hp,expected", [(1, ["dig", "pickup", "cave"]), (21, ["dig", "pickup", "cave", "fall"]),
                                         (31, ["dig", "pickup", "cave", "fall", "heat"])])
def test_lethal_mutation_and_no_later_effect(hp, expected):
    # Explicit map overrides exercise damage ordering even on a non-generated hot hazard/ore tile.
    start = opening("default", x=15, y=72, hull=hp, cells=[(16, 72, 2, 1, 2)],
                    rules={"cave_dmg": 20, "heat_rate": 9})
    after, events, refusal = primitive(start, "R")
    assert refusal is None and [e["e"] for e in events] == expected
    assert after.outcome == "destroyed" and after.rig.hull == 0
    assert after.ledger.hull_lost == hp
    assert after.ledger.ore_mined == after.rig.cargo == (1, 0, 0, 0, 0, 0)
    assert after.terrain[72, 16] == 1 and after.ore[72, 16] == after.hazard[72, 16] == 0
    if hp == 1:
        assert events[-1]["rubble"] == [] and after.max_depth == 72
    elif hp == 31:
        assert events[-1] == dict(e="heat", y=72, ticks=1, raw_rate=9, dmg=3)
        assert after.rig.y == 73 and after.tick == 3


def test_all_fall_impacts_before_heat_in_traversal_order():
    start = opening("default", x=15, y=71, cells=[(16, 71, 2, 0, 2)],
                    rules={"cave_dmg": 10, "heat_rate": 4})
    after, events, _ = primitive(start, "R")
    assert [e["e"] for e in events] == ["dig", "cave", "fall", "fall", "heat", "heat", "heat"]
    assert [(e["y"], e["ticks"], e["dmg"]) for e in events[-3:]] == [(71, 2, 8), (72, 1, 4), (73, 1, 4)]
    assert after.rig.y == 73 and after.tick == 4


def test_t28_public_upper_bound_and_second_step_learning():
    case = next(c for c in fixtures.corpus("regressions") if c["id"].startswith("fuel-refusal"))
    for burn in case["input"]["burn_values"]:
        start = opening("default", x=16, y=70, fuel=case["input"]["fuel"], tiers=(0, 0, 0, 3, 0),
                        cells=[(16, 71, 6, 0, 0), (16, 72, 6, 0, 0)],
                        rules={"burn": (1, 2, 3, 5, burn, 4)})
        after, reply = action_result(start, dict(type="moves", seq="D"))
        assert reply["interrupted"] == case["expected"]["interrupt"]
        assert not reply["events"] and reply["executed"] == 0 and after.tick == 0
        # The affordable first dig reveals its true base coefficient for the second admission.
        paid = replace(start, rig=replace(start.rig, fuel=14))
        after, r = action_result(paid, dict(type="moves", seq="DD"))
        assert r["executed"] == (2 if burn == 4 else 1)
        assert r["learned"]["burn"] == {"^": burn}
        assert after.rig.fuel == 14 - r["executed"] * burn


def test_t28_stranded_uses_empty_hold_and_public_cost():
    cells = [(1, 1, 9, 0, 0), (3, 1, 9, 0, 0), (2, 2, 9, 0, 0), (2, 0, 1, 0, 0)]
    state = opening(y=1, cells=cells, cargo=(0, 4, 0, 0, 0, 0), fuel=1)
    assert primitive(state, "U")[2] == "insufficient_fuel" and not physics.stranded(state)
    for true in range(1, 4):
        s = opening(y=2, fuel=2, items=(0, 0, 1, 0), rules={"burn": (true, 2, 3, 5, 4, 4)},
                    cells=[(2+dx, 2+dy, 2, 0, 0) for dx, dy in C.DIRECTION_OFFSETS.values()])
        assert physics.stranded(s)
        for held in [(1, 0, 0, 0), (0, 0, 0, 1)]:
            assert not physics.stranded(replace(s, rig=replace(s.rig, items=held)))
    sealed = opening(y=2, fuel=0, cells=[(2+dx, 2+dy, 9, 0, 0) for dx, dy in C.DIRECTION_OFFSETS.values()])
    assert not physics.stranded(sealed)


def test_exact_fit_and_refusal_precedence():
    start = opening(y=1, cargo=(0, 0, 0, 0, 0, 2), cells=[(2, 2, 4, 2, 0)])
    after, _, refusal = primitive(start, "D")
    assert refusal is None and C.cargo_mass(after.rig.cargo) == 100
    over = replace(start, tick=start.config.tick_budget, rig=replace(start.rig, cargo=(2, 3, 0, 0, 0, 0), fuel=0))
    assert primitive(over, "D")[2] == "hold_full"
    hot = opening("default", y=73, fuel=0, cargo=(0, 5, 0, 0, 0, 0), cells=[(16, 74, 4, 2, 0)])
    assert primitive(hot, "D")[2] == "heat_lock"
    keel = opening("default", y=73, fuel=0, cells=[(16, 74, 9, 0, 0)])
    assert primitive(keel, "D")[2] == "keel"


def test_t24_round_each_unit_across_floor():
    prices, counts = (5, 20, 72, 180, 140, 280), (30, 0, 0, 0, 0, 4)
    credits, sold, lines = market.sell(prices, counts, (0, 1, 2, 3, 4, 29))
    assert sold == (30, 1, 2, 3, 4, 33)
    assert [l["ore"] for l in lines] == ["h", "n"]
    assert lines[0]["credits"] == 93 and lines[1]["unit_prices"] == [117, 112, 112, 112]
    assert credits == 93 + 117 + 3 * 112
    assert market.sell(prices, (0, 0, 0, 0, 0, 4), (0,)*6)[0] == 1085
    assert market.unit_price is C.unit_price
