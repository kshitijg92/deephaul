from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from deephaul.core import constants as C, engine, macros, physics
from deephaul.core.hashing import state_hash
from deephaul.core.state import Plan
from deephaul.core.types import Rig
from deephaul.core.wire import public_reply, state_delta
from deephaul.schemas.validate import validate, validate_action
from deephaul.testing import fixtures, stub_knowledge
from e1_cases import action_result, opening, primitive, vectors


@pytest.mark.parametrize("row", vectors()["transitions"], ids=lambda r: r["case"]["name"])
def test_c0_complete_transitions(row):
    s = fixtures.materialize(row["case"], backend=engine)
    for i, (action, expected) in enumerate(zip(row["actions"], row["expected"], strict=True)):
        assert state_hash(s) == row["state_hashes"][i]
        s, reply = action_result(s, action)
        assert reply == expected and state_hash(s) == row["state_hashes"][i+1]
        validate("reply_full", reply)


def test_long_macro_receipt_and_progressive_reveal():
    case, = fixtures.corpus("long_macro")
    v = case["input"]
    config = engine.make_config(**v["config"])
    rig = Rig(**{k: tuple(val) if isinstance(val, list) else val for k, val in v["rig"].items()})
    world = fixtures.tiny_world(v["world"])
    start = engine.initial_state(world, config, rig=rig)
    after, reply = action_result(start, v["action"])
    assert reply == case["expected"]["full"] and public_reply(reply) == case["expected"]["public"]
    assert after.know_rev == 1 and after.calls == 1
    fog = engine.initial_state(world, replace(config, variant="fog"), rig=rig)
    after, reply = action_result(fog, v["action"])
    assert reply["revealed_tiles"] == np.count_nonzero(fog.know.terrain_k == 0)
    assert reply["learned"] == case["expected"]["full"]["learned"]
    assert after.know_rev == 1 and after.calls == 1


@pytest.mark.parametrize("kind", ["move_to", "return_to_base"])
@pytest.mark.parametrize("calls", [1, 9999, 10000, 65535])
def test_t9_t32_e006_preview_and_cross_family_commit(kind, calls):
    start = opening(config={"call_cap": 65535})
    counted = replace(start, calls=calls)
    action = {"type": kind}
    if kind == "move_to":
        action.update(x=2, y=0)
    path = Mock(wraps=engine.plan_path)
    saved, seq, preview, error = macros.prepare_macro(counted, action, engine.knowledge_view, path)
    assert path.call_args.args[1:] == ((2, 0), "fuel", True)
    assert action.keys() == ({"type", "x", "y"} if kind == "move_to" else {"type"})
    assert seq is error is None
    assert saved.plan == Plan(f"p-{calls:04d}", "", 0, 0)
    assert preview["plan_id"] == saved.plan.plan_id
    validate("preview", preview)
    commit = dict(type="return_to_base" if kind == "move_to" else "move_to",
                  plan_id=preview["plan_id"], confirm=True)
    assert validate_action(commit, saved.config) is None
    consumed, seq, preview, error = macros.prepare_macro(saved, commit, engine.knowledge_view, path)
    assert consumed.plan is None and seq == "" and preview is error is None
    assert path.call_count == 1
    for changed in [replace(saved, tick=1), replace(saved, know_rev=1), consumed]:
        kept, _, _, error = macros.prepare_macro(changed, commit, engine.knowledge_view, path)
        assert error == "stale_plan" and kept is changed


def test_t32_preview_replacement_refusal_and_plan_invalidation():
    start = opening()
    first, p = action_result(start, dict(type="move_to", x=2, y=1))
    second, _ = action_result(first, dict(type="return_to_base"))
    assert first.plan.plan_id == p["plan_id"] and second.plan.plan_id != first.plan.plan_id
    with patch.object(engine, "plan_path", return_value=None):
        unreachable, reply = action_result(second, dict(type="return_to_base"))
    assert reply["error"] == "unreachable" and unreachable.plan is second.plan
    for action in [None, dict(type="use", item="charge", dir="D"), dict(type="moves", seq="U"),
                   dict(type="move_to", x=2, y=0, confirm=True)]:
        kept, _ = action_result(second, action)
        assert kept.plan is second.plan
    moved, _ = action_result(second, dict(type="moves", seq="D"))
    assert moved.plan is None and moved.know_rev == second.know_rev
    planned = dict(type="return_to_base", objective="ticks", avoid_flagged=False, confirm=True)
    path = Mock(wraps=engine.plan_path)
    with patch.object(engine, "plan_path", path):
        returned, _ = action_result(moved, planned)
    assert (returned.rig.x, returned.rig.y) == (2, 0)
    assert path.call_args.args[1:] == ((2, 0), "ticks", False)


def test_t24_exact_budget_two_step_last_call_and_terminal_preview():
    cargo = (1, 0, 0, 0, 0, 0)
    start = opening(y=3, cargo=cargo, config={"call_cap": 1, "tick_budget": 2})
    end, r = action_result(start, dict(type="moves", seq="DDD"))
    assert end.calls == 1 and end.tick == 2 and end.outcome == "arrived"
    assert (r["executed"], r["interrupted"]) == (2, None)
    assert [e["e"] for e in r["events"]] == ["move", "move", "arrive", "sell", "end"]
    assert end.ledger.ore_lost == (0,)*6 and end.ledger.ore_sold == cargo
    end, p = action_result(start, dict(type="move_to", x=2, y=3))
    assert p["cargo_lost"] == {"h": 1} and end.ledger.ore_lost == cargo and end.plan is None
    assert p["end"] == {"e": "end", "outcome": "call_cap"}
    assert public_reply(p) == p


@pytest.mark.parametrize("seq,rig,cells,stop", [
    ("U", {}, [], "blocked"), ("D", {}, [(2, 1, 9, 0, 0)], "unexpected_terrain"),
    ("D", {"cargo": (0, 5, 0, 0, 0, 0)}, [(2, 1, 3, 1, 0)], "hold_full"),
    ("D", {"fuel": 1}, [(2, 1, 2, 0, 0)], "fuel_low"),
    ("", {}, [], None)])
def test_t24_macro_refusals(seq, rig, cells, stop):
    s = opening(cells=cells, **rig)
    after, events, reason, n = macros.execute(s, seq, primitive)
    assert after is s and (events, reason, n) == ((), stop, 0)


def test_t24_budget_refusal_distinct_from_exact_exhaustion():
    start = opening(config={"tick_budget": 1}, cells=[(2, 1, 3, 0, 0)])
    s, r = action_result(start, dict(type="moves", seq="D"))
    assert (s.outcome, r["interrupted"], r["error"], r["executed"], s.tick) == ("timeout", "budget", None, 0, 0)
    s, r = action_result(start, dict(type="moves", seq="RL"))
    assert (s.outcome, r["interrupted"], r["executed"], s.tick) == ("timeout", None, 1, 1)


@pytest.mark.parametrize("case", [c for c in fixtures.corpus("boundaries") if c["id"].startswith("consumables")],
                         ids=lambda c: c["id"])
def test_t29_c0_quantities(case):
    spec, expected = case["input"], case["expected"]
    action = spec["action"]
    fields = {k: spec[k] for k in ("fuel", "hull") if k in spec}
    if action["item"] in C.ITEMS:
        items = [0]*4
        items[C.ITEMS.index(action["item"])] = spec.get("carried", 1)
        fields["items"] = tuple(items)
    start = opening(**fields)
    s, r = action_result(start, action)
    assert r["error"] == expected.get("error")
    if "error" in expected:
        assert s.rig == start.rig and start.ledger == s.ledger and s.tick == 0
    elif action["type"] == "use":
        assert r["events"][0]["gained"] == expected["expected_gained"]
        assert r["events"][0]["wasted"] == expected["expected_wasted"]
        if action["item"] == "fuel_cell":
            assert s.ledger.fuel_added == 150 and s.ledger.fuel_wasted == 149
    else:
        assert (s.ledger.fuel_added, s.ledger.credits_spent) == (expected["expected_gained"], expected["expected_cost"])


def test_t25_t53_upgrades_equipment_services_and_subsets():
    s = opening(credits=5000, hull=89, fuel=280, cargo=(4, 2, 0, 0, 0, 0))
    for line in C.LINES:
        after, r = action_result(s, dict(type="buy", item=line))
        assert r["events"] == [dict(e="buy", item=line, qty=1, cost=C.DEFAULT.tier_price[C.LINES.index(line)][1], tier=1)]
        assert after.rig.fuel == s.rig.fuel and after.rig.hull == s.rig.hull
        s = after
    s, _ = action_result(s, dict(type="buy", item="comb"))
    assert s.rig.bits_owned == 3 and s.rig.bit_active == 1
    for action, error in [(dict(type="buy", item="comb"), "already_owned"),
                          (dict(type="switch_bit", bit="comb"), "already_active"),
                          (dict(type="switch_bit", bit="auger"), "not_owned")]:
        refused, r = action_result(s, action)
        assert r["error"] == error and refused.rig is s.rig
    s, r = action_result(s, dict(type="switch_bit", bit="stock"))
    assert s.rig.bit_active == 0 and r["d"]["ticks"] == 3 and r["d"]["credits"] == 0
    s, r = action_result(s, dict(type="buy", item="fuel_cell", qty=3))
    assert r["d"]["credits"] == -330 and r["d"]["ticks"] == 3 and s.rig.items == (3, 0, 0, 0)
    s, r = action_result(s, dict(type="buy", item="repair", qty=100))
    assert r["d"]["hull"] == 41 and r["d"]["credits"] == -82
    s, r = action_result(s, dict(type="sell", items={"c": 2, "h": 1}))
    assert [l["ore"] for l in r["events"][0]["lines"]] == ["h", "c"]
    assert s.sold_surface == (1, 2, 0, 0, 0, 0) and r["learned"]["price"] == {"h": 13, "c": 37}
    s, r = action_result(s, dict(type="sell", items={"h": 1}))
    assert r["learned"] == {} and s.know_rev > 0
    s, r = action_result(s, dict(type="jettison", items={"h": 2}))
    assert s.rig.cargo == (0,)*6 and s.ledger.ore_jettisoned == (2, 0, 0, 0, 0, 0)
    assert r["events"] == [dict(e="jettison", items={"h": 2})]


@pytest.mark.parametrize("name,fields,action,error", [
    ("stub", {"y": 1, "credits": 0}, {"type": "buy", "item": "fuel_cell", "qty": 4}, "not_at_base"),
    ("stub", {"y": 1}, {"type": "switch_bit", "bit": "comb"}, "not_at_base"),
    ("stub", {"y": 1}, {"type": "sell"}, "not_at_base"),
    ("stub", {"y": 1}, {"type": "sell", "items": {"h": 1}}, "not_at_base"),
    ("stub", {"credits": 0}, {"type": "buy", "item": "charge", "qty": 4}, "item_max"),
    ("stub", {"credits": 0}, {"type": "buy", "item": "repair"}, "already_full"),
    ("stub", {"credits": 0}, {"type": "buy", "item": "refuel"}, "already_full"),
    ("stub", {"credits": 1, "fuel": 294}, {"type": "buy", "item": "refuel"}, "insufficient_credits"),
    ("stub", {"credits": 329}, {"type": "buy", "item": "fuel_cell", "qty": 3}, "insufficient_credits"),
    ("stub", {"credits": 0, "tiers": (4, 0, 0, 0, 0)}, {"type": "buy", "item": "tank"}, "tier_max"),
    ("stub", {"credits": 0, "bits_owned": 3}, {"type": "buy", "item": "comb"}, "already_owned"),
    ("stub", {}, {"type": "sell"}, "nothing_to_sell"),
    ("stub", {"cargo": (2, 0, 0, 0, 0, 0)}, {"type": "sell", "items": {"h": 1, "c": 1}}, "insufficient_cargo"),
    ("stub", {"cargo": (2, 0, 0, 0, 0, 0)}, {"type": "jettison", "items": {"h": 1, "c": 1}}, "insufficient_cargo"),
    ("stub", {}, {"type": "use", "item": "fuel_cell"}, "no_item"),
    ("stub", {}, {"type": "use", "item": "charge", "dir": "U"}, "no_item"),
    ("stub", {"items": (0, 1, 0, 0)}, {"type": "use", "item": "repair_kit"}, "already_full"),
    ("stub", {"fuel": 3}, {"type": "scan"}, "insufficient_fuel"),
    ("straight", {"y": 1, "credits": 0}, {"type": "buy", "item": "charge"}, "not_available")])
def test_t29_refusal_precedes_budget_with_atomic_state(name, fields, action, error):
    start = opening(name, tick=1, config={"tick_budget": 1}, **fields)
    after, events, reason = physics.nonmovement(start, action, stub_knowledge)
    assert after is start and events == () and reason == error


@pytest.mark.parametrize("item,y,direction", [("charge", 1, "U"), ("charge", 4, "D"), ("charge", 2, "L")])
def test_t24_charge_centre_before_budget(item, y, direction):
    start = opening(x=0, y=y, items=(0, 0, 1, 0), tick=1, config={"tick_budget": 1})
    s, events, error = physics.nonmovement(start, dict(type="use", item=item, dir=direction), stub_knowledge)
    assert s is start and (events, error) == ((), "blocked")


@pytest.mark.parametrize("y,dy", [(1, -1), (3, 1)])
def test_t53_charge_clips_footprint_preserves_surface_depot(y, dy):
    # Tiny-charge-gap spans rows 0..4 and columns 0..2. Blast centred on x=0.
    cells = [(0, y, 9, 0, 0), (0, y-dy, 3, 4, 0), (1, y-dy, 2, 0, 1), (1, y, 1, 0, 0)]
    s = opening("charge-gap", x=1, y=y, variant="fog", cells=cells, items=(0, 0, 1, 0))
    scan = np.zeros_like(s.know.hz_tot)
    scan[y-dy, 1] = 1
    s = replace(s, know=replace(s.know, hz_pos=scan, hz_tot=scan), calls=1)
    before = state_hash(s)
    after, r = action_result(s, dict(type="use", item="charge", dir="L"))
    assert r["events"] == [dict(e="use", item="charge", dir="L", gained=0, wasted=0,
                                cleared=3, ore_destroyed={"a": 1})]
    assert np.all(after.terrain[[0, 4]] == s.terrain[[0, 4]]) and np.all(after.terrain[:, 2] == s.terrain[:, 2])
    assert after.hazard[y-dy, 1] == after.know.hz_tot[y-dy, 1] == after.know.hz_pos[y-dy, 1] == 0
    assert after.know.terrain_k[y, 0] == 1 and after.know.ore_k[y-dy, 0] == 0
    assert after.ledger.ore_blasted == (0, 0, 0, 1, 0, 0)
    assert state_hash(s) == before


def test_t53_literal_recall_and_fall_stops():
    cases = dict(fixtures.tiny_world_cases(backend=engine))
    original = cases["elective-recall"]
    s, r = action_result(original, dict(type="use", item="recall"))
    assert r["error"] is None and (s.rig.x, s.rig.y) == C.profile(s.config.profile).spawn == (1, 0)
    assert s.rig.cargo == original.rig.cargo and s.tick-original.tick == 20
    cave = cases["cave-stop"]
    s, _, stop, _ = macros.execute(cave, "DDDDDD", primitive)
    assert stop == "hazard_damage" and s.rig.y < C.profile(s.config.profile).depot_row


@pytest.mark.parametrize("case", [c for c in fixtures.corpus("regressions") if c["id"].startswith("heat-order")],
                         ids=lambda c: c["id"])
def test_t27_hot_items(case):
    v, expected = case["input"], case["expected"]
    start = opening("default", y=v["row"], hull=v["hull"], tiers=(0, 0, 0, v["shield"], 0),
                    rules={"heat_rate": v["raw_heat"]}, items=(0, 1, 0, 1))
    after, r = action_result(start, dict(type="use", item=v["item"]))
    assert r["events"][0]["e"] == "heat" and r["learned"]["heat_rate"] == v["raw_heat"]
    if v["item"] == "repair_kit":
        assert after.outcome == expected["outcome"] and after.tick == 3 and after.rig.items[1] == 0
        assert after.ledger.hull_restored == 0 and [e["e"] for e in r["events"]] == ["heat", "end"]
    else:
        assert list((after.rig.x, after.rig.y)) == expected["expected_pos"]
        assert after.ledger.hull_lost == expected["expected_heat"] and after.tick == 20


@pytest.mark.parametrize("item,ticks", [("scan", 6), ("charge", 4), ("repair_kit", 3), ("recall", 20)])
def test_t27_one_lethal_heat_tick_consumes_reserved_resources(item, ticks):
    s = opening("default", y=78, hull=8, tiers=(0, 0, 0, 2, 0), items=(0, 1, 1, 1), rules={"heat_rate": 9})
    a = {"type": "scan"} if item == "scan" else {"type": "use", "item": item}
    if item == "charge":
        a["dir"] = "D"
    spy = Mock(wraps=stub_knowledge)
    after, events, error = physics.nonmovement(s, a, spy)
    assert error is None and after.tick == ticks and after.rig.y == 78 and after.outcome == "destroyed"
    assert events == (dict(e="heat", y=78, ticks=1, raw_rate=9, dmg=8),)
    assert after.ledger.hull_restored == 0 and after.terrain is s.terrain
    assert after.scan_index == 0 and not spy.apply_scan.called and not spy.reveal_passive.called
    if item == "scan":
        assert after.rig.fuel == s.rig.fuel - 4
    else:
        assert after.rig.items[C.ITEMS.index(item)] == 0


def test_t53_scan_assay_reading_only_revision_and_callback_inputs():
    s = opening(y=1, tiers=(0, 0, 0, 0, 4), cells=[(2, 2, 2, 1, 0)])
    s = replace(s, scan_index=7, calls=7)
    spy = Mock(wraps=stub_knowledge)
    after, events, _ = physics.nonmovement(s, dict(type="scan"), spy)
    args = spy.apply_scan.call_args.args
    assert args[4:] == (2, 1, 4, 7, s.world.noise_key, s.world.rules.price, s.world.rules.burn)
    assert after.scan_index == 8 and len(events) == 1 and events[0]["tiles_read"] == 1
    after, r = action_result(s, dict(type="scan"))
    assert r["learned"] == {"assay": {"price": {"h": [13, 13]}, "burn": {":": [1, 1]}}}
    again, r = action_result(after, dict(type="scan"))
    assert again.know_rev == after.know_rev+1 and r["learned"] == {}
    dug, r = action_result(again, dict(type="moves", seq="D"))
    assert dug.know.hz_tot[2, 2] == 0 and dug.know.ore_k[2, 2] == 0 and r["learned"] == {}
    assert again.know.hz_tot[2, 2] == 2


@pytest.mark.parametrize("tile", ["comb", "punch", "auger", "hull", "hold", "scanner"])
def test_t54_restricted_a4_unavailable_before_location(tile):
    s = opening("default", y=1)
    s = engine.initial_state(s.world, replace(s.config, profile="default-a4"), rig=s.rig)
    after, events, error = physics.nonmovement(s, dict(type="buy", item=tile), stub_knowledge)
    assert after is s and events == () and error == "not_available"


def test_t54_primitive_action_set_and_grammar():
    s = opening("default", config={"action_set": "primitive"})
    s = replace(s, invalid_streak=7)
    for case in fixtures.corpus("action"):
        assert (validate_action(case["input"], s.config) is None) == case["expected"]["valid"]
    for action in [dict(type="move_to", x=1, y=1), dict(type="return_to_base"),
                   dict(type="move_to", plan_id="p-0001", confirm=True), dict(type="moves", seq="DD")]:
        after, r = action_result(s, action)
        assert r["error"] == "not_available" and after.invalid_streak == 0 and after.calls == s.calls + 1
    assert action_result(s, dict(type="moves", seq="D"))[1]["executed"] == 1
    for a in [dict(type="buy", item="stock"), dict(type="move_to", x=True, y=0),
              dict(type="moves", seq="D\n"), dict(type="return_to_base", confirm=1)]:
        after, r = action_result(s, a)
        assert r["error"] == "bad_action" and r["action"] is None and after.invalid_streak == 8


# Physical death and arrival exclude each other. A valid primitive, an end_run
# and a tenth invalid output also require mutually exclusive submissions.
_EXCLUSIVE = {"destroyed-arrived", "destroyed-abandoned", "destroyed-invalid_streak",
              "arrived-abandoned", "arrived-invalid_streak", "abandoned-invalid_streak"}


@pytest.mark.parametrize("case", [c for c in fixtures.corpus("terminal") if c["id"] not in _EXCLUSIVE],
                         ids=lambda c: c["id"])
def test_t30_coincident_end_conditions(case):
    first, second = case["input"]
    cap = 1 if second == "call_cap" else 20
    cargo = (1, 0, 0, 0, 0, 0)
    if first == "destroyed":
        s = opening(y=1, fuel=1, hull=1, cargo=cargo, cells=[(2, 2, 2, 0, 1)],
                    config={"tick_budget": 2, "call_cap": cap})
        # Admission must know the actual coefficient to allow this last fuel unit.
        s = replace(s, know=stub_knowledge.learn_burn(s.know, 2, 1))
        a = dict(type="moves", seq="D")
    elif first == "arrived":
        s = opening(y=4, fuel=1, cargo=cargo, config={"tick_budget": 1, "call_cap": cap})
        a = dict(type="moves", seq="D")
    else:
        timeout = "timeout" in case["input"]
        is_stranded = "stranded" in case["input"]
        s = opening(y=1, fuel=0 if is_stranded else 10, cargo=cargo, tick=int(timeout),
                    config={"tick_budget": 1 if timeout else 10, "call_cap": cap})
        a = {"type": "end_run"} if first == "abandoned" else None
        if first == "invalid_streak":
            s = replace(s, invalid_streak=9)
    after, r = action_result(s, a)
    assert after.outcome == case["expected"] and r["events"][-1] == dict(e="end", outcome=first)
    assert sum(e["e"] == "end" for e in r["events"]) == 1
    assert after.rig.cargo == (0,)*6 and r["d"]["cargo"] == {"h": -1}
    if first != "arrived":
        assert after.ledger.ore_lost == cargo and after.rig.credits == s.rig.credits
    post, r = action_result(after, None)
    assert post is after and r["error"] == "episode_over" and r["events"] == []


def test_t30_unaffordable_tick_budget_latches_timeout_even_with_ticks_left():
    s = opening(config={"tick_budget": 1})
    after, r = action_result(s, dict(type="scan"))
    assert after.outcome == "timeout" and r["error"] == "budget" and after.tick == 0
    assert after.rig is s.rig and after.scan_index == 0 and after.ledger is s.ledger
    s = opening(y=1, fuel=0, config={"tick_budget": 1}, cargo=(0, 1, 0, 0, 0, 0))
    after, r = action_result(s, dict(type="use", item="charge", dir="D"))
    assert after.outcome == "stranded" and r["error"] == "no_item"
    # Positive fuel below every candidate's known upper cost, budget refusal of scan.
    s = opening(y=2, fuel=4, config={"tick_budget": 1}, cargo=(0, 1, 0, 0, 0, 0),
                cells=[(2+dx, 2+dy, 5, 0, 0) for dx, dy in C.DIRECTION_OFFSETS.values()])
    after, r = action_result(s, dict(type="scan"))
    assert (after.outcome, after.tick, r["error"]) == ("stranded", 0, "budget")
    assert r["d"]["cargo"] == {"c": -1} and r["d"]["fuel"] == 0


def test_scanner_purchase_expands_passive_view_only_once():
    s = opening(variant="fog", credits=300)
    spy = Mock(wraps=stub_knowledge)
    after, events, error = physics.nonmovement(s, dict(type="buy", item="scanner"), spy)
    assert error is None and events[0]["tier"] == 1
    assert spy.reveal_passive.call_count == 1 and spy.reveal_passive.call_args.args[3:] == (2, 0, 3)
    _, r = physics.finish_action(s, after, "buy", state_delta=state_delta, events=events)
    assert r["revealed_tiles"] == 5 and r["learned"] == {}


def test_t53_fatal_fall_synchronizes_only_known_rubble():
    # Upward dig at y=5 from y=6. y=4 is in the opening light, y=3 is outside.
    s = opening("default", variant="fog", y=6, hull=21, cells=[(16, 5, 2, 0, 2)],
                rules={"cave_dmg": 20})
    after, events, _ = primitive(s, "U")
    assert [e["e"] for e in events] == ["dig", "cave", "fall"] and after.outcome == "destroyed"
    assert events[1]["rubble"] == [[16, 4], [16, 3]]
    assert after.terrain[3, 16] == after.terrain[4, 16] == after.know.terrain_k[4, 16] == 8
    assert after.know.terrain_k[3, 16] == after.know.ore_k[3, 16] == 0


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_t9_zero_time_preview_changes_only_permitted_fields(variant):
    s = opening(variant=variant)
    s = replace(s, invalid_streak=6)
    a = {"type": "move_to", "x": 2, "y": 2}
    saved, reply = action_result(s, a)
    again, other = action_result(s, a)
    assert reply == other and state_hash(saved) == state_hash(again)
    assert saved.calls == 1 and saved.invalid_streak == 0 and saved.plan.seq == "DD"
    assert state_hash(replace(saved, plan=s.plan, calls=s.calls, invalid_streak=6)) == state_hash(s)


def test_t54_exact_number_shapes_execute_as_integers():
    from deephaul.core.canon import strict_loads
    s = opening(credits=200)
    for wire in ['{"type":"buy","item":"charge","qty":1.000}', '{"type":"buy","item":"charge","qty":1e0}']:
        a = strict_loads(wire)
        after, r = action_result(s, a)
        assert r["error"] is None and type(r["events"][0]["qty"]) is int
        assert type(after.rig.items[2]) is int
    for bad in ['{"type":"buy","item":"charge","qty":1.0000000000000001}',
                '{"type":"return_to_base","confirm":1.0}',
                '{"type":"return_to_base","avoid_flagged":"false"}']:
        after, r = action_result(s, strict_loads(bad))
        assert r["error"] == "bad_action" and after.tick == 0 and after.calls == 1


def test_t28_identical_zero_progress_terminal_receipts_for_unseen_burn():
    cells = [(2+dx, 2+dy, 3, 0, 0) for dx, dy in C.DIRECTION_OFFSETS.values()]
    for variant in ("fog", "full"):
        replies = []
        for true in range(2, 5):
            s = opening(y=2, fuel=3, variant=variant, cells=cells, cargo=(1, 0, 0, 0, 0, 0),
                        rules={"burn": (1, true, 3, 5, 4, 4)})
            end, r = action_result(s, dict(type="moves", seq="D"))
            assert end.outcome == "stranded" and r["interrupted"] == "fuel_low" and r["executed"] == 0
            replies.append(r)
        assert replies[0] == replies[1] == replies[2]


def test_t30_tenth_invalid_on_last_call_with_empty_tank():
    s = opening(y=1, fuel=0, cargo=(1, 1, 0, 0, 0, 0), config={"call_cap": 10})
    end, r = action_result(replace(s, calls=9, invalid_streak=9), None)
    assert end.outcome == "invalid_streak" and end.calls == end.invalid_streak == 10
    assert r["error"] == "bad_action" and r["events"] == [{"e": "end", "outcome": "invalid_streak"}]
    assert end.ledger.ore_lost == s.rig.cargo


def test_t27_hot_kit_heals_after_heat_and_reports_actual_overflow():
    s = opening("default", y=78, hull=90, tiers=(0, 0, 0, 2, 0),
                rules={"heat_rate": 9}, items=(0, 1, 0, 0))
    after, r = action_result(s, dict(type="use", item="repair_kit"))
    assert r["events"] == [dict(e="heat", y=78, ticks=3, raw_rate=9, dmg=27),
                           dict(e="use", item="repair_kit", dir=None, gained=37, wasted=33,
                                cleared=0, ore_destroyed={})]
    assert after.rig.hull == 100 and after.ledger.hull_restored == 37 and after.ledger.hull_lost == 27


def test_t27_zero_read_scan_and_zero_clear_charge_after_surviving_heat():
    s = opening("default", y=78, hull=100, tiers=(0, 0, 0, 2, 0),
                rules={"heat_rate": 4}, items=(0, 0, 1, 0))
    s, r = action_result(s, dict(type="scan"))
    assert r["events"] == [dict(e="heat", y=78, ticks=6, raw_rate=4, dmg=24),
                           dict(e="scan", tiles_read=0, positive=0, revealed=0)]
    s, r = action_result(s, dict(type="use", item="charge", dir="D"))
    assert r["events"] == [dict(e="heat", y=78, ticks=4, raw_rate=4, dmg=16),
                           dict(e="use", item="charge", dir="D", gained=0, wasted=0,
                                cleared=0, ore_destroyed={})]
    assert s.tick == 10 and s.rig.hull == 60 and s.scan_index == 1


def test_t24_literal_charge_gap_from_spawn_then_arrival():
    config = engine.make_config(profile="tiny-charge-gap", variant="fog", tick_budget=96, call_cap=24)
    terrain = np.array([
        [1, 10, 1],
        [9, 9, 9],
        [9, 1, 9],
        [9, 1, 9],
        [11, 11, 11],
    ], dtype=np.uint8)
    empty = np.zeros_like(terrain)
    s = engine.initial_state(fixtures.tiny_world("charge-gap"), config,
                             terrain=terrain, ore=empty, hazard=empty)
    assert s.rig.items == (0, 0, 0, 0)
    s, bought = action_result(s, dict(type="buy", item="charge"))
    assert bought["error"] is None and s.rig.items == (0, 0, 1, 0)
    s, fired = action_result(s, dict(type="use", item="charge", dir="D"))
    assert fired["events"][0]["cleared"] == 5 and s.terrain[0].tolist() == [1, 10, 1]
    s, r = action_result(s, dict(type="moves", seq="DDDD"))
    assert s.outcome == "arrived" and r["executed"] == 4 and r["events"][-2]["market"] == "depot"
