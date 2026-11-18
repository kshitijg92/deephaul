from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import deephaul.core as core
from deephaul.core.constants import profile
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.core.state import Plan
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import corpus, tiny_world, tiny_world_cases
from deephaul.tools import exact_tiny as X
from deephaul.tools.upper_bound import bound_inputs, market_bound

DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
PROOFS = json.loads((DATA / "exact_evidence.json").read_bytes())
OBJECTS = PROOFS["objects"]
CONTROLS = OBJECTS[PROOFS["brute_force_sha"]]


def digest(obj):
    return sha256(canon(obj)).hexdigest()


def opening(**options):
    config = E.make_config(profile="tiny-stub", variant="full", **options)
    return E.initial_state(tiny_world("stub"), config)


def solve(tmp_path, name, s, backend=E, **caps):
    with X.evidence_run(tmp_path, fixtures={name: state_hash(s)}):
        report = X.solve_with_backend(s, backend=backend, **caps)
    validate("exact_report", report)
    directory = tmp_path / "evidence/x1"
    assert (directory / (digest(report) + ".json")).read_bytes() == canon(report)
    if report["labels_sha"] is None:
        return report, None
    raw = (directory / (report["labels_sha"] + ".json")).read_bytes()
    assert sha256(raw).hexdigest() == report["labels_sha"]
    table = json.loads(raw)
    assert raw == canon(table)
    validate("exact_labels", table)
    by_id = {r["id"]: r for r in table["rows"]}
    assert sorted(by_id) == [r["id"] for r in table["rows"]]
    assert report["unique_labels"] == len(by_id)
    assert report["expanded_labels"] == sum(r["key"]["state"]["outcome"] == "running" for r in by_id.values())
    assert report["successor_count"] == sum(len(r["edges"]) for r in by_id.values())
    reached, stack = set(), [table["root"]]
    while stack:
        ident = stack.pop()
        if ident in reached:
            continue
        row = by_id[ident]
        reached.add(ident)
        assert digest(row["key"]) == ident
        choices = [canon(e["choice"]) for e in row["edges"]]
        assert sorted(set(choices)) == choices
        for edge in row["edges"]:
            if edge["dominated_by"] is None:
                stack.append(edge["successor"])
            else:
                assert edge["dominated_by"] in by_id
    assert reached == by_id.keys()
    return report, table


@pytest.mark.parametrize("control", CONTROLS, ids=lambda v: v["fixture"])
def test_t23_five_independent_proofs(tmp_path, control):
    name = control["fixture"]
    expected = OBJECTS[control["exact_digest"]]
    literal = OBJECTS[expected["labels_sha"]]
    root = next(r for r in literal["rows"] if r["id"] == literal["root"])["key"]["state"]
    s = opening(tick_budget=2, call_cap=1)
    rig = root["rig"]
    s = E.initial_state(s.world, s.config, rig=replace(s.rig, y=rig["y"], fuel=rig["fuel"],
                                                       cargo=tuple(rig["cargo"]), credits=rig["credits"]))
    report, table = solve(tmp_path, name, s)
    assert table == literal
    assert {k: report[k] for k in expected if k not in ("cpu_s", "code_hash")} == {
        k: expected[k] for k in expected if k not in ("cpu_s", "code_hash")}
    assert report["config_hash"] == digest(asdict(s.config))
    assert report["code_hash"] == sha256(Path(X.__file__).read_bytes()).hexdigest()

    # Independent whole-action oracle. One unit of fuel allows at most one
    # displacement. A second attempted direction covers every possible stop.
    moves = ["".join(d) for n in (1, 2) for d in product("DLRU", repeat=n)]
    actions = [{"type": "moves", "seq": m} for m in moves] + [{"type": "scan"}, {"type": "end_run"}]
    actions.extend({"type": "jettison", "items": {"h": n}} for n in range(1, s.rig.cargo[0] + 1))
    arrivals = []
    for a in actions:
        after, reply = E.step(s, a)
        if reply["ok"] and after.outcome == "arrived":
            arrivals.append(E.haul(after))
    assert max(arrivals, default=None) == report["optimum"] == control["optimum"]
    inp = bound_inputs(s)
    assert market_bound(profile(s.config.profile), inp["ore_counts"], inp["prices"], start=inp["start"]) >= max(arrivals, default=0)


@pytest.mark.parametrize(("labels", "cpu", "reason"), [(1, 120, "label_cap"), (100, 0, "cpu_cap"), (1, 0, "label_cap")])
def test_cap_is_uncertified(tmp_path, labels, cpu, reason):
    report, table = solve(tmp_path, "limited", opening(), label_cap=labels, cpu_cap_s=cpu)
    assert report["status"] == "UNKNOWN" and report["cap_reason"] == reason
    assert table is report["witness_actions"] is report["optimum"] is None
    assert len(list((tmp_path / "evidence/x1").iterdir())) == 1


@pytest.mark.parametrize("action_set,expected", [
    ("macro", [{"type": "moves", "seq": "LDD"}]),
    ("primitive", [{"type": "moves", "seq": d} for d in "LDD"]),
])
def test_tied_detours_and_final_call(tmp_path, action_set, expected):
    s = opening(tick_budget=3, call_cap=len(expected), action_set=action_set)
    terrain = s.terrain.copy()
    terrain[4, 2] = 9
    s = E.initial_state(s.world, s.config, rig=replace(s.rig, y=3), terrain=terrain)
    report, table = solve(tmp_path, "tied-detours", s)
    assert report["status"] == "OPTIMAL" and report["witness_actions"] == expected
    for action in expected:
        s, reply = E.step(s, action)
        assert reply["ok"]
    assert s.outcome == "arrived" and E.haul(s) == report["optimum"]
    assert s.tick == s.config.tick_budget and s.calls == s.config.call_cap
    if action_set == "primitive":
        assert all(r["key"]["batch"]["mode"] == "idle" for r in table["rows"])
    else:
        assert any(r["key"]["batch"]["mode"] == "open" for r in table["rows"])


def test_complete_shop_alphabet_and_semantic_refusal(tmp_path):
    s = opening(call_cap=1, tick_budget=32, action_set="primitive")
    s = replace(s, rig=replace(s.rig, hull=98, fuel=296, cargo=(1, 1, 0, 0, 0, 0), credits=400,
                               bits_owned=3, bit_active=1, items=(1, 1, 1, 1)))
    # A one-call scripted shop supports each candidate, except a charge with
    # its centre outside the interior. The production stub lacks this shop.
    def step(state, action):
        if action["type"] == "moves":
            return E.step(state, action)
        accepted = action.get("item") != "charge" or action["type"] == "buy" or action["dir"] == "D"
        return replace(state, outcome="call_cap", calls=1), {"ok": accepted}

    backend = SimpleNamespace(step=step, primitive_step=E.primitive_step, haul=E.haul)
    _, table = solve(tmp_path, "shop", s, backend)
    row = next(r for r in table["rows"] if r["id"] == table["root"])
    actual = [e["choice"]["action"] for e in row["edges"] if e["choice"]["kind"] == "act"]
    expected = [
        {"type": "end_run"}, {"type": "scan"}, {"type": "switch_bit", "bit": "stock"},
        {"type": "sell"}, {"type": "sell", "items": {"c": 1}}, {"type": "sell", "items": {"h": 1}},
        *({"type": "jettison", "items": x} for x in ({"c": 1}, {"h": 1}, {"h": 1, "c": 1})),
        *({"type": "buy", "item": x} for x in ("tank", "hull", "shield", "scanner", "punch", "auger",
                                               "fuel_cell", "repair_kit", "charge", "refuel", "repair")),
        *({"type": "buy", "item": x, "qty": 2} for x in ("fuel_cell", "repair_kit", "charge")),
        *({"type": "buy", "item": "refuel", "qty": n} for n in (1, 2, 3)),
        {"type": "buy", "item": "repair", "qty": 1},
        *({"type": "use", "item": x} for x in ("recall", "fuel_cell", "repair_kit")),
        {"type": "use", "item": "charge", "dir": "D"},
    ]
    assert sorted(map(canon, expected)) == sorted(map(canon, actual))
    # When a full service is unaffordable, the largest affordable quantity is
    # still an explicit partial purchase.
    low_cash = replace(s, rig=replace(s.rig, fuel=290, credits=1))
    refuels = [a for a in X._actions(low_cash) if a.get("item") == "refuel"]
    assert refuels == [{"type": "buy", "item": "refuel", "qty": n} for n in range(1, 6)]


def test_forced_close_on_hazard_but_continue_on_heat():
    s = opening()
    label = X._Label(s)
    def transitions(event):
        def primitive(state, d):
            after, events, refusal = E.primitive_step(state, d)
            return after, (*events, {"e": event}), refusal
        backend = SimpleNamespace(step=E.step, primitive_step=primitive)
        return next(node for choice, node in X._movement(label, backend) if choice.get("dir") == "D")
    for kind in ("gas", "cave"):
        next_label = transitions(kind)
        assert next_label.start is None
        assert state_hash(next_label.state) == state_hash(E.step(s, {"type": "moves", "seq": "D"})[0])
    assert transitions("heat").start is label


def test_capacity_64_closes_once_on_corpus_sequence():
    boundary = next(v for v in corpus("boundaries") if v["id"] == "moves-2")
    assert boundary["expected"]["valid"]
    action = boundary["input"]["action"]
    config = E.make_config(profile="tiny-long-macro", variant="full", tick_budget=100, call_cap=1)
    world = tiny_world("long-macro")
    terrain = world.terrain0.copy()
    terrain[1:-1, 1] = 1
    s = E.initial_state(world, config, terrain=terrain)
    node = X._Label(s)
    for i, d in enumerate(action["seq"], 1):
        node = next(n for choice, n in X._movement(node, E) if choice.get("dir") == d)
        assert node.state.calls == 1
        if i < len(action["seq"]):
            assert node.prefix == d * i and node.state.outcome == "running"
            assert node.key()["batch"]["remaining"] == 64 - i
    assert node.start is None and node.state.outcome == "call_cap"
    assert state_hash(node.state) == state_hash(E.step(s, action)[0])


def test_dominators_have_an_exact_reachable_path(tmp_path):
    s = opening(tick_budget=2, call_cap=3, action_set="primitive")
    _, table = solve(tmp_path, "dominance", s)
    by_id = {r["id"]: r for r in table["rows"]}
    root = by_id[table["root"]]
    refusal = next(e for e in root["edges"] if e["choice"] == {"kind": "extend", "dir": "U"})
    # A refused moves action resets the streak and consumes a call. Here all
    # other fields match the root, whose extra call strictly improves rank.
    assert refusal["dominated_by"] == table["root"]
    after, _ = E.step(s, {"type": "moves", "seq": "U"})
    assert refusal["successor"] == digest(X._Label(after).key()) != table["root"]


def test_fixture_name_is_bound_to_materialized_prefix(tmp_path):
    name, s = next((name, s) for name, s in tiny_world_cases(backend=E) if s.calls)
    with X.evidence_run(tmp_path):
        report = X.solve_with_backend(s, backend=E, label_cap=1)
    assert report["fixture"] == name and report["initial_state_hash"] == state_hash(s)
    with X.evidence_run(tmp_path, fixtures={name: state_hash(s)}), pytest.raises(ValueError, match="unregistered"):
        X.solve_with_backend(replace(s, calls=0), backend=E, label_cap=1)


def test_final_call_open_state_and_public_entry_point(tmp_path, monkeypatch):
    s = opening(call_cap=3, tick_budget=12)
    s = replace(s, rig=replace(s.rig, y=3), tick=10, calls=2, invalid_streak=4,
                know_rev=7, plan=Plan("p-0002", "DD", 10, 7))
    for module in ("engine", "physics", "scoring", "worldgen"):
        monkeypatch.setattr(core, module, E, raising=False)
        monkeypatch.setitem(sys.modules, "deephaul.core." + module, E)
    with X.evidence_run(tmp_path, fixtures={"final-call": state_hash(s)}):
        report = X.solve(s)
    table = json.loads((tmp_path / "evidence/x1" / (report["labels_sha"] + ".json")).read_bytes())
    rows = {r["id"]: r for r in table["rows"]}
    down = {"kind": "extend", "dir": "D"}
    first = rows[next(e["successor"] for e in rows[table["root"]]["edges"] if e["choice"] == down)]
    key = first["key"]
    assert key["batch"] == dict(mode="open", prefix="D", remaining=63, start=state_record(s))
    assert key["state"]["calls"] == 3 and key["state"]["invalid_streak"] == 0
    assert key["state"]["plan"] == asdict(s.plan) and key["state"]["know_rev"] == 7
    assert key["state"]["outcome"] == "running"
    end = rows[next(e["successor"] for e in first["edges"] if e["choice"] == down)]
    replay, _ = E.step(s, {"type": "moves", "seq": "DD"})
    assert end["key"]["state"] == state_record(replay)
    assert report["witness_actions"] == [{"type": "moves", "seq": "DD"}] and report["optimum"] == E.haul(replay)


@pytest.mark.parametrize("mode,seq", [("haul", "DLD"), ("sprint", "DD")])
def test_terminal_rank_uses_mode(tmp_path, mode, seq):
    s = opening(mode=mode, call_cap=1, tick_budget=3)
    s = replace(s, rig=replace(s.rig, y=3))

    # Script a higher-paying depot tile one column away. The direct descent
    # and both orderings of the detour are available on the same final call.
    def payout(state):
        if state.outcome == "arrived" and state.rig.x == 1:
            return replace(state, rig=replace(state.rig, credits=state.rig.credits + 5))
        return state

    def step(state, action):
        after, reply = E.step(state, action)
        return payout(after), reply

    def primitive(state, d):
        after, events, refusal = E.primitive_step(state, d)
        return payout(after), events, refusal

    backend = SimpleNamespace(step=step, primitive_step=primitive, haul=E.haul)
    report, _ = solve(tmp_path, "terminal-rank", s, backend)
    assert report["witness_actions"] == [{"type": "moves", "seq": seq}]
    assert report["optimum"] == s.rig.credits + (5 if mode == "haul" else 0)


def test_deadline_during_table_write_discards_partial_proof(tmp_path, monkeypatch):
    s = replace(opening(), outcome="arrived")
    chunks = X._Search.table_bytes
    clock = [0]
    monkeypatch.setattr(X, "process_time", lambda: clock[0])

    def delayed(self, *args):
        for chunk in chunks(self, *args):
            yield chunk
            clock[0] = 120

    monkeypatch.setattr(X._Search, "table_bytes", delayed)
    report, table = solve(tmp_path, "deadline", s)
    assert table is None and report["cap_reason"] == "cpu_cap"
    assert report["witness_actions"] is report["optimum"] is None
    assert report["unique_labels"] == 1 and report["expanded_labels"] == report["successor_count"] == 0
    assert len(list((tmp_path / "evidence/x1").iterdir())) == 1
