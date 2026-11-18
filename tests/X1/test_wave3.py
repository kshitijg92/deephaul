import csv
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from deephaul.core import constants as C, engine
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.schemas.validate import validate
from deephaul.testing.fixtures import materialize, tiny_world, tiny_world_cases, tiny_world_spares
from deephaul.tools import exact_tiny as exact
from deephaul.tools.upper_bound import bound_inputs, list_bound, market_bound
from tests.X1.measure import ARCHIVE, INDEX, member
from tests.X1.proposal import DATA, EDITS, descriptors
from tests.X1.test_upper_bound import exhaustive
from tests.X1.verify_proof import digest, verify

HERE = Path(__file__).parent


def read_address(archive, group, address):
    raw = archive.read(member("x1-" + group, address))
    assert sha256(raw).hexdigest() == address
    result = json.loads(raw)
    assert raw == canon(result)
    return result


@pytest.fixture(scope="module")
def measurements():
    with (HERE / INDEX).open(newline="") as stream:
        return {(row["group"], row["fixture"]): row for row in csv.DictReader(stream)}


@pytest.fixture(scope="module")
def archive():
    with ZipFile(HERE / ARCHIVE) as stream:
        yield stream


@pytest.fixture(scope="module")
def proposed(archive):
    doc = json.loads(archive.read("proposed_tiny_cases.json"))
    validate("tiny_cases", doc)
    assert doc["cases"] == json.loads(canon(list(descriptors())))
    assert doc["spares"] == json.loads((DATA / "tiny_cases.json").read_bytes())["spares"]
    return {c["name"]: materialize(c, backend=engine) for c in doc["cases"]}


def checked_report(archive, row):
    r = read_address(archive, row["group"], row["exact_sha"])
    validate("exact_report", r)
    assert r["fixture"] == row["fixture"] and r["initial_state_hash"] == row["initial_state_hash"]
    assert r["code_hash"] == sha256(Path(exact.__file__).read_bytes()).hexdigest()
    for k in ("status", "optimum", "cap_reason", "cpu_s", "unique_labels",
              "expanded_labels", "successor_count", "labels_sha"):
        assert row[k] == ("" if r[k] is None else str(r[k]))
    return r


def test_measurements_cover_c0_order(archive, measurements):
    candidates = tiny_world_cases() + tiny_world_spares()
    assert len(candidates) == 48 and len(EDITS) == 40
    assert list(measurements) == ([("registered", n) for n, s in candidates] +
                                  [("proposed", n) for n in EDITS])
    files = {"proposed_tiny_cases.json"}
    for name, state in candidates:
        row = measurements["registered", name]
        report = checked_report(archive, row)
        # C0 can adopt the reviewed openings without invalidating this archive
        # of the wave-2 inputs. Either commitment identifies a measured case.
        proposed_hash = measurements.get(("proposed", name), row)["initial_state_hash"]
        assert state_hash(state) in (report["initial_state_hash"], proposed_hash)
        if name == "straight":
            assert report["optimum"] == 24
        else:
            assert report["status"] == "UNKNOWN" and report["cap_reason"] == "label_cap"
            assert report["unique_labels"] == 2_000_000 and report["labels_sha"] is None
    for row in measurements.values():
        for key in ("exact_sha", "labels_sha"):
            if row[key]:
                files.add(member("x1-" + row["group"], row[key]))
    assert sorted(files) == sorted(archive.namelist())


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_w1_08_revised_straight_closes_on_final_call(tmp_path, variant):
    cases = json.loads((DATA / "tiny_cases.json").read_bytes())["cases"]
    case = next(c for c in cases if c["name"] == "straight")
    s = materialize(case, backend=engine, variant=variant)
    assert (s.config.tick_budget, s.config.call_cap) == (5, 1)
    expected = json.loads((DATA / "real_openings.json").read_bytes())["straight"][variant]
    with exact.evidence_run(tmp_path, fixtures={"straight": expected}):
        r = exact.solve(s)
    raw = (tmp_path / "evidence/x1" / (r["labels_sha"] + ".json")).read_bytes()
    assert sha256(raw).hexdigest() == r["labels_sha"]
    verify(s, r, json.loads(raw))
    assert (r["unique_labels"], r["expanded_labels"], r["successor_count"]) == (79, 35, 186)
    assert r["witness_actions"] == [{"type": "moves", "seq": "DDDDD"}] and r["optimum"] == 24
    end, _ = engine.step(s, r["witness_actions"][0])
    assert end.calls == end.config.call_cap and end.tick == end.config.tick_budget


@pytest.mark.parametrize("name", EDITS)
def test_t23_t38_proposed_closure_and_market(archive, measurements, proposed, name):
    row = measurements["proposed", name]
    s = proposed[name]
    r = checked_report(archive, row)
    assert digest(asdict(s.config)) == r["config_hash"]
    assert r["status"] == "OPTIMAL" and r["cpu_s"] < 120 and r["unique_labels"] <= 2_000_000
    table = read_address(archive, "proposed", r["labels_sha"])
    validate("exact_labels", table)
    verify(s, r, table)
    end = s
    for action in r["witness_actions"]:
        end, reply = engine.step(end, action)
        assert reply["ok"]
    assert end.outcome == "arrived" and engine.haul(end) == r["optimum"]
    inp = bound_inputs(s)
    p = C.profile(s.config.profile)
    args = inp["ore_counts"], inp["prices"]
    ub = market_bound(p, *args, start=inp["start"])
    heat = max((lv for lo, hi, lv in p.heat_bands if hi > s.rig.y), default=0)
    gate = sum(p.tier_price[3][s.rig.tiers[3] + 1:heat])
    assert ub == exhaustive(p, *args, inp["start"], gate)
    assert int(row["ub_market"]) == ub >= r["optimum"]


@pytest.mark.parametrize(("name", "y", "held", "credits"), [
    ("one-step", 4, 2, 5), ("zero-arrival", 4, 0, 0), ("short-fuel", 3, 0, 0),
    ("one-chunk", 4, 1, 7), ("short-cargo", 3, 2, 5),
])
def test_t23_real_brute_force(tmp_path, name, y, held, credits):
    cfg = engine.make_config(profile="tiny-stub", variant="full", tick_budget=2, call_cap=1)
    world = tiny_world("stub")
    rig = replace(engine.initial_state(world, cfg).rig, y=y, fuel=1, cargo=(held, 0, 0, 0, 0, 0),
                  credits=credits)
    s = engine.initial_state(world, cfg, rig=rig)
    # Whole, legal actions independently of the solver's prefix automaton.
    # Off base with no items. One unit of fuel allows at most one displacement;
    # the second direction tests every forced interruption of that prefix.
    actions = [{"type": "moves", "seq": "".join(seq)} for size in (1, 2) for seq in product("UDLR", repeat=size)]
    actions += [{"type": "end_run"}, {"type": "scan"}]
    actions += [{"type": "jettison", "items": {"h": n}} for n in range(1, held + 1)]
    arrivals = []
    for action in actions:
        end, reply = engine.step(s, action)
        if reply["ok"] and end.outcome == "arrived":
            arrivals.append((-engine.haul(end), end.tick, end.calls, canon([action])))
    with exact.evidence_run(tmp_path, fixtures={name: state_hash(s)}):
        r = exact.solve(s)
    assert r["status"] == ("OPTIMAL" if arrivals else "NO_ARRIVAL")
    expected = min(arrivals) if arrivals else None
    assert r["optimum"] == (-expected[0] if expected else None)
    assert r["witness_actions"] == (json.loads(expected[-1]) if expected else None)
    table = json.loads((tmp_path / "evidence/x1" / (r["labels_sha"] + ".json")).read_bytes())
    verify(s, r, table)


def test_batched_prefix_counts_against_literal_strings():
    s = tiny_world_cases()[0][1]
    # Enumerate the actual words, including different words reaching the same
    # complete physical state. An open prefix can never exhaust the tick budget.
    open_states = [replace(s, calls=1)]
    total = 0
    while open_states:
        children = []
        for before in open_states:
            for d in "UDLR":
                after, events, refused = engine.primitive_step(before, d)
                if refused is None and after.outcome == "running" and after.tick < s.config.tick_budget:
                    assert all(e["e"] not in ("gas", "cave") for e in events)
                    children.append(after)
        total += len(children)
        open_states = children
    assert total == 34
    for capacity in (total, total + 1):
        search = exact._Search(engine, capacity, float("inf"))
        search.insert(exact._Label(s))
        if capacity == total:
            with pytest.raises(exact._Cap, match="label_cap"):
                search.count_open_prefixes(s)
            assert search.open_count + 1 == total
        else:
            search.count_open_prefixes(s)
            assert search.open_count == 0


def test_revised_horizon_excludes_old_two_million_prefix_obstruction():
    s = tiny_world_cases()[0][1]
    s = replace(s, config=replace(s.config, tick_budget=48, call_cap=24), calls=1)
    def play(s, seq):
        for d in seq:
            s, events, refused = engine.primitive_step(s, d)
            assert refused is None and s.outcome == "running" and s.tick < s.config.tick_budget
            assert all(e["e"] not in ("gas", "cave") for e in events)
        return s
    # Visit the first shaft tile to equalize max_depth and knowledge. Induction
    # then covers all 3^14 different E-011 prefixes without sampling them.
    s = play(s, "DU")
    for _ in range(14):
        states = [play(s, loop) for loop in ("LR", "RL", "DU")]
        assert state_record(states[0]) == state_record(states[1]) == state_record(states[2])
        s = states[0]
    assert s.tick == 30 and 3 ** 14 > 2_000_000


def test_t38_real_equal_resource_openings_on_either_side_of_gate():
    opening = engine.reset(0, engine.make_config())
    results = []
    for y in (77, 81):
        rig = replace(opening.rig, y=y, cargo=(0, 0, 0, 0, 0, 10), tiers=(0, 0, 4, 1, 0))
        s = engine.initial_state(opening.world, opening.config, rig=rig, sold_surface=(0, 0, 0, 0, 0, 30))
        inp = bound_inputs(s)
        validate("ub_inputs", inp)
        assert C.cargo_mass(inp["start"]["cargo"]) == 400 and inp["start"]["y"] == y
        assert inp["start"]["sold_surface"][-1] == 30 and inp["reset_hash"] == state_hash(s)
        args = inp["ore_counts"], inp["prices"]
        pair = tuple(fn(C.DEFAULT, *args, start=inp["start"]) for fn in (market_bound, list_bound))
        assert pair[0] <= pair[1]
        results.append(pair)
    assert tuple(high - low for low, high in zip(*results)) == (800, 800)
