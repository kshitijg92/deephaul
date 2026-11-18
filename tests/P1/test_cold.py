"""Real-engine cold construction, exact checkpoint storage and retrospective replay."""
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from deephaul.core import engine
from deephaul.core.hashing import canon, state_hash
from deephaul.planners.a import columns, construct, plan, trip_kernel
from deephaul.planners.a.storage import StateStore
from deephaul.testing.fixtures import tiny_world, tiny_world_cases
from tests.P1.dev_cold import dual_replay, register_pair


def test_real_dev_constructor_and_registered_companion(tmp_path):
    seed = 7
    budget = 12
    batch = register_pair(tmp_path/"cold", seed, "fog", budget)
    result = plan.plan(seed, engine.make_config(), budget, stop_after_units=48)
    assert result["work_units"] == 48 and result["arrived"] and result["haul"] > 0
    row = dual_replay(batch, result)
    assert row["work_units_this_run"] == result["work_units"]
    assert row["replays"]["fog"]["initial_state_hash"] != row["replays"]["full"]["initial_state_hash"]
    assert all(r["final_hash"] == json.loads((batch.root/r["log"]).read_bytes().splitlines()[-1])["hash"]
               for r in row["replays"].values())


def test_x1_straight_exact_optimum_and_registered_replays(tmp_path):
    # Real-engine closure of C0-13 / W1-08: 79 labels, 186 successors, optimum 24.
    s = dict(tiny_world_cases())["straight"]
    batch = register_pair(tmp_path/"tiny", None, s.config.variant, 30, fixture="straight")
    result = plan.plan_state(s, 30)
    assert (result["arrived"], result["haul"], result["arrival_tick"], result["calls"]) == (True, 24, 5, 1)
    assert result["actions"] == [{"type":"moves","seq":"DDDDD"}]
    dual_replay(batch, result)


def test_audit_resume_widens_own_frontier_and_counts_only_new_transitions(tmp_path, monkeypatch):
    config = engine.make_config(profile="tiny-stub", tick_budget=18, call_cap=15)
    state = engine.initial_state(tiny_world("stub"), config)
    ckpt = tmp_path/"pa.bin"
    transitions = set()
    root_expansions = []
    step = engine.step
    next_block = plan._Search.next_block

    def traced_step(state, action):
        transition = state_hash(state), canon(action)
        assert transition not in transitions
        transitions.add(transition)
        return step(state, action)

    def traced_next_block(search, schedule, deadline):
        label = search.queue[0]
        if label["node"] == search.states.root:
            root_expansions.append((label.get("schedule", schedule), label["cursor"]))
        return next_block(search, schedule, deadline)

    monkeypatch.setattr(engine, "step", traced_step)
    monkeypatch.setattr(plan._Search, "next_block", traced_next_block)
    standard = plan.plan_state(state, 5, stop_after_units=5, checkpoint_out=ckpt)
    assert len(transitions) == standard["work_units"] == 5
    assert any(schedule == "standard" and cursor > 0 for schedule, cursor in root_expansions)

    root_expansions.clear()
    audit = plan.plan_state(state, 8, schedule="audit", stop_after_units=35, checkpoint_in=ckpt)
    assert audit["checkpoint_parent_sha"] == standard["checkpoint_id"] == sha256(ckpt.read_bytes()).hexdigest()
    assert root_expansions and root_expansions[0] == ("audit", 0)
    assert len(transitions) == audit["work_units"] == 35
    assert audit["arrived"] and audit["haul"] >= standard["haul"]


def test_store_preserves_historical_state_and_does_not_alias_new_tiles():
    s = dict(tiny_world_cases())["excavated"]
    store = StateStore(state_hash(s), s)
    # Alter a field of each physical map, the reveal, sale counters and ledger.
    terrain, ore, hazards = (a.copy() for a in (s.terrain, s.ore, s.hazard))
    terrain[2, 1], ore[2, 1], hazards[2, 1] = 3, 1, 0
    s2 = replace(s, terrain=terrain, ore=ore, hazard=hazards, know=replace(s.know, terrain_k=terrain),
                 sold_surface=(30,1,2,3,4,5), ledger=replace(s.ledger, credits_earned=19))
    node = store.insert(s2)
    old = store.insert(s)
    assert old != node
    assert state_hash(store.get(node)) == state_hash(s2)
    assert state_hash(store.get(old)) == state_hash(s)
    for a in (store.get(node).terrain, store.get(node).know.hz_tot):
        assert not a.flags.writeable
    assert store.insert(replace(s2, calls=s2.calls+1)) != node


def test_marginal_sale_retains_highest_loss_depot_cargo():
    s = dict(tiny_world_cases())["retained-cargo"]
    scn, rs = plan._scenario(s)
    w = trip_kernel._Walk(replace(scn, price=(20,20,12,30,20,80)), rs, trip_kernel._Work(100))
    w.sold = (30,0,0,0,0,0)
    w.rig = replace(w.rig, credits=0, cargo=(2,2,0,0,0,0))
    assert list(construct._sales(w, 20)) == [None, {"type":"sell", "items":{"c":1}}, {"type":"sell"}]


@pytest.mark.parametrize("alt", [0, 8, 15])
def test_resource_scheduling_retains_early_cell_for_one_continuous_batch(alt):
    s = dict(tiny_world_cases())["straight"]
    # An underground checkpoint with one cell and one move call after use.
    s = replace(s, config=replace(s.config, tick_budget=7, call_cap=2),
                rig=replace(s.rig, y=1, fuel=1, items=(1,0,0,0)))
    w = trip_kernel._Walk(*plan._scenario(s), trip_kernel._Work(1000))
    arrived = list(columns.scheduled(w, ["depot"], alt, 8))
    assert arrived
    for visit in arrived:
        state = s
        for action in visit.actions:
            state, reply = engine.step(state, action)
            assert reply["ok"]
        assert state.outcome == "arrived" and state.rig == visit.rig
        assert state.calls == visit.calls == 2 and state.tick == visit.tick


def test_cursor_resume_via_real_financing_constructor(tmp_path):
    s = engine.reset(1, engine.make_config(variant="full"))
    path = tmp_path/"one.bin"
    first = plan.plan_state(s, 4, stop_after_units=7, checkpoint_out=path)
    resumed = plan.plan_state(s, 8, stop_after_units=50, checkpoint_in=path)
    uninterrupted = plan.plan_state(s, 8, stop_after_units=50)
    assert first["work_units"] == 7 and resumed["arrived"]
    for key in ("actions","calls","haul","arrival_tick","work_units"):
        assert resumed[key] == uninterrupted[key]
    def curve(result):
        return [(p["work_units"],p["haul"],p["arrival_tick"]) for p in result["curve"]]
    assert curve(resumed) == curve(uninterrupted)
