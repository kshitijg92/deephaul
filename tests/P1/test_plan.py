"""T43 on materialized openings, the real engine, and registered synthetic jobs."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
import pytest

from deephaul.core import constants as C, engine as E
from deephaul.core.hashing import state_hash
from deephaul.planners.a import bound, evidence, plan as P
from deephaul.planners.a.sites import decompose
from deephaul.schemas.validate import validate
from deephaul.testing import fixtures
from deephaul.testing.fixtures import tiny_world, tiny_world_cases


@pytest.fixture(scope="module")
def reference():
    return json.loads((Path(fixtures.__file__).parent/"fixtures/reference_vectors.json").read_bytes())


def initial(variant="fog", name="stub", **kwargs):
    cfg = E.make_config(profile=f"tiny-{name}", variant=variant, **kwargs)
    return E.initial_state(tiny_world(name), cfg)


def incumbent(result):
    return {k: result[k] for k in ("actions", "world_hash", "config_hash", "initial_state_hash")} | {
        "source_log_hash": "9" * 64}


def replay(state, result):
    for action in result["actions"]:
        state, reply = E.step(state, action)
        assert reply["ok"]
    assert (state.outcome, state.calls, E.haul(state)) == (result["outcome"], result["calls"], result["haul"])
    return state


def test_same_physical_result_on_both_variants_and_converted_witness():
    fog, full = initial(), initial("full")
    cold = P.plan_state(fog, 1, stop_after_units=6)
    other = P.plan_state(full, 1, stop_after_units=6)
    validate("plan_result", cold)
    assert cold["actions"] == other["actions"] and cold["haul"] == other["haul"] == 400
    assert state_hash(fog) != state_hash(full)
    inc = incumbent(other) | {"actions": cold["actions"]}
    warm = P.plan_state(full, 0, incumbent=inc)
    assert warm["checkpoint_parent_sha"] is None and warm["actions"] == inc["actions"]
    assert warm["work_units"] == 1
    replay(fog, cold)
    replay(full, warm)


@pytest.mark.parametrize("field", ["config_hash", "initial_state_hash", "world_hash"])
def test_foreign_incumbent_rejected(field):
    s = initial()
    r = P.plan_state(s, 1, stop_after_units=2)
    with pytest.raises(ValueError, match="opening"):
        P.plan_state(s, 1, incumbent=incumbent(r) | {field: "0" * 64})


def test_65_step_last_call_not_a_portable_incumbent():
    s = initial("full", name="long-macro", call_cap=1)
    s = E.initial_state(s.world, s.config, terrain=np.ones_like(s.terrain), ore=np.zeros_like(s.ore),
                        rig=replace(s.rig, y=1))
    # A coordinate commit fits on the original final call. Its 65-step expansion
    # uses that call for the first 64 directions and cannot begin the last one.
    dest, reply = E.step(s, {"type":"move_to", "confirm":True, "x":1, "y":66})
    assert reply["executed"] == 65 and dest.outcome == "arrived"
    r = P.plan_state(s, 1, stop_after_units=2)
    witness = incumbent(r) | {"actions": [{"type":"moves", "seq":"D"*64}, {"type":"moves", "seq":"D"}]}
    with pytest.raises(ValueError, match="infeasible"):
        P.plan_state(s, 1, incumbent=witness)
    observed = dict(r, arrived=True, haul=dest.rig.credits, calls=1, arrival_tick=dest.tick)
    assert evidence.rescue_input([(observed, None)]) is None
    assert observed["haul"] > r["haul"] and replay(s, r).outcome == "abandoned"


def logical(result):
    return {k:v for k,v in result.items() if k not in {
        "cpu_model", "cpu_s", "curve", "checkpoint_id", "checkpoint_parent_sha"}} | {
        "curve":[(pt["work_units"], pt["haul"], pt["arrival_tick"]) for pt in result["curve"]]}


def image(path):
    return json.loads(zlib.decompress(path.read_bytes().rsplit(b"\n", 1)[0]))


@pytest.mark.parametrize("split", [0, 1, 3, 8, 17])
def test_resume_preserves_frontier_pending_block_counters_and_curve(tmp_path, split):
    s = initial(action_set="primitive", tick_budget=18, call_cap=15)
    first, resumed, direct = [tmp_path / f"{n}.bin" for n in ("first", "resumed", "direct")]
    a = P.plan_state(s, 5, search_seed=7, stop_after_units=split, checkpoint_out=first)
    b = P.plan_state(s, 5, search_seed=7, stop_after_units=25, checkpoint_in=first, checkpoint_out=resumed)
    c = P.plan_state(s, 5, search_seed=7, stop_after_units=25, checkpoint_out=direct)
    assert a["checkpoint_id"] == b["checkpoint_parent_sha"] == sha256(first.read_bytes()).hexdigest()
    assert a["work_units"] == split and b["work_units"] == c["work_units"] == 25
    footer = json.loads(resumed.read_bytes().rsplit(b"\n", 1)[1])
    assert footer["checkpoint_parent_sha"] == a["checkpoint_id"]
    assert footer["cpu_s_total"] == a["cpu_s"] + b["cpu_s"]
    assert footer["work_units_this_run"] == b["work_units"] - a["work_units"]
    assert logical(b) == logical(c) and replay(s, b).outcome == "arrived"
    left, right = image(resumed), image(direct)
    for d in (left, right):
        for pt in d["curve"]:
            pt.pop("cpu_s")
    assert left == right
    if split == 3:
        assert image(first)["pending"]["index"] == 2


def test_checkpoint_rejects_different_opening_and_damage(tmp_path):
    path = tmp_path / "pa.bin"
    s = initial()
    P.plan_state(s, 1, stop_after_units=3, checkpoint_out=path)
    with pytest.raises(ValueError, match="checkpoint"):
        P.plan_state(initial("full"), 1, checkpoint_in=path)
    with pytest.raises(ValueError, match="checkpoint"):
        P.plan_state(s, 1, checkpoint_in=path, search_seed=2)
    body = path.read_bytes()
    path.write_bytes(bytes([body[0] ^ 1]) + body[1:])
    with pytest.raises(ValueError, match="digest"):
        P.plan_state(s, 1, checkpoint_in=path)


def test_full_checkpoint_history_absolute_calls_and_zero_credit_arrival():
    s = dict(tiny_world_cases())["excavated"]
    assert s.calls == 1 and s.tick > 0
    r = P.plan_state(s, 0)
    assert r["initial_state_hash"] == state_hash(s) and r["calls"] == s.calls+1
    replay(s, r)
    s = initial()
    s = replace(s, rig=replace(s.rig, credits=0))
    r = P.plan_state(s, 2, stop_after_units=2)
    assert r["arrived"] and r["arrival_tick"] == 5 and r["haul"] == 0
    validate("plan_result", r)


def test_plan_routes_through_reset(monkeypatch):
    cfg = E.make_config(variant="full")
    seen = []
    reset = E.reset
    def traced(seed, config):
        seen.append((seed, config))
        return reset(seed, config)
    monkeypatch.setattr(E, "reset", traced)
    r = P.plan(2, cfg, 0)
    assert seen == [(2, cfg)] and r["initial_state_hash"] == state_hash(reset(2, cfg))


def test_scan_candidates_can_lower_a_binding_upper_burn():
    s = initial(name="scanner-assay")
    s = replace(s, rig=replace(s.rig, tiers=(0,0,0,0,1)),
                world=replace(s.world, rules=replace(s.world.rules, burn=(1,2,3,5,4,4))))
    assert P._useful_assay(s)
    assert next(P._blocks(s, 0, "standard")) == [{"type":"scan"}]
    exact = replace(s, know=replace(s.know, burn_hi=s.world.rules.burn))
    assert not P._useful_assay(exact)


def test_sites_index_live_cells_empty_vein_boundaries_and_each_charge_orientation():
    w = tiny_world("stub")
    ids = np.zeros_like(w.vein_id0)
    ore, terrain = w.ore0.copy(), w.terrain0.copy()
    ids[1, 0:2], ids[2, 1] = 1, 1
    ore[1, 0], ore[2, 1], ore[3, 4] = 1, 5, 6
    terrain[2, 2] = 9
    w = replace(w, terrain0=terrain, vein_id0=ids, ore0=ore)
    live = ore.copy()
    live[1, 0] = 0
    prof = replace(C.profile("tiny-stub"), keel_rows=((2,),))
    index = decompose(w, prof, ore=live)
    assert [(s.vein_id, s.scatter_bin, s.ore_cells) for s in index.sites] == [
        (1, None, ((1, 2),)), (0, (0, 0), ((4, 3),))]
    assert {(0,1), (1,1), (0,2), (2,0), (4,3)} <= set(index.portals)
    assert {d for _, d in index.charge_positions} == set("UDLR")
    assert (2,2) not in index.portals
    assert set(index.entries(2, 0, live, w.rules.price, 1)) == {(1,2), (4,3)}


def test_coverage_rotates_individual_cells_across_scatter_bins():
    s = E.reset(0, E.make_config())
    ore = np.zeros_like(s.ore)
    ore[1:3] = 1
    idx = decompose(replace(s.world, vein_id0=np.zeros_like(s.world.vein_id0)), C.DEFAULT, ore=ore)
    assert len(idx.sites) == 4
    targets = [idx.entries(16,0,ore,s.world.rules.price,k) for k in range(48)]
    assert all(len(t) == len(set(t)) == 17 for t in targets)
    assert len(set().union(*targets)) == 64


def test_all_frozen_cases_index_current_arrays_only():
    for _, s in tiny_world_cases():
        idx = decompose(s.world, C.profile(s.config.profile), terrain=s.terrain, ore=s.ore)
        cells = [(x,y) for site in idx.sites for x,y in site.ore_cells]
        assert len(cells) == len(set(cells)) == np.count_nonzero(s.ore)
        assert all(s.ore[y,x] for x,y in cells)


def test_e016_bound_against_registered_matched_openings(reference):
    for case in reference["bounds"]:
        record = case["inputs"]["start"]
        cfg = E.make_config()
        w = E.generate_world(case["world_seed"],cfg)
        w = replace(w, rules=replace(w.rules, price=tuple(case["inputs"]["prices"])))
        ore = np.zeros_like(w.ore0)
        terrain = w.terrain0.copy()
        for x,y,t,i in case["map_ore"]:
            terrain[y,x], ore[y,x] = t, i
        rig = replace(E.initial_state(w,cfg).rig, y=case["y"], credits=record["credits"],
                      cargo=tuple(record["cargo"]), tiers=(0,0,record["hold_tier"],record["shield_tier"],0))
        state = E.initial_state(w,cfg,rig=rig,terrain=terrain,ore=ore,sold_surface=tuple(record["sold_surface"]))
        assert bound.bound_start(state) == record
        assert bound.remaining_gate_cost(C.DEFAULT,rig.y,rig.tiers[3]) == case["unpaid_shield"]
        assert bound.market_bound(state) == case["ub_market"]
    restricted = replace(C.DEFAULT, tier_price=C.DEFAULT.tier_price[:3] + ((0,350),) + C.DEFAULT.tier_price[4:])
    assert bound.remaining_gate_cost(restricted,0,0) == 0


def test_e011_primary_companion_and_own_checkpoint_join(reference):
    jobs = {r["job_id"]:r for k in ("prestudy","dev_head")
            for r in reference["files"][reference[k]["path"]]["rows"]}
    previous = None
    for example in (reference["planner_runs"][0], reference["continuation"]):
        result = example["result"] | {"actions":[{"type":"moves", "seq":"DDDDD"}]}
        args = dict(job_id=example["job_id"], phase=example["phase"], budget_s=example["budget_s"], variant="fog",
                    replays=example["replays"], replay_results=dict(fog=(True,24),full=(True,24)),
                    registrations=jobs, parent=previous)
        joined = evidence.planner_run(result, **args)
        validate("planner_run", joined)
        assert joined == example
        for changes in (dict(replays={"fog":args["replays"]["fog"]}), dict(replay_results={"fog":(True,24),"full":(False,0)}),
                        dict(replays=dict(fog=args["replays"]["full"],full=args["replays"]["fog"]))):
            with pytest.raises(ValueError):
                evidence.planner_run(result, **(args | changes))
        companion = args["replays"]["full"]["job_id"]
        bad = jobs | {companion: jobs[companion] | {"replay_of": "different"}}
        with pytest.raises(ValueError, match="registered"):
            evidence.planner_run(result, **(args | {"registrations":bad}))
        if previous:
            with pytest.raises(ValueError, match="parent"):
                evidence.planner_run(result, **(args | {"parent":previous | {"planner":"P_B"}}))
        previous = joined


def test_retained_cold_ids_and_rescue_portable_or_cold(reference):
    r = reference["planner_runs"][0]["result"] | {"actions":[{"type":"moves","seq":"DDDDD"}]}
    failure = r | {"arrived": False, "arrival_tick": None, "haul":0}
    assert evidence.COLD_BUDGETS == (600,1200,2400)
    assert evidence.cold_jobs(("a",failure), ("b",r), pa_escalation=("a1",r), pb_escalation=("b1",r)) == dict(
        pa_standard="a",pb_standard="b",pa_retained="a1",pb_retained="b")
    assert evidence.retained_cold(("a",failure), ("a1",failure)) == "a"
    inc = incumbent(r)
    best = r | {"haul": 50}
    assert evidence.rescue_input([(best,None),(r,inc)], [(r | {"haul":32}, inc | {"source_log_hash":"1"*64})])[
        "source_log_hash"] == "1"*64
    assert evidence.rescue_input([(r,inc)], [(best,inc | {"source_log_hash":"1"*64})]) == inc
    assert evidence.rescue_input([(best,None)]) is None
