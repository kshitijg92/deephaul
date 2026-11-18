"""Check the registered physical and checkpoint openings available to replay."""
from dataclasses import asdict, replace
import json

import pytest

from deephaul.core import engine
from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.types import Config
from deephaul.schemas.validate import validate
from deephaul.server.rpc import Dispatch, make_dispatch
from deephaul.server.seeds import SeedStore
from deephaul.testing.fixtures import materialize, tiny_world
from deephaul.testing.stub_seeds import make_store
from tests.S1.conftest import params, request, vector


def test_fixture_store_matches_c0_in_both_variants():
    store = SeedStore(backend=engine)
    suite = vector("tiny_cases")
    for case in suite["cases"] + suite["spares"]:
        for variant in ("fog", "full"):
            expected = materialize(case, backend=engine, variant=variant)
            ref = "fixture:" + case["name"]
            assert store.commitment(ref, config=expected.config) == state_hash(expected)
            assert store.fixture(ref, config=expected.config).calls == len(case["prefix"])


def test_interactive_fixture_requires_descriptor_config(tmp_path):
    seeds = SeedStore(backend=engine)
    cfg = seeds.fixture("fixture:straight").config
    dispatch = Dispatch(backend=engine, seeds=seeds, run_dir=tmp_path, role="dev", registry=None, run_id="dev")
    p = dict(run_id="dev", job_id="test", seed_ref="fixture:straight", config=asdict(cfg),
             agent=dict(kind="script", name="dive", rollout=None, config_sha256=None))
    other = replace(cfg, variant="full" if cfg.variant == "fog" else "fog")
    assert dispatch(request("episode.start", dict(p, config=asdict(other))))["error"]["code"] == -32602
    assert not list(tmp_path.glob("*.jsonl"))
    assert dispatch(request("episode.start", p))["result"]["observation"]["variant"] == cfg.variant


def test_real_a4_and_fixture_replay_registrations(tmp_path):
    vectors = vector("reference_vectors")
    head = vectors["files"][vectors["prestudy"]["path"]]
    seeds = SeedStore(backend=engine)
    expected = {}
    case = next(c for c in vector("tiny_cases")["cases"] if c["name"] == "excavated")
    physical_world = engine.generate_world(0, engine.make_config())
    for row in head["rows"]:
        config = Config(**row["config"])
        if row["seed_ref"].startswith("fixture:"):
            # The opening already spent one action in both variants.
            state = materialize(case, backend=engine, variant=config.variant)
            row.update(seed_ref="fixture:excavated", config=asdict(state.config), seed_commitment=state_hash(state))
        else:
            state = engine.initial_state(physical_world, config)
        expected[row["job_id"]] = state

    dispatch = make_dispatch(backend=engine, seeds=seeds, run_dir=tmp_path, role="harness", registry=head)
    episodes = []
    for row in head["rows"]:
        state = expected[row["job_id"]]
        start = dispatch(request("episode.start", params(head, row)))["result"]
        episode = dict(episode_id=start["episode_id"])
        episodes.append(start["episode_id"])
        assert start["observation"] == engine.observe(state)
        assert dispatch(request("harness.state_hash", episode))["result"]["hash"] == state_hash(state)
        cursor = dispatch(request("episode.resume", dict(episode, run_id=head["run_id"])))["result"]
        assert cursor["history"] == [] and cursor["calls"] == state.calls
        p = dict(episode, i=state.calls + 1, action={"type": "end_run"})
        assert dispatch(request("play.act", p))["result"]["done"]
        final = dispatch(request("episode.finalize", episode))["result"]
        records = [json.loads(line) for line in (tmp_path / final["log"]).read_bytes().splitlines()]
        assert records[0]["job_id"] == row["job_id"] and records[1]["i"] == p["i"]
        assert records[-1]["hash"] == final["final_hash"]
    assert len(set(episodes)) == len(head["rows"])


def test_real_diagnostic_reads(tmp_path):
    vectors = vector("reference_vectors")
    head = vectors["files"][vectors["dev_head"]["path"]]
    registry_dir = tmp_path / "registries"
    registry_dir.mkdir()
    parent = vectors["prestudy"]
    (registry_dir / (parent["sha256"] + ".json")).write_bytes(canon(vectors["files"][parent["path"]]))
    dispatch = make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                             role="harness", registry=head)
    row = next(r for r in head["rows"] if r["job_id"] == "read-map")
    start = dispatch(request("episode.start", params(head, row)))["result"]
    p = {"episode_id": start["episode_id"]}
    assert dispatch(request("harness.reveal_truth", dict(p, what=["rules"])))["error"]["code"] == -32001
    result = dispatch(request("harness.reveal_truth", dict(p, what=["hazards", "map"])))["result"]
    state = engine.reset(0, Config(**row["config"]))
    assert set(result) == {"hazards", "map"}
    assert result["map"]["ores"] and result["map"]["veins"] and result["hazards"]
    assert [(x, y) for x, y, _ in result["hazards"]] == [
        (int(x), int(y)) for y, x in zip(*state.hazard.nonzero())]


@pytest.mark.parametrize("arrival", [True, False], ids=["depot-sale", "preview-forfeiture"])
def test_last_call_with_cargo_in_recovered_log(tmp_path, arrival):
    cfg = engine.make_config(profile="tiny-stub", variant="full", tick_budget=48, call_cap=24)
    world = tiny_world("stub")
    terrain, ore = world.terrain0.copy(), world.ore0.copy()
    terrain[1:4, 2] = 2
    ore[1:3, 2] = [4, 5]
    case = dict(name="last-call-cargo", world="stub", config=asdict(cfg),
                rig=dict(x=2, y=0, fuel=30, hull=32, credits=24, cargo=[4, 1, 0, 0, 0, 0],
                         tiers=[0, 0, 0, 0, 0], bits_owned=1, bit_active=0, items=[0, 0, 0, 0]),
                terrain=state_record(terrain), ore=state_record(ore), hazard=None,
                tick=0, sold_surface=[0] * 6, prefix=[])
    opening = materialize(case, backend=engine)
    ref = "fixture:" + case["name"]
    vectors = vector("reference_vectors")
    head = vectors["files"][vectors["prestudy"]["path"]]
    row = next(r for r in head["rows"] if r["job_id"] == "P_A-straight-fog")
    row.update(seed_ref=ref, seed_commitment=state_hash(opening), config=asdict(cfg))
    head["rows"] = [row]

    def connect():
        store = make_store(physical={}, fixtures={(ref, cfg): opening})
        return make_dispatch(backend=engine, seeds=store, run_dir=tmp_path, role="harness", registry=head)

    server = connect()
    start = server(request("episode.start", params(head, row)))["result"]
    episode = {"episode_id": start["episode_id"]}
    # Leave two ticks for the final descent, then spend the spare calls on previews.
    prefix = [{"type": "sell"}, *[{"type": "scan"}] * 6,
              {"type": "buy", "item": "refuel"}, {"type": "moves", "seq": "DDD"}]
    state = opening
    for i in range(1, cfg.call_cap):
        action = prefix[i-1] if i <= len(prefix) else dict(type="move_to", x=state.rig.x, y=state.rig.y)
        state, reply = engine.step(state, action)
        assert reply["ok"] and server(request("play.act", dict(episode, i=i, action=action)))["result"]["reply"] == reply
    assert state.tick == cfg.tick_budget - 2
    action = dict(type="moves", seq="DDD") if arrival else dict(type="move_to", x=state.rig.x, y=state.rig.y)
    play = request("play.act", dict(episode, i=cfg.call_cap, action=action))
    result = server(play)["result"]
    end, full = engine.step(state, action)
    assert result["done"] and result["reply"] == result["observation"]["last_receipt"] == full
    if arrival:
        assert end.tick == cfg.tick_budget and result["outcome"] == "arrived"
        assert [e["e"] for e in full["events"]] == ["move", "move", "arrive", "sell", "end"]
    else:
        assert result["outcome"] == "call_cap" and full["cargo_lost"] == {"a": 1, "q": 1}
        assert full["end"] == {"e": "end", "outcome": "call_cap"}
    recovered = connect()
    assert recovered(play)["result"] == result
    final = recovered(request("episode.finalize", episode))["result"]
    records = [json.loads(line) for line in (tmp_path / final["log"]).read_bytes().splitlines()]
    for record in records:
        validate("log", record)
    step, tail = records[-2:]
    assert step["reply_full"] == step["reply_public"] == full and step["delta"]["cargo"] == {"a": -1, "q": -1}
    assert tail["ledger"] == state_record(end.ledger) and tail["final_state_hash"] == state_hash(end)
    assert final["haul"] == (state.rig.credits + sum(state.world.rules.price[3:5]) if arrival else 0)
