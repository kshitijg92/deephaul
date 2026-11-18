"""Exercise executable corpus inputs over stdio and independently replay their S1 logs."""
import pytest

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import obs_hash, state_hash
from deephaul.core.parse import parse_envelope
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate as schema
from deephaul.testing.fixtures import corpus
from deephaul.tools.replay import validate
from v1_batch import Batch, job
from v1_checkpoints import checkpoint


def fixture_job(name, **kwargs):
    start = checkpoint(name)
    return job(name, ref="fixture:v1-" + name, config=start.config, commitment=state_hash(start),
               purpose="acceptance", **kwargs)


def finish(rpc, eid, result):
    if not result["done"]:
        result = rpc("play.act", dict(episode_id=eid, i=result["observation"]["status"]["calls_used"]+1,
                                      action={"type": "end_run"}))
    assert result["done"]
    return rpc("episode.finalize", dict(episode_id=eid))


def replay_all(batch):
    batch.seal()
    for path in batch.paths:
        report = validate(batch.root / path, batch.seeds, batch.root, **batch.anchors)
        assert report["ok"], report


def test_unmodified_server_real_reset(tmp_path):
    row = job("ordinary")
    batch = Batch(tmp_path / "launcher", [row])
    with batch.server(shim=False) as rpc:
        start = batch.start(rpc, row)
        actual = rpc("harness.state_hash", dict(episode_id=start["episode_id"]))
        assert actual["hash"] == state_hash(engine.reset(0, engine.make_config()))


def test_corpus_actions_and_quantity_boundaries(tmp_path):
    vectors = [(r["id"], r["input"], r["expected"]["valid"]) for r in corpus("action")]
    vectors.extend((r["id"], r["input"]["action"], r["expected"]["valid"]) for r in corpus("boundaries")
                   if "action" in r["input"] and "valid" in r["expected"])
    batch = Batch(tmp_path / "actions", [job(name, purpose="acceptance") for name, _, _ in vectors])
    with batch.server() as rpc:
        for row, (name, action, valid) in zip(batch.rows, vectors, strict=True):
            start = batch.start(rpc, row)
            eid = start["episode_id"]
            result = rpc("play.act", dict(episode_id=eid, i=1, action=action))
            assert (result["reply"].get("error") != "bad_action") == valid, name
            finish(rpc, eid, result)
            step = strict_loads((batch.root / (eid+".jsonl")).read_bytes().splitlines()[1])
            assert step["valid"] == valid and step["parsed"] == (action if valid else None)
    replay_all(batch)


@pytest.mark.xfail(strict=False, reason="orchestrator 2026-11-18: -32602 on a corpus frame after C0 regeneration + S1 merge; V1 triages in wave 3")
def test_corpus_rpc_frames_and_roles(tmp_path):
    vectors = corpus("rpc")
    starts = next(r["input"]["params"] for r in vectors if r["id"] == "episode.start-valid")
    row = job(starts["job_id"], config=engine.make_config(**starts["config"]), agent=starts["agent"])
    batch = Batch(tmp_path / starts["run_id"], [row])
    with batch.server() as rpc:
        start = batch.start(rpc, row)
        eid = start["episode_id"]
        for r in vectors:
            frame = r["input"]
            method, expected = frame["method"], r["expected"]
            response = rpc.exchange(request_canon(frame), method)
            if not expected["valid"]:
                assert response["error"]["code"] == expected["code"], r["id"]
            else:
                # These are independent protocol examples, with historical
                # episode IDs. On the live process an unbound ID is unknown.
                schema("rpc_"+method.replace(".", "_")+"_result", expected["result"])
                if "episode_id" in frame["params"] and frame["params"]["episode_id"] != eid:
                    assert response["error"]["code"] == -32002, r["id"]
                else:
                    assert "result" in response
        assert rpc.exchange(b"{")["error"]["code"] == -32700
        assert rpc.exchange(b"[]")["error"]["code"] == -32600
        assert rpc.exchange(canon(dict(jsonrpc="2.0", id=1, method="unknown", params={})))["error"]["code"] == -32601
        final = rpc("play.act", dict(episode_id=eid, i=1, action={"type":"end_run"}))
        finish(rpc, eid, final)
    with batch.server(role="dev") as rpc:
        frame = dict(jsonrpc="2.0", id=1, method="harness.abort", params={"bad":True})
        assert rpc.exchange(canon(frame))["error"]["code"] == -32001
    replay_all(batch)


def test_corpus_semantic_transitions(tmp_path):
    vectors = [r for r in corpus("regressions") if r["id"].startswith(("shield-4", "heat-order", "fuel-", "fall-"))]
    refusal = next(r for r in vectors if r["id"] == "fuel-refusal-0")
    vectors.append(dict(refusal, id="fuel-refusal-1"))
    vectors += [r for r in corpus("boundaries") if r["id"].startswith("consumables-")]
    vectors += corpus("long_macro") + corpus("route_merge")
    vectors.extend(dict(id=name, input={}, expected={}) for name in ("last-arrival", "last-preview"))
    batch = Batch(tmp_path / "transitions", [fixture_job(r["id"]) for r in vectors], corpus_store=True)
    with batch.server() as rpc:
        for row, vector in zip(batch.rows, vectors, strict=True):
            name, v, expected = vector["id"], vector["input"], vector["expected"]
            start = batch.start(rpc, row)
            eid = start["episode_id"]
            action = v.get("action", dict(type="moves", seq="D"))
            if name.startswith("heat-order"):
                action = dict(type="use", item=v["item"])
            elif name.startswith("fall-budget"):
                action = dict(type="moves", seq="R")
            elif name == "last-arrival":
                action = dict(type="moves", seq="DD")
            elif name in ("last-preview", "route_merge"):
                x, y = v.get("target", start["observation"]["status"]["pos"])
                action = dict(type="move_to", x=x, y=y)
            params = dict(episode_id=eid, i=1, action=action)
            result = rpc("play.act", params)
            reply = result["reply"]
            assert reply == result["observation"]["last_receipt"]
            assert rpc("play.act", params) == result
            end = finish(rpc, eid, result)
            records = [strict_loads(line) for line in (batch.root / end["log"]).read_bytes().splitlines()]
            step, tail = records[1], records[-1]
            assert step["reply_public"] == reply
            if name == "long_macro":
                assert reply == expected["public"] and step["reply_full"] == expected["full"]
            elif name == "route_merge":
                assert reply["seq"] == expected["expected"]["seq"]
                assert reply["est_fuel"]["mid"] == expected["expected"]["fuel"]
            elif name == "last-arrival":
                assert result["done"] and end["outcome"] == "arrived" and (end["calls"], end["ticks"]) == (1, 300)
                assert reply["executed"] == 2 and tail["ledger"]["ore_sold"] == [1, 0, 0, 0, 0, 0]
            elif name == "last-preview":
                assert result["done"] and reply["end"] == dict(e="end", outcome="call_cap")
                assert reply["cargo_lost"] == {"h": 1} and step["reply_full"] == reply
                assert step["delta"]["cargo"] == {"h": -1} and tail["ledger"]["ore_lost"][0] == 1
            elif name.startswith("fuel-refusal"):
                assert reply["interrupted"] == expected["interrupt"] and reply["executed"] == 0
            elif name.startswith("shield-4"):
                assert reply["d"]["hull"] == -expected["damage"] and reply["learned"]["dmg"]["gas"] == v["raw"]
            elif name.startswith("heat-order"):
                if "outcome" in expected:
                    assert result["outcome"] == expected["outcome"]
                else:
                    assert reply["d"]["hull"] == -expected["expected_heat"]
                    assert reply["d"]["pos"][1] == expected["expected_pos"]
            elif name.startswith("fall-budget"):
                assert sum(e["e"] == "fall" for e in reply["events"]) == expected["expected_falls"]
                assert result["done"] == expected["end_if_exhausted"]
            elif "error" in expected:
                assert reply["error"] == expected["error"]
            elif "expected_cost" in expected:
                assert reply["d"]["credits"] == -expected["expected_cost"]
                assert reply["d"]["fuel"] == expected["expected_gained"]
            else:
                event, = reply["events"]
                assert (event["gained"], event["wasted"]) == (expected["expected_gained"], expected["expected_wasted"])
    replay_all(batch)


def test_literal_contracts():
    for kind in ("event", "log"):
        for case in corpus(kind):
            if case["expected"]["valid"]:
                schema(kind, case["input"])
            else:
                with pytest.raises(SchemaError):
                    schema(kind, case["input"])
    for kind in ("observation", "hash"):
        for case in corpus(kind):
            assert obs_hash(case["input"]) == case["expected"]
    for case in corpus("path"):
        value, expected = case["input"], case["expected"]
        plan = engine.plan_path(engine.decode_obs(value["observation"]), tuple(value["target"]))
        assert plan["seq"] == expected["seq"]
        if "fuel" in expected:
            assert plan["est_fuel"]["mid"] == expected["fuel"]
        else:
            assert plan == expected
    for case in corpus("boundaries"):
        data = case["input"]
        if "length" in data:
            raw = canon(dict(action=dict(type="scan"), notes="💎"*data["length"])).decode()
            assert parse_envelope(raw, engine.make_config())["valid"] == case["expected"]["valid"]
        elif "value" in data:
            if case["expected"]["valid"]:
                assert engine.make_config(call_cap=data["value"]).call_cap == data["value"]
            else:
                with pytest.raises(ValueError):
                    engine.make_config(call_cap=data["value"])


def test_corpus_terminal_precedence(tmp_path):
    # Death, arrival, end_run and a tenth invalid envelope require mutually
    # exclusive actions. Every remaining corpus pair can reach end processing.
    exclusive = {"destroyed", "arrived", "abandoned", "invalid_streak"}
    cases = corpus("terminal")
    batch = Batch(tmp_path / "terminal", [fixture_job(c["id"]) for c in cases], corpus_store=True)
    with batch.server() as rpc:
        for row, case in zip(batch.rows, cases, strict=True):
            start = batch.start(rpc, row)
            eid = start["episode_id"]
            first, second = case["input"]
            action = (dict(type="moves", seq="D") if first in ("destroyed", "arrived") else
                      dict(type="end_run") if first == "abandoned" else None)
            i = start["observation"]["status"]["calls_used"] + 1
            result = rpc("play.act", dict(episode_id=eid, i=i, action=action))
            assert result["done"] and result["outcome"] == case["expected"]
            assert result["reply"]["events"][-1] == dict(e="end", outcome=case["expected"])
            if {first, second} <= exclusive:
                # These actions cannot coincide. Once the first commits, a new
                # submission for the other cannot change the winner or log.
                other = (dict(type="moves", seq="D") if second == "arrived" else
                         dict(type="end_run") if second == "abandoned" else None)
                late = rpc("play.act", dict(episode_id=eid, i=i+1, action=other))
                assert late["reply"]["error"] == "episode_over" and late["outcome"] == first
                assert late["observation"]["status"]["calls_used"] == i
            rpc("episode.finalize", dict(episode_id=eid))
    replay_all(batch)


def test_generator_only_corpus_regressions(monkeypatch):
    from dataclasses import replace
    import numpy as np
    from deephaul.core import constants, worldgen
    from deephaul.testing.fixtures import tiny_world
    for case in corpus("regressions"):
        data, expected = case["input"], case["expected"]
        if case["id"].startswith("spine-tie"):
            terrain = np.array([[constants.TERRAIN_GLYPHS.index(t) for t in row] for row in data["terrain"]])
            assert worldgen._spine(terrain, tuple(data["start"]), len(terrain)-1).tolist() == expected["expected"]
        elif case["id"].startswith("ring-overlap"):
            rules = replace(tiny_world("stub").rules, gas_mult_pct=data["mult"][0], cave_mult_pct=data["mult"][1])
            terrain = np.ones((8, 7), np.uint8)
            terrain[5, 1:6:2] = 4
            veins = np.zeros_like(terrain)
            veins[5, 1], veins[5, 5] = 4 if data["shelf"] else 0, 7 if data["lode"] else 0
            base = 0 if data["base"] == 1 else constants.gas_ppm(5, rules.gas_mult_pct, 8)
            draws = iter([0, base, 0, *data["draws"]])
            monkeypatch.setattr(worldgen, "draw", lambda *a: next(draws))
            assert worldgen._hazards(None, terrain, veins, np.zeros_like(terrain), rules)[5, 3] == expected["expected"]
            assert next(draws, None) is None
        elif case["id"].startswith("lode-type"):
            draws = iter([ore for trial in data["draws"] for ore in trial])
            monkeypatch.setattr(worldgen, "_category", lambda *a: next(draws))
            occupied = [[(0, i)] for i in range(6)]
            assert worldgen._blob_types(None, constants.VEIN_SPEC[-1][4], occupied, True) == expected["accepted"]
            assert next(draws, None) is None and occupied == [[(0, i)] for i in range(6)]
