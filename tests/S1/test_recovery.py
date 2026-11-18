from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import multiprocessing
import os

import pytest

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.schemas.validate import validate
from deephaul.server import logwriter, rpc
from deephaul.server.seeds import SeedStore
from deephaul.testing.fixtures import corpus
from tests.S1.conftest import DATA, Run, params, request, sha, vector


def test_exact_request_identity_and_bad_outputs(run, monkeypatch):
    monkeypatch.setattr(rpc, "_episode_id", lambda *_: "e-00000001")
    run.start()
    v = vector("recovery_vectors")["overflow"]
    def submit(key):
        return run.dispatch(request("play.act", strict_loads(v[key])))
    assert submit("request")["result"] == v["result"]
    run.dispatch = run.server()
    assert submit("retry")["result"] == v["result"]
    assert submit("conflict")["error"] == v["error"]
    rec = run.rows()[1]
    assert rec["raw"] == v["raw"] and rec["request_sha"] == v["sha"]
    assert rec["parsed"] is None and not rec["valid"]
    for i, action in enumerate([[], False, True, "bad", 3, {}, None, {"foo": 4}], 2):
        assert run.call("play.act", i=i, action=action)["result"]["reply"]["error"] == "bad_action"
    assert run.call("play.act", i=10, action=False)["result"]["outcome"] == "invalid_streak"


def test_terminal_retry_after_partial_write_and_restart(run):
    start = run.start()
    assert run.call("episode.finalize")["error"]["code"] == -32003
    assert run.call("play.act", i=2, action=None)["error"]["code"] == -32602
    play = dict(i=1, action={"type": "end_run"})
    result = run.call("play.act", **play)["result"]
    assert result["done"] and result["outcome"] == "abandoned"
    durable = run.log.read_bytes()
    with run.log.open("ab") as file:
        file.write(b'{"rec":"step","i":2')
    run.dispatch = run.server()
    assert run.cursor()["result"]["history"] == [result["reply"]]
    assert run.start() == start
    assert run.call("play.act", **play)["result"] == result
    assert run.call("play.act", **dict(play, action=None))["error"]["code"] == -32602
    over = run.call("play.act", **dict(play, i=2))["result"]
    assert over["reply"]["error"] == "episode_over" and over["observation"] == result["observation"]
    assert run.log.read_bytes() == durable
    final = run.call("episode.finalize")["result"]
    run.dispatch = run.server()
    assert run.call("episode.finalize")["result"] == final
    assert run.call("play.act", **play)["result"] == result
    assert final["final_hash"] == run.rows()[-1]["hash"]
    assert [r["rec"] for r in run.rows()] == ["header", "step", "final"]


def test_resumed_llm_notes_history_and_probe_at_20(tmp_path):
    v = vector("recovery_vectors")
    reference = vector("reference_vectors")
    agent = reference["files"][reference["b_head"]["path"]]["rows"][0]["agent"]
    run = Run(tmp_path, agent=agent)
    run.start()
    template = v["exchanges"]["lost_act"][0]["params"]["provenance"]
    replies = []
    for i in range(1, 21):
        action = {"type": "move_to", "x": 2, "y": 0}
        envelope = {"action": action}
        if i == 1:
            envelope["notes"] = "keep the route"
        raw = canon(envelope).decode()
        attempt = dict(template["attempts"][0], invocation_id=i, stdout_sha=sha(raw.encode()))
        prov = dict(template, raw=raw, stdout_sha=attempt["stdout_sha"], attempts=[attempt])
        result = run.call("harness.act", i=i, action=action, provenance=prov)["result"]
        replies.append(result["reply"])
    assert replies == v["history"]
    assert run.cursor()["result"]["last_probe_i"] is None
    record = v["exchanges"]["lost_probe"][1]["params"]["record"]
    assert run.call("harness.probe_truth", seq=record["seq"])["result"] == record["truth"]
    record["attempts"][0]["invocation_id"] = 21
    record["answers"]["hold_value"] = Decimal("1234567890123456789.000000000000000001")
    record["raw"] = request_canon(record["answers"]).decode()
    assert run.call("harness.log_probe", record=record)["result"] == {"ok": True}
    run.dispatch = run.server()
    cursor = run.cursor()["result"]
    assert (cursor["calls"], cursor["last_probe_i"], cursor["notes"]) == (20, 20, "keep the route")
    assert cursor["history"] == replies[-12:]
    assert cursor["observation"]["last_receipt"] == replies[-1]
    assert run.call("harness.log_probe", record=record)["result"] == {"ok": True}
    assert run.call("harness.log_probe", record=dict(record, raw="[]"))["error"]["code"] == -32602
    assert run.call("harness.log_probe", record=dict(record, i=19))["error"]["code"] == -32602
    row = strict_loads(run.log.read_bytes().splitlines()[-1])
    assert row["answers"] == strict_loads(record["raw"])
    digest = row.pop("hash")
    assert digest == sha(request_canon(row))
    assert row["prior_forecast"] == strict_loads(request_canon(record["prior_forecast"]))
    delivery = v["exchanges"]["lost_act"][0]["params"]
    prov = dict(delivery["provenance"], attempts=[dict(template["attempts"][0], invocation_id=22)])
    p = dict(i=21, action=delivery["action"], provenance=prov)
    assert run.call("harness.act", **dict(p, action=None))["error"]["code"] == -32602
    assert run.call("harness.act", **dict(p, provenance=dict(prov, notes_sha="0"*64)))["error"]["code"] == -32602
    done = run.call("harness.act", **p)["result"]
    run.dispatch = run.server()
    assert done["done"] and run.call("harness.act", **p)["result"] == done
    assert run.call("harness.log_probe", record=record)["result"] == {"ok": True}
    assert run.cursor()["result"]["last_probe_i"] == 20
    assert sum(r["rec"] == "probe" for r in run.rows()) == 1
    assert [a["invocation_id"] for r in run.rows() for a in r.get("attempts", [])] == list(range(1, 23))


def test_irreversible_abort_and_cached_keys(run):
    start = run.start()
    p = dict(i=1, action={"type": "moves", "seq": "D"})
    step = run.call("play.act", **p)
    v = vector("recovery_vectors")
    missing = dict(v["denied"]["probe"]["record"], i=1, tick=step["result"]["observation"]["status"]["tick"])
    assert run.call("harness.log_probe", record=missing)["result"] == {"ok": True}
    abort = dict(v["crashes"][0]["link"], episode_id=run.eid)
    assert run.send("harness.abort", **abort)["result"] == {"ok": True}
    durable = run.log.read_bytes()
    run.dispatch = run.server()
    assert run.start() == start
    assert run.send("harness.abort", **abort)["result"] == {"ok": True}
    assert run.send("harness.abort", **dict(abort, detail="other"))["error"]["code"] == -32602
    assert run.call("play.act", **p) == step
    assert run.call("harness.log_probe", record=missing)["result"] == {"ok": True}
    assert run.call("play.act", **dict(p, action=None))["error"]["code"] == -32602
    assert run.call("harness.log_probe", record=dict(missing, seq=""))["error"]["code"] == -32602
    for response in (run.cursor(), run.call("episode.finalize"), run.call("play.act", i=2, action=None),
                     run.call("harness.log_probe", record=dict(missing, i=2))):
        assert response["error"] == {"code": -32004, "message": "episode aborted"}
    assert run.log.read_bytes() == durable
    assert run.rows()[-1]["attempts"] == [v["crashes"][0]["expected_finish"]["attempt"]]
    for rec in run.rows():
        validate("log", rec)


@pytest.mark.parametrize("mutation", ["json", "chain", "step", "obs", "final", "index", "request", "after-tail"])
def test_corrupt_complete_records_fail_closed(run, mutation):
    run.start()
    run.call("play.act", i=1, action={"type": "end_run"})
    run.call("episode.finalize")
    rows = run.rows()
    if mutation == "json":
        data = run.log.read_bytes() + b'{bad}\n'
    elif mutation == "chain":
        data = run.log.read_bytes().replace(b'"tick_before":0', b'"tick_before":1')
    else:
        if mutation == "step":
            rows[1]["state_hash"] = "sha256:" + "a"*64
        elif mutation == "obs":
            rows[1]["observation"]["status"]["credits"] += 1
        elif mutation == "index":
            rows[1]["i"] += 1
        elif mutation == "request":
            rows[1]["request_sha"] = "a"*64
        elif mutation == "final":
            rows[-1]["calls"] += 1
        else:
            rows.append(rows[-1].copy())
        prev = "0"*64
        for row in rows:
            row.pop("hash")
            row["prev"] = prev
            prev = row["hash"] = sha(canon(row))
        data = b"".join(canon(r) + b"\n" for r in rows)
    run.log.write_bytes(data)
    run.dispatch = run.server()
    with pytest.raises(logwriter.CorruptLog):
        run.cursor()
    assert run.log.read_bytes() == data and len(list(run.path.glob("*.jsonl"))) == 1


def test_crash_immediately_after_fsync_before_ack(run, monkeypatch):
    original = logwriter.append
    def crash(*args):
        original(*args)
        os._exit(75)
    def child():
        monkeypatch.setattr(logwriter, "append", crash)
        run.call("play.act", i=1, action={"type": "end_run"})
    run.start()
    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(10)
    assert process.exitcode == 75
    done = run.call("play.act", i=1, action={"type": "end_run"})["result"]
    assert done["done"] and run.cursor()["result"]["calls"] == 1
    assert [r["rec"] for r in run.rows()] == ["header", "step"]


def test_concurrent_starts_and_acts(tmp_path):
    run = Run(tmp_path)
    servers = [run.server() for _ in range(4)]
    def all_send(method, p):
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda d: d(request(method, p)), servers))
    starts = all_send("episode.start", params(run.head, run.row))
    assert starts.count(starts[0]) == 4
    eid = starts[0]["result"]["episode_id"]
    acts = all_send("play.act", dict(episode_id=eid, i=1, action={"type":"end_run"}))
    assert acts.count(acts[0]) == 4 and acts[0]["result"]["done"]
    finals = all_send("episode.finalize", {"episode_id": eid})
    assert finals.count(finals[0]) == 4
    assert len((tmp_path / (eid + ".jsonl")).read_bytes().splitlines()) == 3


@pytest.mark.parametrize("case", corpus("log"), ids=lambda c: c["id"])
def test_log_corpus(case):
    from deephaul.core.types import SchemaError
    entry = case["input"]
    if case["expected"]["valid"]:
        validate("log", entry)
    else:
        with pytest.raises(SchemaError):
            validate("log", entry)


def test_crash_between_header_link_and_unlink(run, monkeypatch):
    from copy import deepcopy
    first = params(run.head, run.row)
    second = dict(deepcopy(run.row), job_id="test-job-2", purpose="preflight")
    run.head["rows"].append(second)
    run.dispatch = run.server()
    link = os.link
    def crash(*args):
        link(*args)
        os._exit(76)
    def child():
        monkeypatch.setattr(os, "link", crash)
        run.send("episode.start", **first)
    worker = multiprocessing.get_context("fork").Process(target=child)
    worker.start()
    worker.join(10)
    assert worker.exitcode == 76
    original, = run.path.glob("*.jsonl")
    data = original.read_bytes()
    assert run.send("episode.start", **params(run.head, second))["result"]["episode_id"] != original.stem
    assert original.read_bytes() == data
    assert run.start()["episode_id"] == original.stem
    assert len(list(run.path.glob("*.jsonl"))) == 2


def test_opaque_id_collision_keeps_both_jobs(run, monkeypatch):
    monkeypatch.setattr(rpc, "_episode_id", lambda run, job, n: f"e-{n:08x}")
    second = dict(run.row, job_id="test-job-2", purpose="preflight")
    run.head["rows"].append(second)
    run.dispatch = run.server()
    first = run.start()
    other = run.send("episode.start", **params(run.head, second))["result"]
    assert (first["episode_id"], other["episode_id"]) == ("e-00000000", "e-00000001")
    run.dispatch = run.server()
    assert run.start() == first
    assert run.send("episode.start", **params(run.head, second))["result"] == other


def test_exact_quota_and_attempt_link_on_resume(tmp_path):
    vectors = vector("recovery_vectors")
    reference = vector("reference_vectors")
    agent = reference["files"][reference["b_head"]["path"]]["rows"][0]["agent"]
    run = Run(tmp_path, agent=agent)
    run.start()
    original = vectors["crashes"][-1]
    accepted = original["link"]
    quota = {"five_hour": {"used_pct": Decimal("0.20000000000000001"), "reset_utc":None},
             "seven_day":None}
    prov = dict(accepted["provenance"], quota=quota)
    delivery = dict(i=1, action=accepted["action"], provenance=prov)
    done = run.call("harness.act", **delivery)
    run.dispatch = run.server()
    assert run.cursor()["result"]["done"]
    assert run.call("harness.act", **delivery) == done
    q2 = dict(quota, five_hour=dict(quota["five_hour"], used_pct=Decimal("0.2")))
    assert run.call("harness.act", **dict(delivery, provenance=dict(prov, quota=q2)))["error"]["code"] == -32602
    step = strict_loads(run.log.read_bytes().splitlines()[1])
    assert step["quota"] == quota
    assert step["attempts"] == [original["expected_finish"]["attempt"]]
    assert step["attempts"][0]["invocation_id"] == original["journal"][0]["invocation_id"]
    assert run.call("harness.abort", reason="aborted", detail="", attempts=step["attempts"])["error"]["code"] == -32602
    assert run.call("play.act", i=2, action=None)["result"]["reply"]["error"] == "episode_over"


def test_unbounded_integer_quantity_is_replayable(run):
    run.start()
    digits = "9" * 5000
    data = ('{"id":9,"jsonrpc":"2.0","method":"play.act","params":{"episode_id":"' + run.eid +
            '","i":1,"action":{"type":"buy","item":"refuel","qty":' + digits + '}}}').encode()
    result = rpc.dispatch_bytes(run.dispatch, data)
    assert result["result"]["observation"]["status"]["calls_used"] == 1
    # The request, parsed action and full hash chain retain the exact integral quantity.
    record = strict_loads(run.log.read_bytes().splitlines()[1])
    assert record["valid"] and record["parsed"]["qty"] == int(Decimal(digits))
    run.dispatch = run.server()
    assert run.cursor()["result"]["calls"] == 1
    assert rpc.dispatch_bytes(run.dispatch, data) == result


def test_existing_c0_log_can_be_resumed_without_reallocation(tmp_path):
    original = (DATA / "log_example.jsonl").read_bytes()
    header, *_, final = map(strict_loads, original.splitlines())
    registry = vector("rpc_protocol_examples")["registry"]
    job = next(row for row in registry["rows"] if row["job_id"] == header["job_id"])
    dispatch = rpc.make_dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                                 role="harness", registry=registry)
    episode = dict(episode_id=header["episode_id"])
    saved = tmp_path / (header["episode_id"] + ".jsonl")
    saved.write_bytes(original)
    start = dispatch(request("episode.start", params(registry, job)))["result"]
    assert start == dict(episode_id=header["episode_id"], observation=header["initial_observation"])
    cursor = dispatch(request("episode.resume", dict(episode, run_id=header["run_id"])))["result"]
    assert cursor["done"] and cursor["calls"] == final["calls"]
    assert dispatch(request("episode.finalize", episode))["result"]["final_hash"] == final["hash"]
    assert list(tmp_path.glob("*.jsonl")) == [saved]
    assert saved.read_bytes() == original
