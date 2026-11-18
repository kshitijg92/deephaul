"""Recover the H1 journal and S1 log from disk, then let V1 replay their sealed bytes."""
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from deephaul.core.canon import request_canon, strict_loads
from deephaul.harness import cli_adapters as cli
from deephaul.harness.budget import InvocationJournal, digest, read_blob
from deephaul.harness.step_loop import RpcError
from deephaul.schemas.validate import validate
from offline_episode import Episode


def test_t11_w1_01_same_gameplay_after_two_different_probe_answers(tmp_path):
    runs = []
    for vendor, marker in (("claude", "probe-first"), ("codex", "probe-second")):
        ep = Episode(tmp_path / vendor, vendor=vendor, marker=marker)
        assert ep.play()["status"] == "final"
        rows = ep.seal()
        assert ep.replay()["status"] == "valid_final"
        for r in rows:
            validate("log", r)
        probe, = (r for r in rows if r["rec"] == "probe")
        assert probe["i"] == 20 and marker in probe["raw"]
        assert probe["answers"] == dict(p_hazard=Decimal("0.20000000000000001"), hold_value=None,
                                        fuel_to_surface=None)
        steps = [r for r in rows if r["rec"] == "step"]
        assert steps[1]["valid"] is False and rows[-1]["outcome"] == "abandoned"
        assert rows[-1]["calls"] == 21 and len(ep.grants_started) == 22
        prompt = read_blob(ep.root, steps[-1]["user_sha"])
        assert prompt.startswith("NOTES\nkeep 🧊\n\nHISTORY\n".encode())
        assert marker.encode() not in prompt and b'"prior_forecast"' not in prompt
        golden = Path("deephaul/testing/fixtures/log_example.jsonl").read_bytes().splitlines()[0]
        assert rows[0]["initial_state_hash"] == strict_loads(golden)["initial_state_hash"]
        runs.append([(r["state_hash"], r["user_sha"], r["system_sha"]) for r in steps])
    assert runs[0] == runs[1]


class LostWorker(Exception):
    pass


def test_t36_t37_spent_grant_spool_finish_and_lost_delivery(tmp_path, monkeypatch):
    ep = Episode(tmp_path / "recovery")
    cuts = ["reserve", "spool", "finish", "probe_ack", "terminal_ack"]
    submitted = []
    while cuts:
        cut = cuts[0]
        with ep.server() as rpc, monkeypatch.context() as patch:
            def lose_ack(method, params):
                result = rpc(method, params)
                if method == "harness.log_probe" or method == "harness.act" and params["i"] == 21:
                    submitted.append(request_canon(params))
                    if (cut, method) in (("probe_ack", "harness.log_probe"), ("terminal_ack", "harness.act")):
                        raise LostWorker
                return result

            driver = ep.driver(lose_ack)
            opened = driver.start(ep.row)
            assert opened == getattr(ep, "eid", opened)
            ep.eid = opened
            n = {"reserve": 1, "spool": 2, "finish": 3}.get(cut)
            reserve, finish = driver.journal.reserve, driver.journal.finish

            def cut_reserve(**kwargs):
                grant = reserve(**kwargs)
                if cut == "reserve" and grant["invocation_id"] == n:
                    raise LostWorker
                return grant

            def cut_finish(row):
                if row["invocation_id"] == n and cut == "spool":
                    raise LostWorker
                finish(row)
                if row["invocation_id"] == n and cut == "finish":
                    raise LostWorker

            patch.setattr(driver.journal, "reserve", cut_reserve)
            patch.setattr(driver.journal, "finish", cut_finish)
            with pytest.raises(LostWorker):
                driver.run(ep.eid, wait_until=ep.wait)
        cuts.pop(0)

    with ep.server() as rpc:
        def finish_delivery(method, params):
            if method == "harness.act":
                submitted.append(request_canon(params))
            return rpc(method, params)
        driver = ep.driver(finish_delivery)
        assert driver.run(ep.eid, wait_until=ep.wait)["status"] == "final"
    assert submitted[0] == submitted[1] and submitted[2] == submitted[3]
    assert not list((ep.root / "pending").glob("*.json"))
    rows = ep.seal()
    journal = InvocationJournal(ep.root)
    assert list(journal.grants) == list(range(1, 24)) and len(ep.grants_started) == 22
    attempts = [a for r in rows for a in r.get("attempts", [])]
    assert [a["invocation_id"] for a in attempts] == list(journal.grants)
    assert [a["outcome"] for a in attempts] == ["interrupted"] + ["ok"] * 22
    assert attempts[0]["started_utc"] is None
    assert journal.grants[1]["user_sha"] == journal.grants[2]["user_sha"]
    assert digest(journal.path.read_bytes()) == ep.commits["manifest"]["ledger_sha"]
    assert ep.replay()["status"] == "valid_final"


def test_t37_exhausted_action_replays_as_missing(tmp_path):
    ep = Episode(tmp_path / "missing", vendor="claude", scenario="fail")
    before = ep.time
    assert ep.play() == dict(status="harness_error")
    rows = ep.seal()
    assert len(ep.grants_started) == 12 and len(set(ep.grants_started)) == 1
    assert ep.time - before == timedelta(seconds=1623)
    assert [r["rec"] for r in rows] == ["header", "attempt_final"]
    assert rows[-1]["calls"] == 0 and len(rows[-1]["attempts"]) == 12
    with ep.server() as rpc:
        with pytest.raises(RpcError) as exc:
            rpc("episode.resume", dict(episode_id=ep.eid, run_id=ep.root.name))
        assert exc.value.code == -32004
    assert ep.replay()["status"] == "valid_missing"


def test_live_launch_default_is_closed():
    with pytest.raises(ValueError, match="A7"):
        cli.live_invoker("codex", a7_released=True, launch=lambda *_: pytest.fail("vendor launch"))


@pytest.mark.parametrize("denied", [False, True], ids=["exhausted-probe", "denied-probe-and-action"])
def test_t37_probe_miss_and_next_action(tmp_path, denied):
    from deephaul.harness.budget import interrupted

    ep = Episode(tmp_path / "diagnostic-miss", scenario="fail-probe")
    journal = InvocationJournal(ep.root)
    if denied:
        # Leave exactly the 20 gameplay grants before the due diagnostic.
        for _ in range(380):
            grant = journal.reserve(now=ep.time, purpose="smoke", vendor="codex", account="offline")
            journal.finish(interrupted(grant))
    result = ep.play()
    rows = ep.seal()
    probe, = (r for r in rows if r["rec"] == "probe")
    assert probe["i"] == 20 and probe["raw"] is probe["answers"] is None
    assert probe["scores"]["malformed"] == probe["payload"]["questions"]
    report = ep.replay()
    if denied:
        assert result["status"] == "harness_error" and report["status"] == "valid_missing"
        assert rows[-1]["calls"] == 20 and rows[-1]["attempts"] == probe["attempts"] == []
        assert len(ep.grants_started) == 20 and InvocationJournal(ep.root).preflight.total == 400
    else:
        assert result["status"] == "final" and report["status"] == "valid_final"
        assert rows[-1]["calls"] == 21 and len(ep.grants_started) == 33
        assert [a["outcome"] for a in probe["attempts"]] == ["crash"] * 12
