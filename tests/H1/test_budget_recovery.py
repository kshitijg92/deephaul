from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from deephaul.core.canon import request_canon, strict_loads
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine, stub_probes
from deephaul.testing.fixtures import tiny_world
from deephaul.testing.stub_rpc import make_client

from deephaul.harness.budget import (InvocationJournal, StageBBudget, PreflightBudget, atomic_write,
                                    digest, instant, interrupted, projected_duration, quota_reset, utc)
from deephaul.harness.cli_adapters import AttemptResult
from deephaul.harness.prompts import TEMPLATES
from deephaul.harness.step_loop import StepLoop

DATA = Path("deephaul/testing/fixtures")
VECTORS = strict_loads((DATA / "recovery_vectors.json").read_bytes())
EID = "e-00000001"
TIME = datetime(2026, 11, 18, 10, tzinfo=UTC)
CFG = stub_engine.make_config(profile="tiny-stub")
PAIR = dict(vendor="fixture", account="acct1", job_id="probe-job", seed_ref="fixture:stub")
CURSOR = VECTORS["exchanges"]["lost_probe"][0]["result"]


class Clock:
    value = TIME

    def now(self):
        return self.value

    def wait_until(self, time):
        assert time >= self.value
        self.value = time


def result(raw, system, user, outcome="ok", **kwargs):
    r = AttemptResult(outcome, raw, "example", digest(raw.encode()), 0, 15, None, 100, None,
                      dict(outcome=outcome), delivered_system=system, delivered_user=user)
    return replace(r, **kwargs)


def journal(root):
    return InvocationJournal(root, pairs={"probe-job": (0, 0)})


def driver(root, *, rpc, invoke, clock=None, **kw):
    return StepLoop(rpc=rpc, invoke=invoke, journal=journal(root), now=(clock or Clock()).now,
                    config=CFG, template=(TEMPLATES / "step.txt").read_bytes(), rules=b"rules", actions=b"actions",
                    **(dict(**PAIR, model="example", effort="high", probes=stub_probes,
                            forecasts=stub_probes.forecasts) | kw))


def forbidden(*args, **kwargs):
    pytest.fail("unexpected new launch or RPC")


def initial():
    s = stub_engine.initial_state(tiny_world("stub"), CFG)
    return dict(episode_id=EID, observation=stub_engine.observe(s), calls=0, done=False,
                notes="", history=[], last_probe_i=None)


def test_all_funding_boundaries():
    b = StageBBudget()
    for m in range(2):
        for s in range(26):
            for probe, cap in [(False, 400), (True, 21)]:
                assert b.reserve(model=m, seed=s, calls=cap, probe=probe)
                assert not b.reserve(model=m, seed=s, probe=probe)
    assert b.reserve(calls=108) and not b.reserve() and b.total == 22000
    preflight = PreflightBudget()
    assert preflight.reserve(calls=400) and not preflight.reserve() and preflight.total == 400


@pytest.mark.parametrize("kwargs", [dict(model=True, seed=0), dict(model=1, seed=False),
    dict(model=2, seed=20), dict(model=0), dict(seed=2), dict(calls=True), dict(calls=0), dict(probe=True)])
def test_bad_budget_input(kwargs):
    with pytest.raises(ValueError):
        StageBBudget().reserve(**kwargs)


def test_preflight_shared_restart_and_concurrent_workers(tmp_path):
    def reserve(_):
        ledger = InvocationJournal(tmp_path)
        return ledger.reserve(now=TIME, purpose="setup", vendor="claude", account="a")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(reserve, range(112)))
    assert sorted(r["invocation_id"] for r in results if r) == list(range(1,109))
    ledger = InvocationJournal(tmp_path)
    for _ in range(400):
        assert ledger.reserve(now=TIME, purpose="smoke", vendor="claude", account="a")["reservation"] == "preflight"
    before = ledger.path.read_bytes()
    assert not ledger.reserve(now=TIME, purpose="canary", vendor="codex", account="b")
    assert ledger.path.read_bytes() == before
    with ledger.path.open("ab") as stream:
        stream.write(b'{"rec":')
    new = InvocationJournal(tmp_path)
    assert new.path.read_bytes() == before and new.stage_b.total == 108 and new.preflight.total == 400
    with new.path.open("ab") as stream:
        stream.write(b"broken\n")
    with pytest.raises(ValueError):
        InvocationJournal(tmp_path)


def test_forecast_current_window_and_outstanding():
    reset = TIME + timedelta(days=1)
    q = dict(seven_day=dict(used_pct=84, reset_utc=utc(reset)))
    assert quota_reset(q, {"seven_day": 0.5}, TIME, outstanding=1) is None
    assert quota_reset(q, {"seven_day": 0.5}, TIME, outstanding=2) == reset
    assert quota_reset(q, {"seven_day": 0.5}, reset, outstanding=2) is None
    assert projected_duration(2, q, {"seven_day": 0.5}, TIME) == timedelta(0)
    assert projected_duration(173, q, {"seven_day": 0.5}, TIME) == timedelta(days=8)


def inject_crash(root, crash):
    for sha, data in VECTORS["blobs"].items():
        atomic_write(root / "blobs" / sha, data.encode())
    atomic_write(root / "invocations.jsonl", b"".join(request_canon(r)+b"\n" for r in crash["journal"]))
    p = root / "pending" / (EID+".json")
    atomic_write(p, request_canon(crash["pending"]))
    if crash["spool"]:
        atomic_write(p.with_name("inv-1.json"), request_canon(crash["spool"]))


@pytest.mark.parametrize("crash", VECTORS["crashes"], ids=lambda r:r["at"])
def test_c0_crash_boundaries(tmp_path, crash):
    root = tmp_path / "kt1"
    inject_crash(root, crash)
    clock = Clock()
    if crash["at"] == "reserve":
        clock.value += timedelta(hours=3)
        rows = [VECTORS["exchanges"]["lost_probe"][0]]
        def rpc(method, params):
            if method == "harness.abort":
                assert params["attempts"] == [crash["expected_finish"]["attempt"]]
                return {"ok": True}
            return make_client(rows)(method, params)
    elif crash["at"] == "act_ack":
        act = VECTORS["exchanges"]["lost_act"][0]
        obs = act["result"]["observation"]
        cursor = dict(CURSOR, calls=21, done=True, observation=obs,
                      history=CURSOR["history"][1:]+[act["result"]["reply"]])
        rpc = make_client([dict(VECTORS["exchanges"]["lost_probe"][0], result=cursor), act,
                           dict(VECTORS["exchanges"]["lost_probe"][0], result=cursor),
                           VECTORS["exchanges"]["terminal"][-1]])
    else:
        exchanges = VECTORS["exchanges"]["lost_probe"]
        rows = [exchanges[2] if crash["at"] == "probe_ack" else exchanges[0]]
        if crash["at"] != "probe_ack":
            rows.append(dict(method="harness.probe_truth", params=dict(episode_id=EID, seq=crash["link"]["record"]["seq"]),
                             result=crash["link"]["record"]["truth"]))
        rpc = make_client([*rows, exchanges[1]])
    loop = driver(root, rpc=rpc, invoke=forbidden, clock=clock)
    result = loop.advance(EID)
    assert result["status"] == {"attempt_final": "harness_error", "step": "step", "probe": "probe"}[crash["linked_to"]]
    if crash["at"] == "act_ack":
        assert loop.advance(EID)["status"] == "final"
    assert not list((root / "pending").glob("*.json"))
    assert list(loop.journal.finishes.values()) == [crash["expected_finish"]]
    assert len(loop.journal.grants) == 1


def test_actual_lost_probe_ack_and_partial_answer(tmp_path):
    root = tmp_path / "kt1"
    seen, sent = [], []
    def forecasts(obs, payload):
        seen.append("forecasts")
        return stub_probes.forecasts(obs, payload)
    def rpc(method, params):
        if method == "episode.resume":
            return dict(CURSOR, last_probe_i=20 if sent else None)
        if method == "harness.probe_truth":
            pending = strict_loads((root / "pending" / (EID+".json")).read_bytes())
            assert pending["forecasts"] and pending["accepted"]
            seen.append("truth")
            return VECTORS["probe_cases"][0]["truth"]
        assert method == "harness.log_probe"
        sent.append(request_canon(params))
        if len(sent) == 1:
            raise ConnectionError("lost acknowledgement")
        return dict(ok=True)
    def invoke(system, user):
        assert journal(root).grants[1]["purpose"] == "probe"
        seen.append("invoke")
        return result(VECTORS["probe_cases"][0]["raw"], system, user)
    with pytest.raises(ConnectionError):
        driver(root, rpc=rpc, invoke=invoke, forecasts=forecasts).advance(EID)
    loop = driver(root, rpc=rpc, invoke=forbidden, forecasts=forbidden)
    record = loop.advance(EID)
    assert seen == ["forecasts", "invoke", "truth"]
    assert record["status"] == "probe" and sent[0] == sent[1]
    assert strict_loads(sent[0])["record"]["answers"] == VECTORS["probe_cases"][0]["answers"]
    assert len(loop.journal.grants) == len(loop.journal.finishes) == 1


def test_retries_quota_and_counted_invalid(tmp_path):
    root = tmp_path / "kt1"
    clock = Clock()
    delivered, acts = [], []
    outcomes = iter(["quota", "crash", "ok"])
    cursor = initial()
    def invoke(system, user):
        delivered.append((system,user))
        n = len(delivered)
        assert n in journal(root).grants and n not in journal(root).finishes
        return result("not JSON", system, user, next(outcomes))
    def rpc(method, params):
        if method == "episode.resume":
            return cursor
        assert method == "harness.act"
        acts.append(params)
        s = stub_engine.initial_state(tiny_world("stub"), CFG)
        after, reply = stub_engine.step(s, None)
        return dict(observation=dict(stub_engine.observe(after), last_receipt=reply), reply=reply, done=False, outcome="running")
    def advance():
        return driver(root, rpc=rpc, invoke=invoke, clock=clock).advance(EID)
    paused = advance()
    assert paused == dict(status="paused", until=utc(TIME+timedelta(hours=1)))
    assert advance() == paused and len(delivered) == 1
    clock.wait_until(instant(paused["until"]))
    retry = advance()
    assert retry == dict(status="retry", until=utc(clock.value+timedelta(seconds=1)))
    clock.wait_until(instant(retry["until"]))
    assert advance()["status"] == "step" and delivered == [delivered[0]] * 3
    p = acts[0]["provenance"]
    assert acts[0]["i"] == 1 and acts[0]["action"] is None and not p["valid"] and p["retries"] == 1
    assert [a["reservation"] for a in p["attempts"]] == ["action", "shared", "shared"]
    for a in p["attempts"]:
        assert a == journal(root).finishes[a["invocation_id"]]["attempt"]


def test_twelve_nonquota_attempts_and_calendar(tmp_path):
    clock, seen = Clock(), []
    root = tmp_path / "kt1"
    def rpc(method, params):
        if method == "episode.resume":
            return initial()
        assert method == "harness.abort"
        seen.extend(params["attempts"])
        return dict(ok=True)
    def invoke(system, user):
        return result("x", system, user, "tool_attempt")
    loop = driver(root, rpc=rpc, invoke=invoke, clock=clock)
    waits = []
    while True:
        status = loop.advance(EID)
        if status["status"] == "harness_error":
            break
        wake = instant(status["until"])
        waits.append((wake-clock.value).total_seconds())
        clock.wait_until(wake)
    assert waits == [1,2,4,8,16,32,64,128,256,512,600] and len(seen) == 12
    ledger = journal(root)
    assert ledger.reserve(now=TIME+timedelta(days=84), vendor="fixture", account="acct1", purpose="setup") is None


@pytest.mark.parametrize("probe", [False, True])
def test_denied_first_grant(tmp_path, probe):
    root = tmp_path / "kt1"
    seen = []
    cursor = CURSOR if probe else initial()
    def rpc(method, params):
        if method == "episode.resume":
            return cursor
        if method == "harness.probe_truth":
            return VECTORS["probe_cases"][0]["truth"]
        seen.append((method,params))
        return dict(ok=True)
    loop = driver(root, rpc=rpc, invoke=forbidden)
    # Fill the pair's class using distinct prior logical requests, before this pending index.
    for i in range(21 if probe else 400):
        row = loop.journal.reserve(now=TIME, **PAIR, purpose="probe" if probe else "step",
                                   i=i+1000, user_sha="1"*64, system_sha="2"*64)
        loop.journal.finish(interrupted(row))
    before = loop.journal.path.read_bytes()
    assert loop.advance(EID)["status"] == ("probe" if probe else "harness_error")
    assert before == loop.journal.path.read_bytes()
    method, params = seen[0]
    if probe:
        assert method == "harness.log_probe"
        assert params["record"]["attempts"] == [] and params["record"]["answers"] is None
        assert request_canon(params["record"]["scores"]) == request_canon(VECTORS["denied"]["probe"]["record"]["scores"])
        assert params["record"]["raw"] is None
    else:
        assert params == VECTORS["denied"]["action"]["abort"]


def test_standalone_interrupted_and_finished_controls(tmp_path):
    root = tmp_path / "kt1"
    ledger = journal(root)
    kwargs = dict(now=Clock().now, purpose="quota_calibration", vendor="codex", account="a",
                  system=b"", user=None)
    class SimulatedPowerLoss(BaseException):
        pass
    def die(s,u):
        raise SimulatedPowerLoss()
    with pytest.raises(SimulatedPowerLoss):
        ledger.control(**kwargs, invoke=die)
    recovered = journal(root)
    recovered.recover_controls()
    assert recovered.finishes[1]["attempt"]["outcome"] == "interrupted"
    assert recovered.finishes[1]["system_bytes"] is None
    recovered.control(**kwargs, invoke=lambda s,u:result("ok",s,u))
    finish = recovered.finishes[2]
    assert finish["delivered_system_sha"] == digest(b"") and finish["system_bytes"] == 0
    assert finish["user_bytes"] is None and finish["attempt"]["user_sha"] is None
    assert recovered.preflight.total == 2 and recovered.stage_b.total == 0


def test_non_object_probe_then_counted_action(tmp_path):
    root = tmp_path/"kt1"
    clock = Clock()
    recorded = []
    def rpc(method, params):
        if method == "episode.resume":
            return dict(CURSOR, last_probe_i=20 if recorded else None)
        if method == "harness.probe_truth":
            return VECTORS["probe_cases"][1]["truth"]
        if method == "harness.log_probe":
            recorded.append(params["record"])
            return dict(ok=True)
        assert method == "harness.act" and params["i"] == 21
        return VECTORS["exchanges"]["lost_act"][0]["result"]
    def invoke(system, user):
        raw = "[]" if not recorded else '{"action":{"type":"end_run"}}'
        if recorded:
            assert b"\n\nPROBE\n" not in user and b"expert_forecast" not in user
        return result(raw,system,user)
    loop = driver(root, rpc=rpc, invoke=invoke, clock=clock)
    assert loop.advance(EID)["status"] == "probe" and recorded[0]["answers"] is None
    assert loop.advance(EID)["status"] == "step"
    assert [r["reservation"] for r in loop.journal.grants.values()] == ["probe","action"]


def test_deadline_after_quota_reset_counts_downtime(tmp_path):
    root = tmp_path/"kt1"
    clock = Clock()
    def rpc(method, params):
        if method == "episode.resume":
            return initial()
        assert method == "harness.abort" and len(params["attempts"]) == 1
        return dict(ok=True)
    loop = driver(root, rpc=rpc, invoke=lambda s,u: result("",s,u,"quota"), clock=clock)
    assert loop.advance(EID)["status"] == "paused"
    clock.value += timedelta(hours=3)
    assert driver(root, rpc=rpc, invoke=forbidden, clock=clock).advance(EID)["status"] == "harness_error"


def test_projected_pause_persists_without_reset_timestamp(tmp_path):
    root, clock = tmp_path/"kt1", Clock()
    def control(s,u):
        return result("ok", s, u, quota=dict(seven_day=dict(used_pct=85, reset_utc=None),five_hour=None))
    kwargs = dict(now=clock.now, purpose="canary", vendor="claude",account="a", system=b"s",user=b"u",
                  costs=dict(seven_day=1))
    journal(root).control(**kwargs, invoke=control)
    from deephaul.harness.budget import QuotaPause
    with pytest.raises(QuotaPause) as pause:
        journal(root).control(**kwargs, invoke=forbidden)
    assert pause.value.until == TIME+timedelta(hours=1)
    clock.wait_until(pause.value.until)
    journal(root).control(**kwargs, invoke=control)
    assert journal(root).preflight.total == 2


def test_heldout_authority_and_exposure_precede_delivery(tmp_path):
    root = tmp_path / "kt1"
    calls = []
    def authorize(*args):
        calls.append(("authorize", args[-1]))
    def expose(ref):
        assert journal(root).path.exists() and ref == "heldout:H000"
        calls.append("expose")
    def invoke(s,u):
        assert calls == [("authorize", 1), "expose"]
        calls.append("invoke")
        return result('{"action":{"type":"end_run"}}',s,u)
    def rpc(method, params):
        if method == "episode.resume":
            return initial()
        assert method == "harness.act"
        return VECTORS["exchanges"]["lost_act"][0]["result"]
    loop = driver(root, rpc=rpc, invoke=invoke, authorize=authorize, expose=expose, seed_ref="heldout:H000")
    assert loop.advance(EID)["status"] == "step" and calls[-1] == "invoke"


def test_injected_accepted_provenance_uses_c0_parser(tmp_path):
    exact = VECTORS["crashes"][-1]["link"]["provenance"]
    def invoke(system,user):
        return dict(exact, system_sha=digest(system), user_sha=digest(user), prompt_bytes=len(system)+len(user))
    def rpc(method, params):
        if method == "episode.resume":
            return initial()
        assert params["provenance"]["valid"] and params["action"] == {"type":"end_run"}
        assert params["provenance"]["notes_sha"] == digest(b"keep the route")
        return VECTORS["exchanges"]["lost_act"][0]["result"]
    loop = driver(tmp_path/"kt1", rpc=rpc, invoke=invoke)
    assert loop.advance(EID)["status"] == "step"


def test_concurrent_completion_cannot_end_another_calls_quota_suspension(tmp_path):
    from deephaul.harness.budget import QuotaPause
    ledger = journal(tmp_path/"kt1")
    args = dict(purpose="setup", vendor="fixture", account="acct1")
    first, second = [ledger.reserve(now=TIME, **args) for _ in range(2)]
    for grant, outcome in ((second, "quota"), (first, "ok")):
        r = result("recording", None, None, outcome, quota=dict(
            five_hour=dict(used_pct=50,reset_utc=utc(TIME+timedelta(hours=1))),seven_day=None))
        ledger.finish(ledger.completion(grant,r,TIME,TIME))
    with pytest.raises(QuotaPause) as pause:
        journal(ledger.root).reserve(now=TIME, **args)
    assert pause.value.until == TIME+timedelta(hours=1)
