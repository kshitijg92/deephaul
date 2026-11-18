"""Record the §4.8 exchanges and §4.9 log through the real S1 writer."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon
from deephaul.core.rng import seed_commitment
from deephaul.core.types import SyntheticProvenance
from deephaul.server.rpc import Dispatch, dispatch_bytes
from deephaul.server.seeds import SeedStore

# SHIM(H2): the trusted probe/forecast providers have not landed in this checkout.
from deephaul.testing import stub_probes as probes

# Freeze offline recording metadata independently of the regenerating checkout's HEAD.
ENGINE_GIT = "44f9b33550213f1eb9a972a72d1c2bb51802265a"
STARTED_UTC = "2026-11-18T09:19:06Z"
RUN_ID = "examples"
SCAN = {"type": "scan"}
# Cross the first controller probe boundary on the scan, five rows below the Wellhead.
APPROACH = ("LR" * 32, "RL" * 32, "LR" * 4, "DDDDD")


def job(job_id, agent, grant):
    return dict(job_id=job_id, phase=0, agent=agent,
                agent_tag="sha256:" + sha256(canon(agent)).hexdigest(), seed_ref="dev:000",
                seed_commitment=seed_commitment(0), config=asdict(engine.make_config()),
                purpose="diagnostic" if grant["kind"] == "diagnostic" else "policy",
                rollout=None, grant=grant, launcher_key=None, canary_run_id=None, replay_of=None)


def record(directory):
    controller = dict(kind="controller", name="fixture", author=dict(vendor="offline", model="fixture"),
                      policy_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    fixture_sha = sha256(b"offline singleton fixture").hexdigest()
    diagnostic = dict(kind="diagnostic", base="frp", oracle="singleton", config_sha256=fixture_sha)
    primary = job("controller", controller, dict(kind="ordinary"))
    auxiliary = job("diagnostic", diagnostic, dict(kind="diagnostic", projection="singleton", bundle_sha=fixture_sha))
    registry = dict(schema="deephaul.job_registry/0.2", run_id=RUN_ID, phase=0,
                    parent_sha=None, prereg_sha=None, rows=[primary, auxiliary])
    server = Dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=directory,
                      registry=registry, role="harness", engine_git=ENGINE_GIT, started_utc=STARTED_UTC)
    samples = {}
    transcript = []
    errors = {}
    ident = 0

    def call(method, **params):
        nonlocal ident
        ident += 1
        req = dict(jsonrpc="2.0", id=ident, method=method, params=params)
        response = dispatch_bytes(server, canon(req))
        if "error" in response:
            raise ValueError((method, response))
        transcript.append(dict(request=req, response_sha=sha256(request_canon(response)).hexdigest()))
        bad = dict(req, params=dict(params, extra=True))
        error = server(bad)["error"]
        assert error["code"] == -32602
        samples[method] = (req, response, bad, error)
        errors[error["code"]] = dict(jsonrpc="2.0", id=ident, error=error)
        return response["result"]

    def start(row):
        return call("episode.start", run_id=RUN_ID, **{k: row[k] for k in ("job_id","config","seed_ref","agent")})

    def error(frame, expected):
        assert frame["error"]["code"] == expected
        errors[expected] = frame

    try:
        call("session.hello")
        other = start(auxiliary)["episode_id"]
        call("harness.reveal_truth", episode_id=other, what=["rules", "hazards", "map"])
        call("harness.abort", episode_id=other, reason="harness_error", detail="offline control", attempts=[])
        error(server(dict(jsonrpc="2.0", id=0, method="episode.finalize", params=dict(episode_id=other))), -32004)
        eid = start(primary)["episode_id"]
        def act(i, action):
            return call("play.act", episode_id=eid, i=i, action=action)
        for i, seq in enumerate(APPROACH, 1):
            before = act(i, dict(type="moves", seq=seq))["observation"]
        i += 1
        obs = act(i, SCAN)["observation"]
        act_row = samples["play.act"]
        assert probes.due(before["status"]["tick"], obs["status"]["tick"], i, True, "controller")
        payload = probes.build_payload(probes.choose_seq(obs))
        prior, expert = probes.forecasts(obs, payload)
        answer = dict(fuel_to_surface=10, p_hazard=0.5, hold_value=0)
        truth = call("harness.probe_truth", episode_id=eid, seq=payload["seq"])
        call("harness.log_probe", episode_id=eid, record=dict(i=i, tick=obs["status"]["tick"],
             seq=payload["seq"], payload=payload, user_sha=None, raw=canon(answer).decode(), answers=answer,
             prior_forecast=prior, expert_forecast=expert, truth=truth, scores=probes.score(answer, truth),
             tokens=None, attempts=[]))
        call("harness.state_hash", episode_id=eid)
        call("episode.resume", run_id=RUN_ID, episode_id=eid)
        error(server(dict(jsonrpc="2.0", id=0, method="episode.finalize", params=dict(episode_id=eid))), -32003)
        # Supply the actual non-LLM provenance format produced for the preceding play.act.
        steps = [r for r in read_log(directory, eid) if r["rec"] == "step"]
        preview_action = dict(type="move_to", x=18, y=7)
        provenance = {key: steps[-1][key] for key in SyntheticProvenance.__annotations__}
        provenance["raw"] = canon({"action": preview_action}).decode()
        preview = call("harness.act", episode_id=eid, i=i+1, action=preview_action, provenance=provenance)["reply"]
        assert preview["kind"] == "preview"
        act(i+2, dict(type="move_to", confirm=True, plan_id=preview["plan_id"]))
        act(i+3, dict(type="end_run"))
        final = call("episode.finalize", episode_id=eid)
        samples["play.act"] = act_row
        error(dispatch_bytes(server, b"{"), -32700)
        error(server({}), -32600)
        error(server(dict(jsonrpc="2.0", id=0, method="unknown", params={})), -32601)
        error(server(dict(jsonrpc="2.0", id=0, method="harness.reveal_truth",
                          params=dict(episode_id=eid, what=["rules"]))), -32001)
        error(server(dict(jsonrpc="2.0", id=0, method="harness.state_hash",
                          params=dict(episode_id="e-00000000"))), -32002)
        return dict(rpc=samples, errors=errors, log=(directory / final["log"]).read_bytes(),
                    abort_log=(directory / (other+".jsonl")).read_bytes(), registry=registry,
                    transcript=transcript, obs=obs, preview=preview,
                    probe=dict(payload=payload, truth=truth, answer=answer))
    finally:
        server.close()


def read_log(directory, eid):
    return [json.loads(line) for line in (directory / (eid+".jsonl")).read_bytes().splitlines()]


def dispatch_controls(directory, registry, start_request):
    """Exercise error precedence and a counted invalid public action on a fresh run."""
    def server(role):
        return Dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=directory,
                        registry=registry, role=role, engine_git=ENGINE_GIT, started_utc=STARTED_UTC)
    dev, public = server("dev"), server("public")
    try:
        eid = dev(start_request)["result"]["episode_id"]
        public.bind_public(RUN_ID, eid)
        cases = [dict(name="malformed-json", raw="{", code=dispatch_bytes(public, b"{")["error"]["code"])]
        for name, role, method, params in (
            ("unknown-method", "public", "unknown", {}),
            ("forbidden-before-bad-params", "public", "harness.abort", {}),
            ("held-out-ref-in-dev", "dev", "episode.start", dict(start_request["params"], seed_ref="heldout:H000")),
            ("invalid-game-action-counts", "public", "play.act", dict(episode_id=eid, i=1, action={"type":"nonsense"})),
        ):
            req = dict(jsonrpc="2.0", id=57, method=method, params=params)
            response = (public if role == "public" else dev)(req)
            case = dict(name=name, role=role, request=req)
            if "error" in response:
                case["code"] = response["error"]["code"]
            else:
                case["receipt_error"] = response["result"]["reply"]["error"]
                assert response["result"]["observation"]["status"]["calls_used"] == 1
            cases.append(case)
        return cases
    finally:
        public.close()
        dev.close()


def recording():
    with TemporaryDirectory() as tmp:
        run = record(Path(tmp))
        run["dispatch"] = dispatch_controls(Path(tmp) / "controls", run["registry"],
                                            run["rpc"]["episode.start"][0])
        return run
