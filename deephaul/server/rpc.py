"""Role-bound JSON-RPC dispatch. The engine and seed authority are private dependencies."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import UTC, datetime
from decimal import DecimalException
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import subprocess
from threading import RLock
from typing import Callable

import numpy as np

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.parse import parse_envelope
from deephaul.core.rng import stream
from deephaul.core.state import EngineBackend, SeedStore
from deephaul.core.types import Config, JobRegistry, ORE_GLYPHS, SchemaError, TERRAIN_GLYPHS
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.schemas.validate import validate
from . import logwriter
from .logwriter import CorruptLog
from .resume import Episode, abort_fields, action_result, final_fields, restore, runner_matches, step_fields
from .seeds import diagnostic_bundle_matches, opening, registered_jobs, validate_agent_record

_ERRORS = {-32700: "parse error", -32600: "invalid request", -32601: "unknown method",
           -32602: "bad params", -32001: "forbidden method for this role",
           -32002: "unknown episode", -32003: "episode still running", -32004: "episode aborted"}
_PUBLIC = {"session.hello", "play.act"}
_DEV = _PUBLIC | {"episode.start", "episode.finalize"}
_HARNESS = _DEV | {"episode.resume", "harness.act", "harness.state_hash", "harness.reveal_truth",
                    "harness.probe_truth", "harness.log_probe", "harness.abort"}
_ROLES = {"public": _PUBLIC, "dev": _DEV, "harness": _HARNESS}
_PROJECTIONS = {"rules": {"rules"}, "rules+hazards": {"rules", "hazards"},
                "map": {"map", "hazards"}, "singleton": {"rules", "hazards", "map"}}


class RpcError(Exception):
    def __init__(self, code):
        super().__init__(_ERRORS[code])
        self.code = code


def error_frame(code, ident=None):
    frame = dict(jsonrpc="2.0", id=ident, error=dict(code=code, message=_ERRORS[code]))
    validate("rpc_error", frame)
    return frame


def dispatch_bytes(dispatch, data):
    try:
        request = strict_loads(data)
    except (ValueError, RecursionError, DecimalException):
        return error_frame(-32700)
    return dispatch(request)


@lru_cache(maxsize=1)
def build_identity():
    revision, epoch = subprocess.check_output(
        ["git", "show", "-s", "--format=%H %ct", "HEAD"], cwd=Path(__file__).parent,
    ).decode("ascii").split()
    return revision, datetime.fromtimestamp(int(epoch), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _episode_id(run_id, job_id, collision):
    return "e-" + sha256(canon([run_id, job_id, collision])).hexdigest()[:8]


def _synthetic(raw, valid):
    fields = dict.fromkeys(("stdout_sha", "notes_sha", "system_sha", "user_sha", "prompt_bytes",
                            "effort", "exit_code", "tool_attempts", "overhead_tokens", "quota",
                            "tokens", "latency_ms", "model_reported", "runner"))
    return dict(fields, raw=raw, valid=valid, cred_rewritten=False, usage_missing=False,
                retries=0, attempts=[])


def _reveal(state, grant, what):
    if grant["kind"] != "diagnostic" or not set(what) <= _PROJECTIONS[grant["projection"]]:
        raise RpcError(-32001)
    result = {}
    world = state.world
    if "rules" in what:
        result["rules"] = dict(state_record(world.rules),
                               price=dict(zip(ORE_GLYPHS, world.rules.price)),
                               burn=dict(zip(TERRAIN_GLYPHS[2:8], world.rules.burn)))
    if "hazards" in what:
        result["hazards"] = [[int(x), int(y), ("gas", "unstable")[state.hazard[y, x] - 1]]
                             for y, x in zip(*np.nonzero(state.hazard))]
    if "map" in what:
        result["map"] = dict(terrain=["".join(TERRAIN_GLYPHS[t] for t in row) for row in world.terrain0],
                             ores=[[int(x), int(y), ORE_GLYPHS[world.ore0[y, x] - 1]]
                                   for y, x in zip(*np.nonzero(world.ore0))],
                             veins=[[int(x), int(y), int(world.vein_id0[y, x])]
                                    for y, x in zip(*np.nonzero(world.vein_id0))])
    return result


class Dispatch:
    def __init__(self, *, backend, seeds, run_dir, role, registry, run_id=None,
                 engine_git=None, started_utc=None):
        self.backend, self.seeds = backend, seeds
        self.run_dir, self.role = Path(run_dir), role
        self.methods = _ROLES[role]
        self.run_id = registry["run_id"] if registry is not None else run_id
        self.registered = registry is not None
        self.jobs = registered_jobs(registry, self.run_dir) if self.registered else {}
        self.engine_git = engine_git or build_identity()[0]
        self.started_utc = started_utc or build_identity()[1]
        self.episodes = {}
        self.lock = RLock()
        self.bound_id = self.bound_writer = None
        self._known_logs = None

    def __call__(self, request):
        ident = None
        try:
            # Dict callers and strict stdio callers get the same integer-boundary normalization.
            try:
                request = strict_loads(request_canon(request))
            except (TypeError, ValueError, RecursionError, DecimalException):
                raise RpcError(-32600) from None
            if isinstance(request, dict) and type(request.get("id")) is int:
                ident = request["id"]
            if (ident is None or set(request) != {"jsonrpc", "id", "method", "params"}
                    or request["jsonrpc"] != "2.0" or not isinstance(request["method"], str)):
                raise RpcError(-32600)
            method, params = request["method"], request["params"]
            if method not in _HARNESS:
                raise RpcError(-32601)
            if method not in self.methods:
                raise RpcError(-32001)
            if not isinstance(params, dict):
                raise RpcError(-32600)
            stem = "rpc_" + method.replace(".", "_")
            try:
                validate_agent_record(stem + "_request", request)
            except SchemaError:
                raise RpcError(-32602) from None
            with self.lock:
                result = self._route(method, params)
                frame = dict(jsonrpc="2.0", id=ident, result=result)
                validate(stem + "_result", frame)
                return deepcopy(frame)
        except RpcError as exc:
            return error_frame(exc.code, ident)

    def _job(self, params):
        if (params["run_id"] != self.run_id or not params["job_id"] or
                self.role != "harness" and params["seed_ref"].startswith("heldout:")):
            raise RpcError(-32602)
        if self.registered:
            row = self.jobs.get(params["job_id"])
            if (row is None or params.get("baseline_rollout") != row["rollout"] or
                any(request_canon(params[k]) != request_canon(row[k]) for k in ("agent", "config", "seed_ref"))):
                raise RpcError(-32602)
            return row
        # Trusted startup selects a dedicated, unscored interactive run directory.
        agent = params["agent"]
        random_script = agent["kind"] == "script" and agent["name"] == "random"
        if (self.role == "harness" or agent["kind"] in ("diagnostic", "llm_step")
                or "baseline_rollout" in params or random_script):
            raise RpcError(-32602)
        config = self.backend.make_config(**params["config"])
        fixture = self.seeds.fixture(params["seed_ref"])
        if fixture is not None and fixture.config != config:
            raise RpcError(-32602)  # A companion opening requires a registered job.
        return dict(params, seed_commitment=self.seeds.commitment(params["seed_ref"], config=config),
                    purpose="policy", phase=0, rollout=None, grant={"kind": "ordinary"})

    def _row(self, params):
        try:
            return self._job(params)
        except (KeyError, ValueError):
            raise RpcError(-32602) from None

    def _opening(self, row):
        try:
            return opening(self.backend, self.seeds, row, self.jobs)
        except (KeyError, ValueError) as exc:
            raise RpcError(-32602) from exc

    def _path(self, eid):
        return self.run_dir / (eid + ".jsonl")

    def _start(self, params):
        if self.role != "harness" and "baseline_rollout" in params:
            raise RpcError(-32602)
        row = self._row(params)
        job_id = row["job_id"]
        with logwriter.directory_lock(self.run_dir) as fd:
            if self._known_logs is None:
                # Also recognize pre-existing logs whose opaque ID was assigned by another build.
                known_logs = {}
                for path in sorted(self.run_dir.glob("e-????????.jsonl")):
                    with path.open("rb") as file:
                        header = logwriter.decode(file.readline(), logwriter.GENESIS)
                    if (header["rec"] != "header" or header["run_id"] != self.run_id
                            or header["episode_id"] != path.stem or header["job_id"] in known_logs):
                        raise CorruptLog("invalid or duplicate episode header")
                    known_logs[header["job_id"]] = path.stem
                self._known_logs = known_logs
            eid = self._known_logs.get(job_id)
            if eid is None:
                collision = 0
                while True:
                    eid = _episode_id(self.run_id, job_id, collision)
                    path = self._path(eid)
                    if not path.exists():
                        state = self._opening(row)
                        obs = enrich_observation(self.backend.observe(state), None)
                        header = dict(rec="header", schema="deephaul.log/0.2", run_id=self.run_id,
                                      episode_id=eid, job_id=job_id, config=state_record(state.config),
                                      agent=row["agent"], seed_ref=row["seed_ref"], seed_commitment=row["seed_commitment"],
                                      world_attempt=state.world.attempt, initial_state_hash=state_hash(state),
                                      initial_observation=obs, engine_git=self.engine_git, numpy=np.__version__,
                                      python=platform.python_version(), started_utc=self.started_utc)
                        record, size = logwriter.publish(path, fd, header)
                        self.episodes[eid] = Episode(record, state, obs, record["hash"], size)
                        break
                    with path.open("rb") as file:
                        header = logwriter.decode(file.readline(), logwriter.GENESIS)
                    if header["job_id"] == job_id:
                        break
                    collision += 1
                self._known_logs[job_id] = eid
        with self._locked(eid) as (_, episode):
            header = episode.header
            if any(request_canon(header[k]) != request_canon(row[k]) for k in ("agent", "config", "seed_ref")):
                raise RpcError(-32602)
            result = dict(episode_id=eid, observation=header["initial_observation"])
            if row["rollout"] is not None:
                result["baseline_rng_state"] = stream(self.seeds.resolve(row["seed_ref"]), "policy",
                                                      row["rollout"]).bit_generator.state
            return result

    def _load(self, file, eid):
        records = logwriter.records(file)
        header = next(records, None)
        if not header or header["rec"] != "header" or header["episode_id"] != eid or header["run_id"] != self.run_id:
            raise CorruptLog("missing or mismatched episode header")
        if self.role != "harness" and header["seed_ref"].startswith("heldout:"):
            raise RpcError(-32002)
        params = {k: header[k] for k in ("run_id", "job_id", "agent", "config", "seed_ref")}
        if header["agent"]["kind"] == "script" and header["agent"]["name"] == "random":
            params["baseline_rollout"] = header["agent"]["rollout"]
        row = self._row(params)
        if row["seed_commitment"] != header["seed_commitment"]:
            raise CorruptLog("header commitment differs from job")
        episode = restore(self.backend, header, self._opening(row), records)
        episode.size = file.tell()
        self.episodes[eid] = episode
        return episode

    @contextmanager
    def _locked(self, eid, replay=False):
        if self.role == "public" and self.bound_id != eid:
            raise RpcError(-32002)
        context = nullcontext(self.bound_file) if self.bound_writer else logwriter.writer(self._path(eid))
        try:
            with context as file:
                ep = self.episodes.get(eid)
                if replay or ep is None or ep.size != os.fstat(file.fileno()).st_size:
                    self.episodes.pop(eid, None)
                    ep = self._load(file, eid)
                try:
                    yield file, ep
                finally:
                    if ep.tail:
                        self.episodes.pop(eid, None)
        except FileNotFoundError:
            raise RpcError(-32002) from None

    def bind_public(self, run_id, eid):
        if self.role != "public" or self.bound_writer or run_id != self.run_id or not re.fullmatch(r"e-[0-9a-f]{8}", eid):
            raise ValueError("invalid public binding")
        context = logwriter.writer(self._path(eid))
        file = context.__enter__()
        try:
            self._load(file, eid)
        except BaseException:
            context.__exit__(None, None, None)
            raise
        self.bound_id, self.bound_writer, self.bound_file = eid, context, file

    def close(self):
        if self.bound_writer:
            self.bound_writer.__exit__(None, None, None)
            self.bound_id = self.bound_writer = None

    def _append(self, file, ep, fields, after=None, notes=None):
        try:
            ep.check_attempts(fields.get("attempts", []))
        except ValueError:
            raise RpcError(-32602) from None
        record = logwriter.append(file, fields, ep.tip)
        ep.remember(record, after, notes)
        ep.size = file.tell()

    def _act(self, method, p, file, ep):
        index, action = p["i"], p["action"]
        digest = sha256(request_canon([method, p])).hexdigest()
        if index in ep.steps:
            saved, result = ep.steps[index]
            if digest != saved:
                raise RpcError(-32602)
            return result
        if ep.tail and ep.tail["rec"] == "attempt_final":
            raise RpcError(-32004)
        if index != ep.state.calls + 1:
            raise RpcError(-32602)
        if ep.state.outcome != "running" and method == "play.act":
            _, full = self.backend.step(ep.state, None)
            return action_result(public_reply(full), ep.observation)
        llm = ep.header["agent"]["kind"] == "llm_step"
        synthetic_raw = request_canon({"action": action}).decode()
        supplied = p.get("provenance")
        raw = supplied["raw"] if supplied else synthetic_raw
        parsed = parse_envelope(raw, ep.state.config)
        provenance = supplied or _synthetic(raw, parsed["valid"])
        if parsed["valid"] != provenance["valid"] or llm != (provenance["notes_sha"] is not None):
            raise RpcError(-32602)
        if supplied and request_canon(parsed["action"]) != request_canon(action):
            raise RpcError(-32602)
        notes = ep.notes if parsed["notes"] is None else parsed["notes"]
        if llm:
            if provenance["notes_sha"] != sha256(notes.encode()).hexdigest():
                raise RpcError(-32602)
        elif raw != synthetic_raw or not runner_matches(provenance["runner"], action):
            raise RpcError(-32602)
        if ep.state.outcome != "running":
            _, full = self.backend.step(ep.state, None)
            return action_result(public_reply(full), ep.observation)
        after, derived = step_fields(self.backend, ep.state, parsed["action"])
        if after.calls != index:
            raise RuntimeError("backend did not count exactly one running action")
        fields = dict(provenance, **derived, rec="step", request_sha=digest)
        self._append(file, ep, fields, after, notes)
        return ep.steps[index][1]

    def _route(self, method, p):
        if method == "session.hello":
            return dict(protocol="dh-rpc/0.2", engine=self.engine_git, rules=Config().rules_version)
        if method == "episode.start":
            return self._start(p)
        if method == "episode.resume" and p["run_id"] != self.run_id:
            raise RpcError(-32002)
        eid = p["episode_id"]
        with self._locked(eid, replay=method == "episode.resume") as (file, ep):
            state = ep.state
            aborted = ep.tail and ep.tail["rec"] == "attempt_final"
            if method in ("harness.act", "play.act"):
                return self._act(method, p, file, ep)
            if method == "harness.log_probe":
                record = p["record"]
                index = record["i"]
                if index in ep.probes:
                    if ep.probes[index] != request_canon(record):
                        raise RpcError(-32602)
                elif aborted:
                    raise RpcError(-32004)
                elif (ep.tail or state.outcome != "running" or index != state.calls or index not in ep.steps
                        or record["tick"] != state.tick or record["payload"]["seq"] != record["seq"]):
                    raise RpcError(-32602)
                else:
                    self._append(file, ep, dict(record, rec="probe"))
                return {"ok": True}
            if method == "harness.abort":
                fields = dict(abort_fields(state), **{k: p[k] for k in ("reason", "detail", "attempts")})
                if ep.tail:
                    if not aborted or any(ep.tail[k] != v for k, v in fields.items()):
                        raise RpcError(-32602)
                else:
                    self._append(file, ep, fields)
                return {"ok": True}
            if aborted and method in ("episode.finalize", "episode.resume", "harness.probe_truth"):
                raise RpcError(-32004)
            if method == "episode.resume":
                return ep.cursor()
            if method == "harness.state_hash":
                return {"hash": state_hash(state)}
            if method == "harness.probe_truth":
                return self.backend.probe_truth(state, p["seq"])
            if method == "harness.reveal_truth":
                row = self.jobs[ep.header["job_id"]]
                if row["grant"]["kind"] == "diagnostic":
                    try:
                        matches = diagnostic_bundle_matches(self.run_dir, row)
                    except (OSError, ValueError, SchemaError):
                        matches = False
                    if not matches:
                        raise RpcError(-32001)
                return _reveal(state, row["grant"], p["what"])
            if state.outcome == "running":
                raise RpcError(-32003)
            if ep.tail is None:
                self._append(file, ep, final_fields(self.backend, state))
            return dict(outcome=state.outcome, haul=ep.tail["haul"], ticks=state.tick, calls=state.calls,
                        max_depth=state.max_depth, log=eid + ".jsonl", final_hash=ep.tip)


def make_dispatch(*, backend: EngineBackend, seeds: SeedStore, run_dir: Path, role: str,
                  registry: JobRegistry) -> Callable[[dict], dict]:
    return Dispatch(backend=backend, seeds=seeds, run_dir=run_dir, role=role, registry=registry)
