"""Replay an open prefix and rebuild the durable RPC cursors at its last record."""
from dataclasses import dataclass, field
from hashlib import sha256

from deephaul.core.canon import request_canon, strict_loads
from deephaul.core.hashing import obs_hash, state_hash, state_record
from deephaul.core.parse import parse_envelope
from deephaul.core.state import GameState
from deephaul.core.types import CliProvenance, SchemaError
from deephaul.core.wire import enrich_observation, public_reply, state_delta
from deephaul.schemas.validate import validate
from .logwriter import CorruptLog


def action_result(reply, observation):
    outcome = observation["status"]["outcome"]
    return dict(reply=reply, observation=observation, done=outcome != "running", outcome=outcome)


def step_fields(backend, state, action):
    after, full = backend.step(state, action)
    public = public_reply(full)
    obs = enrich_observation(backend.observe(after), public)
    return after, dict(i=after.calls, tick_before=state.tick, parsed=action, reply_full=full,
                       reply_public=public, observation=obs, delta=state_delta(state, after),
                       state_hash=state_hash(after), obs_hash=obs_hash(obs))


def final_fields(backend, state):
    return dict(rec="final", calls=state.calls, tick=state.tick, outcome=state.outcome,
                haul=backend.haul(state), max_depth=state.max_depth,
                ledger=state_record(state.ledger), final_state_hash=state_hash(state))


def abort_fields(state):
    return dict(rec="attempt_final", calls=state.calls, tick=state.tick, state_hash=state_hash(state))


def submitted_probe(record):
    return {k: v for k, v in record.items() if k not in ("rec", "prev", "hash")}


def runner_matches(runner, action):
    if runner is None:
        return True
    raw = runner["raw"]
    return action is None and (raw is None or sha256(raw.encode()).hexdigest() == runner["bytes_sha"])


@dataclass
class Episode:
    header: dict
    state: GameState
    observation: dict
    tip: str
    size: int = 0
    notes: str = ""
    steps: dict = field(default_factory=dict)
    probes: dict = field(default_factory=dict)
    attempts: set = field(default_factory=set)
    tail: dict | None = None

    def check_attempts(self, attempts):
        ids = [a["invocation_id"] for a in attempts]
        if len(ids) != len(set(ids)) or self.attempts.intersection(ids):
            raise ValueError("invocation already linked")

    def remember(self, rec, after=None, notes=None):
        self.tip = rec["hash"]
        self.attempts.update(a["invocation_id"] for a in rec.get("attempts", ()))
        if rec["rec"] == "step":
            self.state, self.notes = after, notes
            self.observation = rec["observation"]
            result = action_result(rec["reply_public"], self.observation)
            self.steps[rec["i"]] = rec["request_sha"], result
        elif rec["rec"] == "probe":
            self.probes[rec["i"]] = request_canon(submitted_probe(rec))
        else:
            self.tail = rec

    def cursor(self):
        recent = list(self.steps.values())[-12:]
        return dict(episode_id=self.header["episode_id"], calls=self.state.calls,
                    observation=self.observation, done=self.state.outcome != "running",
                    notes=self.notes, history=[result["reply"] for _, result in recent],
                    last_probe_i=next(reversed(self.probes), None))


def verify_fields(record, expected):
    for key, value in expected.items():
        # Derived engine fields contain only integral quantities and public wire values.
        if request_canon(record[key]) != request_canon(value):
            raise CorruptLog(f"replayed {record['rec']} differs at {key}")


def verify_request(header, record):
    provenance = {k: record[k] for k in CliProvenance.__required_keys__}
    try:
        validate("call_provenance", provenance)
        params = dict(episode_id=header["episode_id"], i=record["i"], action=record["parsed"])
        digests = []
        llm = header["agent"]["kind"] == "llm_step"
        if llm != (provenance["notes_sha"] is not None):
            raise ValueError("wrong provenance branch")
        if not llm:
            # Invalid synthetic actions still bind every submitted key and number.
            params["action"] = strict_loads(record["raw"])["action"]
            if record["raw"] != request_canon({"action": params["action"]}).decode():
                raise ValueError("noncanonical synthetic envelope")
            if provenance["runner"] is None:
                digests.append(sha256(request_canon(["play.act", params])).hexdigest())
            elif not runner_matches(provenance["runner"], params["action"]):
                raise ValueError("inconsistent runner failure evidence")
        if request_canon(params["action"]) == request_canon(record["parsed"]):
            params["provenance"] = provenance
            digests.append(sha256(request_canon(["harness.act", params])).hexdigest())
        if record["request_sha"] not in digests:
            raise ValueError("request identity mismatch")
    except (SchemaError, TypeError, ValueError, KeyError) as exc:
        raise CorruptLog("invalid logged action provenance or request SHA") from exc


def restore(backend, header, state, records):
    observation = enrich_observation(backend.observe(state), None)
    verify_fields(header, dict(initial_observation=observation, initial_state_hash=state_hash(state),
                               world_attempt=state.world.attempt))
    episode = Episode(header, state, observation, header["hash"])
    for rec in records:
        if episode.tail is not None:
            raise CorruptLog("record after log closure")
        try:
            episode.check_attempts(rec.get("attempts", []))
        except ValueError as exc:
            raise CorruptLog("duplicate invocation linkage") from exc
        state = episode.state
        match rec["rec"]:
            case "step":
                if state.outcome != "running" or rec["i"] != state.calls + 1:
                    raise CorruptLog("invalid counted index")
                verify_request(header, rec)
                parsed = parse_envelope(rec["raw"], state.config)
                notes = episode.notes if parsed["notes"] is None else parsed["notes"]
                llm = header["agent"]["kind"] == "llm_step"
                after, fields = step_fields(backend, state, parsed["action"])
                verify_fields(rec, dict(fields, valid=parsed["valid"],
                                        notes_sha=sha256(notes.encode()).hexdigest() if llm else None))
                episode.remember(rec, after, notes)
            case "probe":
                if (state.outcome != "running" or rec["i"] != state.calls or rec["i"] not in episode.steps
                        or rec["i"] in episode.probes or rec["tick"] != state.tick
                        or rec["payload"]["seq"] != rec["seq"]):
                    raise CorruptLog("misplaced probe")
                episode.remember(rec)
            case "final":
                if state.outcome == "running":
                    raise CorruptLog("gameplay final on a running state")
                verify_fields(rec, final_fields(backend, state))
                episode.remember(rec)
            case "attempt_final":
                verify_fields(rec, abort_fields(state))
                episode.remember(rec)
            case _:
                raise CorruptLog("unexpected record in episode")
    return episode
