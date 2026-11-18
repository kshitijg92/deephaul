"""Validate a sealed DeepHaul episode from independent registry and manifest heads."""
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from deephaul.core import engine
from deephaul.core.canon import canon, log_record_hash, log_record_loads, request_canon, strict_loads
from deephaul.core.hashing import obs_hash, state_hash, state_record
from deephaul.core.parse import parse_envelope
from deephaul.core.rng import seed_commitment
from deephaul.core.state import SeedStore
from deephaul.core.types import CliProvenance, ORE_GLYPHS, Report, SchemaError, TERRAIN_GLYPHS, UnsolvableSeed
from deephaul.core.wire import enrich_observation, public_reply, state_delta
from deephaul.harness.budget import instant
from deephaul.harness.cli_adapters import smoke_baseline
from deephaul.harness.prompts import build_prompt
from deephaul.harness.run import check_canary
from deephaul.schemas.validate import validate as schema

_INPUTS = ContextVar("replay_inputs", default={})
_GENESIS = "0" * 64


@contextmanager
def replay_inputs(*, probes=None, forecasts=None, controller_probes=None, evidence=None, verify_canary=None,
                  calibration_samples=None):
    """Bind trusted track providers and an independently pinned phase_evidence file ref.

    controller_probes(job_row) returns the capability measured at launcher reset.
    forecasts receives only the regenerated public observation and payload.
    verify_canary(report, binding) audits the full controls for a live launcher.
    calibration_samples(report, launcher_key) reads H1's frozen smoke measurements.
    """
    token = _INPUTS.set(dict(probes=probes, forecasts=forecasts, controller_probes=controller_probes,
                             evidence=evidence, verify_canary=verify_canary, calibration_samples=calibration_samples))
    try:
        yield
    finally:
        _INPUTS.reset(token)


def _sha(data):
    return sha256(data).hexdigest()


def _require(condition, field):
    if not condition:
        raise _Mismatch(field)


class _Mismatch(ValueError):
    pass


class _Checks:
    def __init__(self):
        self.i = self.count = 0
        self.field = "manifest_sha"

    def equal(self, field, actual, expected):
        self.field = field
        self.count += 1
        if isinstance(expected, bytes):
            _require(actual == expected, field)
        elif isinstance(expected, (dict, list, tuple)):
            # Ordinary wire objects take the stdlib fast path. The exact codec
            # handles decimal probe values, large action quantities and 1.0/1.
            try:
                if canon(actual) == canon(expected):
                    return
            except (ValueError, TypeError):
                pass
            _require(request_canon(actual) == request_canon(expected), field)
        else:
            _require(actual == expected and isinstance(actual, bool) == isinstance(expected, bool), field)

    def fields(self, record, **expected):
        for key, value in expected.items():
            self.equal(key, record[key], value)


def _bytes(path, digest):
    _require(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest), "sha256")
    data = path.read_bytes()
    _require(_sha(data) == digest, path.name)
    return data


def _archive(root, directory, digest, suffix=".json"):
    _require(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest), directory)
    return _bytes(root / directory / (digest + suffix), digest)


def _blob(root, digest):
    return _archive(root, "blobs", digest, "")


def _index(root, ref, kind):
    data = strict_loads(_bytes(root / ref["path"], ref["sha256"]))
    schema("phase_evidence", data)
    names = [v["name"] for v in data["files"]]
    _require(data["kind"] == kind and names == sorted(set(names)), kind)
    return {v["name"]: v for v in data["files"]}


def _registry(root, head, authority):
    batches = []
    seen = set()
    while head is not None:
        _require(head not in seen, "registry.parent_sha")
        seen.add(head)
        raw = _archive(root, "registries", head)
        batch = strict_loads(raw)
        schema("job_registry", batch)
        batch = json.loads(raw)  # agent_tag uses ordinary canon, including 30.0 versus 30
        _require(raw == canon(batch) and batch["run_id"] == root.name, "registry.run_id")
        if batches:
            _require(batch["phase"] <= batches[-1]["phase"], "registry.phase")
        batches.append(batch)
        first = head
        head = batch["parent_sha"]
    study = {}
    if batches[0]["prereg_sha"] is None:
        _require(authority == first, "prereg_sha")
    else:
        study = strict_loads(_bytes(root / "prereg.json", authority))
    jobs, policies, stage_b_pairs = {}, set(), set()
    for batch in reversed(batches):
        rows = batch["rows"]
        ids = [r["job_id"] for r in rows]
        _require(ids == sorted(set(ids)) and not jobs.keys() & set(ids), "registry.job_id")
        _require(batch["prereg_sha"] == (authority if batch["phase"] >= 1 else None), "prereg_sha")
        jobs.update(zip(ids, rows))
        for r in rows:
            agent, cfg = r["agent"], r["config"]
            _require(r["phase"] == batch["phase"], "registry.phase")
            _require(r["agent_tag"] == "sha256:" + _sha(canon(agent)), "agent_tag")
            grant = r["grant"]["kind"]
            random = agent["kind"] == "script" and agent["name"] == "random"
            _require(grant == ("random" if random else "diagnostic" if agent["kind"] == "diagnostic"
                               else "ordinary"), "grant")
            _require(not (random and r["seed_ref"].startswith("fixture:")), "rollout")
            _require(not r["seed_ref"].startswith("heldout:") or batch["prereg_sha"] == authority, "prereg_sha")
            if agent["kind"] == "script":
                _require(agent["rollout"] == r["rollout"], "rollout")
            if r["purpose"] == "stage_b":
                _require(r["phase"] == 5 and agent["kind"] == "llm_step" and cfg["variant"] == "fog"
                         and cfg["mode"] == "haul" and re.fullmatch(r"heldout:H0(?:[01][0-9]|2[0-5])", r["seed_ref"]),
                         "registry.stage_b")
                pair = agent["cli"], r["seed_ref"]
                _require(pair not in stage_b_pairs, "registry.stage_b")
                stage_b_pairs.add(pair)
            if r["purpose"] in ("policy", "stage_b") or random:
                identity = r["agent_tag"], r["seed_ref"], cfg["variant"], cfg["mode"], r["rollout"]
                _require(identity not in policies, "registry.policy")
                policies.add(identity)
            if r["purpose"] == "planner_replay":
                primary = jobs[r["replay_of"]]
                _require(primary["replay_of"] is None and agent["kind"] == "planner" and primary["agent"] == agent
                         and r["seed_ref"] == primary["seed_ref"] and cfg["variant"] != primary["config"]["variant"]
                         and dict(cfg, variant=primary["config"]["variant"]) == primary["config"], "replay_of")
            else:
                _require(r["replay_of"] is None, "replay_of")
    return jobs, study


def _opening(seeds, job, jobs, check):
    ref = job["seed_ref"]
    cfg = engine.make_config(**job["config"])
    check.equal("seed_commitment", seeds.commitment(ref, config=cfg), job["seed_commitment"])
    if ref.startswith("fixture:"):
        state = seeds.fixture(ref, config=cfg)
        _require(state is not None and state.config == cfg, "fixture")
        check.equal("seed_commitment", state_hash(state), job["seed_commitment"])
        return state
    seed = seeds.resolve(ref)
    check.equal("seed_commitment", seed_commitment(seed), job["seed_commitment"])
    if cfg.profile == "default":
        return engine.reset(seed, cfg)
    primary = jobs[job["replay_of"]] if job["replay_of"] is not None else job
    _require(cfg.profile == "default-a4" and job["agent"]["kind"] == "planner" and job["phase"] == 0
             and primary["purpose"] == "a4" and re.fullmatch(r"dev:0(?:[0-2][0-9]|3[01])", ref), "config.profile")
    return engine.initial_state(engine.generate_world(seed, replace(cfg, profile="default")), cfg)


def _record(line, prev, check, calls=None):
    check.field = "log"
    _require(line.endswith(b"\n"), "log.newline")
    rec = strict_loads(line)
    kind = rec["rec"]
    if calls is not None:
        check.i = calls + (kind == "step")
    _require(kind in ("header", "step", "probe", "attempt_final", "final"), "rec")
    schema("log_" + kind, rec)
    check.equal("prev", rec["prev"], prev)
    check.equal("hash", rec["hash"], log_record_hash(log_record_loads(line)))
    return rec


def _ledger(root, manifest, jobs, check):
    check.field = "ledger_sha"
    data = _archive(root, "ledgers", manifest["ledger_sha"], ".jsonl")
    grants, finishes = {}, {}
    requests = defaultdict(list)
    classes = Counter()
    first_stage_b = None
    for line in data.splitlines(keepends=True):
        _require(line.endswith(b"\n"), "ledger.newline")
        row = strict_loads(line)
        schema("invocation_record", row)
        n = row["invocation_id"]
        if row["rec"] == "reserve":
            _require(n == len(grants) + 1, "invocation_id")
            grants[n] = row
            classes[row["reservation"]] += 1
            if row["reservation"] != "preflight":
                at = instant(row["reserved_utc"])
                if first_stage_b is None:
                    first_stage_b = at
                _require(first_stage_b <= at < first_stage_b + timedelta(days=84), "reservation.calendar")
            for part in ("system_sha", "user_sha"):
                if row[part] is not None:
                    _blob(root, row[part])
            if row["purpose"] not in ("step", "probe"):
                _require(row["reservation"] in ("preflight", "shared") and row["i"] is None, "reservation")
                if row["purpose"] != "setup":
                    _require(row["reservation"] == "preflight", "reservation")
            else:
                job = jobs[row["job_id"]]
                check.fields(row, vendor=job["agent"]["cli"], seed_ref=job["seed_ref"])
                _require(None not in (row["system_sha"], row["user_sha"], row["i"]), "reserve")
                ids = requests[row["job_id"], row["purpose"], row["i"]]
                check.equal("attempt", row["attempt"], len(ids) + 1)
                if job["purpose"] == "stage_b":
                    required = "shared" if ids else "action" if row["purpose"] == "step" else "probe"
                else:
                    _require(not row["seed_ref"].startswith("heldout:"), "reservation")
                    required = "preflight"
                check.equal("reservation", row["reservation"], required)
                ids.append(n)
        else:
            _require(n in grants and n not in finishes, "invocation_id")
            grant = grants[n]
            attempt = row["attempt"]
            check.fields(attempt, **{k: grant[k] for k in ("invocation_id", "attempt", "reservation", "user_sha")})
            for part in ("system", "user"):
                key, size = row["delivered_" + part + "_sha"], row[part + "_bytes"]
                check.equal(part + "_bytes", size, None if key is None else len(_blob(root, key)))
            evidence = None
            if row["evidence_sha"] is not None:
                raw = _blob(root, row["evidence_sha"])
                if grant["purpose"] in ("step", "probe"):
                    evidence = strict_loads(raw)
                    check.equal("evidence.outcome", evidence["outcome"], attempt["outcome"])
            if attempt["outcome"] == "interrupted":
                check.fields(attempt, error="interrupted", **dict.fromkeys(
                    ("started_utc", "model_reported", "exit_code", "stdout_sha", "tokens", "latency_ms")))
            finishes[n] = row, evidence
    _require(finishes.keys() == grants.keys(), "ledger.finish")
    check.fields(manifest["invocations"], stage_b_reserved=classes["action"] + classes["probe"],
                 shared_reserved=classes["shared"], preflight_reserved=classes["preflight"])
    indexed = {e["job_id"] for e in manifest["episodes"]}
    _require(all(job in indexed for job, _, _ in requests), "ledger.job_id")
    _require(classes["shared"] <= 108 and classes["preflight"] <= 400
             and len(grants) - classes["preflight"] <= 22_000, "reservation")
    per_pair = Counter((g["vendor"], g["seed_ref"], g["reservation"]) for g in grants.values()
                       if g["reservation"] in ("action", "probe"))
    _require(all(count <= (400 if kind == "action" else 21) for (_, _, kind), count in per_pair.items()),
             "reservation")
    return requests, grants, finishes


def _request(rec, eid, llm, parsed, check):
    provenance = {key: rec[key] for key in CliProvenance.__required_keys__}
    schema("call_provenance", provenance)
    params = dict(episode_id=eid, i=rec["i"], action=parsed["action"])
    digests = []
    if not llm:
        check.equal("notes_sha", rec["notes_sha"], None)
        action = strict_loads(rec["raw"])["action"]
        check.equal("raw", rec["raw"], request_canon({"action": action}).decode())
        params["action"] = action
        runner = rec["runner"]
        if runner is None:
            digests.append(_sha(request_canon(["play.act", params])))
        else:
            _require(action is None, "runner")
            if runner["raw"] is not None:
                check.equal("runner.bytes_sha", runner["bytes_sha"], _sha(runner["raw"].encode()))
    params["provenance"] = provenance
    digests.append(_sha(request_canon(["harness.act", params])))
    _require(rec["request_sha"] in digests, "request_sha")


def _accepted(rec, agent, evidence, check, baseline):
    _require(isinstance(evidence, dict), "evidence_sha")
    _require(agent["cli"] in ("codex", "claude"), "agent.cli")
    checks = evidence["checks"]
    required = {"single_model", "turn", "effort", "quota", "overhead", "delivered"}
    quota = evidence["quota"]
    schema("quota", quota)
    if agent["cli"] == "claude":
        required.update(("empty_context", "builtin_plugins", "end_turn"))
        check.fields(evidence, init_counts=dict.fromkeys(("tools", "mcp_servers", "skills", "slash_commands"), 0),
                     model_usage=[agent["model"]], stop_reason="end_turn", num_turns=1, is_error=False)
        _require(all(quota.values()), "evidence.quota")
        usage = evidence["input_usage"]
        check.fields(rec["tokens"], **{"in": sum(usage[k] for k in
                     ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")),
                     "cached_in": usage["cache_read_input_tokens"]})
    else:
        required.add("item_errors")
        _require(any(quota.values()), "evidence.quota")
        contexts = evidence["turn_context"]
        _require(contexts and all(c == dict(model=agent["model"], effort=agent["effort"]) for c in contexts),
                 "evidence.turn_context")
    _require(required <= checks.keys() and all(v is True for v in checks.values()), "evidence.checks")
    check.fields(evidence, outcome="ok", final_sha=_sha(rec["raw"].encode()), tokens=rec["tokens"],
                 model_reported=agent["model"], effort=agent["effort"], tool_attempts=0)
    overhead = evidence["tokens"]["in"] - evidence["prompt_tokens"]
    check.equal("evidence.baseline", Decimal(str(evidence["baseline"])), baseline)
    check.equal("overhead_tokens", evidence["overhead_tokens"], overhead)
    _require(20 * abs(overhead - baseline) <= baseline, "evidence.overhead")
    if rec["rec"] == "step":
        check.fields(rec, effort=agent["effort"], overhead_tokens=overhead, quota=evidence["quota"],
                     tool_attempts=0, runner=None, usage_missing=rec["tokens"] is None)
        if "cred_rewritten" in evidence:
            check.equal("cred_rewritten", rec["cred_rewritten"], evidence["cred_rewritten"])


def _attempts(rec, job, kind, i, prompt, ledger, check, launcher):
    requests, grants, finishes = ledger
    ids = requests.pop((job["job_id"], kind, i), [])
    attempts = rec["attempts"]
    check.equal("attempts", attempts, [finishes[n][0]["attempt"] for n in ids])
    _require(sum(a["outcome"] != "quota" for a in attempts[:-1]) < 12, "attempts")
    _require(all(a["outcome"] != "ok" for a in attempts[:-1]), "attempts")
    baseline = None
    for n in ids:
        grant = grants[n]
        _require(prompt is not None, "attempts")
        if launcher:
            key, baseline = launcher(n, grant["reserved_utc"])
            check.equal("account", grant["account"], key["account"])
        check.fields(grant, system_sha=prompt[0], user_sha=prompt[1])
    accepted = (rec["rec"] == "step" or (rec["rec"] == "probe" and rec["raw"] is not None))
    if prompt is None:
        _require(not ids, "attempts")
        return
    _require(bool(attempts and attempts[-1]["outcome"] == "ok") == accepted, "attempts")
    if accepted:
        finish, evidence = finishes[ids[-1]]
        check.fields(finish, delivered_system_sha=prompt[0], delivered_user_sha=prompt[1])
        check.fields(finish["attempt"], model_reported=job["agent"]["model"], exit_code=0, error=None,
                     tokens=rec["tokens"])
        if rec["rec"] == "step":
            check.fields(rec, **{k: finish["attempt"][k] for k in
                                ("latency_ms", "model_reported", "exit_code", "stdout_sha")},
                         retries=sum(a["outcome"] != "quota" for a in attempts[:-1]))
        _require(baseline is not None, "calibration")
        _accepted(rec, job["agent"], evidence, check, baseline)
    elif rec["rec"] == "probe":
        check.equal("tokens", rec["tokens"], None)


def _projection(s, what):
    result = {}
    world = s.world
    if "rules" in what:
        result["rules"] = state_record(world.rules) | dict(price=dict(zip(ORE_GLYPHS, world.rules.price)),
                                                          burn=dict(zip(TERRAIN_GLYPHS[2:8], world.rules.burn)))
    if "map" in what:
        result["map"] = dict(terrain=["".join(TERRAIN_GLYPHS[t] for t in row) for row in world.terrain0],
                             ores=[[int(x), int(y), ORE_GLYPHS[world.ore0[y, x]-1]]
                                   for y, x in zip(*np.nonzero(world.ore0))],
                             veins=[[int(x), int(y), int(world.vein_id0[y, x])]
                                    for y, x in zip(*np.nonzero(world.vein_id0))])
    if "hazards" in what:
        result["hazards"] = [[int(x), int(y), ("gas", "unstable")[s.hazard[y, x]-1]]
                             for y, x in zip(*np.nonzero(s.hazard))]
    return result


def _diagnostic(job, opening, root, files, check):
    if job["grant"]["kind"] != "diagnostic":
        return deque()
    ref = files["grant/" + job["job_id"]]
    evidence = strict_loads(_bytes(root / ref["path"], ref["sha256"]))
    schema("grant_evidence", evidence)
    grant = job["grant"]
    check.fields(evidence, job_id=job["job_id"], projection=grant["projection"], bundle_sha=grant["bundle_sha"])
    allowed = {"rules": {"rules"}, "rules+hazards": {"rules", "hazards"}, "map": {"map", "hazards"},
               "singleton": {"rules", "hazards", "map"}}[grant["projection"]]
    opening_sha = state_hash(opening)
    seen = set()
    for read in evidence["reads"]:
        what = read["what"]
        _require(what and len(set(what)) == len(what) and set(what) <= allowed, "grant.reads")
        if read["state_hash"] == opening_sha:
            seen.update(what)
    _require(seen == allowed, "grant.init_sha")
    check.equal("grant.init_sha", evidence["init_sha"], _sha(canon(_projection(opening, allowed))))
    return deque(evidence["reads"])


def _check_reads(reads, s, digest, check):
    while reads and reads[0]["state_hash"] == digest:
        read = reads.popleft()
        check.equal("grant.result_sha", read["result_sha"], _sha(canon(_projection(s, read["what"]))))


def _launcher(job, run_start, root, study, files, check, inputs):
    agent = job["agent"]
    requires_canary = (agent["kind"] in ("controller", "frp", "llm_step") or
                       agent.get("base") == "frp" or job["canary_run_id"] is not None)
    live = job["seed_ref"].startswith("heldout:") and requires_canary
    _require(not live or None not in (job["launcher_key"], job["canary_run_id"]), "launcher_key")
    if agent["kind"] == "llm_step":
        check.equal("canary_run_id", job["canary_run_id"], agent["canary_run_id"])
    if job["launcher_key"] is None:
        _require(job["canary_run_id"] is None, "canary_run_id")
        return None
    preflight, calibration = {}, {}
    if job["canary_run_id"] is not None:
        ref = study.get("design", {}).get("preflight") or files.get("preflight")
        _require(ref, "preflight")
        idx = _index(root, ref, "preflight")
        ref = idx["canary"]
        preflight = strict_loads(_bytes(root / ref["path"], ref["sha256"]))
        if agent["kind"] == "llm_step":
            ref = idx["calibration"]
            calibration = strict_loads(_bytes(root / ref["path"], ref["sha256"]))

    controllers = {}
    if live and agent["kind"] == "controller":
        controllers = _index(root, study["design"]["controllers"], "controllers")

    def key_for(binding):
        raw = _archive(root, "evidence/v1", binding["launcher_key"])
        key = strict_loads(raw)
        schema("launcher_key", key)
        check.equal("launcher_key", raw, canon(key))
        bundle = agent.get("bundle_sha256", agent.get("policy_sha256", job["grant"].get("bundle_sha")))
        if bundle is not None:
            check.equal("launcher.bundle_sha", key["bundle_sha"], bundle)
        if controllers:
            from deephaul.tools.canary import check_registered_bundle
            check_registered_bundle(root, controllers["bundle/"+agent["name"]], files, agent, key)
        if agent["kind"] == "llm_step":
            check.fields(key, cli_sha=agent["cli_sha256"], model=agent["model"], effort=agent["effort"],
                         argv=agent["argv"])
        baseline = None
        if calibration:
            extract = inputs.get("calibration_samples")
            key_sha = binding["launcher_key"]
            samples = extract(calibration, key_sha) if extract else calibration[key_sha]
            baseline = smoke_baseline(samples)
        return key, baseline

    initial = key_for(job)
    def verify_binding(binding, key, started):
        renewal = binding if "first_invocation_id" in binding else None
        check_canary(job, preflight["bindings"], key, instant(started), renewal=renewal)
        if live:
            from deephaul.tools.canary import verify_report
            verify = inputs.get("verify_canary") or verify_report
            _require(verify(preflight, binding) is True, "canary.controls")

    if preflight:
        verify_binding(job, initial[0], run_start)
    renewals = []
    for name, ref in files.items():
        if name.startswith("renewal/" + job["job_id"] + "/"):
            renewal = strict_loads(_bytes(root / ref["path"], ref["sha256"]))
            schema("canary_renewal", renewal)
            _require(name == f"renewal/{job['job_id']}/{renewal['first_invocation_id']}"
                     and renewal["job_id"] == job["job_id"], "renewal")
            renewals.append((renewal["first_invocation_id"], renewal, key_for(renewal)))
    renewals.sort(key=lambda r: r[0])

    def select(n, at=None):
        key = initial
        for first, binding, new in renewals:
            if first > n:
                break
            key = new
            if at is not None and first == n:
                verify_binding(binding, new[0], at)
        return key
    return select


def _metrics(root, entry, job, launcher, check):
    agent = job["agent"]
    if entry["metrics_sha"] is None:
        _require(not (launcher and agent["kind"] in ("controller", "frp") and entry["status"] == "final"),
                 "metrics_sha")
        return None
    path = root / "metrics" / (entry["episode_id"] + ".json")
    metrics = strict_loads(_bytes(path, entry["metrics_sha"]))
    _require(metrics.keys() == {"episode_id", "bundle_sha", "config_sha", "final_hash", "cpu_ns", "peak_rss_bytes",
                                "termination", "calls"}, "metrics")
    check.fields(metrics, episode_id=entry["episode_id"], final_hash=entry["final_hash"])
    bundle = agent.get("policy_sha256", agent.get("bundle_sha256", job["grant"].get("bundle_sha")))
    if launcher:
        bundle = launcher(0)[0]["bundle_sha"]
    if bundle is not None:
        check.equal("bundle_sha", metrics["bundle_sha"], bundle)
    _require(re.fullmatch(r"[0-9a-f]{64}", metrics["bundle_sha"]), "metrics.bundle_sha")
    config = agent.get("config_sha256") or _sha(canon(job["config"]))
    check.equal("metrics.config_sha", metrics["config_sha"], config)
    _require(metrics["termination"] in {"completed", "crash", "timeout", "killed"}, "metrics.termination")
    for row in [metrics, *metrics["calls"]]:
        _require(all(type(row[k]) is int and row[k] >= 0 for k in ("cpu_ns", "peak_rss_bytes")), "metrics")
    for call in metrics["calls"]:
        _require(call.keys() == {"i", "cpu_ns", "peak_rss_bytes", "reported"}, "metrics.calls")
        report = call["reported"]
        if report is not None:
            counters = {"i", "guard_hits", "proposals", "accepted", "completions", "rebuilds"}
            _require(agent["kind"] == "frp" and report.keys() == counters | {"ess"}
                     and all(type(report[k]) is int and report[k] >= 0 for k in counters)
                     and type(report["ess"]) in (Decimal, int) and report["ess"] >= 0, "metrics.reported")
            check.equal("metrics.reported.i", report["i"], call["i"])
    return metrics


def _probe_ops(inputs):
    if inputs.get("probes") is not None:
        return inputs["probes"]
    # Production binding. Offline integration can inject C0's E-004 probe ABI.
    from deephaul.harness import probes
    return probes


def _episode(records, check, seeds, root, manifest, entry, jobs, study, ledger, inputs):
    check.i = 0
    hdr = records[0]
    job = jobs[entry["job_id"]]
    agent = job["agent"]
    check.fields(hdr, rec="header", episode_id=entry["episode_id"], run_id=manifest["run_id"],
                 **{k: manifest[k] for k in ("engine_git", "numpy", "python")},
                 **{k: job[k] for k in ("agent", "seed_ref", "seed_commitment", "config", "job_id")})
    check.equal("rules_version", hdr["config"]["rules_version"], manifest["rules_version"])
    _require(instant(manifest["started_utc"]) <= instant(hdr["started_utc"]) <= instant(manifest["ended_utc"]),
             "started_utc")
    check.field = "opening"
    s = _opening(seeds, job, jobs, check)
    obs = enrich_observation(engine.observe(s), None)
    check.fields(hdr, initial_state_hash=state_hash(s), initial_observation=obs, world_attempt=s.world.attempt)
    files = _index(root, inputs["evidence"], "evidence") if inputs.get("evidence") else {}
    launcher = _launcher(job, manifest["started_utc"], root, study, files, check, inputs)
    metrics = _metrics(root, entry, job, launcher, check)
    reads = _diagnostic(job, s, root, files, check)
    _check_reads(reads, s, hdr["initial_state_hash"], check)
    initial_calls = s.calls
    history = deque(maxlen=12)
    notes = ""
    llm = agent["kind"] == "llm_step"
    assets = [_blob(root, agent[k]) for k in ("prompt_template_sha", "rules_sha", "actions_sha")] if llm else []

    def prompt(payload=None):
        if not llm:
            return None
        system, user = build_prompt(*assets, notes, history, obs, s.config, probe=payload)
        sh, uh = _sha(system), _sha(user)
        check.equal("system_sha", agent["system_sha"], sh)
        check.equal("system", _blob(root, sh), system)
        return sh, uh, len(system) + len(user)

    due = False
    for position, rec in enumerate(records[1:], 1):
        check.i = s.calls + 1
        kind = rec["rec"]
        if kind != "step" or due:
            check.i = s.calls
        _require(due == (kind == "probe"), "probe.schedule")
        if kind == "step":
            _require(s.outcome == "running", "outcome")
            check.fields(rec, i=s.calls + 1, tick_before=s.tick)
            built = prompt()
            if llm:
                check.fields(rec, system_sha=built[0], user_sha=built[1], prompt_bytes=built[2])
            _attempts(rec, job, "step", s.calls+1, built, ledger, check, launcher)
            parsed = parse_envelope(rec["raw"], s.config)
            check.fields(rec, parsed=parsed["action"], valid=parsed["valid"])
            if parsed["notes"] is not None:
                notes = parsed["notes"]
            check.equal("notes_sha", rec["notes_sha"], _sha(notes.encode()) if llm else None)
            _request(rec, hdr["episode_id"], llm, parsed, check)
            after, full = engine.step(s, parsed["action"])
            pub = public_reply(full)
            obs = enrich_observation(engine.observe(after), pub)
            digest = state_hash(after)
            check.fields(rec, reply_full=full, reply_public=pub, observation=obs, obs_hash=obs_hash(obs),
                         delta=state_delta(s, after), state_hash=digest)
            history.append(pub)
            if after.outcome == "running":
                if llm:
                    due = after.calls % 20 == 0
                elif after.tick // 150 > s.tick // 150 and agent["kind"] in ("controller", "script", "frp", "diagnostic"):
                    capability = inputs.get("controller_probes")
                    if agent["kind"] == "controller":
                        _require(capability is not None, "controller.answer_probe")
                    if capability is not None:
                        due = capability(job)
                        _require(type(due) is bool, "controller.answer_probe")
            _check_reads(reads, after, digest, check)
            s = after
        elif kind == "probe":
            check.field = "probe.providers"
            probes = _probe_ops(inputs)
            seq = probes.choose_seq(obs)
            payload = probes.build_payload(seq)
            forecasts = inputs.get("forecasts")
            _require(forecasts is not None, "probe.forecasts")
            prior, expert = forecasts(obs, payload)
            answers = probes.parse_answer(rec["raw"])
            truth = engine.probe_truth(s, seq)
            built = prompt(payload)
            check.fields(rec, i=s.calls, tick=s.tick, seq=seq, payload=payload, prior_forecast=prior,
                         expert_forecast=expert, user_sha=built[1] if llm else None, truth=truth,
                         answers=answers, scores=probes.score(answers, truth))
            if not llm:
                check.fields(rec, tokens=None, attempts=[])
                if rec["raw"] is not None:
                    answer = strict_loads(rec["raw"])
                    _require(isinstance(answer, dict) and request_canon(answer).decode() == rec["raw"], "probe.raw")
            _attempts(rec, job, "probe", s.calls, built, ledger, check, launcher)
            due = False
        else:
            _require(kind in ("final", "attempt_final"), "rec")
            check.fields(rec, calls=s.calls, tick=s.tick)
            if kind == "final":
                _require(s.outcome != "running", "outcome")
                check.fields(rec, outcome=s.outcome, final_state_hash=state_hash(s), max_depth=s.max_depth,
                             haul=engine.haul(s), ledger=state_record(s.ledger))
            else:
                check.fields(rec, state_hash=state_hash(s))
                built = prompt() if rec["attempts"] else None
                _attempts(rec, job, "step", s.calls+1, built, ledger, check, launcher)
            check.fields(entry, status=rec.get("reason", "final"), final_hash=rec["hash"])
            _require(s.calls <= s.config.call_cap and s.tick <= s.config.tick_budget, "budget")
            _require(not reads, "grant.reads")
            _require(not any(key[0] == job["job_id"] for key in ledger[0]), "ledger.attempts")
            if metrics is not None:
                check.equal("metrics.calls", [r["i"] for r in metrics["calls"]], list(range(initial_calls+1, s.calls+1)))
            _require(position == len(records) - 1, "tail")
            return "valid_final" if kind == "final" else "valid_missing"
    raise _Mismatch("tail")


def _authenticated_log(root, entry, check):
    """Hash and schema-check exactly the records later used for semantic replay."""
    path = root / entry["log"]
    _require(path.resolve() == root.resolve() / entry["log"], "log")
    records = []
    prev, calls = _GENESIS, 0
    check.i = 0
    with path.open("rb") as lines:
        for line in lines:
            rec = _record(line, prev, check, calls)
            if not records:
                _require(rec["rec"] == "header", "header")
                calls = rec["initial_observation"]["status"]["calls_used"]
            elif rec["rec"] == "step":
                calls += 1
            prev = rec["hash"]
            records.append(rec)
    _require(records and records[-1]["rec"] in ("final", "attempt_final"), "tail")
    check.equal("final_hash", prev, entry["final_hash"])
    return records


def _other_ledger_links(root, entries, ledger, current, check):
    requests, _, finishes = ledger
    # Each linked job needs an authenticated appearance even when this caller
    # validates a different episode from the sealed batch.
    for job_id in sorted({job for job, _, _ in requests} - {current}):
        entry = entries[job_id]
        for rec in _authenticated_log(root, entry, check):
            if "attempts" not in rec:
                continue
            i = rec["calls"] + 1 if rec["rec"] == "attempt_final" else rec["i"]
            purpose = "probe" if rec["rec"] == "probe" else "step"
            ids = requests.pop((job_id, purpose, i), [])
            check.equal("ledger.attempts", rec["attempts"], [finishes[n][0]["attempt"] for n in ids])
        _require(not any(key[0] == job_id for key in requests), "ledger.attempts")
    check.i = 0


def validate(log_path: Path, seeds: SeedStore, run_dir: Path, *, manifest_sha: str, prereg_sha: str,
             registry_sha: str) -> Report:
    """Return the first divergence, or an authenticated final/missing disposition."""
    root, path = Path(run_dir), Path(log_path)
    check = _Checks()
    name = path.name
    try:
        data = _archive(root, "manifests", manifest_sha)
        manifest = strict_loads(data)
        schema("run_manifest", manifest)
        check.fields(manifest, run_id=root.name, registry_sha=registry_sha, prereg_sha=prereg_sha)
        check.field = "registry_sha"
        jobs, study = _registry(root, registry_sha, prereg_sha)
        by_name, scheduled = {}, {}
        for entry in manifest["episodes"]:
            job = jobs[entry["job_id"]]
            check.fields(entry, log=entry["episode_id"] + ".jsonl", **{k: job[k] for k in
                         ("agent_tag", "rollout", "seed_ref")}, mode=job["config"]["mode"], variant=job["config"]["variant"])
            _require(entry["log"] not in by_name and entry["job_id"] not in scheduled, "episodes")
            by_name[entry["log"]] = entry
            scheduled[entry["job_id"]] = entry
        check.field = "log"
        if path == Path(name):
            path = root / path
        _require(path.resolve() == (root.resolve() / name) and name in by_name, "log")
        ledger = _ledger(root, manifest, jobs, check)
        entry = by_name[name]
        _other_ledger_links(root, scheduled, ledger, entry["job_id"], check)
        records = _authenticated_log(root, entry, check)
        inputs = _INPUTS.get()
        status = _episode(records, check, seeds, root, manifest, entry, jobs, study, ledger, inputs)
        primary = scheduled.get(jobs[entry["job_id"]]["replay_of"])
        if primary is not None and status == "valid_final":
            source = _authenticated_log(root, primary, check)
            source_status = _episode(source, check, seeds, root, manifest, primary, jobs, study, ledger, inputs)
            check.equal("replay_of.status", source_status, status)
            actions = [r["parsed"] for r in source if r["rec"] == "step"]
            check.equal("replay_of.actions", [r["parsed"] for r in records if r["rec"] == "step"], actions)
            check.equal("replay_of.arrived", records[-1]["outcome"] == "arrived", source[-1]["outcome"] == "arrived")
            check.equal("replay_of.haul", records[-1]["haul"], source[-1]["haul"])
        return dict(ok=True, status=status, log=name, first_divergence=None, checks=check.count)
    except (_Mismatch, SchemaError, ValueError, TypeError, KeyError, OSError, IndexError, StopIteration,
            ImportError, ArithmeticError, RecursionError, UnsolvableSeed, AttributeError) as exc:
        field = str(exc) if isinstance(exc, _Mismatch) else check.field
        if isinstance(exc, SchemaError) and exc.path:
            field += exc.path
        return dict(ok=False, status="invalid", log=name, first_divergence=dict(i=check.i, field=field),
                    checks=check.count)


def _atomic_choices(s):
    """Generate whole nonmovement submissions independently of X1's search."""
    from itertools import product
    from deephaul.core import constants as c

    rig, profile = s.rig, c.profile(s.config.profile)
    base = rig.y == 0 and profile.base_x[0] <= rig.x <= profile.base_x[1]
    yield {"type": "end_run"}
    yield {"type": "scan"}
    for amounts in product(*(range(n+1) for n in rig.cargo)):
        items = {g:n for g,n in zip(ORE_GLYPHS,amounts) if n}
        if items:
            yield dict(type="jettison",items=items)
            if base:
                yield {"type":"sell"} if amounts==rig.cargo else dict(type="sell",items=items)
    for sku,n in zip(c.ITEMS,rig.items):
        if n:
            if sku=="charge":
                for d in "UDLR":
                    yield dict(type="use",item=sku,dir=d)
            else:
                yield dict(type="use",item=sku)
    if not base:
        return
    for sku in c.LINES + c.BITS[1:]:
        yield dict(type="buy",item=sku)
    for bit in c.BITS:
        yield dict(type="switch_bit",bit=bit)
    for sku,capacity,owned in zip(c.ITEMS,profile.item_max,rig.items):
        for quantity in range(1,capacity-owned+1):
            yield dict(type="buy",item=sku,**({"qty":quantity} if quantity>1 else {}))
    for item,capacity,present in (("repair",profile.tier_value[1][rig.tiers[1]],rig.hull),
                                  ("refuel",profile.tier_value[0][rig.tiers[0]],rig.fuel)):
        needed = capacity-present
        for units in range(1,needed+1):
            yield dict(type="buy",item=item,**({"qty":units} if units<needed else {}))


def _proof_edges(state, start, prefix):
    if state.outcome!="running":
        return
    if prefix:
        act = dict(type="moves",seq=prefix)
        after,_ = engine.step(start,act)
        yield {"kind":"close"}, after, None, "", act
    else:
        for act in _atomic_choices(state):
            after,reply = engine.step(state,act)
            if reply["ok"]:
                yield dict(kind="act",action=act), after, None, "", act
    origin = start if prefix else state
    counted = state if prefix else replace(state,calls=state.calls+1,invalid_streak=0)
    for d in "UDLR":
        seq = prefix+d
        after,events,refusal = engine.primitive_step(counted,d)
        choice = dict(kind="extend",dir=d)
        if (refusal is not None or after.outcome!="running" or after.tick>=after.config.tick_budget
            or any(e["e"] in ("gas","cave") for e in events) or len(seq)==64 or state.config.action_set=="primitive"):
            act = dict(type="moves",seq=seq)
            closed,_ = engine.step(origin,act)
            yield choice,closed,None,"",act
        else:
            yield choice,after,origin,seq,None


def verify_exact(initial, report, table):
    """Rebuild the complete E-011 graph from the opening. Return false for a cap exit."""
    from graphlib import TopologicalSorter

    schema("exact_report",report)
    _require(report["initial_state_hash"]==state_hash(initial) and
             report["config_hash"]==_sha(canon(state_record(initial.config))),"exact.opening")
    if report["status"]=="UNKNOWN":
        return False
    schema("exact_labels",table)
    _require(report["labels_sha"]==_sha(canon(table)) and table["fixture"]==report["fixture"]
             and table["initial_state_hash"]==report["initial_state_hash"],"exact.labels")
    def key(s,start,prefix):
        return dict(state=state_record(s),batch=dict(mode="open" if prefix else "idle",
                    start=state_record(start) if prefix else None,prefix=prefix,remaining=64-len(prefix) if prefix else 0))
    root = _sha(canon(key(initial,None,"")))
    rows = {r["id"]:r for r in table["rows"]}
    _require(table["root"]==root and [r["id"] for r in table["rows"]]==sorted(rows)
             and report["unique_labels"]==len(rows),"exact.root")
    pending = [(root,initial,None,"")]
    graph, terminals, pruned = {}, {}, []
    order = TopologicalSorter()
    expanded = edges = 0
    while pending:
        ident,state,start,prefix = pending.pop()
        if ident in graph:
            continue
        row = rows[ident]
        _require(row["key"]==key(state,start,prefix),"exact.key")
        if state.outcome=="arrived":
            h,t = engine.haul(state),state.tick
            terminals[ident] = (t,-h,state.calls,h) if initial.config.mode=="sprint" else (-h,t,state.calls,h)
        expected = sorted(_proof_edges(state,start,prefix),key=lambda e:canon(e[0]))
        _require([e[0] for e in expected]==[e["choice"] for e in row["edges"]],"exact.choices")
        expanded += state.outcome=="running"
        edges += len(expected)
        graph[ident] = []
        order.add(ident)
        for edge,(_,after,origin,seq,act) in zip(row["edges"],expected,strict=True):
            actual = key(after,origin,seq)
            target = _sha(canon(actual))
            _require(target==edge["successor"],"exact.successor")
            if edge["dominated_by"] is None:
                pending.append((target,after,origin,seq))
                order.add(target,ident)
                graph[ident].append((target,act))
                continue
            kept_id = edge["dominated_by"]
            kept = rows[kept_id]["key"]
            _require(kept["batch"]==actual["batch"] and after.outcome=="running","exact.dominance")
            limits = ("calls","tick")
            resources = ("hull","fuel","credits")
            a,b = actual["state"],kept["state"]
            _require(all(b[k]<=a[k] for k in limits) and all(b["rig"][k]>=a["rig"][k] for k in resources),
                     "exact.dominance")
            same = dict(b,rig=b["rig"]|{k:a["rig"][k] for k in resources},**{k:a[k] for k in limits})
            _require(a==same and kept_id!=target,"exact.dominance")
            pruned.append((ident,act,kept_id))
    _require(graph.keys()==rows.keys() and (expanded,edges)==(report["expanded_labels"],report["successor_count"]),
             "exact.reachability")
    # Compare canonical complete prefixes after every incoming edge is known.
    paths = {root:()}
    for node in order.static_order():
        for successor,act in graph[node]:
            path = paths[node] + ((canon(act),) if act else ())
            if successor not in paths or path<paths[successor]:
                paths[successor]=path
    for node,act,kept in pruned:
        path = paths[node] + ((canon(act),) if act else ())
        _require(len(paths[kept])<len(path) or paths[kept]<=path,"exact.dominance_prefix")
    if not terminals:
        _require(report["status"]=="NO_ARRIVAL","exact.no_arrival")
    else:
        best = min(terminals,key=lambda k:(*terminals[k][:3],paths[k]))
        _require(report["status"]=="OPTIMAL" and terminals[best][3]==report["optimum"] and
                 paths[best]==tuple(map(canon,report["witness_actions"])),"exact.optimum")
    return True
