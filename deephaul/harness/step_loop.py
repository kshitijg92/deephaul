"""Trusted step-play parent. The RPC service alone owns the episode and its log."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import timedelta
import subprocess
import sys
from threading import Lock

from deephaul.core.canon import request_canon, strict_loads
from deephaul.core.parse import parse_envelope
from deephaul.core.types import Config
from deephaul.schemas.validate import validate

from .budget import (QuotaPause, atomic_write, digest, instant, interrupted, locked,
                     read_blob, retire, store_blob, utc)
from .cli_adapters import AttemptResult
from .prompts import build_prompt


def _probe_provider(probes):
    if probes is None:
        # SHIM(H2): lazy production binding; wave 1 injects C0's ProbeOps.
        from . import probes
    return probes


def checked_rpc(rpc, method, params):
    stem = "rpc_" + method.replace(".", "_")
    frame = dict(jsonrpc="2.0", id=1)
    validate(stem + "_request", dict(frame, method=method, params=params))
    result = rpc(method, params)
    validate(stem + "_result", dict(frame, result=result))
    return result


class RpcError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@contextmanager
def server_rpc(root, registry_sha, *, started_utc, engine_git, heldout_manifest=None, salt_file=None):
    """Open the trusted S1 stdio transport under the independently committed head."""
    argv = [sys.executable, "-B", "-m", "deephaul.server.main", "--role", "harness",
            "--run-dir", str(root), "--run-id", root.name, "--registry-sha", registry_sha,
            "--started-utc", started_utc, "--engine-git", engine_git]
    if (heldout_manifest is None) != (salt_file is None):
        raise ValueError("held-out membership and salt must be supplied together")
    if heldout_manifest is not None:
        argv.extend(["--heldout-manifest", str(heldout_manifest), "--salt-file", str(salt_file)])
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True) as server:
        sequence = 0
        pipe = Lock()

        def exchange(method, params):
            nonlocal sequence
            sequence += 1
            frame = dict(jsonrpc="2.0", id=sequence, method=method, params=params)
            server.stdin.write(request_canon(frame) + b"\n")
            server.stdin.flush()
            line = server.stdout.readline()
            if not line.endswith(b"\n"):
                raise ConnectionError("incomplete S1 response")
            reply = strict_loads(line)
            if reply.get("id") != sequence or reply.get("jsonrpc") != "2.0":
                raise ValueError("unmatched S1 response")
            if "error" in reply:
                validate("rpc_error", reply)
                raise RpcError(**reply["error"])
            validate("rpc_" + method.replace(".", "_") + "_result", reply)
            return reply["result"]

        def rpc(method, params):
            with pipe:
                return exchange(method, params)

        try:
            yield rpc
        finally:
            server.stdin.close()
            if server.wait() and sys.exc_info()[0] is None:
                raise ChildProcessError("S1 exited unsuccessfully")


def action_submission(episode_id, i, provenance, notes, config):
    parsed = parse_envelope(provenance["raw"], config)
    updated = notes if parsed["notes"] is None else parsed["notes"]
    return dict(episode_id=episode_id, i=i, action=parsed["action"],
                provenance=dict(provenance, valid=parsed["valid"], notes_sha=digest(updated.encode())))


def _save(path, schema, obj):
    validate(schema, obj)
    atomic_write(path, request_canon(obj))


def _load(path, schema):
    obj = strict_loads(path.read_bytes())
    validate(schema, obj)
    return obj


class StepLoop:
    """One registered job. advance() resumes one durable action or diagnostic at a time.

    now() supplies UTC and the scheduler waits until the returned wakeup. The caller
    injects an offline invoke(system,user), either a captured attempt or accepted
    CallProvenance. A held-out worker also needs its independently bound grant check.
    """
    def __init__(self, *, rpc, probes=None, forecasts, invoke, journal, now, job_id, seed_ref,
                 vendor, account, model, effort, config, template, rules, actions,
                 preflight=False, quota_costs=None, authorize=None, expose=None, timeout_s=600):
        if timeout_s < 600:
            raise ValueError("per-call timeout below 600 seconds")
        self.timeout_ms = timeout_s * 1000
        self.rpc = rpc
        self.probes = _probe_provider(probes)
        self.forecasts = forecasts
        self.invoke = invoke
        self.journal = journal
        self.root = journal.root
        self.now = now
        self.job_id, self.seed_ref = job_id, seed_ref
        self.vendor, self.account, self.model, self.effort = vendor, account, model, effort
        self.config = config if isinstance(config, Config) else Config(**config)
        self.template, self.rules, self.actions = template, rules, actions
        self.preflight, self.costs = preflight, quota_costs
        self.authorize, self.expose = authorize, expose
        for data in (template, rules, actions):
            store_blob(self.root, data)

    def call(self, method, **params):
        return checked_rpc(self.rpc, method, params)

    def _new(self, cursor, kind, path):
        obs = cursor["observation"]
        payload = forecasts = None
        if kind == "probe":
            payload = self.probes.build_payload(self.probes.choose_seq(obs))
            prior, expert = self.forecasts(obs, payload)
            forecasts = dict(prior_forecast=prior, expert_forecast=expert)
        system, user = build_prompt(self.template, self.rules, self.actions, cursor["notes"],
                                    cursor["history"], obs, self.config, payload)
        pending = dict(job_id=self.job_id, episode_id=cursor["episode_id"], kind=kind,
                       i=cursor["calls"] + (kind == "step"), notes=cursor["notes"],
                       system_sha=store_blob(self.root, system), user_sha=store_blob(self.root, user),
                       invocation_ids=[], active_ms=0, active_since=utc(self.now()), paused_until=None,
                       accepted=None, forecasts=forecasts, pending_probe=None)
        _save(path, "pending_call", pending)
        return pending

    def _reconcile(self, path, pending):
        ledger = self.journal
        with ledger.transaction():
            ids = list(ledger.requests[self.job_id, pending["kind"], pending["i"]])
        if pending["invocation_ids"] != ids[:len(pending["invocation_ids"])]:
            raise ValueError("pending call contradicts durable ledger")
        pending["invocation_ids"] = ids
        for ordinal, n in enumerate(ids, 1):
            grant = ledger.grants[n]
            if any(grant[k] != pending[k] for k in ("system_sha", "user_sha")) or grant["attempt"] != ordinal:
                raise ValueError("grant contradicts pending prompt")
            if (grant["vendor"], grant["account"], grant["seed_ref"]) != (self.vendor, self.account, self.seed_ref):
                raise ValueError("grant identity mismatch")
            spool = path.with_name(f"inv-{n}.json")
            if spool.exists():
                row = _load(spool, "completion_spool")
                if row["finish"]["invocation_id"] != n:
                    raise ValueError("wrong completion spool")
                ledger.finish(row["finish"])
                if row["accepted"] is not None:
                    pending["accepted"] = row["accepted"]
                _save(path, "pending_call", pending)
                retire(spool)
            elif n not in ledger.finishes:
                ledger.finish(interrupted(grant))
        if ids and ledger.finishes[ids[-1]]["attempt"]["outcome"] == "ok" and pending["accepted"] is None:
            raise ValueError("finished acceptance missing from pending call and spool")
        _save(path, "pending_call", pending)
        return [ledger.finishes[n]["attempt"] for n in ids]

    def _measure(self, system, user):
        try:
            result = self.invoke(system, user)
        except (TimeoutError, OSError, UnicodeError) as exc:
            disposition = "timeout" if isinstance(exc, TimeoutError) else "transport"
            return AttemptResult(disposition, None, None, None, None, 0, None, None, None,
                                 dict(error=type(exc).__name__))
        if isinstance(result, dict):  # E-004 accepted-output injection boundary
            outcome = "ok" if (result["effort"] == self.effort and result["system_sha"] == digest(system)
                               and result["user_sha"] == digest(user)
                               and result["prompt_bytes"] == len(system) + len(user)) else "acceptance"
            result = AttemptResult(outcome, result["raw"], result["model_reported"], result["stdout_sha"],
                                   result["exit_code"], result["latency_ms"], result["tokens"],
                                   result["overhead_tokens"], result["quota"], dict(source="accepted_provenance"),
                                   result["tool_attempts"], result["cred_rewritten"], system, user)
        if result.outcome == "ok":
            if result.model_reported != self.model:
                return replace(result, outcome="model_changed")
            if result.tool_attempts:
                return replace(result, outcome="tool_attempt")
            if result.exit_code != 0 or result.raw is None or (system, user) != (
                    result.delivered_system, result.delivered_user):
                return replace(result, outcome="acceptance")
        return result

    def _completion(self, p, grant, earlier, result, started):
        finish = self.journal.completion(grant, result, started, self.now())
        accepted = None
        if result.outcome == "ok":
            if p["kind"] == "probe":
                accepted = dict(method="probe.answer", params=dict(raw=result.raw, tokens=result.tokens))
            else:
                provenance = dict(raw=result.raw, stdout_sha=result.stdout_sha,
                                  system_sha=p["system_sha"], user_sha=p["user_sha"],
                                  prompt_bytes=finish["system_bytes"] + finish["user_bytes"],
                                  effort=self.effort, exit_code=result.exit_code, tool_attempts=result.tool_attempts,
                                  overhead_tokens=result.overhead_tokens, quota=result.quota,
                                  cred_rewritten=result.cred_rewritten, tokens=result.tokens,
                                  usage_missing=result.tokens is None, latency_ms=result.latency_ms,
                                  retries=sum(x["outcome"] != "quota" for x in earlier),
                                  model_reported=result.model_reported, attempts=[*earlier, finish["attempt"]], runner=None)
                accepted = dict(method="harness.act", params=action_submission(
                    p["episode_id"], p["i"], provenance, p["notes"], self.config))
        return dict(finish=finish, accepted=accepted)

    def _deliver(self, path, p, cursor, attempts):
        eid = p["episode_id"]
        if p["kind"] == "step":
            params = p["accepted"]["params"]
            if params["episode_id"] != eid or params["i"] != p["i"]:
                raise ValueError("accepted action belongs to another cursor")
            result = self.call("harness.act", **params)
            if cursor["calls"] == p["i"]:
                if (result["observation"] != cursor["observation"] or cursor["history"][-1] != result["reply"]
                        or digest(cursor["notes"].encode()) != params["provenance"]["notes_sha"]):
                    raise ValueError("cached action and resume cursor disagree")
        else:
            if p["pending_probe"] is None:
                obs = cursor["observation"]
                seq = self.probes.choose_seq(obs)
                payload = self.probes.build_payload(seq)
                response = p["accepted"]["params"]
                answers = self.probes.parse_answer(response["raw"])
                truth = self.call("harness.probe_truth", episode_id=eid, seq=seq)
                p["pending_probe"] = dict(i=p["i"], tick=obs["status"]["tick"], seq=seq, payload=payload,
                                          user_sha=p["user_sha"], **response, answers=answers, truth=truth,
                                          scores=self.probes.score(answers, truth), attempts=attempts, **p["forecasts"])
                _save(path, "pending_call", p)
            result = self.call("harness.log_probe", episode_id=eid, record=p["pending_probe"])
        retire(path)
        return dict(status=p["kind"], result=result)

    def _exhaust(self, path, p, cursor, attempts, detail):
        if p["kind"] == "probe":
            p["accepted"] = dict(method="probe.answer", params=dict(raw=None, tokens=None))
            _save(path, "pending_call", p)
            return self._deliver(path, p, cursor, attempts)
        params = dict(episode_id=p["episode_id"], reason="harness_error", detail=detail, attempts=attempts)
        abort = path.with_suffix(".abort.json")
        atomic_write(abort, request_canon(params))
        self.call("harness.abort", **params)
        retire(path)
        retire(abort)
        return dict(status="harness_error")

    def _try(self, path, p, cursor, attempts):
        now = self.now()
        calendar = None
        if not self.preflight and self.journal.first_b:
            calendar = self.journal.first_b + timedelta(days=84)
        if calendar and now >= calendar:
            return self._exhaust(path, p, cursor, attempts, "calendar stop")
        failed = sum(a["outcome"] != "quota" for a in attempts)
        # Restore quota timing from the finish even if the process died before checkpointing.
        evidence = {}
        if attempts:
            finish = self.journal.finishes[attempts[-1]["invocation_id"]]
            if finish["evidence_sha"] and attempts[-1]["outcome"] in ("quota", "crash", "transport",
                                                                      "timeout", "acceptance", "refusal",
                                                                      "model_changed", "tool_attempt"):
                retained = read_blob(self.root, finish["evidence_sha"])
                try:
                    details = strict_loads(retained)
                except ValueError:
                    details = None
                if isinstance(details, dict):
                    evidence = details
        if evidence.get("paused_until") and p["active_since"] and instant(p["active_since"]) < instant(evidence["paused_until"]):
            self._pause(p, instant(evidence["finished_utc"]), instant(evidence["paused_until"]))
        if p["paused_until"]:
            wake = instant(p["paused_until"])
            if wake > now:
                _save(path, "pending_call", p)
                return dict(status="paused", until=utc(min(wake, calendar) if calendar else wake))
            p.update(paused_until=None, active_since=utc(wake))
        if not p["active_since"]:
            p["active_since"] = utc(now)
        deadline = instant(p["active_since"]) + timedelta(milliseconds=7200000-p["active_ms"])
        if failed >= 12 or now >= deadline:
            return self._exhaust(path, p, cursor, attempts, "action attempt limit" if failed >= 12 else "active time limit")
        if attempts and attempts[-1]["outcome"] != "quota":
            last = self.journal.grants[attempts[-1]["invocation_id"]]["reserved_utc"]
            wake = instant(evidence.get("finished_utc", last)) + timedelta(seconds=min(600, 2 ** (failed-1)))
            if wake > now:
                return dict(status="retry", until=utc(min(wake, deadline, calendar or deadline)))
        system, user = (read_blob(self.root, p[k]) for k in ("system_sha", "user_sha"))
        before_grant = None
        if self.seed_ref.startswith("heldout:"):
            if self.authorize is None or self.expose is None:
                raise ValueError("missing independent stage B authorization or exposure recorder")
            def before_grant(invocation_id):
                self.authorize(self.job_id, self.seed_ref, self.vendor, self.account, self.model, self.effort,
                               self.config, invocation_id)
        _save(path, "pending_call", p)
        try:
            grant = self.journal.reserve(now=now, purpose=p["kind"], vendor=self.vendor, account=self.account,
                                         job_id=self.job_id, seed_ref=self.seed_ref, i=p["i"],
                                         system_sha=p["system_sha"], user_sha=p["user_sha"],
                                         preflight=self.preflight, costs=self.costs, before_grant=before_grant)
        except QuotaPause as pause:
            self._pause(p, now, pause.until)
            _save(path, "pending_call", p)
            return dict(status="paused", until=utc(min(pause.until, calendar) if calendar else pause.until))
        if grant is None:
            return self._exhaust(path, p, cursor, attempts, "action reservation denied")
        p["invocation_ids"].append(grant["invocation_id"])
        _save(path, "pending_call", p)
        if before_grant is not None:
            self.expose(self.seed_ref)
        started = self.now()
        result = self._measure(system, user)
        calendar = None if self.preflight else self.journal.first_b + timedelta(days=84)
        if (result.latency_ms > self.timeout_ms or self.now() > deadline
                or calendar is not None and self.now() >= calendar):
            result = replace(result, outcome="timeout")
        spool = self._completion(p, grant, attempts, result, started)
        spool_path = path.with_name(f"inv-{grant['invocation_id']}.json")
        _save(spool_path, "completion_spool", spool)
        self.journal.finish(spool["finish"])
        p["accepted"] = spool["accepted"]
        _save(path, "pending_call", p)
        retire(spool_path)
        attempts = [*attempts, spool["finish"]["attempt"]]
        if p["accepted"]:
            return self._deliver(path, p, cursor, attempts)
        return self._try(path, p, cursor, attempts)

    @staticmethod
    def _pause(p, at, until):
        if p["active_since"]:
            elapsed = at - instant(p["active_since"])
            p["active_ms"] += max(0, elapsed // timedelta(milliseconds=1))
        p.update(active_since=None, paused_until=utc(until))

    def advance(self, episode_id):
        """Reconcile against the committed server cursor before every new intent."""
        validate("rpc_episode_resume_request", dict(jsonrpc="2.0", id=1, method="episode.resume",
                 params=dict(episode_id=episode_id, run_id=self.root.name)))
        path = self.root / "pending" / (episode_id + ".json")
        with locked(self.root / "locks" / digest(self.job_id.encode())):
            abort = path.with_suffix(".abort.json")
            if abort.exists():
                self.call("harness.abort", **strict_loads(abort.read_bytes()))
                retire(path)
                retire(abort)
                return dict(status="harness_error")
            try:
                cursor = self.call("episode.resume", run_id=self.root.name, episode_id=episode_id)
            except Exception as exc:
                if getattr(exc, "code", None) == -32004:
                    return dict(status="harness_error")
                raise
            calls = cursor["calls"]
            if cursor["episode_id"] != episode_id or cursor["observation"]["status"]["calls_used"] != calls:
                raise ValueError("invalid resume cursor")
            if path.exists():
                p = _load(path, "pending_call")
                if (p["job_id"], p["episode_id"]) != (self.job_id, episode_id):
                    raise ValueError("pending job mismatch")
                valid_cursor = (calls == p["i"] if p["kind"] == "probe" else calls in (p["i"]-1, p["i"]))
                if not valid_cursor:
                    raise ValueError("stale pending index")
            elif cursor["done"]:
                return dict(status="final", result=self.call("episode.finalize", episode_id=episode_id))
            else:
                tick = cursor["observation"]["status"]["tick"]
                due = self.probes.due(tick, tick, calls, True, "step")
                kind = "probe" if due and cursor["last_probe_i"] != calls else "step"
                p = self._new(cursor, kind, path)
            attempts = self._reconcile(path, p)
            if p["accepted"] or p["pending_probe"]:
                if p["kind"] == "probe" and (p["i"] != calls or p["notes"] != cursor["notes"]):
                    raise ValueError("retained probe does not match public cursor")
                return self._deliver(path, p, cursor, attempts)
            if cursor["done"] or (p["kind"] == "step" and calls == p["i"]):
                raise ValueError("server advanced without retained output")
            if p["notes"] != cursor["notes"] or (p["kind"] == "probe" and cursor["last_probe_i"] == calls):
                raise ValueError("pending notes or probe contradict resume cursor")
            return self._try(path, p, cursor, attempts)

    def start(self, row):
        """Idempotently open the registered job; the original episode ID survives restarts."""
        validate("job_row", row)
        agent = row["agent"]
        if (row["job_id"] != self.job_id or row["seed_ref"] != self.seed_ref
                or row["config"] != asdict(self.config) or agent["kind"] != "llm_step"
                or (agent["cli"], agent["model"], agent["effort"]) != (self.vendor, self.model, self.effort)):
            raise ValueError("driver differs from registered job")
        system, _ = build_prompt(self.template, self.rules, self.actions, "", [], {}, self.config)
        blobs = (self.template, self.rules, self.actions, system)
        fields = ("prompt_template_sha", "rules_sha", "actions_sha", "system_sha")
        if any(digest(data) != agent[k] for k, data in zip(fields, blobs)):
            raise ValueError("prompt differs from registration")
        return self.call("episode.start", run_id=self.root.name, job_id=self.job_id, config=row["config"],
                         seed_ref=self.seed_ref, agent=agent)["episode_id"]

    def run(self, episode_id, *, wait_until):
        while True:
            result = self.advance(episode_id)
            if result["status"] in ("final", "harness_error"):
                return result
            if "until" in result:
                wait_until(instant(result["until"]))


def stage_b(job, *, root, authority, prepare, collect, seal):
    """Consume the independent authorization before preparing any registered B episode."""
    from .run import verify_stage_b
    jobs = verify_stage_b(root, job, **authority)
    for row in jobs.values():
        # prepare uses idempotent episode.start on the exact registered row.
        collect(row, prepare(row))
    outputs = seal()
    return dict(status="ok", reason=None, outputs=outputs, next="none")


def main(argv=None, *, supervisor=None):
    from .run import blocked, phase_entry
    return phase_entry("stage_b", supervisor or (lambda job: blocked("operational_hold")), argv)


if __name__ == "__main__":
    raise SystemExit(main())
