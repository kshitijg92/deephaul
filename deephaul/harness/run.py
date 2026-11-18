"""Trusted phase dispatcher and immutable run artifacts. Signing authority is out of process."""
from dataclasses import asdict
from datetime import timedelta
import json
from pathlib import Path
import re
import subprocess
import sys

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate, validate_phase_result

from .budget import atomic_write, digest, instant, locked, store_blob

MODULES = dict(dev="tools.seedsets", acceptance="tools.acceptance", polish="tools.seedsets",
               a7="killtest.a7", preflight="harness.cli_adapters", author="harness.authoring",
               qualify="tools.seedsets", clause1="killtest.killtest", stage_b="harness.step_loop",
               report="killtest.report")


def invalid(reason="invalid_handoff"):
    return dict(status="error", reason=reason, outputs={}, next="none")


def blocked(reason):
    return dict(status="blocked", reason=reason, outputs={}, next="none")


def checked_bytes(base, ref):
    data = (Path(base) / ref["path"]).read_bytes()
    if digest(data) != ref["sha256"]:
        raise ValueError("artifact digest mismatch")
    return data


def document(base, ref):
    data = checked_bytes(base, ref)
    strict_loads(data)
    return json.loads(data)


def archive(root, directory, data, suffix=".json"):
    sha = digest(data)
    path = Path(directory) / (sha + suffix)
    ref = dict(path=str(path), sha256=sha)
    if (root / path).exists():
        checked_bytes(root, ref)
    else:
        atomic_write(root / path, data)
    return ref


def _artifact(base, key, ref, phase):
    if key == "study" or key == "authority" and phase:
        return document(base, ref)
    schema = {"registry": "job_registry", "authority": "job_registry", "seeds": "seed_manifest",
              "jobs": "run_manifest", "authorization": "phase_result_clause1"}.get(key)
    obj = document(base, ref)
    validate(schema or "phase_evidence", obj)
    if schema is None:
        names = [item["name"] for item in obj["files"]]
        if obj["kind"] != key or names != sorted(set(names)):
            raise ValueError("wrong evidence kind or file order")
        for item in obj["files"]:
            checked_bytes(base, item)
    return obj


def dispatch(job, *, runner=subprocess.run):
    """Run a registered phase tool with --job and verify its on-disk and stdout handoff."""
    try:
        validate("phase_job", job)
        base = Path(job["run_dir"]).resolve()
        for key, ref in job["inputs"].items():
            _artifact(base, key, ref, job["phase"])
        path = base / archive(base, "phase_jobs", canon(job))["path"]
        output = base / job["output_path"]
        with locked(base / "locks" / ("phase-" + digest(str(output).encode()))):
            # A stale output from an earlier dispatch must not satisfy this execution.
            output.unlink(missing_ok=True)
            proc = runner([sys.executable, "-m", "deephaul." + MODULES[job["operation"]], "--job", str(path)],
                          stdin=subprocess.DEVNULL, capture_output=True, close_fds=True)
            result = strict_loads(proc.stdout)
            validate_phase_result(job, result)
            if ((proc.returncode == 0) != (result["status"] != "error")
                    or strict_loads(output.read_bytes()) != result):
                return invalid()
            for key, ref in result["outputs"].items():
                _artifact(base, key, ref, job["phase"])
            archive(base, "phase_results", output.read_bytes())
        return result
    except (KeyError, ValueError, OSError, SchemaError, subprocess.SubprocessError):
        return invalid()


def phase_entry(operation, worker, argv=None):
    """Shared producer framing for the two H1 operations."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    arg = parser.parse_args(argv)
    job = None
    try:
        job = strict_loads(arg.job.read_bytes())
        validate("phase_job", job)
        if job["operation"] != operation:
            raise ValueError("unexpected operation")
        for key, ref in job["inputs"].items():
            _artifact(job["run_dir"], key, ref, job["phase"])
        result = worker(job)
        validate_phase_result(job, result)
        for key, ref in result["outputs"].items():
            _artifact(job["run_dir"], key, ref, job["phase"])
    except (KeyError, ValueError, OSError, SchemaError):
        result = invalid()
    data = request_canon(result)
    if isinstance(job, dict) and "run_dir" in job and "output_path" in job:
        atomic_write(Path(job["run_dir"]) / job["output_path"], data)
    sys.stdout.buffer.write(data + b"\n")
    return int(result["status"] == "error")


def _extend(rows, batch):
    validate("job_registry", batch)
    ids = [r["job_id"] for r in batch["rows"]]
    if ids != sorted(set(ids)) or rows.keys() & set(ids):
        raise ValueError("duplicate or unsorted registry jobs")
    combined = rows | {r["job_id"]: r for r in batch["rows"]}
    policies = set()
    b_pairs = set()
    for r in combined.values():
        agent, cfg = r["agent"], r["config"]
        if r["agent_tag"] != "sha256:" + digest(canon(agent)):
            raise ValueError("wrong registered agent digest")
        if r["purpose"] == "stage_b":
            pair = agent.get("cli"), r["seed_ref"]
            if (pair in b_pairs or r["phase"] != 5 or agent["kind"] != "llm_step"
                    or not re.fullmatch(r"heldout:H0(?:[01][0-9]|2[0-5])", r["seed_ref"])
                    or cfg["variant"] != "fog" or cfg["mode"] != "haul"):
                raise ValueError("invalid or duplicate stage B pair")
            b_pairs.add(pair)
        if r["purpose"] in ("policy", "stage_b") or r["grant"]["kind"] == "random":
            key = r["agent_tag"], r["seed_ref"], cfg["variant"], cfg["mode"], r["rollout"]
            if key in policies:
                raise ValueError("duplicate registered policy tuple")
            policies.add(key)
        if r["purpose"] == "planner_replay":
            parent = combined.get(r["replay_of"])
            if (parent is None or parent["replay_of"] is not None or parent["agent"] != agent
                    or parent["seed_ref"] != r["seed_ref"] or agent["kind"] != "planner"
                    or parent["config"]["variant"] == cfg["variant"]
                    or dict(cfg, variant=parent["config"]["variant"]) != parent["config"]):
                raise ValueError("invalid companion replay")
        if agent["kind"] == "llm_step" and r["canary_run_id"] is not None and agent["canary_run_id"] != r["canary_run_id"]:
            raise ValueError("canary registration mismatch")
    if any(row["phase"] != batch["phase"] for row in batch["rows"]):
        raise ValueError("registry phase mismatch")
    return combined


def registry(root, signed_head):
    """Resolve only the head selected by the independent phase commitment."""
    batches = []
    head = signed_head
    seen = set()
    while head is not None:
        if not re.fullmatch("[a-f0-9]{64}", head) or head in seen:
            raise ValueError("invalid registry link")
        seen.add(head)
        batch = document(root, dict(path=f"registries/{head}.json", sha256=head))
        if batch["run_id"] != root.name or digest(canon(batch)) != head:
            raise ValueError("registry identity mismatch")
        batches.append(batch)
        head = batch["parent_sha"]
    rows = {}
    for batch in reversed(batches):
        rows = _extend(rows, batch)
    return rows, seen


def register(root, batch, *, signed_parent, signed_study, membership, commit, authorizing_result=None):
    """commit atomically compare-and-appends at the external authority, before any launch."""
    if batch["run_id"] != root.name or batch["parent_sha"] != signed_parent or batch["prereg_sha"] != signed_study:
        raise ValueError("registry differs from signed authority")
    rows, _ = registry(root, signed_parent)
    _extend(rows, batch)
    for r in batch["rows"]:
        if r["seed_ref"].startswith("heldout:") and (
                signed_study is None or membership.get(r["seed_ref"]) != r["seed_commitment"]):
            raise ValueError("held-out job precedes signed study or admission")
    ref = archive(root, "registries", canon(batch))
    commit("registry", dict(run_id=root.name, parent_sha=signed_parent, registry_sha=ref["sha256"],
                            prereg_sha=signed_study, authorizing_result=authorizing_result))
    return ref


def check_canary(row, bindings, key, run_start, *, renewal=None):
    validate("launcher_key", key)
    key_sha = digest(canon(key))
    expected = row if renewal is None else renewal
    if renewal is not None:
        validate("canary_renewal", renewal)
        if renewal["job_id"] != row["job_id"]:
            raise ValueError("renewal belongs to a different job")
    ordered = [(b["canary_run_id"], b["launcher_key"]) for b in bindings]
    if ordered != sorted(set(ordered)):
        raise ValueError("ambiguous canary index")
    for b in bindings:
        validate("canary_binding", b)
        if (b["canary_run_id"], b["launcher_key"]) == (expected["canary_run_id"], key_sha):
            age = run_start - instant(b["completed_utc"])
            if b["passed"] and key_sha == expected["launcher_key"] and timedelta(0) <= age <= timedelta(days=7):
                return
    raise ValueError("preflight_failed")


def renewal_binding(root, renewal, *, commit):
    validate("canary_renewal", renewal)
    key = store_blob(root, canon(renewal))
    name = "renewal/{job_id}/{first_invocation_id}".format(**renewal)
    ref = dict(name=name, path="blobs/"+key, sha256=key)
    commit("renewal", ref)
    return ref


def freeze_study(root, study, *, q10, acceptance_passed, a7_released, calibration,
                 enabled_checks, projections, frozen_expert, signed_dev, commit):
    """Consume the owner decision and V1's enabled-launcher checks at phase 1."""
    if not acceptance_passed:
        return blocked("acceptance_hold")
    if not a7_released:
        return blocked("a7_hold")
    if not q10 or study.get("q10") != q10:
        return blocked("missing_prereg_evidence")
    validate("q10_decision", q10)
    validate("controller_registration", {k: study[k] for k in ("controller_track", "controller_reason")})
    required = {"frp", "claude", "codex"}
    if study["controller_track"] == "enabled":
        required.update(("controller", "authoring"))
    elif study["selected_scripts"] != ["expert", "expert"]:
        raise ValueError("omitted controller requires both frozen expert scripts")
    if (not all(enabled_checks.get(k) is True for k in required)
            or not all(calibration.get(v) for v in ("claude", "codex"))):
        return blocked("preflight_failed")
    if any(v not in projections or projections[v] > timedelta(days=84) for v in ("claude", "codex")):
        return blocked("operational_hold")
    # Section 9.1 permits opaque study bytes. Name each required design input and pin its exact bytes.
    design = study.get("design", {})
    required_design = {"rules", "constants", "engine", "frp", "launchers", "prompts", "adapters", "killtest",
                       "statistics", "resources", "quota_projection", "seeds", "planners", "bounds", "oc", "preflight"}
    if study["controller_track"] == "enabled":
        required_design.add("controllers")
    if (not required_design <= design.keys() or study.get("dev_authority") != signed_dev
            or not signed_dev or len(study.get("selected_scripts", [])) != 2):
        return blocked("missing_prereg_evidence")
    for artifact in design.values():
        checked_bytes(root, artifact)
    # The study binds B2's frozen implementation and configurations as exact files.
    expert = study.get("expert")
    if not expert or expert != frozen_expert or not {"bundle", "configs"} <= expert.keys():
        return blocked("missing_prereg_evidence")
    for artifact in expert.values():
        checked_bytes(root, artifact)
    data = canon(study)
    dest = root / "prereg.json"
    with locked(root / "locks" / "prereg"):
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError("study already frozen")
        atomic_write(dest, data)
        ref = dict(path="prereg.json", sha256=digest(data))
        commit("study", ref)
    return ref


def failed_k2(seeds):
    rows = {r["logical_ref"]: r for r in seeds["rows"]}
    uncovered = {r["logical_ref"] for r in (seeds["reference_evidence"] or {}).get("uncovered", [])}
    slots = [f"heldout:H{i:03d}" for i in range(26)]
    return [s for s in slots if s in uncovered or s not in rows or rows[s]["qualification"]["status"] != "ok"]


def pin_decision(root, job, result, *, signed_inputs, commit):
    validate_phase_result(job, result)
    if job["operation"] != "clause1" or result["status"] != "ok":
        raise ValueError("successful clause1 result required")
    inputs = {k: v["sha256"] for k, v in job["inputs"].items()}
    if inputs != signed_inputs:
        raise ValueError("decision inputs differ from independent barrier")
    for key, ref in job["inputs"].items():
        _artifact(job["run_dir"], key, ref, job["phase"])
    idx = _artifact(job["run_dir"], "decision", result["outputs"]["decision"], job["phase"])
    basis = document(job["run_dir"], next(r for r in idx["files"] if r["name"] == "basis"))
    validate("decision_basis", basis)
    if (basis["run_id"] != root.name or basis["next"] != result["next"] or basis["phase"] != job["phase"]
            or any(basis[k+"_sha"] != v for k, v in inputs.items())):
        raise ValueError("decision basis mismatch")
    seeds = document(job["run_dir"], job["inputs"]["seeds"])
    if result["next"] == "run_stage_b" and (failed_k2(seeds) or basis["ref_frozen_hash"] is None or
            any(r["ref_frozen_hash"] != basis["ref_frozen_hash"] for r in seeds["rows"][:26])):
        raise ValueError("ineligible stage B basis")
    ref = archive(root, "decisions", canon(result))
    anchor = dict(authorization_sha=ref["sha256"], basis=basis, decision_sha=result["outputs"]["decision"]["sha256"])
    commit("decision", anchor)
    return anchor


def verify_stage_b(root, job, *, signed_decision, signed_registry, signed_study, signed_preflight,
                   allowed_jobs, signed_seeds=None):
    """The job list originates at registration. An operational retry keeps those IDs."""
    validate("phase_job", job)
    if job["operation"] != "stage_b":
        raise ValueError("expected stage B")
    refs = job["inputs"]
    if (refs["preflight"]["sha256"] != signed_preflight
            or refs["seeds"]["sha256"] != (signed_seeds or signed_decision["basis"]["seeds_sha"])
            or refs["authorization"]["sha256"] != signed_decision["authorization_sha"]
            or refs["registry"]["sha256"] != signed_registry or refs["study"]["sha256"] != signed_study):
        raise ValueError("stage B inputs disagree with authority")
    objs = {k: _artifact(job["run_dir"], k, v, job["phase"]) for k, v in refs.items()}
    result, basis = objs["authorization"], signed_decision["basis"]
    rows, chain = registry(root, signed_registry)
    if (result["status"] != "ok" or result["next"] != "run_stage_b" or basis["next"] != result["next"]
            or result["outputs"]["decision"]["sha256"] != signed_decision["decision_sha"]
            or basis["registry_sha"] not in chain or basis["study_sha"] != signed_study
            or objs["registry"]["prereg_sha"] != signed_study or basis["run_id"] != root.name):
        raise ValueError("unauthorized stage B")
    idx = _artifact(job["run_dir"], "decision", result["outputs"]["decision"], basis["phase"])
    if document(job["run_dir"], next(r for r in idx["files"] if r["name"] == "basis")) != basis:
        raise ValueError("decision basis changed")
    seeds = objs["seeds"]
    if (not basis["ref_frozen_hash"] or failed_k2(seeds)
            or any(r["ref_frozen_hash"] != basis["ref_frozen_hash"] for r in seeds["rows"][:26])):
        raise ValueError("K2 reference changed")
    jobs = {k: r for k, r in rows.items() if r["purpose"] == "stage_b"}
    slots = {r["logical_ref"]: r for r in seeds["rows"][:26]}
    for row in jobs.values():
        slot = slots.get(row["seed_ref"])
        if (slot is None or slot["seed_commitment"] != row["seed_commitment"] or row["phase"] != 5
                or row["agent"]["kind"] != "llm_step" or row["config"]["variant"] != "fog"
                or row["config"]["mode"] != "haul" or row["grant"]["kind"] != "ordinary"):
            raise ValueError("stage B job differs from the registered K2 cohort")
    if set(jobs) != set(allowed_jobs):
        raise ValueError("stage B jobs differ from registration")
    return jobs


def check_reference_jobs(seed, rows, episodes, validated):
    """Bind each frozen cold job and both replay tips to independently validated jobs."""
    by_id = {}
    for run in seed["planner_runs"]:
        validate("planner_run", run)
        primary = rows[run["job_id"]]
        if primary["agent"]["kind"] != "planner" or primary["seed_ref"] != seed["logical_ref"]:
            raise ValueError("planner source mismatch")
        result = run["result"]
        if (primary["replay_of"] is not None or run["job_id"] in by_id
                or result["code_hash"] != primary["agent"]["code_sha256"]
                or any(result[k] != run[k] for k in ("objective", "schedule", "search_seed"))
                or run["checkpoint_parent_sha"] != result["checkpoint_parent_sha"] or
                any(run[k] != primary["agent"][a] for k, a in (("planner", "name"), ("objective", "objective"),
                    ("phase", "phase"), ("budget_s", "budget_s"), ("search_seed", "search_seed")))):
            raise ValueError("planner provenance mismatch")
        for v, replay in run["replays"].items():
            job_id = replay["job_id"]
            row, entry = rows[job_id], episodes[job_id]
            if (entry["final_hash"] != replay["final_hash"] or entry["log"] != replay["log"]
                    or validated[job_id]["log"] != replay["log"]
                    or validated[job_id]["status"] != "valid_final" or validated[job_id]["ok"] is not True
                    or row["config"]["variant"] != v or digest(canon(row["config"])) != replay["config_hash"]):
                raise ValueError("unvalidated planner replay")
            if v == primary["config"]["variant"]:
                if (job_id, replay["log"], replay["final_hash"], replay["initial_state_hash"]) != (
                    run["job_id"], run["log"], run["log_final_hash"], result["initial_state_hash"]):
                    raise ValueError("planner primary replay mismatch")
            elif row["replay_of"] != run["job_id"]:
                raise ValueError("planner companion replay mismatch")
        by_id[run["job_id"]] = run
    if seed["cold_jobs"] is not None:
        for slot, job_id in seed["cold_jobs"].items():
            run = by_id[job_id]
            if run["objective"] != "haul" or run["planner"] != {"pa": "P_A", "pb": "P_B"}[slot[:2]]:
                raise ValueError("wrong retained cold planner")
            if run["phase"] not in ("cold", "audit") or slot.endswith("standard") and run["schedule"] != "standard":
                raise ValueError("wrong standard cold job")


def seal(root, metadata, *, ledger, signed_registry, signed_authority, log_paths, commit):
    """Anchor a ledger prefix and episode index. Validate all grant links before signing."""
    rows, chain = registry(root, signed_registry)
    head = document(root, dict(path=f"registries/{signed_registry}.json", sha256=signed_registry))
    if head["prereg_sha"] is not None:
        if head["prereg_sha"] != signed_authority:
            raise ValueError("wrong manifest authority")
    elif (signed_authority not in chain or document(root, dict(path=f"registries/{signed_authority}.json",
            sha256=signed_authority))["parent_sha"] is not None):
        raise ValueError("wrong manifest authority")
    episodes, seen, links = [], set(), {}
    for path in log_paths:
        records = (root / path).read_bytes().splitlines()
        header, final = strict_loads(records[0]), strict_loads(records[-1])
        row = rows[header["job_id"]]
        if (header["rec"] != "header" or header["run_id"] != root.name or row["job_id"] in seen
                or any(header[k] != row[k] for k in ("agent", "config", "seed_ref", "seed_commitment"))
                or final["rec"] not in ("final", "attempt_final")):
            raise ValueError("unregistered or unclosed episode")
        seen.add(row["job_id"])
        for line in records[1:]:
            rec = strict_loads(line)
            for a in rec.get("attempts", ()):
                n = a["invocation_id"]
                if n in links:
                    raise ValueError("duplicate attempt link")
                purpose = "probe" if rec["rec"] == "probe" else "step"
                i = rec["calls"] + 1 if rec["rec"] == "attempt_final" else rec["i"]
                links[n] = (row["job_id"], purpose, i, a)
        eid = header["episode_id"]
        sidecar = root / "metrics" / (eid+".json")
        metrics_sha = None
        if sidecar.exists():
            data = sidecar.read_bytes()
            metrics = strict_loads(data)
            if metrics["episode_id"] != eid or metrics["final_hash"] != final["hash"]:
                raise ValueError("metrics belong to another episode")
            metrics_sha = digest(data)
        episodes.append(dict(job_id=row["job_id"], episode_id=eid, agent_tag=row["agent_tag"],
                             seed_ref=row["seed_ref"], variant=row["config"]["variant"], mode=row["config"]["mode"],
                             rollout=row["rollout"], log=str(path), metrics_sha=metrics_sha, final_hash=final["hash"],
                             status=final.get("reason", "final")))
    with ledger.transaction():
        if ledger.finishes.keys() != ledger.grants.keys():
            raise ValueError("unfinished invocation at barrier")
        expected = {n: (g["job_id"], g["purpose"], g["i"], ledger.finishes[n]["attempt"])
                    for n, g in ledger.grants.items() if g["purpose"] in ("step", "probe")}
        for n in expected:
            grant = ledger.grants[n]
            row = rows[grant["job_id"]]
            if grant["seed_ref"] != row["seed_ref"] or grant["vendor"] != row["agent"]["cli"]:
                raise ValueError("invocation differs from registered episode")
        if request_canon(list(sorted(links.items()))) != request_canon(list(sorted(expected.items()))):
            raise ValueError("episode attempts do not reconcile with ledger")
        prefix = archive(root, "ledgers", ledger.path.read_bytes(), ".jsonl")
        counts = ledger.counts.copy()
    manifest = dict(metadata, schema="deephaul.run/0.2", run_id=root.name, registry_sha=signed_registry,
                    prereg_sha=signed_authority, episodes=sorted(episodes, key=lambda e:e["job_id"]),
                    ledger_sha=prefix["sha256"], invocations=dict(stage_b_reserved=counts["action"]+counts["probe"],
                    shared_reserved=counts["shared"], preflight_reserved=counts["preflight"]))
    validate("run_manifest", manifest)
    data = canon(manifest)
    ref = archive(root, "manifests", data)
    commit("manifest", dict(run_id=root.name, authority_sha=signed_authority, registry_sha=signed_registry,
                            manifest_sha=ref["sha256"], ledger_sha=prefix["sha256"]))
    atomic_write(root / "manifest.json", data)
    return ref


def evaluation(perform, *, completed_b=False, extended=False):
    """Drive reached looks. perform supplies signed jobs, seals and validates each sub-batch."""
    phase = 5 if completed_b else 4
    while True:
        decision = perform(phase, "clause1")
        if decision["status"] != "ok":
            return decision
        if decision["next"] == "finish":
            return perform(5, "report")
        if decision["next"] == "extend_k1":
            if extended:
                raise ValueError("K1x already reached")
            extended = True
            work = [(4, "qualify"), (4, "collect"), (4, "polish")]
        elif decision["next"] == "run_stage_b" and not completed_b:
            work = [(5, "stage_b"), (5, "polish")]
            completed_b = True
        else:
            raise ValueError("unexpected or repeated B authorization")
        for p, operation in work:
            result = perform(p, operation)
            if result["status"] != "ok":
                if result["reason"] == "integrity_failure":
                    break  # The signed invalid report is input to the global validity gate.
                return result
        phase = 5 if completed_b else 4


def collect_batch(*, register_jobs, execute, seal_batch, validate_batch, consume):
    authority = register_jobs()
    executed = execute(authority)
    barrier = seal_batch(authority, executed)
    reports = validate_batch(barrier)
    return consume(barrier, reports)


def study_sequence(perform, *, controllers_enabled, review_a8):
    """Barrier callbacks handle local H1 stages and dispatch named producer operations."""
    sequence = [(0, op) for op in ("dev", "acceptance", "expert_freeze", "dev_convergence",
                "frp_selection", "collect", "polish", "a7", "preflight")]
    if controllers_enabled:
        sequence.append((0, "author"))
    sequence.extend(((0, "script_selection"), (0, "polish"), (0, "a7"), (1, "preregister"),
                     (2, "admit"), (2, "qualify"), (3, "commit"), (4, "collect"), (4, "polish")))
    for phase, op in sequence:
        result = perform(phase, op)
        if result["status"] != "ok":
            if phase == 4 and result["reason"] == "integrity_failure":
                break
            return result
        if op == "acceptance":
            decision = review_a8(result)
            if decision is None:
                return blocked("missing_prereg_evidence")
            validate("q10_decision", decision)
    return evaluation(perform)


def stage_grant_check(jobs, *, bindings, launcher, run_start, check_settings, now, renewals=()):
    """Check the actual launcher under the run lock, including any signed renewal."""
    def check(job_id, seed_ref, vendor, account, model, effort, config, invocation_id):
        row = jobs[job_id]
        agent = row["agent"]
        key = launcher(job_id)
        if (row["seed_ref"] != seed_ref or row["config"] != asdict(config)
                or row["purpose"] != "stage_b" or agent["kind"] != "llm_step"
                or (vendor, model, effort) != (agent["cli"], agent["model"], agent["effort"])
                or (account, model, effort) != (key["account"], key["model"], key["effort"])):
            raise ValueError("launch differs from registered settings")
        check_settings(row, key)
        active = [r for r in renewals if r["job_id"] == job_id and r["first_invocation_id"] <= invocation_id]
        renewal = max(active, key=lambda r: r["first_invocation_id"], default=None)
        check_canary(row, bindings, key, run_start if renewal is None else now(), renewal=renewal)
    return check


def standard_cold_jobs(seed_refs, rung, *, advancing=False):
    """Expand the adopted schedule. Check-0 escalations are separate registered audit jobs."""
    if rung not in (600, 1200, 2400):
        raise ValueError("unknown standard Haul rung")
    for ref in seed_refs:
        witness = ref.startswith("dev:") and 32 <= int(ref[4:]) <= 63
        if witness and advancing:
            continue
        for planner in ("P_A", "P_B"):
            yield ref, planner, 60 if witness else rung
