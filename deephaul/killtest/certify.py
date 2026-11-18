"""Read sealed evidence and qualify the empirical planner reference (§4.10, §6.4)."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import file_digest, sha256
from math import inf
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import NamedTemporaryFile

from deephaul.core.canon import canon, log_record_hash, log_record_loads, ordinary_canon, ordinary_loads, strict_loads
from deephaul.schemas.validate import SchemaError, validate, validate_audit_link, validate_phase_result


class IntegrityError(ValueError):
    """Evidence does not match its independent commitment."""


class DigestError(ValueError):
    """A named file differs from the exact bytes committed by its producer."""


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def digest(value):
    return sha256(canon(value)).hexdigest()


def read_bytes(path, expected):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise DigestError(f"digest mismatch: {path}")
    return raw


def decoded(raw):
    return ordinary_loads(raw)


def addressed(root, producer, sha, schema=None):
    raw = read_bytes(root / "evidence" / producer / f"{sha}.json", sha)
    obj = decoded(raw)
    require(raw == canon(obj), "noncanonical evidence")
    if schema:
        validate(schema, obj)
    return obj


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def publish(root, value):
    raw = canon(value)
    sha = sha256(raw).hexdigest()
    path = Path("evidence/v2") / f"{sha}.json"
    atomic_write(root / path, raw)
    return {"path": str(path), "sha256": sha}


class EvidenceFiles(dict):
    """Decoded documents together with their authenticated index and exact file identities."""

    def __init__(self, root, index, kind):
        super().__init__()
        validate("phase_evidence", index)
        require(index["kind"] == kind, "wrong evidence index kind")
        names = [f["name"] for f in index["files"]]
        require(names == sorted(set(names)), "duplicate or unordered evidence names")
        self.index = index
        self.digests = {}
        self.audit_index_path = None
        for ref in index["files"]:
            name = ref["name"]
            if kind == "evidence" and name == "audit_evidence":
                # E-011 evaluates unavailable external proofs at the certification barrier.
                self.audit_index_path = root / ref["path"]
                continue
            raw = read_bytes(root / ref["path"], ref["sha256"])
            if kind == "evidence" and name in ("validity", "operations", "bound_controls", "frp_offline_controls", "strength"):
                validate(name, strict_loads(raw))
            self.digests[name] = ref["sha256"]
            self[name] = decoded(raw)


def index_files(root, index, kind):
    return EvidenceFiles(root, index, kind)


def phase_main(operation, handler):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = None
    try:
        job = decoded(args.job.read_bytes())
        validate("phase_job", job)
        require(job["operation"] == operation, "wrong operation")
        root = Path(job["run_dir"])
        inputs = {}
        for key, ref in job["inputs"].items():
            raw = read_bytes(root / ref["path"], ref["sha256"])
            inputs[key] = strict_loads(raw) if key == "study" else decoded(raw)
        files, next_step, hold = handler(root, job, inputs)
        outputs = {}
        if files:
            entries = [dict(name=k, **publish(root, value)) for k, value in sorted(files.items())]
            kind = {"a7":"a7", "clause1":"decision", "report":"report"}[operation]
            outputs[kind] = publish(root, dict(schema="deephaul.phase_evidence/0.2", kind=kind, files=entries))
        result = dict(status="blocked" if hold else "ok", reason=hold, outputs=outputs, next=next_step)
        validate_phase_result(job, result)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        result = dict(status="error", reason="invalid_handoff", outputs={}, next="none")
    raw = canon(result)
    if isinstance(job, dict) and "output_path" in job:
        atomic_write(Path(job["run_dir"]) / job["output_path"], raw)
    print(raw.decode())
    return int(result["status"] == "error")


def registry_rows(root, head, registry_sha, authority_sha):
    rows, batch, sha = {}, head, registry_sha
    batches = []
    while True:
        validate("job_registry", batch)
        require(digest(batch) == sha and batch["run_id"] == head["run_id"], "registry chain mismatch")
        require(batch["prereg_sha"] == (None if batch["phase"] == 0 else authority_sha), "prereg mismatch")
        ids = [r["job_id"] for r in batch["rows"]]
        require(ids == sorted(set(ids)), "registry rows not sorted and unique")
        batches.append(batch)
        parent = batch["parent_sha"]
        if parent is None:
            if head["phase"] == 0:
                require(sha == authority_sha, "uncommitted dev registry")
            break
        child = batch
        batch = decoded(read_bytes(root / "registries" / f"{parent}.json", parent))
        # A post-B extension has phase 4 again. Only study authority is monotonic.
        require(child["prereg_sha"] is not None or batch["prereg_sha"] is None, "registry authority changed")
        sha = parent
    for batch in reversed(batches):
        for r in batch["rows"]:
            key = r["job_id"]
            require(key not in rows and r["phase"] == batch["phase"], "duplicate job or wrong phase")
            require(r["agent_tag"] == "sha256:"+digest(r["agent"]), "agent tag mismatch")
            rows[key] = r
        for r in batch["rows"]:
            if r["purpose"] == "planner_replay":
                p = rows.get(r["replay_of"])
                require(p and p["agent"]["kind"] == "planner" and p["replay_of"] is None
                        and r["seed_ref"] == p["seed_ref"] and r["agent"] == p["agent"]
                        and p["config"]["variant"] != r["config"]["variant"]
                        and dict(r["config"], variant=p["config"]["variant"]) == p["config"],
                        "companion registry mismatch")
            else:
                require(r["replay_of"] is None, "unexpected replay parent")
    return rows


@dataclass
class Episode:
    job: dict
    entry: dict
    header: dict
    steps: list
    probes: list
    tail: dict
    metrics: dict | None = None

    @property
    def haul(self):
        return self.tail.get("haul")

    @property
    def arrived(self):
        return self.tail.get("outcome") == "arrived"

    @property
    def actions(self):
        return [s["parsed"] for s in self.steps]


def validated_episode(root, job, entry, files, run_id):
    key = job["job_id"]
    report = files.get("validation/" + key)
    status = "valid_final" if entry["status"] == "final" else "valid_missing"
    require(report and set(report)=={"ok","status","first_divergence","checks","log"} and report["ok"] is True and report["status"] == status
            and report["first_divergence"] is None and report["log"] == entry["log"]
            and report["checks"] > 0, f"no valid replay: {key}")
    for k in ("job_id", "agent_tag", "seed_ref", "rollout"):
        require(entry[k] == job[k], "manifest job mismatch: " + k)
    require(all(entry[k] == job["config"][k] for k in ("mode", "variant")), "manifest config mismatch")
    hdr = tail = None
    steps, probes = [], []
    prev = "0"*64
    with (root / entry["log"]).open("rb") as stream:
        for raw in stream:
            require(raw.endswith(b"\n"), f"unterminated log record: {key}")
            rec = log_record_loads(raw)
            # V1 replay validation covers schemas, transitions and reported scores.
            # Re-authenticate the bytes we consume, including each pre-truth forecast.
            require(rec["prev"] == prev and log_record_hash(rec) == rec["hash"],
                    f"broken log chain: {key}")
            prev = rec["hash"]
            if hdr is None:
                require(rec["rec"] == "header", "missing header")
                hdr = {k:v for k,v in rec.items() if k != "initial_observation"}
            elif tail is not None:
                raise IntegrityError("record after episode tail")
            elif rec["rec"] == "step":
                steps.append({k:rec[k] for k in ("rec","i","parsed","valid","attempts")})
            elif rec["rec"] == "probe":
                require(steps and steps[-1]["i"] == rec["i"] and
                        (not probes or probes[-1]["i"] < rec["i"]), "stale or duplicate forecast")
                probes.append(rec)
            else:
                tail = rec
    require(prev == entry["final_hash"] and hdr and tail, "unanchored episode tip")
    require(hdr["rec"] == "header" and hdr["run_id"] == run_id and hdr["episode_id"] == entry["episode_id"]
            and all(hdr[k] == job[k] for k in ("job_id","seed_ref","seed_commitment","agent","config")),
            "episode header mismatch")
    if job["seed_ref"].startswith("fixture:"):
        require(hdr["seed_commitment"] == hdr["initial_state_hash"], "fixture start mismatch")
    require(tail["rec"] == ("final" if status == "valid_final" else "attempt_final"), "wrong tail")
    if tail["rec"] == "final":
        validate("log_final", tail)
        require(tail["outcome"] == "arrived" or tail["haul"] == 0, "scored gameplay failure")
    else:
        require(tail["reason"] == entry["status"], "wrong missing disposition")
    metrics = files.get("metrics/"+key)
    if entry["metrics_sha"] is not None:
        require(metrics is not None
                and metrics["episode_id"] == entry["episode_id"]
                and metrics["final_hash"] == prev, "metrics not bound to episode")
        agent = job["agent"]
        if agent["kind"] in ("controller", "frp"):
            field = "policy_sha256" if agent["kind"] == "controller" else "bundle_sha256"
            require(metrics.get("bundle_sha") == agent[field], "metrics deployed bundle mismatch")
    else:
        require(metrics is None, "unanchored metrics")
    return Episode(job, entry, hdr, steps, probes, tail, metrics)


def grant_totals(journal, episodes):
    reserves, finished, links = {}, {}, {}
    counts, pair_counts, ordinals = Counter(), Counter(), Counter()
    for row in journal:
        validate("invocation_record", row)
        i = row["invocation_id"]
        if row["rec"] == "reserve":
            require(i == len(reserves)+1, "reservation order")
            grant = row["reservation"]
            purpose = row["purpose"]
            if purpose in ("step","probe"):
                key = (row["job_id"],purpose,row["i"])
                ordinals[key] += 1
                require(row["attempt"] == ordinals[key], "episode reservation ordinal")
                if grant != "preflight":
                    expected = ("probe" if purpose == "probe" else "action") if ordinals[key]==1 else "shared"
                    require(grant==expected, "incorrect episode reservation class")
                pair_counts[row["job_id"],grant] += 1
            counts[grant] += 1
            reserves[i] = row
        else:
            attempt = row["attempt"]
            r = reserves.get(i)
            require(r and i not in finished and attempt["invocation_id"] == i and
                    all(attempt[k] == r[k] for k in ("reservation","attempt","user_sha")),
                    "unmatched finish")
            finished[i] = attempt
    require(reserves.keys() == finished.keys(), "unsealed invocation ledger")
    for job_id, ep in episodes.items():
        for rec in [*ep.steps, *ep.probes, ep.tail]:
            for attempt in rec.get("attempts", []):
                i = attempt["invocation_id"]
                r = reserves.get(i)
                kind = rec["rec"]
                index = ep.tail["calls"]+1 if kind == "attempt_final" else rec["i"]
                require(r and r["job_id"] == job_id and r["seed_ref"] == ep.job["seed_ref"]
                        and r["i"] == index and r["purpose"] == ("probe" if kind == "probe" else "step")
                        and i not in links and finished[i] == attempt, "episode attempt linkage")
                links[i] = job_id
    require(links.keys() == {i for i,r in reserves.items() if r["purpose"] in ("step","probe")},
            "missing episode attempt")
    require(counts["shared"] <= 108 and counts["preflight"] <= 400 and
            counts["action"] + counts["probe"] <= 52 * 421 and
            all(n <= (400 if grant=="action" else 21) for (_,grant),n in pair_counts.items()
                if grant in ("action","probe")), "reservation ceiling exceeded")
    return dict(stage_b_reserved=counts["action"]+counts["probe"], shared_reserved=counts["shared"],
                preflight_reserved=counts["preflight"])


def check_canary(root, job, binding, start, *, renewal=False):
    validate("canary_binding", binding)
    key = addressed(root, "v1", job["launcher_key"], "launcher_key")
    age = datetime.fromisoformat(start) - datetime.fromisoformat(binding["completed_utc"])
    require(job["launcher_key"] == binding["launcher_key"] and job["canary_run_id"] == binding["canary_run_id"]
            and binding["passed"] and timedelta(0) <= age <= timedelta(days=7), "canary binding failure")
    agent = job["agent"]
    if agent["kind"] == "llm_step":
        require((renewal or agent["canary_run_id"] == binding["canary_run_id"]) and agent["argv"] == key["argv"]
                and agent["model"] == key["model"] and agent["effort"] == key["effort"]
                and agent["cli_sha256"] == key["cli_sha"], "step launcher mismatch")
    elif agent["kind"] in ("frp", "controller"):
        require(key["bundle_sha"] == agent.get("bundle_sha256", agent.get("policy_sha256")), "bundle mismatch")


def load_batch(root, registry, jobs, files, *, registry_sha, authority_sha, manifest_sha, manifest_bytes=None, reached_slots=None):
    raw = canon(jobs) if manifest_bytes is None else manifest_bytes
    require(sha256(raw).hexdigest() == manifest_sha and (manifest_bytes is None or decoded(raw) == jobs),
            "independent run manifest digest")
    validate("run_manifest", jobs)
    require(files.digests.get("manifest") == manifest_sha, "independent manifest digest")
    require(digest(files["manifest"]) == digest(jobs) and jobs["registry_sha"] == registry_sha
            and jobs["prereg_sha"] == authority_sha and jobs["run_id"] == registry["run_id"],
            "independent manifest/registry mismatch")
    rows = registry_rows(root, registry, registry_sha, authority_sha)
    episodes = {}
    seen_jobs, seen_ids, seen_paths, policy_keys = set(), set(), set(), set()
    for job in rows.values():
        if job["purpose"] in ("stage_b", "policy", "qualification") and job["agent"]["kind"] != "planner":
            key = (job["agent_tag"], job["seed_ref"], job["config"]["variant"], job["config"]["mode"], job["rollout"])
            require(key not in policy_keys, "duplicate scored policy tuple")
            policy_keys.add(key)
    for e in jobs["episodes"]:
        key = e["job_id"]
        require(files.digests.get("metrics/"+key) == e["metrics_sha"], "metrics digest mismatch")
        require(key in rows and key not in seen_jobs and e["episode_id"] not in seen_ids
                and e["log"] not in seen_paths, "duplicate or unregistered episode")
        seen_jobs.add(key)
        seen_ids.add(e["episode_id"])
        seen_paths.add(e["log"])
        job = rows[key]
        if reached_slots is not None and job["seed_ref"].startswith("heldout:") and job["seed_ref"] not in reached_slots:
            continue
        if job["grant"]["kind"]=="diagnostic":
            evidence = files.get("grant/"+key)
            require(evidence is not None, "missing diagnostic grant evidence")
            validate("grant_evidence",evidence)
            require(evidence["job_id"]==key and all(job["grant"][k]==evidence[k] for k in ("bundle_sha","projection")),
                    "wrong diagnostic evidence")
            allowed = {"rules":{"rules"}, "rules+hazards":{"rules","hazards"},
                       "map":{"map","hazards"}, "singleton":{"rules","hazards","map"}}[evidence["projection"]]
            require(all(read["what"] and len(set(read["what"]))==len(read["what"]) and set(read["what"])<=allowed
                        for read in evidence["reads"]), "unregistered diagnostic projection")
        episodes[key] = validated_episode(root, job, e, files, jobs["run_id"])
    raw = read_bytes(root / "ledgers" / (jobs["ledger_sha"]+".jsonl"), jobs["ledger_sha"])
    require(not raw or raw.endswith(b"\n"), "incomplete ledger record")
    totals = grant_totals((decoded(line) for line in raw.splitlines()), episodes)
    require(totals == jobs["invocations"], "reservation total mismatch")
    return rows, episodes


def run_directory(root, job):
    """The dispatcher can address a registry in another run by absolute or relative path."""
    ref = job.get("inputs",{}).get("registry")
    if ref:
        path = root / ref["path"]
        if path.parent.name == "registries" and path.name == ref["sha256"]+".json":
            return path.parent.parent
    return root


def phase_batch(root, job, inputs, files, *, reached_slots=None):
    refs = job["inputs"]
    manifest_ref = next(f for f in inputs["evidence"]["files"] if f["name"] == "manifest")
    return load_batch(run_directory(root,job), inputs["registry"], inputs["jobs"], files,
                      registry_sha=refs["registry"]["sha256"],
                      authority_sha=refs.get("study", refs.get("authority"))["sha256"],
                      manifest_sha=refs["jobs"]["sha256"],
                      manifest_bytes=read_bytes(root / manifest_ref["path"], manifest_ref["sha256"]),
                      reached_slots=reached_slots)


def check_planner(run, episodes, slot, parent=None):
    validate("planner_run", run)
    result = run["result"]
    src = episodes[run["job_id"]]
    agent = src.job["agent"]
    require(src.job["seed_ref"] == slot and src.job["replay_of"] is None and agent["kind"] == "planner"
            and agent["name"] == run["planner"] and agent["code_sha256"] == result["code_hash"]
            and all(agent[k] == run[k] for k in ("phase","objective","budget_s","search_seed"))
            and all(result[k] == run[k] for k in ("objective","schedule","search_seed","checkpoint_parent_sha")),
            "planner registration mismatch")
    require(src.job["config"]["mode"] == run["objective"] and src.haul is not None
            and (src.arrived,src.haul,src.tail["outcome"],src.tail["calls"],
                 src.tail["tick"] if src.arrived else None) ==
                tuple(result[k] for k in ("arrived","haul","outcome","calls","arrival_tick")), "planner result mismatch")
    for v, replay in run["replays"].items():
        ep = episodes[replay["job_id"]]
        require(ep.job["seed_ref"] == slot and ep.job["config"]["variant"] == v
                and digest(ep.job["config"]) == replay["config_hash"]
                and replay["initial_state_hash"] == ep.header["initial_state_hash"]
                and (replay["log"],replay["final_hash"]) == (ep.entry["log"],ep.entry["final_hash"])
                and (ep.arrived,ep.haul,ep.actions) == (src.arrived,src.haul,src.actions), "unmatched dual replay")
        if v == src.job["config"]["variant"]:
            require(ep is src and (run["log"],run["log_final_hash"]) == (replay["log"],replay["final_hash"])
                    and all(result[k] == replay[k] for k in ("initial_state_hash","config_hash")), "source mismatch")
        else:
            require(ep.job["purpose"] == "planner_replay" and ep.job["replay_of"] == run["job_id"]
                    and ep.job["agent"] == agent
                    and dict(ep.job["config"],variant=src.job["config"]["variant"]) == src.job["config"],
                    "wrong companion")
    prior_work = prior_cpu = 0
    if parent is not None:
        p = parent["result"]
        require(parent["planner"] == run["planner"] and p["checkpoint_id"] is not None
                and p["checkpoint_id"] == run["checkpoint_parent_sha"] and
                all(p[k] == result[k] for k in ("config_hash","initial_state_hash","code_hash","world_hash")),
                "wrong checkpoint parent")
        prior_work, prior_cpu = parent["work_units_total"], parent["cpu_s_total"]
    else:
        require(run["checkpoint_parent_sha"] is None, "missing parent")
    require(result["work_units"] == run["work_units_total"] == prior_work + run["work_units_this_run"]
            and run["cpu_s_total"] in (prior_cpu + result["cpu_s"],
                float(Decimal(str(prior_cpu)) + Decimal(str(result["cpu_s"])))), "cumulative counter mismatch")
    return src


PLANNERS = ("P_A", "P_B")


def escalation(pair, random):
    require(len(pair) == 2 and set(random) == {"full","fog"} and
            all(len(a) == 8 and all(type(h) is int and h >= 0 for h in a) for a in random.values()),
            "need both planners and eight random scores on each variant")
    require(all(type(a) is bool and type(h) is int and h >= 0 and (a or h == 0) for a,h in pair),
            "invalid cold score")
    cold = max(h for _,h in pair)
    if any(10*sum(v) > 8*cold for v in random.values()):
        return list(PLANNERS)
    return [p for p,(a,h) in zip(PLANNERS,pair) if not a or h < 1]


def lift(old, new):
    return Fraction(new,old) if old else inf if new else Fraction(1)


def convergence(standard, extended):
    require(len(standard) == len(extended) == 24, "check 2 needs 24 paired standard checkpoints")
    before, after = [], []
    changed = False
    for pair, later in zip(standard, extended):
        require(len(pair) == len(later) == 2, "incomplete planner pair")
        for (a,h),(b,k) in zip(pair,later):
            require(k >= h and (not a or b), "continuation lost incumbent")
            changed |= b and not a
        before.append(max(h for a,h in pair))
        after.append(max(h for a,h in later))
    lifts = [lift(a,b) for a,b in zip(before,after)]
    return dict(passed=(not changed and median(lifts) <= Fraction(101,100)
                and 100*sum(after) <= 101*sum(before) and max(lifts) <= Fraction(11,10)
                and sum(x > Fraction(103,100) for x in lifts) <= 2),
                arrival_change=changed, zero_aggregate=sum(before)==0)


def next_rung(budget_s, passed):
    require(budget_s in (600,1200,2400), "unregistered standard budget")
    return budget_s if passed else 2*budget_s if budget_s < 2400 else None


def budget_decision(budget_s, passed, *, dev):
    rung = next_rung(budget_s,passed)
    if passed:
        return "qualified",rung
    if rung is not None:
        return "regenerate_colds",rung
    return ("block_preregistration" if dev else "check_2_failed"),None


def current_budget(rows, initial):
    """The held-out ladder can advance again after the adopted dev rung."""
    budgets = set()
    for row in rows:
        if not row["cold_jobs"] or row["logical_ref"].startswith("dev:") and 32<=int(row["logical_ref"][-3:])<64:
            continue
        standard = {row["cold_jobs"][k] for k in ("pa_standard","pb_standard")}
        budgets.update(r["budget_s"] for r in row["planner_runs"] if r["job_id"] in standard)
    require(len(budgets)<=1, "mixed standard cold rungs")
    budget = next(iter(budgets), initial)
    require(initial in (600,1200,2400) and budget in (600,1200,2400) and budget>=initial,"invalid budget ladder")
    return budget


def agreement(pairs):
    marked = [i for i,(a,b) in enumerate(pairs) if 10*abs(a-b)>max(a,b)]
    return dict(marked=marked, zero=[i for i,pair in enumerate(pairs) if max(pair)==0],
                audits=marked if 5*len(marked)>len(pairs) else [])


def check3(rows, violations_a, violations_b):
    slots = [r["logical_ref"] for r in rows]
    union = set(violations_a) | set(violations_b)
    require(union <= set(slots) and len(slots) == len(set(slots)), "violation outside reached set")
    lifts = [lift(r["h_cold"],r["h_ref"]) for r in rows]
    return dict(passed=20*len(union)<=len(rows) and median(lifts)<=Fraction(101,100),
                slots=[s for s in slots if s in union], median_lift=median(lifts))


def certificate(membership_sha, ref_frozen_hash, reached_slots, checks, coverage, *, at_barrier):
    flags = [*checks.values(),coverage]
    status = ("passed" if ref_frozen_hash and all(x is True for x in flags) else "failed"
              if at_barrier or False in flags else "pending")
    value = dict(membership_sha=membership_sha, ref_frozen_hash=ref_frozen_hash,
                 reached_slots=reached_slots, checks=checks, portable_coverage=coverage, status=status)
    validate("certification", value)
    return value


def exact_result(root, sha):
    result = addressed(root, "x1", sha, "exact_report")
    status = result["status"]
    if status != "UNKNOWN":
        # V1 regenerated the graph. Authenticate its opaque table without decoding game state.
        sha = result["labels_sha"]
        with (root / "evidence/x1" / f"{sha}.json").open("rb") as stream:
            require(file_digest(stream,"sha256").hexdigest() == sha and result["cap_reason"] is None,
                    "wrong exact table")
    if status == "OPTIMAL":
        require(type(result["optimum"]) is int and isinstance(result["witness_actions"],list),
                "optimal without arriving witness")
    else:
        require(result["optimum"] is result["witness_actions"] is None, "invalid exact outcome")
        if status == "UNKNOWN":
            require(result["labels_sha"] is None and result["cap_reason"] in ("cpu_cap","label_cap"),
                    "capped search claimed proof")
    return result


def tiny_check(root, evidence, episodes, suite_sha):
    tiny = addressed(root, "v1", evidence["tiny_report_sha"], "tiny_report")
    rows = tiny["rows"]
    require(tiny["suite_sha"] == suite_sha == digest([[r["fixture"],r["initial_state_hash"]] for r in rows])
            and len(set(r["fixture"] for r in rows))==len(rows)==40, "wrong frozen suite")
    controls = addressed(root,"v1",tiny["brute_force_sha"],"brute_force")
    require(len({r["fixture"] for r in controls})==len(controls)==5, "missing brute-force controls")
    for r in controls:
        x = exact_result(root,r["exact_digest"])
        if (not r["agrees"] or x["status"]=="UNKNOWN" or (r["fixture"],r["arrived"],r["optimum"]) !=
                (x["fixture"],x["status"]=="OPTIMAL",x["optimum"])):
            return False
    complete = True
    for r in rows:
        x = exact_result(root,r["exact_digest"])
        require((r["fixture"],r["exact_status"],r["optimum"],r["initial_state_hash"]) ==
                (x["fixture"],x["status"],x["optimum"],x["initial_state_hash"]), "tiny result mismatch")
        if x["status"]=="UNKNOWN" or not r["closure_ok"]:
            complete = False
            continue
        if x["status"]=="NO_ARRIVAL":
            return False
        for planner,key in zip(PLANNERS,("pa_job_id","pb_job_id")):
            ep = episodes.get(r[key])
            if ep is None:
                complete = False
                continue
            a = ep.job["agent"]
            require(ep.job["seed_ref"]=="fixture:"+r["fixture"] and ep.job["purpose"]=="tiny"
                    and ep.header["initial_state_hash"]==r["initial_state_hash"]
                    and digest(ep.job["config"])==x["config_hash"] and a["kind"]=="planner"
                    and (a["name"],a["phase"],a["budget_s"],a["search_seed"])==(planner,"cold",30,0), "tiny job identity")
            if not ep.arrived or ep.haul != x["optimum"]:
                return False
    return True if complete else None


def independence_check(root, evidence, codes):
    i = addressed(root,"v1",evidence["independence_sha"],"independence")
    graph = addressed(root,"v1",i["import_graph_sha"])
    caches = addressed(root,"v1",i["cache_audit_sha"])
    for pairs in (graph,caches):
        require(isinstance(pairs,list) and pairs==sorted(pairs) and
                all(isinstance(p,list) and len(p)==2 and all(type(k) is str for k in p) for p in pairs),
                "invalid independence evidence")
    roots = [Path(i[k+"_cache_root"]) for k in ("pa","pb")]
    return (all(i[k] for k in ("distinct_authors","disjoint_caches","t20_ok","pb_isolated_ok"))
            and bool(graph) and i["pa_author"] != i["pb_author"]
            and tuple(codes) == (i["pa_code_sha"],i["pb_code_sha"])
            and caches == [[name,str(p)] for name,p in zip(PLANNERS,roots)]
            and all(p.is_absolute() and ".." not in p.parts for p in roots)
            and not any(a.is_relative_to(b) for a,b in (roots,roots[::-1]))
            and not any("planners.b" in a and ("planners.a" in b or "core.pathing" in b) for a,b in graph))


def checked_seeds(seeds):
    validate("seed_manifest",seeds)
    rows = seeds["rows"]
    refs = [r["logical_ref"] for r in rows]
    require(refs==sorted(set(refs)) and len({r["seed_commitment"] for r in rows})==len(rows)
            and len({r["source_index"] for r in rows})==len(rows), "duplicate or unordered membership")
    require(seeds["membership_sha"]==digest([[r[k] for k in ("logical_ref","source_index","seed_commitment",
                                                              "world_attempt")] for r in rows]), "membership mismatch")
    return rows


def rank(ep):
    return (not ep.arrived, -ep.haul, ep.tail["tick"], ep.tail["calls"], ordinary_canon(ep.actions))


def check_anchors(row, eps):
    random = {}
    for variant in ("full","fog"):
        rolls = sorted((ep.job["rollout"],ep.haul) for ep in eps if ep.job["grant"]["kind"]=="random"
                       and ep.job["config"]["variant"]==variant and ep.job["config"]["mode"]=="haul")
        require([i for i,h in rolls]==list(range(8)) and all(h is not None for i,h in rolls), "missing random rollout")
        random[variant] = [h for i,h in rolls]
        require(Fraction(sum(random[variant]),8)==Fraction(str(row["h_rand"][variant])), "random mean mismatch")
    return random


def check_colds(row, eps, budget):
    jobs = row["cold_jobs"]
    runs = {p["job_id"]:p for p in row["planner_runs"]}
    random = check_anchors(row,eps)
    def pair(ids):
        return [(r["result"]["arrived"],r["result"]["haul"]) for r in ids]
    standard = [runs[jobs[p+"_standard"]] for p in ("pa","pb")]
    require(all(r["planner"]==name and r["objective"]=="haul" and r["budget_s"]==budget
                and r["phase"]=="cold" and r["search_seed"]==0 and r["schedule"]=="standard"
                and r["checkpoint_parent_sha"] is None for r,name in zip(standard,PLANNERS)), "standard cold identity")
    failed = escalation(pair(standard),random)
    by_id = {ep.job["job_id"]:ep for ep in eps}
    kept = []
    for key,p,std in zip(("pa","pb"),PLANNERS,standard):
        winner = std
        extra = [r for r in runs.values() if r["planner"]==p and r["objective"]=="haul"
                 and r["budget_s"]==4*budget and r["schedule"]=="audit" and r["search_seed"]==1
                 and r["checkpoint_parent_sha"] is None and r["phase"] in ("cold","audit")]
        require(len(extra)==int(p in failed), "missing or extra check-0 escalation")
        if extra and extra[0]["result"]["arrived"] and rank(by_id[extra[0]["job_id"]]) < rank(by_id[std["job_id"]]):
            winner = extra[0]
        require(winner["job_id"]==jobs[key+"_retained"], "wrong retained cold job")
        kept.append(winner)
    scores = pair(kept)
    ok = not escalation(scores,random)
    require(row["h_cold"]==max(h for a,h in scores) and row["qualification"]["status"]==
            ("ok" if ok else "reference_failed"), "frozen qualification mismatch")
    return ok, standard


def _available(fn, *args):
    try:
        return fn(*args)
    except (OSError, ValueError, SchemaError, KeyError, TypeError, IndexError, StopIteration):
        return None


def _replay_runs(row, episodes):
    parents = {}
    seen = set()
    for r in row["planner_runs"]:
        parent_sha = r["checkpoint_parent_sha"]
        parent = parents[parent_sha] if parent_sha is not None else None
        check_planner(r,episodes,row["logical_ref"],parent)
        ids = {v["job_id"] for v in r["replays"].values()}
        require(len(ids)==2 and not seen.intersection(ids), "repeated planner replay")
        seen.update(ids)
        if r["result"]["checkpoint_id"]:
            parents[r["result"]["checkpoint_id"]] = r
    for key in seen:
        job = episodes[key].job
        require(job["seed_commitment"] == row["seed_commitment"] or job["seed_ref"].startswith("fixture:"),
                "planner slot commitment mismatch")
    return seen


def reset_evidence(root, seeds, rows, episodes):
    ev = seeds["reference_evidence"]
    table = addressed(root,"v1",ev["reset_audit_sha"],"reset_audit")
    require(table["membership_sha"] == seeds["membership_sha"], "wrong reset membership")
    expected = {(r["logical_ref"],replay["job_id"]):run
                for r in rows for run in r["planner_runs"] for replay in run["replays"].values()}
    keys = [(v["logical_ref"],v["job_id"]) for v in table["rows"]]
    require(keys==sorted(expected), "incomplete reset coverage")
    parents = {run["result"]["checkpoint_id"]:run for run in expected.values() if run["result"]["checkpoint_id"]}
    for parent_sha in sorted({run["checkpoint_parent_sha"] for run in expected.values() if run["checkpoint_parent_sha"]}):
        parent = parents[parent_sha]
        prefix = {"P_A":"pa","P_B":"pb"}[parent["planner"]]
        path = root/"checkpoints"/prefix/(parent["job_id"]+".bin")
        with path.open("rb") as stream:
            require(file_digest(stream,"sha256").hexdigest()==parent_sha, "checkpoint file digest mismatch")
    for rec in table["rows"]:
        job_id = rec["job_id"]
        ep = episodes[job_id]
        run = expected[rec["logical_ref"],job_id]
        require(rec["logical_ref"]==ep.job["seed_ref"] and rec["config_hash"]==digest(ep.job["config"])
                and rec["initial_state_hash"]==ep.header["initial_state_hash"] and rec["reset_ok"]
                and rec["lineage_ok"] and rec["checkpoint_parent_sha"]==run["checkpoint_parent_sha"],
                "unverified opening or checkpoint lineage")
    return table


def snapshot_checks(rows, episodes, evidence, budget):
    """Compute checks 0, 2, 3 and coverage from this immutable reached snapshot."""
    slots = {r["logical_ref"]:[] for r in rows}
    for ep in episodes.values():
        slot = ep.job["seed_ref"]
        if slot in slots:
            slots[slot].append(ep)
    require(budget in (600,1200,2400), "unknown standard budget")
    all_ok, before, after, portable = [], [], [], []
    standard_scores, schedules = [], []
    frozen = all(row["h_ref"] is not None for row in rows)
    violations = {"A":set(),"B":set()}
    uncovered, trajectories = [], set()
    for row in rows:
        slot = row["logical_ref"]
        eps = slots[slot]
        known = _available(_replay_runs,row,episodes)
        slot_budget = 60 if slot.startswith("dev:") and 32 <= int(slot[-3:]) < 64 else budget
        colds = _available(check_colds,row,eps,slot_budget) if known else None
        all_ok.append(colds[0] if colds else None)
        runs = row["planner_runs"]
        hauls = [r for r in runs if r["objective"]=="haul"]
        best = max((r["result"]["haul"] for r in hauls),default=0)
        if slot[-3:].isdigit() and int(slot[-3:])<24 and colds:
            std = colds[1]
            audits = [[r for r in hauls if r["planner"]==p["planner"] and r["phase"]=="audit"
                       and r["schedule"]=="audit" and r["checkpoint_parent_sha"] is not None
                       and r["checkpoint_parent_sha"]==p["result"]["checkpoint_id"]
                       and r["budget_s"]==3*budget] for p in std]
            if all(len(a)==1 for a in audits):
                before.append([(r["result"]["arrived"],r["result"]["haul"]) for r in std])
                after.append([(r["result"]["arrived"],r["result"]["haul"]) for [r] in audits])
        if not frozen:
            continue
        if colds:
            standard_scores.append([r["result"]["haul"] for r in colds[1]])
        schedules.append(hauls)
        observed = [ep for ep in eps if ep.job["config"]["mode"]=="haul" and ep.job["agent"]["kind"]!="planner"
                    and ep.haul is not None]
        require(row["h_ref"]==max([best]+[ep.haul for ep in observed]), "reference not the empirical maximum")
        for ep in observed:
            if ep.haul>row["h_cold"]:
                stage = "B" if ep.job["purpose"]=="stage_b" else "A"
                violations[stage].add(slot)
                trajectories.add(ep.job["job_id"])
            if ep.haul>best:
                uncovered.append(dict(logical_ref=slot,job_id=ep.job["job_id"],variant=ep.entry["variant"],
                                      final_hash=ep.entry["final_hash"],haul=ep.haul))
        portable.append(None if not known else all(ep.haul<=best for ep in observed))
        src = row["ref_source"]
        if src and src["kind"]=="nonportable":
            require(row["h_ref"]>best,"obsolete nonportable reference source")
            ep = episodes[src["job_id"]]
            require(ep.haul==row["h_ref"] and ep.job["seed_ref"]==slot and ep.entry["variant"]==src["variant"]
                    and ep.entry["final_hash"]==src["final_hash"], "wrong nonportable tip")
        elif known:
            winner = min((i for i,run in enumerate(runs) if run["objective"]=="haul"),
                         key=lambda i:rank(episodes[runs[i]["job_id"]]))
            require(src and src["index"]==winner, "wrong reference source or rank tie")
    def combine(flags):
        return False if False in flags else None if None in flags else True
    gain = _available(convergence,before,after)
    c2 = gain["passed"] if gain else None
    if not frozen:
        return combine(all_ok), c2, None, None
    if len(standard_scores) == len(rows):
        for idx in agreement(standard_scores)["audits"]:
            lower = PLANNERS[standard_scores[idx].index(min(standard_scores[idx]))]
            wanted = [r for r in schedules[idx] if r["planner"]==lower and r["phase"]=="audit"
                      and r["schedule"]=="audit" and r["search_seed"]==2 and r["budget_s"]==4*budget
                      and r["checkpoint_parent_sha"] is None]
            if len(wanted)!=1:
                portable[idx]=None
    rescues_complete = True
    for row,runs in zip(rows,schedules):
        s = row["logical_ref"]
        due = int(s in violations["A"])+int(s in violations["B"])
        for name in PLANNERS:
            rescue = [r for r in runs if r["planner"]==name and r["phase"]=="rescue" and r["budget_s"]==4*budget]
            if len(rescue)!=due:
                rescues_complete = False
    vsets = all(evidence["cold_violations_"+k]==sorted(v) for k,v in violations.items())
    tips = evidence["trajectories"]
    linked = trajectories<=set(tips) and all(key in episodes and episodes[key].haul is not None
                                              for key in tips) and len(tips)==len(set(tips))
    order = lambda r:(r["logical_ref"],r["job_id"])
    coverage = combine(portable)
    if None not in portable:
        require(sorted(uncovered,key=order)==sorted(evidence["uncovered"],key=order),
                "uncovered witness list disagrees with validated trajectories")
    elif sorted(uncovered,key=order)!=sorted(evidence["uncovered"],key=order):
        coverage = None
    violations_pass = check3(rows,*violations.values())["passed"] if vsets and linked else None
    if violations_pass and not rescues_complete:
        violations_pass = None
    return combine(all_ok), c2, violations_pass, coverage


def audit_episodes(audit_root, phase_run_id, source, files):
    raw_index = files.audit_index_path.read_bytes() if files.audit_index_path is not None else None
    index = validate_audit_link(files.index, phase_run_id, source, raw_index)
    if raw_index is not None:
        files = index_files(audit_root, index, "evidence")
    reg_sha, manifest_sha = source["registry_sha"], source["manifest_sha"]
    registry = decoded(read_bytes(audit_root / "registries" / f"{reg_sha}.json", reg_sha))
    require(registry["run_id"] == source["run_id"], "audit registry belongs to another run")
    raw = read_bytes(audit_root / "manifests" / f"{manifest_sha}.json", manifest_sha)
    _, episodes = load_batch(audit_root, registry, decoded(raw), files, registry_sha=reg_sha,
                             authority_sha=source["authority_sha"], manifest_sha=manifest_sha, manifest_bytes=raw)
    return episodes


def certify_reference(root, seeds, rows, episodes, study, files, *, at_barrier=True, phase_run_id=None):
    """Publish a cycle-free E-011 certificate. External proofs use their own sealed run."""
    ev = seeds["reference_evidence"]
    slots = [r["logical_ref"] for r in rows]
    freeze = digest([[r["logical_ref"],r["h_ref"]] for r in rows]) if all(r["h_ref"] is not None for r in rows) else None
    require(all(r["ref_frozen_hash"]==freeze for r in rows), "wrong frozen reference digest")
    checks = dict.fromkeys(("c0","c1","c2","c3","c5"))
    coverage = None
    if ev and ev["membership_sha"]==seeds["membership_sha"] and ev["reached_slots"]==slots:
        budget = current_budget(rows,study.get("budget_s",600))
        vals = snapshot_checks(rows,episodes,ev,budget)
        checks["c0"],checks["c2"],checks["c3"],coverage = vals
        if _available(reset_evidence,root,seeds,rows,episodes) is None:
            for key in ("c0","c2"):
                if checks[key] is True:
                    checks[key] = None
            if coverage is True:
                coverage = None
        src = ev["audit_source"]
        if src == study.get("dev_authority"):
            if phase_run_id is None:
                phase_run_id = root.name
            audit_root = root if phase_run_id == src["run_id"] else root.parent / src["run_id"]
            audit_eps = _available(audit_episodes, audit_root, phase_run_id, src, files)
            if audit_eps is not None:
                checks["c1"] = _available(tiny_check,audit_root,ev,audit_eps,study.get("suite_sha"))
                codes = study["planner_codes"]
                checks["c5"] = _available(independence_check,audit_root,ev,codes)
                if checks["c5"]:
                    expected = dict(zip(PLANNERS,codes,strict=True))
                    checks["c5"] = (all(run["result"]["code_hash"] == expected[run["planner"]]
                                        for row in rows for run in row["planner_runs"])
                                    and all(ep.job["agent"]["code_sha256"] == expected.get(ep.job["agent"]["name"])
                                            for ep in audit_eps.values() if ep.job["purpose"]=="tiny"))
    record = certificate(seeds["membership_sha"],freeze,slots,checks,coverage,at_barrier=at_barrier)
    return record,publish(root,record)["sha256"]
