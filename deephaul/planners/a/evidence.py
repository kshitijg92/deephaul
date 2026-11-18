"""Projection of P_A results into the registration owner's dual-replay records.

The caller supplies V1-validated replay outcomes and the registered identities.
These helpers do no log I/O. The original violation and immutable cold snapshot
remain with V1, including when conversion of the strongest new witness fails.
"""
from hashlib import sha256

from deephaul.core.canon import canon
from deephaul.core.types import Incumbent, PlanResult, Replay

COLD_BUDGETS = (600, 1200, 2400)


def rank(result):
    if not result["arrived"]:
        return (1,)
    tick, haul = result["arrival_tick"], result["haul"]
    objectives = (-haul, tick) if result["objective"] == "haul" else (tick, -haul)
    return (0, *objectives, result["calls"], canon(result["actions"]))


def retained_cold(standard, escalation=None):
    """Each input is (registered job_id, validated PlanResult) for this planner."""
    if escalation is not None and rank(escalation[1]) < rank(standard[1]):
        return escalation[0]
    return standard[0]


def cold_jobs(pa_standard, pb_standard, *, pa_escalation=None, pb_escalation=None):
    return dict(pa_standard=pa_standard[0], pb_standard=pb_standard[0],
                pa_retained=retained_cold(pa_standard, pa_escalation),
                pb_retained=retained_cold(pb_standard, pb_escalation))


def rescue_input(new_witnesses, earlier=()) -> Incumbent | None:
    """Witnesses are (validated result, converted incumbent or None), in job order."""
    ordered = sorted(new_witnesses, key=lambda pair: rank(pair[0]))
    if ordered and ordered[0][1] is not None and ordered[0][0]["arrived"]:
        return ordered[0][1]
    available = [(result, inc) for result, inc in [*ordered, *earlier] if inc is not None and result["arrived"]]
    return min(available, key=lambda pair: rank(pair[0]))[1] if available else None


def planner_run(result: PlanResult, *, job_id, phase, budget_s, variant, replays: dict[str, Replay],
                replay_results, registrations, parent=None):
    """Join the already verified primary and companion jobs once, after both finish."""
    if set(replays) != {"fog", "full"} or set(replay_results) != set(replays):
        raise ValueError("two validated variant replays required")
    primary = replays[variant]
    if primary["job_id"] != job_id or replays["fog"]["job_id"] == replays["full"]["job_id"]:
        raise ValueError("primary/companion job mismatch")
    source = registrations[job_id]
    agent = dict(kind="planner", name="P_A", phase=phase, objective=result["objective"], budget_s=budget_s,
                 search_seed=result["search_seed"], code_sha256=result["code_hash"])
    for v, rec in replays.items():
        row = registrations[rec["job_id"]]
        config = row["config"]
        if (row["agent"] != agent or row["job_id"] != rec["job_id"] or row["seed_ref"] != source["seed_ref"]
                or config != (source["config"] | {"variant": v})
                or rec["config_hash"] != sha256(canon(config)).hexdigest()
                or row["replay_of"] != (None if v == variant else job_id)
                or (row["purpose"] == "planner_replay") != (v != variant)):
            raise ValueError("registered replay mismatch")
        if row["seed_ref"].startswith("fixture:") and row["seed_commitment"] != rec["initial_state_hash"]:
            raise ValueError("fixture opening mismatch")
    if any(primary[k] != result[k] for k in ("config_hash", "initial_state_hash")):
        raise ValueError("primary opening mismatch")
    if any(replay_results[v] != (result["arrived"], result["haul"]) for v in replays):
        raise ValueError("nonportable result")
    parent_sha = result["checkpoint_parent_sha"]
    prior_work = prior_cpu = 0
    if parent is not None:
        ps = parent["result"]
        if (parent["planner"] != "P_A" or not parent_sha or parent_sha != ps["checkpoint_id"]
                or any(ps[k] != result[k] for k in ("code_hash", "world_hash", "config_hash", "initial_state_hash"))):
            raise ValueError("wrong checkpoint parent")
        prior_work, prior_cpu = parent["work_units_total"], parent["cpu_s_total"]
    elif parent_sha is not None:
        raise ValueError("missing checkpoint parent")
    work = result["work_units"]
    if prior_work > work:
        raise ValueError("cumulative work regressed")
    return dict(planner="P_A", phase=phase, objective=result["objective"], budget_s=budget_s,
                search_seed=result["search_seed"], schedule=result["schedule"], job_id=job_id,
                log=primary["log"], log_final_hash=primary["final_hash"], checkpoint_parent_sha=parent_sha,
                result={k: v for k, v in result.items() if k != "actions"}, replays=replays,
                cpu_s_total=prior_cpu+result["cpu_s"], work_units_total=work, work_units_this_run=work-prior_work)
