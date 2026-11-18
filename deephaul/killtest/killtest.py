"""Joint, exact-arithmetic inference on the frozen slot order (full, fog)."""
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import inf, lcm

import numpy as np

from . import bound_audit
from . import certify as audit
from .verdict_table import VERDICT_TABLE

B = 10_000
VARIANTS = ("full", "fog")
C1_STATES = ("TRUE", "FALSE", "INFORMATION-LIMITED", "REFERENCE-LIMITED")
C2_STATES = ("TRUE", "FALSE", "power-limited", "harness-limited", "untested")
assert set(VERDICT_TABLE) == set(product(C1_STATES, C2_STATES))
DELTA = Fraction(1, 40)
MARGIN = Fraction(9, 10)
C1_QUANTILES = (Fraction(5, 4), Fraction(395, 4))


def rational(value):
    if isinstance(value, (float, np.floating)):
        value = str(value)
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError("expected a finite number")
    try:
        return Fraction(value)
    except (TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("expected a finite number") from exc


def normalise(agent, rand, ref):
    a, h, r = map(rational, (agent, rand, ref))
    if r <= h:
        raise ValueError("reference must exceed random anchor")
    return (a - h) / (r - h)


@lru_cache(maxsize=6)
def bootstrap_counts(n):
    if n not in (8, 16, 26, 64, 96, 192):
        raise ValueError("unregistered bootstrap size")
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    counts = np.bincount((idx + n * np.arange(B)[:, None]).ravel(),
                         minlength=B * n).reshape(B, n)
    counts.flags.writeable = False
    return counts


def _scaled_sums(column):
    """Move all denominators outside the dot product. Never wrap an int64."""
    values = list(map(rational, column))
    scale = lcm(*(x.denominator for x in values))
    integers = [x.numerator * (scale // x.denominator) for x in values]
    n = len(integers)
    dtype = np.int64 if n * max(map(abs, integers)) < 2**63 else object
    return (bootstrap_counts(n) @ np.asarray(integers, dtype=dtype)).tolist(), scale


def bootstrap_sums(data):
    a = np.asarray(data, dtype=object)
    flat = a.reshape(len(a), -1)
    columns = []
    for col in flat.T:
        sums, scale = _scaled_sums(col)
        columns.append(sums if scale == 1 else [Fraction(v, scale) for v in sums])
    return np.asarray(columns).T.reshape((B,) + a.shape[1:])


def percentile(ordered, p):
    """Linear endpoint of sorted extended rationals, including integral ranks."""
    h = (len(ordered) - 1) * rational(p) / 100
    i, remainder = divmod(h.numerator, h.denominator)
    low = ordered[i]
    if not remainder:
        return low
    high = ordered[i + 1]
    if high == inf or low == -inf:
        return high if high == inf else low
    return low + (high - low) * Fraction(remainder, h.denominator)


def display(value):
    if isinstance(value, dict):
        return {k: display(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [display(v) for v in value]
    if isinstance(value, Fraction):
        try:
            return float(value)
        except OverflowError:
            return value.numerator if value.denominator == 1 else str(value)
    if value == inf:
        return "+inf"
    if value == -inf:
        return "-inf"
    return value


def _column(data, n, *, signed=False):
    if len(data) != n:
        raise ValueError(f"expected {n} paired slots")
    out = list(map(rational, data))
    if not signed and any(v < 0 for v in out):
        raise ValueError("negative Haul")
    return out


def _pair(data, n, *, signed=False):
    a = np.asarray(data, dtype=object)
    if a.shape != (n, 2):
        raise ValueError(f"expected {n} rows by two columns")
    return [_column(col, n, signed=signed) for col in a.T]


def ratio_summary(numerator, denominator, *, quantiles=C1_QUANTILES, undefined_zero=False):
    """All zero-denominator draws survive, even when the numerator is zero."""
    nums, ns = _scaled_sums(numerator)
    dens, ds = _scaled_sums(denominator)
    zero = sum(d == 0 for d in dens)
    undefined = sum(n == d == 0 for n, d in zip(nums, dens)) if undefined_zero else 0
    total = sum(denominator)
    point = (sum(numerator) / total if total else
             None if undefined_zero and sum(numerator) == 0 else inf)
    ci = None
    if not undefined:
        draws = sorted(Fraction(n * ds, d * ns) if d else inf for n, d in zip(nums, dens))
        ci = [percentile(draws, p) for p in quantiles]
    return dict(point=point, ci=ci, zero=zero, undefined=undefined)


@dataclass(frozen=True)
class ClauseResult:
    state: str
    n: int
    extended: bool = False
    fallback: bool = False
    diagnostics: dict | None = None
    marginal_reasons: tuple = ()


def bracket_state(lower_ci, upper_ci, *, guarded_ci=...):
    guarded = lower_ci if guarded_ci is ... else guarded_ci
    yes = guarded is not None and all(rational(x) >= MARGIN for x in guarded[0])
    no = any(x != inf and rational(x) < MARGIN for x in upper_ci[1])
    if yes and no:
        raise RuntimeError("clause 1 TRUE and FALSE both")
    return "TRUE" if yes else "FALSE" if no else "INCONCLUSIVE"


def clause1_look(script, reference, frp, *, upper_bound=None, bounds_validated=False,
                 random_haul=None, qualified=None):
    n = len(reference)
    if n not in (96, 192):
        raise ValueError("clause 1 requires a complete 96- or 192-slot look")
    r = _column(reference, n)
    s, f = _pair(script, n), _pair(frp, n)
    if any(max(a, b) > c for ss, ff in zip(s, f) for a, b, c in zip(ss, ff, r)):
        raise ValueError("polish/rescue required before scoring")
    ub = None
    if upper_bound is not None:
        if len(upper_bound) != n:
            raise ValueError("wrong bound panel size")
        if any(q is not None and rational(q) < h for q, h in zip(upper_bound, r)):
            raise ValueError("upper bound below validated reference")
        if all(q is not None for q in upper_bound):
            ub = _column(upper_bound, n)
    usable = bool(bounds_validated and ub is not None and min(ub) > 0)
    diag = {"bound_validated": usable, "UB_over_ref": sum(ub)/sum(r) if usable and sum(r) else None,
            "unavailable": {}, "numpy": np.__version__}
    for name, denominators in (("L", [r, r]), ("U", f), ("G", [ub, ub])):
        if name == "G" and not usable or name == "L" and min(r) == 0:
            diag[name] = ([sum(col)/sum(r) for col in s] if name == "L" and sum(r) else None)
            diag[name+"_ci"] = None
            diag["unavailable"][name] = ("nonpositive_reference" if name == "L" else
                                         "missing_bound" if ub is None else
                                         "unaudited_bound" if not bounds_validated else "nonpositive_bound")
            continue
        stats = [ratio_summary(a, b) for a, b in zip(s, denominators)]
        diag[name] = [v["point"] for v in stats]
        diag[name+"_ci"] = [list(pair) for pair in zip(*(v["ci"] for v in stats))]
        if name == "U":
            diag["U_zero_draws"] = [v["zero"] for v in stats]
    diag["raw_true"] = diag["L_ci"] is not None and min(diag["L_ci"][0]) >= MARGIN
    state = bracket_state(diag["L_ci"], diag["U_ci"], guarded_ci=diag["G_ci"])
    reasons = ()
    if random_haul is not None:
        h = _pair(random_haul, n)
        mask = [v > 0 for v in r] if qualified is None else list(qualified)
        if len(mask) != n:
            raise ValueError("qualification mask length")
        means = []
        for j in range(2):
            vals = []
            for i, ok in enumerate(mask):
                if ok:
                    if h[j][i] * 10 > r[i]:
                        raise ValueError("invalid random anchor")
                    vals.append(normalise(s[j][i], h[j][i], r[i]))
            means.append(sum(vals)/len(vals) if vals else None)
        diag.update(mean_norm=means, qualified_count=sum(mask))
        if diag["L"] and any(m is not None and (m >= MARGIN) != (l >= MARGIN)
                             for m, l in zip(means, diag["L"])):
            reasons = ("ratio/mean-normalisation disagreement",)
    return ClauseResult(state, n, diagnostics=diag, marginal_reasons=reasons)


def resolve_look(result, certified):
    state = result.state
    extended = result.n == 192
    fallback = extended and state == "INCONCLUSIVE"
    reasons = (("K1x extension",) if extended else ()) + (("clause 1 fallback",) if fallback else ())
    if fallback:
        state = "REFERENCE-LIMITED" if result.diagnostics["raw_true"] else "INFORMATION-LIMITED"
    if not certified and state in ("TRUE", "INFORMATION-LIMITED"):
        state = "REFERENCE-LIMITED"
    return replace(result, state=state, extended=extended, fallback=fallback,
                   marginal_reasons=reasons + result.marginal_reasons)


def clause1(script, reference, frp, *, certified, already_extended=False, **options):
    for n in ((192,) if already_extended else (96, 192)):
        if len(reference) < n:
            raise ValueError("K1x is required" if n == 192 else "K1 is required")
        kw = {k: (v[:n] if k != "bounds_validated" and v is not None else v)
              for k, v in options.items()}
        result = resolve_look(clause1_look(script[:n], reference[:n], frp[:n], **kw), certified)
        if result.state != "INCONCLUSIVE":
            return result


def clause2_look(differences):
    cols = _pair(differences, 26, signed=True)
    ci = []
    for col in cols:
        totals, scale = _scaled_sums(col)
        totals.sort()
        ci.append([percentile(totals, p) / (26 * scale) for p in (5, Fraction(195, 2))])
    lo, hi = map(list, zip(*ci))
    yes, no = min(lo) > DELTA, min(hi) < DELTA
    if yes and no:
        raise RuntimeError("clause 2 TRUE and FALSE both")
    return ClauseResult("TRUE" if yes else "FALSE" if no else "power-limited", 26,
                        diagnostics=dict(D=[sum(c)/26 for c in cols], lower95=lo, upper97_5=hi, delta=DELTA))


def clause2(expert, models, reference, random_haul, *, invalid_outputs, outputs):
    if len(invalid_outputs) != 2 or len(outputs) != 2:
        raise ValueError("per-model counts required")
    if any(i < 0 or i > o for i, o in zip(invalid_outputs, outputs)):
        raise ValueError("invalid harness counts")
    if any(20*i >= o for i, o in zip(invalid_outputs, outputs)):
        return ClauseResult("harness-limited", 26, diagnostics={"reason": "invalid_outputs"})
    e, r, h = (_column(a, 26) for a in (expert, reference, random_haul))
    m = _pair(models, 26)
    if any(10*x > y for x, y in zip(h, r)):
        raise ValueError("invalid random anchor")
    if any(max(a,b,c)>ref for a,b,c,ref in zip(e,*m,r)):
        raise ValueError("reference revision required")
    return clause2_look([[normalise(a - col[i], 0, r[i]-h[i]) for col in m]
                         for i, a in enumerate(e)])


def lookup_verdict(c1, c2):
    verdict, label = VERDICT_TABLE[c1.state, c2.state]
    marginal = c1.marginal_reasons + c2.marginal_reasons
    if marginal:
        label += "; marginal: " + ", ".join(marginal)
    reason = (c2.diagnostics or {}).get("reason")
    return dict(verdict=verdict, label=label, clause1=asdict(c1), clause2=asdict(c2),
                n=c1.n, marginal_reasons=list(marginal), reason_codes=[reason] if reason else [])


def slot_ids(n, *, dev=False):
    return [f"dev:{i:03}" if dev else f"heldout:H{i:03}" for i in (range(64,64+n) if dev else range(n))]


def policy_name(agent):
    if agent["kind"] in ("script","controller"):
        return agent["name"]
    if agent["kind"] == "diagnostic":
        return agent["base"]+"/"+agent["oracle"]
    return agent["kind"]


def policy_panel(episodes, slots, names, *, purpose=("policy","diagnostic"), mode="haul"):
    """Select only ordinary frozen policies, or the explicitly named oracle projection."""
    wanted = set(slots)
    pairs = {}
    identities = {}
    for ep in episodes.values():
        job = ep.job
        if job["seed_ref"] not in wanted or job["purpose"] not in purpose or job["config"]["mode"] != mode:
            continue
        v = job["config"]["variant"]
        name = names[VARIANTS.index(v)]
        kind = ("diagnostic" if "/" in name else "frp" if name=="frp" else
                "script" if name in ("expert","dive","greedy","random") else "controller")
        if job["agent"]["kind"] != kind or policy_name(job["agent"]) != name:
            continue
        identity = audit.digest(job["agent"])
        audit.require(identities.setdefault(v,identity)==identity,"policy changed within frozen panel")
        key = (job["seed_ref"],v)
        audit.require(key not in pairs and ep.haul is not None, "duplicate or missing scored policy")
        pairs[key] = ep
    audit.require(all((s,v) in pairs for s in slots for v in VARIANTS), "missing required policy episode")
    return [[pairs[s,v] for v in VARIANTS] for s in slots]


def _scores(panel):
    return [[ep.haul for ep in pair] for pair in panel]


def stage_b(c1, rows, uncovered, registry, episodes, model_ids, *, closed, operational_ready=True,
            started_ids=(), launched_ids=None):
    slots = slot_ids(26)
    audit.require([r["logical_ref"] for r in rows[:26]]==slots, "K2 slot order")
    bad = {u["logical_ref"] for u in uncovered}
    failed = [s for s,r in zip(slots,rows) if r["qualification"]["status"]!="ok" or s in bad]
    jobs = [j for j in registry.values() if j["purpose"]=="stage_b"]
    started = sorted(set(started_ids) | {j["job_id"] for j in jobs if j["job_id"] in episodes})
    completed = sorted(j["job_id"] for j in jobs if j["job_id"] in episodes and episodes[j["job_id"]].haul is not None)
    if launched_ids is None:
        launched_ids = [j["job_id"] for j in jobs if j["job_id"] in episodes and episodes[j["job_id"]].steps]
    history = dict(started=started,launched=sorted(set(launched_ids)),completed=completed,
                   launch_count=len(set(launched_ids)),completion_count=len(completed))
    if failed:
        return "finish",ClauseResult("untested",26,diagnostics=dict(reason="k2_reference_failed",failed_slots=failed,**history))
    if c1.state=="TRUE" and not started:
        return "finish",ClauseResult("untested",26,diagnostics=dict(reason="stage_b_skipped",**history))
    if not closed and len(completed)!=52:
        return ("run_stage_b" if operational_ready and not started else "none"),None
    audit.require(len(set(model_ids))==len(model_ids)==2, "two registered step models required")
    pairs = {}
    identities = {}
    for job in jobs:
        a = job["agent"]
        key = (a.get("model"),job["seed_ref"])
        audit.require(a["kind"]=="llm_step" and job["config"]["variant"]=="fog" and job["config"]["mode"]=="haul"
                      and key[0] in model_ids and key[1] in slots and key not in pairs, "invalid stage-B registration")
        # Canary renewals may differ per job; model, effort, prompt and adapter stay pinned.
        settings = {k:v for k,v in a.items() if k!="canary_run_id"}
        audit.require(identities.setdefault(key[0],settings)==settings,"step-model registration changed")
        pairs[key] = episodes.get(job["job_id"])
    joined = [[pairs.get((m,s)) for m in model_ids] for s in slots]
    missing = [[s,m] for s,pair in zip(slots,joined) for m,ep in zip(model_ids,pair) if ep is None or ep.haul is None]
    if missing:
        return "finish",ClauseResult("harness-limited",26,diagnostics=dict(reason="missing_pairs",missing=missing,**history))
    invalid = [sum(not s["valid"] for pair in joined for s in pair[j].steps) for j in range(2)]
    outputs = [sum(len(pair[j].steps) for pair in joined) for j in range(2)]
    if any(20*i>=o for i,o in zip(invalid,outputs)):
        c2 = ClauseResult("harness-limited",26,diagnostics={"reason":"invalid_outputs"})
    else:
        # No numerical play result is inspected until every pair and both model gates pass.
        expert = policy_panel(episodes,slots,("expert","expert"),purpose=("policy",))
        c2 = clause2([p[1].haul for p in expert],_scores(joined),
                     [r["h_ref"] for r in rows[:26]],[r["h_rand"]["fog"] for r in rows[:26]],
                     invalid_outputs=invalid,outputs=outputs)
    return "finish",replace(c2,diagnostics=dict(c2.diagnostics,invalid_outputs=invalid,outputs=outputs,**history))


def bound_panel(root, rows, seeds, episodes, study, files):
    """An asserted bound disproved by play is an integrity failure, even without a usable G."""
    evidence = seeds["reference_evidence"]
    for r in rows:
        highest = max([r["h_ref"]] + [ep.haul for ep in episodes.values() if ep.haul is not None
                      and ep.job["seed_ref"]==r["logical_ref"] and ep.entry["mode"]=="haul"])
        for k in ("ub_market","ub_transport","ub_list"):
            audit.require(r[k] is None or highest<=r[k], "validated trajectory exceeds "+k)
    if not evidence or not evidence["reset_audit_sha"]:
        return None,False
    def verify():
        reset = audit.reset_evidence(root,seeds,rows,episodes)
        result = []
        for row in rows:
            group = [x for x in reset["rows"] if x["logical_ref"]==row["logical_ref"]]
            audit._replay_runs(row,episodes)
            result.append(bound_audit.audit_slot(row,group,episodes,root,study["constants_hash"]))
        return result
    result = audit._available(verify)
    return result,result is not None and files.get("bound_controls")=={"toy_equal":64,"tiny_at_least_optimum":40}


def global_stop(reason):
    return dict(verdict="NO-VERDICT",label="global validity",reason_codes=["global_validity"],
                detail=reason,clause1=None,clause2=None,marginal_reasons=[])


def _gate_evidence(study, files):
    controls = files.get("validity",{})
    required = ("integrity_tests","a1_a6","a7_released","a8_reviewed","canary","leak_tests","frp_isolated","freeze")
    audit.require(all(controls.get(k) is True for k in required), "unreleased validity gates")
    audit.validate("q10_decision",study["q10"])
    audit.validate("controller_registration",{k:study[k] for k in ("controller_track","controller_reason")})
    scripts = study["selected_scripts"]
    controllers = study.get("controllers",[])
    if study["controller_track"]=="enabled":
        audit.require(len(set(controllers))==len(controllers)==4, "missing frozen controllers")
    else:
        audit.require(not controllers,"controller outage includes enabled candidates")
    audit.require(len(scripts)==2 and all(name in ("expert",*controllers) for name in scripts),
                  "controller outage registration")


def _check_canaries(root, study, files, episodes, jobs):
    bindings = list(files.get("canary",{}).get("bindings",[]))
    if study.get("canary") and study["canary"] not in bindings:
        bindings.append(study["canary"])
    by_key = {(b["launcher_key"],b["canary_run_id"]):b for b in bindings}
    audit.require(len(by_key)==len(bindings), "duplicate canary binding")
    journal = audit.read_bytes(root/"ledgers"/(jobs["ledger_sha"]+".jsonl"),jobs["ledger_sha"])
    reserves = {}
    launched = set()
    b_start = None
    for raw in journal.splitlines():
        r = audit.decoded(raw)
        if r["rec"]!="reserve":
            if r["attempt"]["started_utc"] is not None:
                launched.add(reserves[r["invocation_id"]]["job_id"])
            continue
        reserves[r["invocation_id"]] = r
        if b_start is None and r["reservation"]!="preflight":
            b_start = r["reserved_utc"]
    for job_id,ep in episodes.items():
        j = ep.job
        if j["canary_run_id"] is None:
            continue
        binding = by_key.get((j["launcher_key"],j["canary_run_id"]))
        audit.require(binding is not None,"missing launcher binding")
        start = b_start if b_start and j["purpose"]=="stage_b" else ep.header["started_utc"]
        audit.check_canary(root,j,binding,start)
    for name,renewal in files.items():
        if not name.startswith("renewal/"):
            continue
        audit.validate("canary_renewal",renewal)
        first, key = renewal["first_invocation_id"], renewal["job_id"]
        audit.require(name==f"renewal/{key}/{first}" and first in reserves and reserves[first]["job_id"]==key
                      and key in episodes,"wrong renewal boundary")
        row = episodes[key].job
        replacement = dict(row,launcher_key=renewal["launcher_key"],canary_run_id=renewal["canary_run_id"])
        binding = by_key.get((replacement["launcher_key"],replacement["canary_run_id"]))
        audit.require(binding is not None,"missing renewed canary")
        audit.check_canary(root,replacement,binding,reserves[first]["reserved_utc"],renewal=True)
    b_jobs = {key for key,ep in episodes.items() if ep.job["purpose"]=="stage_b"}
    return b_jobs.intersection(r["job_id"] for r in reserves.values()), b_jobs.intersection(launched)


def _reached_decision(root, job, inputs, files):
    study, seeds, jobs = (inputs[k] for k in ("study","seeds","jobs"))
    rows = audit.checked_seeds(seeds)
    audit.require([r["logical_ref"] for r in rows]==slot_ids(192), "held-out membership")
    ev = seeds["reference_evidence"]
    reached = set(ev["reached_slots"] if ev else slot_ids(96))
    registry, episodes = audit.phase_batch(root,job,inputs,files,reached_slots=reached)
    root = audit.run_directory(root,job)
    for key,j in registry.items():
        if j["seed_ref"] in reached and j["purpose"] not in ("stage_b","preflight"):
            ep = episodes.get(key)
            audit.require(ep is not None and ep.haul is not None, "closed invalid or missing stage-A job")
    _gate_evidence(study,files)
    n = len(ev["reached_slots"]) if ev else sum(r["ref_frozen_hash"] is not None for r in rows)
    if not ev or n not in (96,192) or any(r["h_ref"] is None for r in rows[:n]):
        return {},"none","operational_hold"
    rows = rows[:n]
    slots = slot_ids(n)
    audit.require(not ev or ev["reached_slots"]==slots, "incorrect reached panel")
    started,launched = _check_canaries(root,study,files,episodes,jobs)
    by_slot = {r["logical_ref"]:r for r in rows}
    for j in registry.values():
        slot = j["seed_ref"]
        if slot not in by_slot:
            continue
        ep = episodes.get(j["job_id"])
        if ep is not None and ep.haul is not None and ep.entry["mode"]=="haul":
            audit.require(ep.haul<=by_slot[slot]["h_ref"],"validated Haul exceeds frozen reference")
        audit.require(j["seed_commitment"]==by_slot[slot]["seed_commitment"], "wrong slot commitment")
    randoms = {s:[] for s in slots}
    for ep in episodes.values():
        slot = ep.job["seed_ref"]
        if slot in randoms and ep.job["grant"]["kind"]=="random":
            randoms[slot].append(ep)
    for r in rows:
        audit.check_anchors(r,randoms[r["logical_ref"]])
    scripts = _scores(policy_panel(episodes,slots,study["selected_scripts"]))
    frp = _scores(policy_panel(episodes,slots,("frp","frp")))
    first = slots[:96]
    for name in ("dive","greedy","expert",*study.get("controllers",[])):
        policy_panel(episodes,first,(name,name))
    for name in ("expert/rules","expert/rules+hazards"):
        policy_panel(episodes,slots,(name,name))
    audit.require(jobs["seed_set_hash"]==seeds["membership_sha"] and
                  jobs["reference_set_hash"]==rows[0]["ref_frozen_hash"], "manifest freeze mismatch")
    bounds, valid = bound_panel(root,rows,seeds,episodes,study,files)
    cert, sha = audit.certify_reference(root,seeds,rows,episodes,study,files)
    if ev and ev["certification_sha"]:
        audit.require(sha==ev["certification_sha"],"certificate mismatch")
    refs = dict(seed_set_hash=seeds["membership_sha"],ref_frozen_hash=cert["ref_frozen_hash"],
                certification_sha=sha,n=n,numpy=np.__version__)
    refs["bounds_validated"] = valid
    refs["reference_over_bound"] = [Fraction(r["h_ref"],u) if u else None for r,u in zip(rows,bounds)] if valid else None
    refs["bounds"] = bounds if valid else None
    c1 = resolve_look(clause1_look(scripts,[r["h_ref"] for r in rows],frp,upper_bound=bounds,
        bounds_validated=valid,random_haul=[[r["h_rand"][v] for v in VARIANTS] for r in rows],
        qualified=[r["qualification"]["status"]=="ok" for r in rows]),cert["status"]=="passed")
    if c1.state=="INCONCLUSIVE":
        return dict(**refs,clause1=asdict(c1),reason_codes=["k1x"]), "extend_k1",None
    closed = job["phase"]==5 or files.get("operations",{}).get("closed") is True
    ready = files.get("operations",{}).get("ready") is True
    if any(r["qualification"]["status"]=="pending" for r in rows[:26]):
        return {},"none","operational_hold"
    if ev["membership_sha"]!=seeds["membership_sha"]:
        raise audit.IntegrityError("reference evidence membership mismatch")
    next_step,c2 = stage_b(c1,rows,ev["uncovered"] if ev else [],registry,episodes,study.get("model_ids",()),
                           closed=closed,operational_ready=ready,started_ids=started,launched_ids=launched)
    if next_step=="none":
        return {},next_step,"operational_hold"
    result = lookup_verdict(c1,c2) if c2 else dict(clause1=asdict(c1),reason_codes=["eligible"])
    return dict(result,**refs),next_step,None


def clause1_phase(root, job, inputs):
    files = audit.index_files(root,inputs["evidence"],"evidence")
    try:
        result,next_step,hold = _reached_decision(root,job,inputs,files)
    except (audit.IntegrityError,FileNotFoundError) as exc:
        result,next_step,hold = global_stop(str(exc)),"finish",None
    if hold:
        return None,next_step,hold
    basis = dict(run_id=inputs["jobs"]["run_id"],phase=job["phase"],ref_frozen_hash=result.get("ref_frozen_hash"),
                 next=next_step,**{k+"_sha":v["sha256"] for k,v in job["inputs"].items()})
    audit.validate("decision_basis",basis)
    return dict(basis=basis,result=display(result)),next_step,None


if __name__=="__main__":
    raise SystemExit(audit.phase_main("clause1",clause1_phase))
