"""Final report on the already decided snapshot and its registered supplementary signals."""
from fractions import Fraction
from statistics import median
from collections import Counter

from . import certify as audit
from .a7 import episode_summary
from .killtest import (VARIANTS, _column, check_study, display, normalise, policy_panel, ratio_summary,
                       rational, slot_ids)


def calibration(episodes):
    """Pair all three forecasts with the truth in that very same (job, call) record."""
    briers = {k:[] for k in ("agent","prior","expert")}
    count = {"fuel_to_surface":0,"p_hazard":0,"hold_value":0}
    malformed = dict.fromkeys(count,0)
    used = set()
    for ep in episodes:
        for p in ep.probes:
            key = ep.job["job_id"],p["i"]
            audit.require(key not in used, "duplicate probe snapshot")
            used.add(key)
            truth = p["truth"]
            for q in count:
                count[q] += int(q!="fuel_to_surface" or truth[q] is not None)
                malformed[q] += int(q in p["scores"]["malformed"])
            for name,answer in (("agent",p["answers"]),("prior",p["prior_forecast"]),("expert",p["expert_forecast"])):
                prob = (answer or {}).get("p_hazard")
                briers[name].append(1 if prob is None else (rational(prob)-truth["hazard_on_path"])**2)
    sums = {k:sum(v,Fraction()) for k,v in briers.items()}
    n = len(used)
    return dict(probes=n,counts=count,malformed=malformed,
                mean_brier={k:x/n if n else None for k,x in sums.items()},
                skill={k:1-sums[k]/sums["prior"] if sums["prior"] else None for k in ("agent","expert")},
                reason=None if sums["prior"] else "zero_prior_brier" if n else "no_probes")


def gap_decomposition(script,expert,rules,hazards,reference):
    total = sum(reference)
    differences = (sum(expert)-sum(script),sum(rules)-sum(expert),sum(hazards)-sum(rules),
                   total-sum(hazards),sum(hazards))
    return {k:Fraction(d,total) if total else None for k,d in
            zip(("selection","rules","hazards","remaining","L_ii"),differences)}


def supplementary(episodes,rows,study):
    slots = slot_ids(96)
    r = _column([row["h_ref"] for row in rows[:96]],96)
    names = ("expert",*study.get("controllers",[]),"frp","expert/rules","expert/rules+hazards")
    panels = {k:policy_panel(episodes,slots,(k,k)) for k in names}
    candidates, gap = {}, {}
    for j,v in enumerate(VARIANTS):
        cols = {k:[pair[j].haul for pair in p] for k,p in panels.items()}
        gap[v] = gap_decomposition(cols[study["selected_scripts"][j]],cols["expert"],cols["expert/rules"],
                                   cols["expert/rules+hazards"],r)
        for k in ("expert",*study.get("controllers",[])):
            summary = episode_summary([pair[j] for pair in panels[k]])
            summary["L"] = ratio_summary(cols[k],r) if min(r)>0 else dict(
                point=Fraction(sum(cols[k]),sum(r)) if sum(r) else None,ci=None,reason="nonpositive_reference")
            summary["U"] = ratio_summary(cols[k],cols["frp"])
            norms = [normalise(h,row["h_rand"][v],ref) for h,ref,row in zip(cols[k],r,rows)
                     if row["qualification"]["status"]=="ok"]
            summary.update(mean_norm=sum(norms)/len(norms) if norms else None,
                           median_norm=median(norms) if norms else None,qualified_count=len(norms))
            candidates.setdefault(k,{})[v] = summary
    probes = {m:calibration(ep for ep in episodes.values() if ep.job["purpose"]=="stage_b" and
                           ep.job["agent"]["model"]==m) for m in study.get("model_ids",[])}
    return dict(S1=candidates,S2=gap,L_full_ii=gap["full"]["L_ii"],S3=probes)


def reached_scores(episodes, rows, scripts, model_ids, *, k2_eligible):
    slots = [r["logical_ref"] for r in rows]
    chosen = policy_panel(episodes,slots,scripts)
    out = {"script": {}, "models": {}}
    for j,v in enumerate(VARIANTS):
        eps = [p[j] for p in chosen]
        out["script"][v] = score_summary(eps,rows,v)
    for m in model_ids:
        ep_by_slot = {ep.job["seed_ref"]:ep for ep in episodes.values() if ep.job["purpose"]=="stage_b"
                      and ep.job["agent"]["model"]==m}
        pairs = [(ep_by_slot.get(r["logical_ref"]),r) for r in rows[:26]]
        complete = [(ep,r) for ep,r in pairs if ep is not None and ep.haul is not None]
        out["models"][m] = dict(slots=slot_ids(26),missing=26-len(complete),
                                raw_hauls=[ep.haul if ep else None for ep,r in pairs])
        if k2_eligible and len(complete)==26:
            out["models"][m].update(score_summary([ep for ep,r in complete],rows[:26],"fog"))
    return out


def score_summary(eps,rows,variant):
    summary = episode_summary(eps)
    norms = [normalise(ep.haul,r["h_rand"][variant],r["h_ref"]) for ep,r in zip(eps,rows,strict=True)
             if r["qualification"]["status"]=="ok"]
    summary.update(qualified_count=len(norms),mean_norm=sum(norms)/len(norms) if norms else None,
                   median_norm=median(norms) if norms else None)
    return summary


def ledger_summary(root, jobs):
    sha = jobs["ledger_sha"]
    journal = audit.read_bytes(root/"ledgers"/(sha+".jsonl"),sha)
    grants, starts, interrupted = Counter(), 0, 0
    for line in journal.splitlines():
        row = audit.decoded(line)
        if row["rec"]=="reserve":
            grants[row["reservation"]]+=1
        else:
            starts += int(row["attempt"]["started_utc"] is not None)
            interrupted += int(row["attempt"]["outcome"]=="interrupted")
    return dict(grants={k:grants[k] for k in ("action","probe","shared","preflight")},
                confirmed_starts=starts,interrupted=interrupted)


def report_phase(root, job, inputs):
    decision = audit.index_files(root,inputs["decision"],"decision")
    basis = decision["basis"]
    audit.validate("decision_basis",basis)
    audit.require(basis["next"]=="finish" and basis["run_id"]==inputs["jobs"]["run_id"]
                  and all(basis[k+"_sha"]==job["inputs"][k]["sha256"] for k in ("study","seeds","jobs","registry","evidence")),
                  "report and decision refer to different barriers")
    result = decision["result"]
    out = dict(decision=result,basis=basis,invocations=inputs["jobs"]["invocations"])
    if "global_validity" not in result["reason_codes"]:
        study = inputs["study"]
        check_study((root / job["inputs"]["study"]["path"]).parent, study)
        files = audit.index_files(root,inputs["evidence"],"evidence")
        rows = audit.checked_seeds(inputs["seeds"])[:result["n"]]
        _,eps = audit.phase_batch(root,job,inputs,files,reached_slots={r["logical_ref"] for r in rows})
        root = audit.run_directory(root,job)
        out.update(supplementary(eps,rows,study))
        out["K1_slots"] = slot_ids(96)
        out["study_scores"] = reached_scores(eps,rows,study["selected_scripts"],study.get("model_ids",[]),
                                              k2_eligible="k2_reference_failed" not in result["reason_codes"])
        out["ledger"] = ledger_summary(root,inputs["jobs"])
        out["reference_evidence"] = inputs["seeds"]["reference_evidence"]
        out["certification"] = audit.addressed(root,"v2",result["certification_sha"],"certification")
        out["reference_conclusion"] = ("empirically qualified reference" if out["certification"]["status"]=="passed"
                                       else "empirical reference qualification failed")
        pairs = []
        for row in rows:
            if not row["cold_jobs"]:
                break
            runs = {p["job_id"]:p for p in row["planner_runs"]}
            ids = [row["cold_jobs"][k] for k in ("pa_standard","pb_standard")]
            if any(key not in runs for key in ids):
                break
            pairs.append([runs[key]["result"]["haul"] for key in ids])
        out["agreement"] = audit.agreement(pairs) if len(pairs)==len(rows) else None
        out["slots"] = [dict(logical_ref=r["logical_ref"],h_cold=r["h_cold"],h_ref=r["h_ref"],
                        qualification=r["qualification"],h_rand=r["h_rand"],ub_market=r["ub_market"],
                        ub_list=r["ub_list"],ub_transport=r["ub_transport"]) for r in rows]
        out["flagged_variants"] = inputs["study"].get("a7_flagged",[])
    return {"report":display(out)},"finish",None


if __name__=="__main__":
    raise SystemExit(audit.phase_main("report",report_phase))
