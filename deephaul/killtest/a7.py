"""Dev-only script selection and the pre-spend redesign gate."""
from collections import Counter
from fractions import Fraction
from statistics import mean

from . import certify as audit
from .killtest import (VARIANTS, _column, _pair, _scores, display, percentile, policy_name,
                       policy_panel, ratio_summary, slot_ids)


def choose_scripts(dev_candidates, dev_ref):
    _column(dev_ref,64)
    audit.require("expert" in dev_candidates, "A7 needs the frozen expert")
    names = sorted(dev_candidates,key=lambda n:(n!="expert",n.encode("utf-8")))
    sums = {name:list(map(sum,_pair(dev_candidates[name],64))) for name in names}
    return tuple(max(names,key=lambda name:sums[name][j]) for j in range(2))


def headroom(script_sums, challengers):
    head = {name:[10*s<9*c for s,c in zip(script_sums,totals,strict=True)] for name,totals in challengers.items()}
    flagged = [v for i,v in enumerate(VARIANTS) if not any(values[i] for values in head.values())]
    return dict(headroom=head,flagged=flagged,passed=len(flagged)<2)


def descriptive_ratio(a,b):
    result = ratio_summary(a,b,quantiles=(Fraction(5,2),Fraction(195,2)),undefined_zero=True)
    return dict(result,reason="undefined_0_over_0" if result["undefined"] else None)


def episode_summary(eps):
    cpu = [Fraction(ep.metrics["cpu_ns"],10**9) for ep in eps if ep.metrics is not None]
    counts = Counter(ep.tail["outcome"] for ep in eps)
    n = len(eps)
    return dict(hauls=[ep.haul for ep in eps],sum=sum(ep.haul for ep in eps),
                mean=Fraction(sum(ep.haul for ep in eps),n),arrival_rate=Fraction(counts["arrived"],n),
                outcomes=dict(sorted(counts.items())),mean_calls=Fraction(sum(ep.tail["calls"] for ep in eps),n),
                mean_ticks=Fraction(sum(ep.tail["tick"] for ep in eps),n),cpu_count=len(cpu),
                cpu_mean=mean(cpu) if cpu else None,cpu_p95=percentile(sorted(cpu),95) if cpu else None,
                cpu_max=max(cpu,default=None),agent_hashes=sorted({ep.job["agent_tag"] for ep in eps}),
                config_hashes=sorted({audit.digest(ep.job["config"]) for ep in eps}),
                agent_configs=sorted({ep.metrics["config_sha"] for ep in eps if ep.metrics}),
                code_hashes=sorted({ep.metrics["bundle_sha"] for ep in eps if ep.metrics}))


def evaluate(panels, reference, controller_names, *, strength, cold_check):
    candidates = ("expert",*controller_names)
    require_names = {"expert","frp","expert/rules+hazards",*controller_names}
    audit.require(set(panels)==require_names and len(candidates)==len(set(candidates)), "A7 agent set")
    scores = {name:_scores(panel) for name,panel in panels.items()}
    ref = _column(reference,64)
    selected = choose_scripts({k:scores[k] for k in candidates},ref)
    data = {k:_pair(value,64) for k,value in scores.items()}
    audit.require(all(x<=h for cols in data.values() for col in cols for x,h in zip(col,ref)),
                  "polish dev reference before A7")
    totals = [sum(data[name][i]) for i,name in enumerate(selected)]
    challengers = {k:list(map(sum,data[k])) for k in ("frp",*controller_names)}
    gate = headroom(totals,challengers)
    agents = {}
    for name,pan in panels.items():
        agents[name] = {}
        for j,v in enumerate(VARIANTS):
            out = episode_summary([pair[j] for pair in pan])
            out["L"] = descriptive_ratio(data[name][j],ref)
            out["U"] = descriptive_ratio(data[name][j],data["frp"][j])
            agents[name][v] = out
    information = {v:(sum(data["expert/rules+hazards"][j])-sum(data["expert"][j]))/sum(ref) if sum(ref) else None
                   for j,v in enumerate(VARIANTS)}
    release = gate["passed"] and sum(ref)>0 and strength["measurable"] is True
    return dict(**gate,release=release,label="A7 PASS" if release else "A7 FAIL — REDESIGN / OWNER REVIEW REQUIRED",
                selected_scripts=list(selected),agents=agents,information_increment=information,
                L_full_ii=agents["expert/rules+hazards"]["full"]["L"],strength=strength,
                cold_reference=cold_check,challenge_ratio={k:[None if not c and not s else
                float("inf") if not c else s/c for s,c in zip(totals,t)] for k,t in challengers.items()})


def a7_phase(root, job, inputs):
    files = audit.index_files(root,inputs["evidence"],"evidence")
    if files.get("frp_offline_controls") is not True:
        return None,"none","operational_hold"
    strength = files["strength"]
    registry,episodes = audit.phase_batch(root,job,inputs,files)
    rows = audit.checked_seeds(inputs["seeds"])
    slots = slot_ids(64,dev=True)
    by_slot = {r["logical_ref"]:r for r in rows}
    rows = [by_slot[s] for s in slots]
    evidence = inputs["seeds"]["reference_evidence"] or {}
    reached = evidence.get("reached_slots",slots)
    freeze = audit.digest([[slot,by_slot[slot]["h_ref"]] for slot in reached])
    audit.require(set(slots)<=set(reached),"A7 uses all dev checking slots")
    audit.require(all(r["qualification"]["status"]=="ok" and r["ref_frozen_hash"]==freeze for r in rows),
                  "incomplete dev reference")
    controllers = sorted({policy_name(row["agent"]) for row in registry.values()
                          if row["purpose"] == "policy" and row["agent"]["kind"] == "controller"
                          and row["seed_ref"] in slots})
    panels = {name:policy_panel(episodes,slots,(name,name)) for name in
              ("expert","frp","expert/rules+hazards",*controllers)}
    audit.require(all(ep.metrics for p in panels.values() for pair in p for ep in pair), "missing CPU metrics")
    violations = {ep.job["seed_ref"] for ep in episodes.values() if ep.job["seed_ref"] in slots
                  and ep.entry["mode"]=="haul" and ep.job["agent"]["kind"]!="planner" and ep.haul is not None
                  and ep.haul>by_slot[ep.job["seed_ref"]]["h_cold"]}
    report = evaluate(panels,[r["h_ref"] for r in rows],controllers,strength=strength,
                      cold_check=audit.check3(rows,violations,[]))
    report.update(seed_set_hash=inputs["seeds"]["membership_sha"],ref_frozen_hash=freeze,
                  reached_slots=slots,certification_sha=(inputs["seeds"]["reference_evidence"] or {}).get("certification_sha"))
    return {"results":display(report)},"none",None if report["release"] else "a7_hold"


if __name__=="__main__":
    raise SystemExit(audit.phase_main("a7",a7_phase))
