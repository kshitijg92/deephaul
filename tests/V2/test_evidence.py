"""Independent barrier, replay, bound and forecast tests using the unmodified C0 data."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deephaul.core.canon import canon
from deephaul.killtest import bound_audit as b, certify as c, killtest as k, report
from deephaul.schemas.validate import validate
from deephaul.testing.fixtures import corpus

DATA = Path(__file__).resolve().parents[2]/"deephaul/testing/fixtures"
R = json.loads((DATA/"reference_vectors.json").read_bytes())
G = json.loads((DATA/"gate_vectors.json").read_bytes())
REC = json.loads((DATA/"recovery_vectors.json").read_bytes())
SRC = R["audit_source"]
CONSTANTS = next(obj for obj in R["files"].values() if isinstance(obj,dict) and "ore_mass" in obj)


@pytest.fixture
def files(tmp_path):
    for path,obj in (R["files"]|G["files"]).items():
        out=tmp_path/path
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(canon(obj))
    for path,rows in R["logs"].items():
        (tmp_path/path).write_bytes(b"".join(canon(r)+b"\n" for r in rows))
    for name in R["run_ids"]:
        raw=b""
        dest=tmp_path/name/"ledgers"/(sha256(raw).hexdigest()+".jsonl")
        dest.parent.mkdir(parents=True)
        dest.write_bytes(raw)
    return tmp_path


@pytest.fixture
def batch(files):
    root=files/SRC["run_id"]
    evidence=c.index_files(files,R["files"][R["dev_index"]["path"]],"evidence")
    rows,eps=c.load_batch(root,R["files"][R["dev_head"]["path"]],evidence["manifest"],evidence,
        registry_sha=SRC["registry_sha"],authority_sha=SRC["authority_sha"],manifest_sha=SRC["manifest_sha"])
    return root,rows,eps


@pytest.mark.parametrize("case",corpus("log"),ids=lambda case:case["id"])
def test_frozen_log_corpus(case):
    if case["expected"]["valid"]:
        validate("log",case["input"])
    else:
        with pytest.raises(Exception,match=".+"): validate("log",case["input"])


@pytest.mark.parametrize("fault",["registration","report","tip","reanchor","none"])
def test_join_requires_independent_evidence(files,fault):
    root=files/SRC["run_id"]
    evidence=c.index_files(files,R["files"][R["dev_index"]["path"]],"evidence")
    reg=deepcopy(R["files"][R["dev_head"]["path"]])
    manifest=deepcopy(evidence["manifest"])
    ep=manifest["episodes"][0]
    if fault=="registration":
        reg["rows"][0]["job_id"]+="x"
    if fault=="report":
        evidence["validation/"+ep["job_id"]]["status"]="invalid"
    if fault=="tip":
        raw=(root/ep["log"]).read_bytes().replace(b'"haul":24',b'"haul":25')
        (root/ep["log"]).write_bytes(raw)
    if fault=="reanchor":
        manifest["registry_sha"]=c.digest(reg["rows"])
    def run():
        return c.load_batch(root,reg,manifest,evidence,registry_sha=SRC["registry_sha"],authority_sha=SRC["authority_sha"],
                            manifest_sha=SRC["manifest_sha"])
    if fault!="none":
        with pytest.raises((ValueError,KeyError)):run()
    else:
        assert len(run()[1])==6


@pytest.mark.parametrize("mut",["none","variant","parent","code","mate","result","work"])
def test_dual_replay_and_checkpoint(batch,mut):
    _,_,eps=batch
    original=R["planner_runs"][0]
    r=deepcopy(R["continuation"])
    if mut=="variant":r["replays"]["full"]=r["replays"]["fog"]
    if mut=="parent":r["result"]["checkpoint_parent_sha"]=r["checkpoint_parent_sha"]="0"*64
    if mut=="code":r["result"]["code_hash"]="0"*64
    if mut=="mate":r["replays"]["full"]=original["replays"]["full"]
    if mut=="result":r["result"]["haul"]-=1
    if mut=="work":r["work_units_this_run"]+=1
    if mut=="none":
        for p in R["planner_runs"]:
            assert c.check_planner(p,eps,"fixture:straight").arrived
        assert c.check_planner(r,eps,"fixture:straight",original).haul==24
    else:
        with pytest.raises(ValueError): c.check_planner(r,eps,"fixture:straight",original)


def test_exact_classes_and_certification_pending(batch):
    root,_,eps=batch
    controls=c.addressed(root,"v1",R["reference_evidence"]["tiny_report_sha"])
    assert c.tiny_check(root,R["reference_evidence"],eps,controls["suite_sha"]) is None
    reports=[c.exact_result(root,v["exact_digest"]) for v in c.addressed(root,"v1",controls["brute_force_sha"])]
    assert any(x["status"]=="OPTIMAL" and x["optimum"]==0 for x in reports)
    assert any(x["status"]=="NO_ARRIVAL" and x["optimum"] is None for x in reports)
    flags=dict(c0=True,c1=None,c2=True,c3=True,c5=True)
    for barrier,status in ((False,"pending"),(True,"failed")):
        assert c.certificate("a"*64,"b"*64,["heldout:H000"],flags,True,at_barrier=barrier)["status"]==status
    assert c.certificate("a"*64,"b"*64,["heldout:H000"],dict(flags,c1=True),True,at_barrier=True)["status"]=="passed"
    codes=[p["result"]["code_hash"] for p in R["planner_runs"]]
    assert c.independence_check(root,R["reference_evidence"],codes)
    assert not c.independence_check(root,R["reference_evidence"],codes[::-1])
    with pytest.raises(ValueError):c.tiny_check(root,R["reference_evidence"],eps,"f"*64)


def test_checkpoint_400kg_and_prior_saturation():
    for row in R["bounds"]:
        inp=row["inputs"]
        assert b.market_bounds(CONSTANTS,inp["ore_counts"],inp["prices"],start=inp["start"])==(row["ub_market"],row["ub_list"])
    assert R["bounds"][1]["ub_market"]-R["bounds"][0]["ub_market"]==800


def test_exhaustive_64_two_ore_economies():
    rng=np.random.default_rng(19)
    for _ in range(64):
        n=list(map(int,rng.integers(0,7,2)))+[0]*4
        p=list(map(int,rng.integers(1,400,6)))
        prior=list(map(int,rng.integers(1,42,2)))+[0]*4
        start=dict(y=119,credits=10,cargo=[1,2,0,0,0,0],sold_surface=prior,hold_tier=0,shield_tier=0)
        constants=deepcopy(CONSTANTS)
        caps=[35,60,95]
        prices=[0,4,12]
        constants["profile"]["tier_value"][2]=caps
        constants["profile"]["tier_price"][2]=prices
        a,bn=n[0]+1,n[1]+2
        def sale(o,i,length):
            return sum(p[o]*max(40,100-2*j)//100 for j in range(i,i+length))
        expected=max(10-sum(prices[:h+1])+sale(0,0,d)+sale(1,0,e)+sale(0,prior[0],a-d)+sale(1,prior[1],bn-e)
                     for h,cap in enumerate(caps) for d,e in product(range(a+1),range(bn+1)) if 15*d+20*e<=cap)
        assert b.market_bound(constants,n,p,start=start)==expected


def dual_example():
    lp=dict(width=32,height=120,depot_row=119,tick_budget=3000,call_cap=400,ore_cells=[[2,11,2,6]],
            burn=[1]*6,hold_caps=[100,140,230,360,560],hold_costs=[0,600,840,1170,1820],
            gate_cost=1150,cell_price=110,cell_fuel=150,initial_fuel=300,initial_credits=400)
    inputs=dict(ore_counts=[0,0,0,0,0,1],prices=[1000]*6,start=None,lp=lp)
    ident=c.digest(inputs)
    dual=dict(inputs_sha=ident,tiers=[dict(hold_tier=h,multipliers=[[0,1] for _ in range(260)]) for h in range(5)])
    # One cell, 232 trips, hold/time/fuel, and 24 market inequalities.
    inputs.update(inputs_sha=ident,reset_hash="sha256:"+"0"*64,constants_hash=c.digest(CONSTANTS),
                  certificate_sha=c.digest(dual))
    return inputs,dual


@pytest.mark.parametrize("fault",["none","host","histogram","denominator","tier","start","fraction"])
def test_exact_transport_certificate(fault):
    inputs,dual=dual_example()
    if fault=="none":
        assert b.transport_bound(inputs,CONSTANTS,dual)==1250
        return
    if fault=="fraction":
        for t in dual["tiers"]:
            t["multipliers"][0]=[1,3]
        inputs["certificate_sha"]=c.digest(dual)
        assert b.transport_bound(inputs,CONSTANTS,dual)==1250
        return
    if fault=="host":inputs["lp"]["ore_cells"][0][2]=4
    if fault=="histogram":inputs["ore_counts"][0]=1
    if fault=="denominator":dual["tiers"][0]["multipliers"][0]=[1,0]
    if fault=="tier":dual["tiers"].pop()
    if fault=="start":inputs["start"]=R["bounds"][0]["inputs"]["start"]
    inputs["certificate_sha"]=c.digest(dual)
    with pytest.raises(ValueError): b.transport_bound(inputs,CONSTANTS,dual)


def test_interrupted_grant_separate_from_starts_and_denials():
    r=REC["crashes"][0]
    journal=[*r["journal"],r["expected_finish"]]
    reserve=journal[0]
    tail=dict(rec="attempt_final",calls=20,attempts=[journal[1]["attempt"]])
    ep=c.Episode(dict(seed_ref=reserve["seed_ref"]),{},{},[],[],tail)
    eps={reserve["job_id"]:ep}
    assert c.grant_totals(journal,eps)==dict(stage_b_reserved=1,shared_reserved=0,preflight_reserved=0)
    assert c.grant_totals(REC["standalone"],{})["preflight_reserved"]==1
    assert journal[1]["attempt"]["started_utc"] is None
    with pytest.raises(ValueError):c.grant_totals(journal,{})
    with pytest.raises(ValueError):c.grant_totals(journal+[journal[-1]],eps)
    ep.tail["attempts"]=[]
    assert c.grant_totals([],eps)["stage_b_reserved"]==0


def test_s3_uses_each_snapshots_validated_forecasts():
    records=[REC["controller"]["record"],dict(REC["denied"]["probe"]["record"],i=40)]
    ep=c.Episode(dict(job_id="j"),{},{},[],records,{})
    res=report.calibration([ep])
    assert res["mean_brier"]==dict(agent=Fraction(26,50),prior=Fraction(1,25),expert=Fraction(1,64))
    assert res["skill"]["agent"]==-12 and res["malformed"]["p_hazard"]==1
    with pytest.raises(ValueError):report.calibration([ep,ep])
    assert report.calibration([])["reason"]=="no_probes"


def test_launcher_expiry_and_wrong_key(files):
    root=files/R["run_ids"][1]
    batch=R["files"][R["held_head"]["path"]]
    rows=c.registry_rows(root,batch,R["held_head"]["sha256"],R["study"]["sha256"])
    for case in R["launcher"]["checks"]:
        binding=dict(R["launcher"]["canary"],launcher_key=case["key"],passed=case["passed"])
        day=16+case["age_days"]
        def check():return c.check_canary(root,rows["held-frp"],binding,f"2026-11-{day:02}T09:00:00Z")
        if case["expected"]=="launch":check()
        else:
            with pytest.raises(ValueError):check()


def test_phase_envelope_global_stop_and_bad_digest(files):
    entry=next(r for r in G["envelopes"] if r["name"]=="invalid-stage-a")
    job=dict(deepcopy(entry["job"]),run_dir=str(files))
    path=files/"input.json"
    def run():
        path.write_bytes(canon(job))
        proc=subprocess.run([sys.executable,"-m","deephaul.killtest.killtest","--job",str(path)],capture_output=True)
        result=json.loads(proc.stdout)
        assert result==json.loads((files/job["output_path"]).read_bytes())
        return proc.returncode,result
    code,result=run()
    assert code==0 and result["next"]=="finish"
    index=c.decoded(c.read_bytes(files/result["outputs"]["decision"]["path"],result["outputs"]["decision"]["sha256"]))
    decision=c.index_files(files,index,"decision")
    assert decision["result"]["reason_codes"]==["global_validity"]
    assert "stage-A job" in decision["result"]["detail"]
    assert decision["basis"]["ref_frozen_hash"] is None
    job["inputs"]["jobs"]=dict(job["inputs"]["jobs"],sha256="a"*64)
    code,result=run()
    assert code and result["status"]=="error" and result["outputs"]=={}


@pytest.mark.parametrize("fault",["none","reset","histogram","host","constants","audit_flag"])
def test_independent_physical_evidence(files,fault):
    root=files/R["run_ids"][1]
    vec=R["bounds"][0]
    inp=deepcopy(vec["inputs"])
    original=c.addressed(root,"v1",R["reference_evidence"]["reset_audit_sha"],"reset_audit")["rows"][0]
    rec=deepcopy(original)
    reg=R["files"][R["bound_head"]["path"]]
    manifest=R["files"][R["bound_manifest"]["path"]]
    job=next(j for j in reg["rows"] if j["job_id"]==rec["job_id"])
    entry=next(j for j in manifest["episodes"] if j["job_id"]==rec["job_id"])
    validation={"validation/"+job["job_id"]:dict(ok=True,status="valid_final",log=entry["log"],
                                                 checks=1,first_divergence=None)}
    ep=c.validated_episode(root,job,entry,validation,manifest["run_id"])
    rec["logical_ref"]=job["seed_ref"]
    row=dict(logical_ref=job["seed_ref"],ub_inputs=inp,ub_market=vec["ub_market"],ub_list=vec["ub_list"],ub_transport=None,
             planner_runs=[dict(replays={"fog":{"job_id":job["job_id"]}},checkpoint_parent_sha=None)])
    if fault=="reset":rec["reset_hash"]="sha256:"+"0"*64
    if fault=="histogram":inp["ore_counts"][0]+=1
    if fault=="host":inp["lp"]=dual_example()[0]["lp"]
    if fault=="constants":inp["constants_hash"]="f"*64
    if fault=="audit_flag":rec["bound_inputs_ok"]=False
    def check():return b.audit_slot(row,[rec],{job["job_id"]:ep},root,c.digest(CONSTANTS))
    if fault=="none":assert check()==vec["ub_market"]
    else:
        with pytest.raises(ValueError):check()


def test_digest_and_source_are_independent(batch):
    root,_,_=batch
    manifest=json.loads((root/"manifests"/(SRC["manifest_sha"]+".json")).read_bytes())
    with pytest.raises(ValueError,match="independent run manifest digest"):
        c.load_batch(root,{},manifest,{"manifest":manifest},registry_sha=SRC["registry_sha"],
                     authority_sha=SRC["authority_sha"],manifest_sha="0"*64)


def test_cross_run_certification_hash_before_freeze(files):
    seeds=deepcopy(R["files"][R["dev_seeds"]["path"]])
    ev=seeds["reference_evidence"]=R["reference_evidence"]
    src=files/SRC["run_id"]
    tiny=c.addressed(src,"v1",ev["tiny_report_sha"])
    study=dict(dev_authority=SRC,suite_sha=tiny["suite_sha"],planner_codes=[r["result"]["code_hash"] for r in R["planner_runs"]])
    phase=files/R["run_ids"][1]
    index=c.index_files(phase,R["files"][R["bound_index"]["path"]],"evidence")
    record,sha=c.certify_reference(phase,seeds,seeds["rows"],{},study,index,phase_run_id=phase.name,at_barrier=False)
    assert sha==ev["certification_sha"] and record["status"]=="pending"
    assert record["checks"]==dict(c0=None,c1=None,c2=None,c3=None,c5=True)
    raw_index = R["files"][R["bound_index"]["path"]]
    link = next(ref for ref in raw_index["files"] if ref["name"] == "audit_evidence")
    (phase / link["path"]).write_bytes(b"{}")
    index = c.index_files(phase, raw_index, "evidence")
    record, _ = c.certify_reference(phase, seeds, seeds["rows"], {}, study, index, phase_run_id=phase.name)
    assert record["checks"]["c1"] is None and record["checks"]["c5"] is None and record["status"] == "failed"


def test_exact_requires_both_planners_on_all_40_including_zero(files,batch):
    root,_,eps=batch
    controls=c.addressed(root,"v1",R["reference_evidence"]["tiny_report_sha"])
    template=next(x for x in c.addressed(root,"v1",controls["brute_force_sha"]) if x["fixture"]=="zero-arrival")
    proof=c.exact_result(root,template["exact_digest"])
    template_table=c.addressed(root,"x1",proof["labels_sha"])
    reference_eps={}
    def save(producer,value):
        sha=c.digest(value)
        (root/"evidence"/producer/(sha+".json")).write_bytes(canon(value))
        return sha
    rows=[]
    for i in range(40):
        name=f"synth-{i:02d}"
        h="sha256:"+c.digest([name])
        pair={}
        for planner,key in zip(c.PLANNERS,("pa_job_id","pb_job_id")):
            ep=deepcopy(eps[planner+"-straight-fog"])
            job_id=f"{name}-{planner}"
            ep.job.update(job_id=job_id,seed_ref="fixture:"+name,seed_commitment=h)
            ep.header["initial_state_hash"]=h
            ep.tail.update(outcome="arrived",haul=0)
            reference_eps[job_id]=ep
            pair[key]=job_id
        table=save("x1",dict(template_table,fixture=name,initial_state_hash=h))
        exact=save("x1",dict(proof,fixture=name,initial_state_hash=h,config_hash=c.digest(ep.job["config"]),labels_sha=table))
        rows.append(dict(fixture=name,initial_state_hash=h,exact_status="OPTIMAL",optimum=0,closure_ok=True,
                         exact_digest=exact,**pair))
    suite=c.digest([[r["fixture"],r["initial_state_hash"]] for r in rows])
    ev=dict(tiny_report_sha=save("v1",dict(controls,rows=rows,suite_sha=suite)))
    assert c.tiny_check(root,ev,reference_eps,suite)
    reference_eps[rows[-1]["pb_job_id"]].tail.update(outcome="destroyed",haul=0)
    assert c.tiny_check(root,ev,reference_eps,suite) is False


def test_ranked_retention_and_anchor_recheck():
    runs=[]
    eps=[]
    for planner,results in zip(c.PLANNERS,((3,6),(5,4))):
        for sched,h,t in zip(("standard","audit"),results,(10,9)):
            key=planner+"-"+sched
            runs.append(dict(job_id=key,planner=planner,objective="haul",phase="cold",schedule=sched,
                             search_seed=int(sched=="audit"),budget_s=600 if sched=="standard" else 2400,
                             checkpoint_parent_sha=None,result=dict(arrived=True,haul=h)))
            eps.append(c.Episode(dict(job_id=key,grant=dict(kind="ordinary")),{},{},[],[],
                                 dict(outcome="arrived",haul=h,tick=t,calls=1)))
    for v in k.VARIANTS:
        for i in range(8):
            eps.append(c.Episode(dict(job_id=f"{v}{i}",config=dict(mode="haul",variant=v),
                                 grant=dict(kind="random"),rollout=i),{},{},[],[],dict(haul=int(v=="full" and i<5))))
    row=dict(cold_jobs=dict(pa_standard="P_A-standard",pb_standard="P_B-standard",
                            pa_retained="P_A-audit",pb_retained="P_B-standard"),
             planner_runs=runs,h_cold=6,h_rand=dict(fog=0,full=.625),qualification=dict(status="reference_failed"))
    assert not c.check_colds(row,eps,600)[0]
    row["cold_jobs"]["pb_retained"]="P_B-audit"
    with pytest.raises(ValueError,match="retained"):c.check_colds(row,eps,600)


def test_report_handoff_for_integrity_stop(files):
    job=deepcopy(next(x for x in G["envelopes"] if x["name"]=="invalid-stage-a")["job"])
    inputs={k:c.decoded(c.read_bytes(files/v["path"],v["sha256"])) for k,v in job["inputs"].items()}
    artifacts,step,hold=k.clause1_phase(files,job,inputs)
    assert hold is None and step=="finish"
    idx=dict(schema="deephaul.phase_evidence/0.2",kind="decision",
             files=[dict(name=name,**c.publish(files,val)) for name,val in sorted(artifacts.items())])
    rjob=dict(job,phase=5,operation="report",inputs=dict(job["inputs"],decision=c.publish(files,idx)))
    out,next_step,reason=report.report_phase(files,rjob,dict(inputs,decision=idx))
    assert reason is None and next_step=="finish" and out["report"]["decision"]["verdict"]=="NO-VERDICT"


def test_phase4_authorization_and_phase5_use_same_registered_scores(files,monkeypatch):
    """Start after the separately tested batch reader, with two verified colds per slot."""
    initial=next(e["job"] for e in G["envelopes"] if e["name"]=="release-b")
    seeds=deepcopy(G["files"][initial["inputs"]["seeds"]["path"]])
    eps={}
    rows=seeds["rows"][:96]
    ev=seeds["reference_evidence"]=deepcopy(R["reference_evidence"])
    ev.update(membership_sha=seeds["membership_sha"],reached_slots=k.slot_ids(96),
              certification_sha=None,reset_audit_sha=None)
    def add(job,row,key,haul):
        cfg=job["config"]
        job.update(seed_ref=row["logical_ref"],seed_commitment=row["seed_commitment"],job_id=key)
        tip=c.digest([key,"tip"])
        header=dict(initial_state_hash="sha256:"+c.digest([row["logical_ref"],cfg]),started_utc="2026-11-20T10:00:00Z")
        ep=c.Episode(job,dict(log=key+".jsonl",mode="haul",variant=cfg["variant"],final_hash=tip),
                     header,[dict(parsed={"type":"moves","seq":"D"},valid=True)],[],
                     dict(outcome="arrived",tick=5,calls=1,haul=haul))
        eps[key]=ep
        return ep
    def policy(row,v,agent,h,kind="policy",grant=None):
        cfg=dict(config,variant=v)
        key=f"{row['logical_ref']}-{v}-{k.policy_name(agent)}-{agent.get('model','')}-{agent.get('rollout','')}"
        return add(dict(agent=agent,config=cfg,purpose=kind,grant=grant or {"kind":"ordinary"},
                        rollout=agent.get("rollout"),canary_run_id=None),row,key,h)
    config=dict(R["files"][R["dev_head"]["path"]]["rows"][0]["config"],profile="default")
    def planner(row,template,*,haul=10,prefix=""):
        r=deepcopy(template)
        planner_name=r["planner"]
        name=prefix+planner_name+row["logical_ref"]
        budget = 2400 if r["phase"]=="rescue" else 600
        r.update(job_id=name,budget_s=budget)
        agent=dict(kind="planner",name=planner_name,code_sha256=r["result"]["code_hash"],phase=r["phase"],
                   budget_s=budget,objective="haul",search_seed=0)
        for v in k.VARIANTS:
            source=v=="fog"
            cfg=dict(config,variant=v)
            ep=add(dict(config=cfg,agent=agent,purpose="planner" if source else "planner_replay",grant={"kind":"ordinary"},
                        replay_of=None if source else name,canary_run_id=None),row,name if source else name+v,haul)
            r["replays"][v]=dict(job_id=ep.job["job_id"],log=ep.entry["log"],final_hash=ep.entry["final_hash"],
                                initial_state_hash=ep.header["initial_state_hash"],config_hash=c.digest(cfg))
            if source:
                r.update(log=ep.entry["log"],log_final_hash=ep.entry["final_hash"])
                r["result"].update(initial_state_hash=ep.header["initial_state_hash"],config_hash=c.digest(cfg),haul=haul)
        row["planner_runs"].append(r)
        return name
    for row in rows:
        for key,template in zip(("pa","pb"),R["planner_runs"]):
            name=planner(row,template)
            for which in ("standard","retained"):row["cold_jobs"][key+"_"+which]=name
        row["ref_source"]=dict(kind="planner",index=0)
        for v in k.VARIANTS:
            for name in ("dive","greedy","expert"):
                policy(row,v,dict(kind="script",name=name),5)
            policy(row,v,dict(kind="frp"),9)
            for oracle in ("rules","rules+hazards"):
                policy(row,v,dict(kind="diagnostic",base="expert",oracle=oracle),6,"diagnostic")
            for i in range(8):
                policy(row,v,dict(kind="script",name="random",rollout=i),0,"qualification",dict(kind="random"))
    study=dict(R["files"][R["study"]["path"]],model_ids=["m1","m2"])
    jobs=dict(run_id=R["run_ids"][1],seed_set_hash=seeds["membership_sha"],reference_set_hash=rows[0]["ref_frozen_hash"],
              ledger_sha=sha256(b"").hexdigest())
    inp=dict(study=study,seeds=seeds,jobs=jobs)
    index=c.index_files(files,G["files"][initial["inputs"]["evidence"]["path"]],"evidence")
    monkeypatch.setattr(c,"phase_batch",lambda *args,**kwargs:({key:ep.job for key,ep in eps.items()},eps))
    def look(phase):
        return k._reached_decision(files,dict(initial,phase=phase),inp,index)
    result,step,hold=look(4)
    assert hold is None and step=="run_stage_b" and result["clause1"]["state"]=="FALSE"
    # A phase-5 comparison cannot authorize a second start. Closure comes from H1.
    assert look(5)[1:] == ("none", "operational_hold")
    index["operations"]["closed"] = True
    assert look(5)[0]["clause2"]["state"] == "harness-limited"
    index["operations"]["closed"] = False
    for row in rows[:26]:
        for m in study["model_ids"]:
            policy(row,"fog",dict(kind="llm_step",model=m),6,"stage_b")
    result,step,hold=look(5)
    assert hold is None and step=="finish" and result["verdict"]=="SURVIVE"
    slot=rows[12]
    witness=next(ep for ep in eps.values() if ep.job["purpose"]=="stage_b" and ep.job["seed_ref"]==slot["logical_ref"])
    witness.tail["haul"]=slot["h_ref"]=13
    ev["trajectories"]=[witness.job["job_id"]]
    ev["cold_violations_B"]=[slot["logical_ref"]]
    tip=dict(job_id=witness.job["job_id"],variant="fog",final_hash=witness.entry["final_hash"])
    slot["ref_source"]=dict(kind="nonportable",**tip)
    ev["uncovered"]=[dict(**tip,logical_ref=slot["logical_ref"],haul=13)]
    freeze=c.digest([[r["logical_ref"],r["h_ref"]] for r in rows])
    jobs["reference_set_hash"]=freeze
    for row in rows:row["ref_frozen_hash"]=freeze
    result,_,_=look(5)
    assert result["clause1"]["state"]=="FALSE" and result["clause2"]["state"]=="untested"
    assert result["reason_codes"]==["k2_reference_failed"] and result["verdict"]=="NO-VERDICT"
    original_ids=result["clause2"]["diagnostics"]["completed"]
    ev["uncovered"]=[]
    for template in R["planner_runs"]:
        planner(slot,dict(template,phase="rescue"),haul=13,prefix="repair-")
    slot["ref_source"]=dict(kind="planner",index=2)
    result,_,_=look(5)
    assert result["verdict"]=="SURVIVE" and result["clause2"]["diagnostics"]["completed"]==original_ids


def test_w1_03_signed_phase_5_to_4_to_5(files):
    root = files / R["run_ids"][1]
    study_sha = R["study"]["sha256"]
    b_head = R["files"][R["b_head"]["path"]]
    extension_row = R["files"][R["held_head"]["path"]]["rows"][0]
    extension = dict(b_head, phase=4, parent_sha=c.digest(b_head),
                     rows=[dict(extension_row, job_id="extension", seed_ref="heldout:H096")])
    (root / "registries" / (c.digest(extension) + ".json")).write_bytes(canon(extension))
    head = dict(b_head, parent_sha=c.digest(extension), rows=[])
    rows = c.registry_rows(root, head, c.digest(head), study_sha)
    assert rows["b-h000"] == b_head["rows"][0] and rows["extension"] == extension["rows"][0]
    for bad in (dict(head, prereg_sha="a"*64), dict(head, rows=b_head["rows"]),
                dict(head, rows=extension["rows"])):
        with pytest.raises((ValueError, c.SchemaError)):
            c.registry_rows(root, bad, c.digest(bad), study_sha)
    unsigned = dict(head, phase=0, prereg_sha=None)
    (root / "registries" / (c.digest(unsigned) + ".json")).write_bytes(canon(unsigned))
    resumed = dict(head, parent_sha=c.digest(unsigned))
    with pytest.raises(c.IntegrityError, match="registry authority changed"):
        c.registry_rows(root, resumed, c.digest(resumed), study_sha)


def archive_file(root, path, raw, **fields):
    dest = root / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    return dict(path=str(path), sha256=sha256(raw).hexdigest(), **fields)


def test_w1_05_deployed_bundle_identity(files):
    root = files / R["run_ids"][1]
    capture = sha256(b"def make_policy(): pass\n").hexdigest()
    deployed = c.digest([["policy.py", capture]])  # H3-02, for an unchanged single-file bundle
    assert deployed != capture
    row = R["files"][R["held_head"]["path"]]["rows"][0]
    agent = dict(kind="controller", name="candidate", author=dict(vendor="offline", model="test"),
                 policy_sha256=deployed)
    binding = R["launcher"]["canary"]
    key = c.addressed(root, "v1", binding["launcher_key"])
    for identity in (deployed, capture):
        key_sha = c.digest(dict(key, bundle_sha=identity))
        archive_file(root, f"evidence/v1/{key_sha}.json", canon(dict(key, bundle_sha=identity)))
        args = (root, dict(row, agent=agent, launcher_key=key_sha), dict(binding, launcher_key=key_sha),
                binding["completed_utc"])
        if identity == deployed:
            c.check_canary(*args)
        else:
            with pytest.raises(c.IntegrityError, match="bundle mismatch"):
                c.check_canary(*args)

    # Exercise the sidecar join using the exact S1-recorded controller episode from C0.
    path = DATA / "log_example.jsonl"
    header = c.decoded(path.read_bytes().splitlines()[0])
    entry = next(e for e in json.loads((DATA/"run_manifest_example.json").read_bytes())["episodes"]
                 if e["episode_id"] == header["episode_id"])
    assert header["agent"]["kind"] == "controller"
    identity = header["agent"]["policy_sha256"]
    (root / entry["log"]).write_bytes(path.read_bytes())
    metrics = dict(episode_id=entry["episode_id"], final_hash=entry["final_hash"], bundle_sha=identity)
    report = dict(ok=True, status="valid_final", first_divergence=None, checks=1, log=entry["log"])
    for bundle_sha in (identity, capture):
        sidecar = dict(metrics, bundle_sha=bundle_sha)
        evidence = {"metrics/"+header["job_id"]: sidecar, "validation/"+header["job_id"]: report}
        args = (root, dict(header, agent_tag=entry["agent_tag"], rollout=entry["rollout"]),
                dict(entry, metrics_sha=c.digest(sidecar)), evidence, header["run_id"])
        if bundle_sha == identity:
            assert c.validated_episode(*args).metrics == sidecar
        else:
            with pytest.raises(c.IntegrityError, match="metrics deployed bundle"):
                c.validated_episode(*args)


@pytest.mark.parametrize(("name", "bad"), [
    ("validity", dict(G["files"]["validity.json"], freeze=1)),
    ("operations", {"ready": True}),
    ("bound_controls", {"toy_equal": True, "tiny_at_least_optimum": 40}),
    ("frp_offline_controls", {"passed": True}),
    ("strength", {"measurable": 1}),
])
def test_w1_06_reached_summary_schemas(files, name, bad):
    a7 = name in ("frp_offline_controls", "strength")
    job = G["a7_job"] if a7 else next(e["job"] for e in G["envelopes"] if e["name"] == "release-b")
    inputs = {k: c.decoded(c.read_bytes(files / r["path"], r["sha256"])) for k, r in job["inputs"].items()}
    index = inputs["evidence"]
    entry = next(r for r in index["files"] if r["name"] == name)
    entry.update(archive_file(files, "replaced.json", canon(bad)))
    from deephaul.killtest.a7 import a7_phase
    with pytest.raises(c.SchemaError):
        (a7_phase if a7 else k.clause1_phase)(files, job, inputs)


def test_w1_06_signed_projection_and_h3_candidate_order(files):
    root = files / R["run_ids"][1]
    study = R["files"][R["study"]["path"]]
    names = ["a1", "a2", "b1", "b2"]
    index = dict(schema="deephaul.phase_evidence/0.2", kind="controllers", files=[
        dict(name="bundle/"+n, path=n, sha256=sha256(n.encode()).hexdigest()) for n in names])
    ref = archive_file(root, "controllers.json", canon(index))
    enabled = dict(study, design={"controllers": ref}, controller_track="enabled", controller_reason=None,
                   controllers=names, selected_scripts=["a1", "expert"])
    k.check_study(root, enabled)
    for bad in (dict(enabled, controllers=names[::-1]), dict(enabled, controllers=names[:3]+["x"]),
                {k:v for k,v in enabled.items() if k != "budget_s"}, dict(enabled, model_ids=["x", "x"])):
        with pytest.raises(c.SchemaError):
            k.check_study(root, bad)


def test_w1_07_audit_link_scopes_reused_job_id(files):
    dev, phase = (files / r for r in R["run_ids"])
    index = R["files"][R["bound_index"]["path"]]
    local = c.index_files(phase, index, "evidence")
    same = c.index_files(files, R["files"][R["dev_index"]["path"]], "evidence")
    key = "P_A-straight-full"
    audit = c.audit_episodes(dev, phase.name, SRC, local)
    assert audit[key].entry["log"] != local["validation/"+key]["log"]
    assert audit[key].entry == c.audit_episodes(dev, dev.name, SRC, same)[key].entry
    with pytest.raises(c.SchemaError, match="missing audit_evidence"):
        c.audit_episodes(dev, phase.name, SRC, same)
    with pytest.raises(c.SchemaError, match="audit manifest differs"):
        c.audit_episodes(dev, phase.name, dict(SRC, manifest_sha=R["bound_manifest"]["sha256"]), local)
    escaped = deepcopy(R["files"][R["audit_index"]["path"]])
    escaped["files"][0]["path"] = "../another-run/report"
    ref = archive_file(phase, "escaped.json", canon(escaped), name="audit_evidence")
    wrong = dict(index, files=[ref if r["name"] == ref["name"] else r for r in index["files"]])
    with pytest.raises(c.SchemaError):
        c.audit_episodes(dev, phase.name, SRC, c.index_files(phase, wrong, "evidence"))


@pytest.mark.parametrize("external", [False, True], ids=["local", "external"])
def test_w1_13_metrics_match_exact_manifest_bytes(files, external):
    dev, phase = (files / r for r in R["run_ids"])
    nested = deepcopy(R["files"][R["audit_index"]["path"]])
    manifest = deepcopy(R["files"][f'{dev.name}/manifests/{SRC["manifest_sha"]}.json'])
    row = manifest["episodes"][0]
    metrics = dict(episode_id=row["episode_id"], final_hash=row["final_hash"], cpu_ns=10)
    raw = json.dumps(metrics, indent=2).encode() + b"\n"
    row["metrics_sha"] = sha256(raw).hexdigest()
    manifest_sha = c.digest(manifest)
    mref = archive_file(dev, f"manifests/{manifest_sha}.json", canon(manifest), name="manifest")
    source = dict(SRC, manifest_sha=manifest_sha)

    def load(sidecar_bytes):
        metrics_ref = archive_file(dev, "sidecar.json", sidecar_bytes, name="metrics/"+row["job_id"])
        entries = [r for r in nested["files"] if r["name"] != "manifest"] + [mref, metrics_ref]
        index = dict(nested, files=sorted(entries, key=lambda r:r["name"]))
        if external:
            ref = archive_file(phase, "audit-index.json", canon(index), name="audit_evidence")
            outer = dict(nested, files=[ref])
            return c.audit_episodes(dev, phase.name, source, c.index_files(phase, outer, "evidence"))
        evidence = c.index_files(dev, index, "evidence")
        return c.load_batch(dev, R["files"][R["dev_head"]["path"]], manifest, evidence,
                            registry_sha=SRC["registry_sha"], authority_sha=SRC["authority_sha"],
                            manifest_sha=manifest_sha)[1]

    assert load(raw)[row["job_id"]].metrics == metrics
    for changed in (canon(metrics), canon(dict(metrics, cpu_ns=11))):
        with pytest.raises(c.IntegrityError, match="metrics digest mismatch"):
            load(changed)
