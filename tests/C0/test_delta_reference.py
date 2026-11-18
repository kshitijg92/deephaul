from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from deephaul.core import constants as C
from deephaul.core.hashing import canon,state_hash,state_record
from deephaul.core.types import Config,SchemaError
from deephaul.schemas.validate import validate,validate_phase_result
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import materialize

DATA=Path(__file__).resolve().parents[2]/"deephaul/testing/fixtures"
def load(name):
    return json.loads((DATA/(name+".json")).read_bytes())
def digest(obj):
    return sha256(canon(obj)).hexdigest()
R=load("reference_vectors")
G=load("gate_vectors")
FILES=R["files"]|G["files"]

def read(ref):
    obj=FILES[ref["path"]]
    assert digest(obj)==ref["sha256"]
    return obj

def addressed(run,kind,sha):
    return read(dict(path=f"{run}/{kind}/{sha}.json",sha256=sha))

def registry(head):
    batch=read(head)
    validate("job_registry",batch)
    rows=registry(dict(path=batch["run_id"]+"/registries/"+batch["parent_sha"]+".json",sha256=batch["parent_sha"])) if batch["parent_sha"] else {}
    ids=[r["job_id"] for r in batch["rows"]]
    assert ids==sorted(set(ids)) and not rows.keys()&set(ids)
    rows.update({r["job_id"]:r for r in batch["rows"]})
    for r in batch["rows"]:
        assert r["agent_tag"]=="sha256:"+digest(r["agent"]) and r["phase"]==batch["phase"]
        if r["replay_of"] is not None:
            p=rows[r["replay_of"]]
            assert r["agent"]==p["agent"] and r["seed_ref"]==p["seed_ref"] and r["purpose"]=="planner_replay"
            assert r["config"]["variant"]!=p["config"]["variant"] and dict(r["config"],variant=p["config"]["variant"])==p["config"]
    return rows


def test_job_chain_physical_and_truth_grants():
    rows=registry(R["dev_head"])
    assert read(R["dev_head"])["parent_sha"]==R["prestudy"]["sha256"]
    a4=[]
    for v in R["a4"]:
        r=rows[v["job_id"]]
        cfg=Config(**r["config"])
        if cfg.profile=="default":
            s=E.reset(0,cfg)
        else:
            with pytest.raises(ValueError):
                E.reset(0,cfg)
            with pytest.raises(ValueError):
                E.generate_world(0,cfg)
            s=E.initial_state(E.generate_world(0,replace(cfg,profile="default")),cfg)
            with pytest.raises(SchemaError):
                validate("job_row",dict(r,phase=4))
        assert (state_hash(s),digest(state_record(s.world)),digest(asdict(cfg)))==(v["state_hash"],v["world_hash"],v["config_hash"])
        a4.append(v)
    assert len({a["world_hash"] for a in a4})==1 and len({a["config_hash"] for a in a4})==4
    random=rows["random-dev"]
    assert random["agent"]["rollout"]==random["grant"]["rollout"]==random["rollout"]==6
    for bad in (dict(random,rollout=5),dict(random,seed_ref="fixture:stub"),dict(random,grant={"kind":"ordinary"})):
        with pytest.raises(SchemaError):
            validate("job_row",bad)
    for test in R["truth_requests"]:
        p=test["projection"]
        r=rows["read-"+p] if p not in ("ordinary","random") else rows["random-dev" if p=="random" else a4[0]["job_id"]]
        permissions={"rules":{"rules"},"rules+hazards":{"rules","hazards"},"map":{"map","hazards"},
                     "singleton":{"rules","map","hazards"}}
        q=test["what"]
        allowed=(r["grant"]["kind"]=="diagnostic" and len(q)>0 and len(set(q))==len(q) and set(q)<=permissions[p])
        assert allowed==test["allowed"]
    held=registry(R["b_head"])
    assert read(R["held_head"])["prereg_sha"]==R["study"]["sha256"]
    assert held["b-h000"]["purpose"]=="stage_b" and read(R["prestudy"])["prereg_sha"] is None


def check_planner(run,rows,manifest,src,parent):
    validate("planner_run",run)
    result=run["result"]
    assert run["checkpoint_parent_sha"]==result["checkpoint_parent_sha"]==parent
    episodes={e["job_id"]:e for e in manifest["episodes"]}
    for v,r in run["replays"].items():
        job=rows[r["job_id"]]
        assert job["config"]["variant"]==v and digest(job["config"])==r["config_hash"]
        episode=episodes[r["job_id"]]
        assert episode["log"]==r["log"] and episode["final_hash"]==r["final_hash"]
        records=R["logs"][src["run_id"]+"/"+r["log"]]
        assert records[0]["initial_state_hash"]==job["seed_commitment"]==r["initial_state_hash"]
        prev="0"*64
        for rec in records:
            validate("log",rec)
            assert rec["prev"]==prev
            prev=digest({k:v for k,v in rec.items() if k!="hash"})
            assert rec["hash"]==prev
        assert prev==r["final_hash"] and records[-1]["haul"]==result["haul"]
        assert records[-1]["outcome"]==result["outcome"]=="arrived"
        if r["job_id"]==run["job_id"]:
            assert run["log"]==r["log"] and run["log_final_hash"]==prev and result["initial_state_hash"]==r["initial_state_hash"]
        else:
            assert job["replay_of"]==run["job_id"]
    assert run["work_units_total"]==result["work_units"] and run["work_units_this_run"]<=run["work_units_total"]
    assert result["cpu_s"]<=run["cpu_s_total"]


def test_audit_lookup_replay_and_missing_evidence():
    src=R["audit_source"];dev=src["run_id"];study=R["run_ids"][1]
    m=addressed(dev,"manifests",src["manifest_sha"])
    validate("run_manifest",m)
    assert m["prereg_sha"]==src["authority_sha"]==R["prestudy"]["sha256"]
    assert m["registry_sha"]==src["registry_sha"]==R["dev_head"]["sha256"]
    assert read(R["study"])["dev_authority"]==src
    rows=registry(R["dev_head"])
    for run in R["planner_runs"]:
        check_planner(run,rows,m,src,None)
    base=R["planner_runs"][0]
    child=R["continuation"]
    parent=base["result"]["checkpoint_id"]
    addressed(dev,"checkpoints",parent)
    check_planner(child,rows,m,src,parent)
    assert child["work_units_total"]==base["work_units_total"]+child["work_units_this_run"]
    assert child["cpu_s_total"]==base["cpu_s_total"]+child["result"]["cpu_s"]
    with pytest.raises(AssertionError):
        check_planner(child,rows,m,src,R["planner_runs"][1]["result"]["checkpoint_id"])
    for mut in ("variant","companion","parent"):
        bad=deepcopy(base)
        if mut=="variant":
            bad["replays"]["full"]=bad["replays"]["fog"]
        elif mut=="companion":
            del bad["replays"]["full"]
        else:
            bad["checkpoint_parent_sha"]=bad["result"]["checkpoint_parent_sha"]="0"*64
        with pytest.raises((SchemaError,AssertionError)):
            check_planner(bad,rows,m,src,None)
    ev=R["reference_evidence"]
    tiny=addressed(dev,"evidence/v1",ev["tiny_report_sha"]);validate("tiny_report",tiny)
    assert digest([[r["fixture"],r["initial_state_hash"]] for r in tiny["rows"]])==tiny["suite_sha"]
    assert [r["fixture"] for r in tiny["rows"]]==list(C.TINY_NAMES)
    for row in tiny["rows"]:
        report=addressed(dev,"evidence/x1",row["exact_digest"]);validate("exact_report",report)
        assert (report["status"],report["initial_state_hash"],report["fixture"])==(row["exact_status"],row["initial_state_hash"],row["fixture"])
        for key in ("pa_job_id","pb_job_id"):
            if row[key]:
                assert rows[row[key]]["seed_commitment"]==row["initial_state_hash"]
    brute=addressed(dev,"evidence/v1",tiny["brute_force_sha"]);validate("brute_force",brute)
    independent=addressed(dev,"evidence/v1",ev["independence_sha"]);validate("independence",independent)
    for name in ("import_graph_sha","cache_audit_sha"):
        pairs=addressed(dev,"evidence/v1",independent[name])
        assert pairs==sorted(pairs)
    cert=addressed(study,"evidence/v2",ev["certification_sha"]);validate("certification",cert)
    assert any(r["exact_status"]=="UNKNOWN" for r in tiny["rows"]) and cert["checks"]["c1"] is None
    with pytest.raises(SchemaError):
        validate("certification",dict(cert,status="passed"))
    with pytest.raises(KeyError):
        addressed(study,"evidence/v1",ev["tiny_report_sha"])


def test_bound_opening_and_independent_market_numbers():
    study=R["run_ids"][1]
    audit=addressed(study,"evidence/v1",R["reference_evidence"]["reset_audit_sha"])
    validate("reset_audit",audit)
    for v,r in zip(R["bounds"],audit["rows"],strict=True):
        inputs=v["inputs"];validate("ub_inputs",inputs)
        numeric={k:inputs[k] for k in ("ore_counts","prices","start","lp")}
        p=addressed(study,"evidence/v1",r["constants_hash"])
        assert p["profile"]==json.loads(canon(asdict(C.DEFAULT))) and digest(numeric)==r["inputs_sha"]==inputs["inputs_sha"]
        w=E.generate_world(v["world_seed"],Config())
        rig=E.initial_state(w,Config()).rig
        start=inputs["start"]
        t,o=w.terrain0.copy(),w.ore0.copy()
        for x,y,terrain,ore in v["map_ore"]:
            t[y,x],o[y,x]=terrain,ore
        s=E.initial_state(w,Config(),rig=replace(rig,y=start["y"],credits=start["credits"],cargo=tuple(start["cargo"]),
            tiers=(0,0,start["hold_tier"],start["shield_tier"],0)),terrain=t,ore=o,sold_surface=tuple(start["sold_surface"]))
        registered=registry(R["bound_head"])[r["job_id"]]
        assert state_hash(s)==registered["seed_commitment"] and registered["config"]==asdict(s.config)
        episode=next(e for e in read(R["bound_manifest"])["episodes"] if e["job_id"]==r["job_id"])
        assert R["logs"][study+"/"+episode["log"]][0]["initial_state_hash"]==r["initial_state_hash"]
        assert state_hash(s)==inputs["reset_hash"]==r["reset_hash"]
        assert start==r["start"] and sum(C.ORE_MASS[i]*k for i,k in enumerate(start["cargo"]))==400
        required=max([0]+[lev-1 for lo,hi,lev in p["profile"]["heat_bands"] if max(lo,start["y"]+1)<=hi])
        prices=p["profile"]["tier_price"][3]
        cost=sum(prices[start["shield_tier"]+1:required+1]) if required<len(prices) else 0
        assert cost==v["unpaid_shield"]
        n=start["cargo"][5]+inputs["ore_counts"][5];price=inputs["prices"][5]
        def sale(prior,count):
            return sum(price*max(40,100-2*j)//100 for j in range(prior,prior+count))
        cap=p["profile"]["tier_value"][2][start["hold_tier"]]
        revenue=max(sale(0,q)+sale(start["sold_surface"][5],n-q) for q in range(n+1) if 40*q<=cap)
        assert v["ub_market"]==start["credits"]-cost+revenue
    a,b=R["bounds"]
    assert b["ub_market"]-a["ub_market"]==800


@pytest.mark.parametrize("entry",G["envelopes"],ids=lambda e:e["name"])
def test_closed_operation_handoffs(entry):
    job,res=entry["job"],entry["result"];op=job["operation"]
    validate("phase_job",job)
    validate("phase_result",res)
    validate_phase_result(job,res)
    for ptr in [*job["inputs"].values(),*res["outputs"].values()]:
        obj=read(ptr)
        if obj.get("schema")=="deephaul.phase_evidence/0.2":
            validate("phase_evidence",obj)
            names=[f["name"] for f in obj["files"]]
            assert names==sorted(set(names))
            for f in obj["files"]:
                read(f)
    if op=="clause1":
        decision=read(res["outputs"]["decision"])
        basis=read(next(r for r in decision["files"] if r["name"]=="basis"))
        validate("decision_basis",basis)
        assert basis["next"]==res["next"] and basis["phase"]==job["phase"]
        if res["next"]=="run_stage_b":
            slots=read(job["inputs"]["seeds"])["rows"]
            assert all(r["qualification"]["status"]=="ok" for r in slots[:26])
            assert basis["ref_frozen_hash"]==digest([[r["logical_ref"],r["h_ref"]] for r in slots[:96]])
        assert all(basis[k+"_sha"]==ptr["sha256"] for k,ptr in job["inputs"].items())
    if op=="stage_b":
        auth=read(job["inputs"]["authorization"])
        assert auth["next"]=="run_stage_b" and auth["status"]=="ok"
        assert read(job["inputs"]["registry"])["parent_sha"]==R["held_head"]["sha256"]
        assert set(registry(R["b_head"]))-{e["job_id"] for e in read(res["outputs"]["jobs"])["episodes"]} >= {"b-h000"}
    with pytest.raises(SchemaError):
        validate("phase_job",dict(job,inputs=dict(job["inputs"],extra=R["prestudy"])))
    with pytest.raises(SchemaError):
        validate("phase_result_"+op,dict(res,outputs={"extra":R["prestudy"]}))


def test_cold_retention_and_eligibility_ladder():
    for r in G["qualification"]:
        scores=r["retained"]
        cold=max(n for _,n in scores)
        ok=all(a and n>=1 for a,n in scores) and all(len(v)==8 and 10*sum(v)<=8*cold for v in r["random"].values())
        assert ok==r["expected_ok"]
        failing=[p for p,(arrived,n) in zip(("P_A","P_B"),r["standard"]) if not arrived or n<1]
        if any(10*sum(v)>8*max(n for _,n in r["standard"]) for v in r["random"].values()):
            failing=["P_A","P_B"]
        for i,key in enumerate(("pa","pb")):
            kept=r["cold_jobs"][key+"_retained"]
            if r["standard"][i]==r["retained"][i]:
                assert kept==r["cold_jobs"][key+"_standard"]
            else:
                assert r["retained"][i]==r["audit"][("P_A","P_B")[i]] and kept.endswith("-audit")
        assert failing==r["escalate"] and r["escalation"]==4*r["budget"]
    for r in G["convergence"]:
        assert max(n for _,n in r["standard"])==max(n for _,n in r["extended"])
        assert any(not s[0] and e[0] for s,e in zip(r["standard"],r["extended"]))
        assert r["next_rung"]==(r["rung"]*2 if r["rung"]<2400 else None)
    ids=G["k2"][0]["completed"]
    assert len(ids)==len(set(ids))==52
    for snap in G["k2"]:
        assert snap["launched"]==snap["completed"]==ids and snap["clause1"]=="FALSE"
        failed=sorted(r for r in snap["uncovered"] if int(r[-3:])<26)
        assert snap["failed_slots"]==failed
        assert (snap["clause2"],snap["verdict"])==(("untested","NO-VERDICT") if failed else ("FALSE","SURVIVE"))
    assert G["late_true"]["completed"]==ids and G["late_true"]["clause2"]=="FALSE"


def test_launcher_bindings():
    launcher=R["launcher"];study=R["run_ids"][1]
    for reg in (launcher["enabled"],launcher["registration"]):
        validate("controller_registration",reg)
    validate("launcher_key",addressed(study,"evidence/v1",launcher["key"]))
    r=registry(R["held_head"])["held-frp"]
    binding=launcher["canary"];validate("canary_binding",binding)
    assert (r["launcher_key"],r["canary_run_id"])==(binding["launcher_key"],binding["canary_run_id"])
    assert r["agent"]["kind"]=="frp" and launcher["registration"]["controller_track"]=="omitted_controller_outage"
    for c in launcher["checks"]:
        matched=c["key"]==r["launcher_key"] and c["age_days"]<=7 and c["passed"]
        assert matched==(c["expected"]=="launch")
    with pytest.raises(SchemaError):
        validate("controller_registration",dict(launcher["registration"],controller_reason=""))
    with pytest.raises(SchemaError):
        validate("job_row",dict(r,canary_run_id=None))
