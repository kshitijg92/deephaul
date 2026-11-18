"""Author synthetic, content-addressed reference barriers without business packages."""
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from deephaul.core import constants as C
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.core.rng import seed_commitment
from deephaul.core.wire import enrich_observation, public_reply, state_delta
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import materialize

DATA = Path("deephaul/testing/fixtures")
def load(name, directory=DATA):
    return json.loads((directory/(name+".json")).read_bytes())
def digest(value):
    return sha256(canon(value)).hexdigest()


def commitments(backend, *, directory=DATA, opening=materialize):
    desc = load("tiny_cases", directory)
    return {c["name"]:{v:state_hash(opening(c,backend=backend,variant=v)) for v in ("fog","full")}
            for c in desc["cases"]+desc["spares"]}


def main(output=DATA, *, opening=materialize):
    files, logs = {}, {}
    def put(path,obj):
        sha = digest(obj)
        path = path.replace("{sha}",sha)
        files[path] = obj
        return dict(path=path,sha256=sha)
    def evidence(run,producer,obj):
        return put(f"{run}/evidence/{producer}/{{sha}}.json",obj)["sha256"]
    def batch(run,phase,rows,parent=None,prereg=None):
        obj=dict(schema="deephaul.job_registry/0.2",run_id=run,phase=phase,parent_sha=parent,prereg_sha=prereg,
                 rows=sorted(rows,key=lambda r:r["job_id"].encode()))
        return put(f"{run}/registries/{{sha}}.json",obj)

    cfg=E.make_config()
    stub_openings=commitments(E, directory=output, opening=opening)
    cases=load("tiny_cases", output)["cases"]
    straight=cases[0]
    states={v:opening(straight,backend=E,variant=v) for v in ("fog","full")}
    ordinary=dict(kind="ordinary")
    def row(job,agent,state,ref,*,purpose="policy",phase=0,replay=None,grant=ordinary,rollout=None,launcher=None,canary=None):
        return dict(job_id=job,agent=agent,agent_tag="sha256:"+digest(agent),phase=phase,seed_ref=ref,
                    seed_commitment=state_hash(state) if ref.startswith("fixture:") else seed_commitment(0),
                    config=asdict(state.config),purpose=purpose,replay_of=replay,grant=grant,rollout=rollout,
                    launcher_key=launcher,canary_run_id=canary)
    dev="dev-audit"
    study="synthetic-study"
    rows, episodes, runs, valid = [], [], [], []
    template=[json.loads(s) for s in (output/"log_example.jsonl").read_text().splitlines()]
    def log_job(job,s,action,run=dev,indexed=episodes,reports=valid):
        after,reply=E.step(s,action)
        assert after.outcome=="arrived"
        eid=f"e-{len(indexed)+1:08x}"
        header=dict(template[0],run_id=run,episode_id=eid,job_id=job["job_id"],agent=job["agent"],seed_ref=job["seed_ref"],
            config=job["config"],seed_commitment=job["seed_commitment"],initial_state_hash=state_hash(s),initial_observation=E.observe(s))
        public=public_reply(reply)
        obs=enrich_observation(E.observe(after),public)
        params=dict(episode_id=eid,i=after.calls,action=action)
        step=dict(template[1],i=after.calls,request_sha=digest(["play.act",params]),tick_before=s.tick,raw=canon(dict(action=action)).decode(),
                  parsed=action,reply_full=reply,reply_public=public,delta=state_delta(s,after),state_hash=state_hash(after),
                  observation=obs,obs_hash="sha256:"+digest(obs))
        final=dict(template[-1],outcome=after.outcome,calls=after.calls,tick=after.tick,haul=E.haul(after),max_depth=after.max_depth,
                   ledger=asdict(after.ledger),final_state_hash=state_hash(after))
        records=[header,step,final]
        head="0"*64
        for rec in records:
            rec.pop("hash")
            rec["prev"]=head
            head=rec["hash"]=digest(rec)
        path=eid+".jsonl"
        logs[run+"/"+path]=records
        report=dict(ok=True,status="valid_final",log=path,first_divergence=None,checks=1)
        reports.append(dict(name="validation/"+job["job_id"],**put(run+"/reports/"+job["job_id"]+".json",report)))
        indexed.append(dict(job_id=job["job_id"],episode_id=eid,metrics_sha=None,agent_tag=job["agent_tag"],
            seed_ref=job["seed_ref"],variant=s.config.variant,mode=s.config.mode,rollout=None,log=path,status="final",final_hash=head))
        return dict(job_id=job["job_id"],log=path,final_hash=head,initial_state_hash=state_hash(s),config_hash=digest(job["config"]))
    for planner in ("P_A","P_B"):
        code=digest([planner,"synthetic"])
        agent=dict(kind="planner",name=planner,phase="cold",objective="haul",budget_s=30,search_seed=0,code_sha256=code)
        src=planner+"-straight-fog"
        replay={}
        for v,s in states.items():
            r=row(planner+"-straight-"+v,agent,s,"fixture:straight",purpose="tiny" if v=="fog" else "planner_replay",
                  replay=None if v=="fog" else src)
            rows.append(r)
            replay[v]=log_job(r,s,dict(type="moves",seq="DDDDD"))
        f=replay["fog"]
        summary=dict(objective="haul",arrived=True,outcome="arrived",haul=states["fog"].rig.credits,arrival_tick=5,calls=1,
            initial_state_hash=f["initial_state_hash"],config_hash=f["config_hash"],cpu_s=1,work_units=5,code_hash=code,
            world_hash=digest(state_record(states["fog"].world)),cpu_model="fixture",schedule="standard",checkpoint_parent_sha=None,
            search_seed=0,checkpoint_id=digest([src,"checkpoint"]),curve=[dict(cpu_s=1,work_units=5,haul=24,arrival_tick=5)])
        runs.append(dict(planner=planner,phase="cold",objective="haul",budget_s=30,search_seed=0,schedule="standard",
            job_id=src,log=f["log"],log_final_hash=f["final_hash"],checkpoint_parent_sha=None,result=summary,
            cpu_s_total=1,work_units_total=5,work_units_this_run=5,replays=replay))
    # A registered continuation spends additional CPU, retaining the originating planner's own checkpoint.
    previous=runs[0]
    later=deepcopy(previous)
    parent=put(dev+"/checkpoints/{sha}.json",[previous["job_id"],"checkpoint"])
    assert parent["sha256"]==previous["result"]["checkpoint_id"]
    continued=dict(rows[0]["agent"],phase="audit",budget_s=90)
    for v,state in states.items():
        job="P_A-extension-"+v
        r=row(job,continued,state,"fixture:straight",purpose="planner" if v=="fog" else "planner_replay",
              replay=None if v=="fog" else "P_A-extension-fog")
        rows.append(r)
        later["replays"][v]=log_job(r,state,dict(type="moves",seq="DDDDD"))
    origin=later["replays"]["fog"]
    later.update(job_id=origin["job_id"],phase="audit",budget_s=90,schedule="audit",log=origin["log"],
        log_final_hash=origin["final_hash"],checkpoint_parent_sha=parent["sha256"],work_units_total=8,work_units_this_run=3,cpu_s_total=3)
    later["result"].update(schedule="audit",checkpoint_parent_sha=parent["sha256"],checkpoint_id=None,
        work_units=8,cpu_s=2,curve=previous["result"]["curve"]+[dict(cpu_s=3,work_units=8,haul=24,arrival_tick=5)])
    default_world=E.generate_world(0,cfg)
    physical=E.initial_state(default_world,cfg)
    a4=[]
    for profile in ("default","default-a4"):
        for v in ("fog","full"):
            s=E.initial_state(default_world,replace(cfg,profile=profile,variant=v))
            job="a4-"+profile+"-"+v
            rows.append(row(job,agent,s,"dev:000",purpose="a4" if v=="fog" else "planner_replay",
                replay=None if v=="fog" else "a4-"+profile+"-fog"))
            a4.append(dict(job_id=job,config_hash=digest(asdict(s.config)),world_hash=digest(state_record(s.world)),state_hash=state_hash(s)))
    random=dict(kind="script",name="random",rollout=6,config_sha256=None)
    rows.append(row("random-dev",random,physical,"dev:000",grant=dict(kind="random",rollout=6),rollout=6))
    first=batch(dev,0,rows)
    base_seeds=load("seed_manifest_example", output)
    seed_manifest=put(dev+"/seeds.json",base_seeds)
    bundle=digest(["fixture diagnostic bundle"])
    more=[]
    for proj,base in (("rules","expert"),("rules+hazards","expert"),("map","frp"),("singleton","frp")):
        agent_diag=dict(kind="diagnostic",base=base,oracle=proj,config_sha256=bundle)
        more.append(row("read-"+proj,agent_diag,physical,"dev:000",purpose="diagnostic",
            grant=dict(kind="diagnostic",projection=proj,bundle_sha=bundle)))
    # Record the exact trusted read and initialization for a map projection.
    true_map=dict(terrain=E.observe(E.reset(0,replace(cfg,variant="full")))["known_terrain"],ores=[],veins=[])
    returned=dict(map=true_map,hazards=[])
    grant_read=dict(job_id="read-map",bundle_sha=bundle,projection="map",
        reads=[dict(state_hash=state_hash(physical),what=["hazards","map"],result_sha=digest(returned))],init_sha=digest(returned))
    grant_ref=put(dev+"/grant/read-map.json",grant_read)
    second=batch(dev,0,more,first["sha256"])
    manifest=dict(load("run_manifest_example", output),run_id=dev,prereg_sha=first["sha256"],registry_sha=second["sha256"],
                  episodes=episodes,seed_set_hash=base_seeds["membership_sha"])
    audit_manifest=put(dev+"/manifests/{sha}.json",manifest)
    audit_source=dict(run_id=dev,manifest_sha=audit_manifest["sha256"],registry_sha=second["sha256"],authority_sha=first["sha256"])
    # Content-addressed controls are distinct from the unmeasured certification suite.
    proofs=load("exact_evidence")
    for sha,obj in proofs["objects"].items():
        producer="v1" if sha==proofs["brute_force_sha"] else "x1"
        assert evidence(dev,producer,obj)==sha
    tiny=[]
    for c in cases:
        name=c["name"]; v=c["config"]["variant"]; h=stub_openings[name][v]
        report=dict(proofs["objects"][proofs["unknown_sha"]],fixture=name,initial_state_hash=h,config_hash=digest(c["config"]))
        tiny.append(dict(fixture=name,initial_state_hash=h,exact_status="UNKNOWN",optimum=None,exact_digest=evidence(dev,"x1",report),
                         closure_ok=False,pa_job_id=runs[0]["job_id"] if name=="straight" else None,
                         pb_job_id=runs[1]["job_id"] if name=="straight" else None))
    suite_sha=digest([[r["fixture"],r["initial_state_hash"]] for r in tiny])
    tiny_sha=evidence(dev,"v1",dict(suite_sha=suite_sha,
                                    brute_force_sha=proofs["brute_force_sha"],rows=tiny))
    import_sha=evidence(dev,"v1",[["planner_a","arrays"],["planner_b","arrays"]])
    cache_sha=evidence(dev,"v1",[["P_A","/fixture/cache/a"],["P_B","/fixture/cache/b"]])
    independence_sha=evidence(dev,"v1",dict(pa_author="a",pb_author="b",pa_code_sha=runs[0]["result"]["code_hash"],
        pb_code_sha=runs[1]["result"]["code_hash"],pa_cache_root="/fixture/cache/a",pb_cache_root="/fixture/cache/b",
        distinct_authors=True,disjoint_caches=True,t20_ok=True,pb_isolated_ok=True,import_graph_sha=import_sha,cache_audit_sha=cache_sha))
    launcher=dict(account=None,os_user="fixture-frp",harness_git="fixture-rev",argv=["policy","--offline"],model=None,
        effort=None,**dict.fromkeys("os_image_sha environment_sha prompt_delivery_sha harness_sha server_sha sandbox_sha adapter_sha cli_sha bundle_sha".split(),None))
    launcher.update(environment_sha=digest(["sanitized"]),harness_sha=digest(["harness"]),bundle_sha=digest(["FRP"]),
                    server_sha=digest(["server"]),sandbox_sha=digest(["sandbox"]),os_image_sha=digest(["image"]))
    key=evidence(study,"v1",launcher)
    registration=dict(controller_track="omitted_controller_outage",controller_reason="authoring launcher unavailable")
    canary=dict(canary_run_id="offline-control",launcher_key=key,passed=True,completed_utc="2026-11-16T09:00:00Z")
    frp=dict(kind="frp",bundle_sha256=launcher["bundle_sha"],config_sha256=digest(["config"]))
    held=row("held-frp",frp,physical,"heldout:H000",phase=4,launcher=key,canary=canary["canary_run_id"])

    # A scheduled pair exists in this later batch even when the closure has no episode row.
    step_agent=dict(kind="llm_step",cli="offline",cli_version="fixture",model="fixture",effort="high",argv=["adapter"],
        environment_keys=[],canary_run_id="model-control",**dict.fromkeys(
        "cli_sha256 config_sha tools_disabled_evidence_sha prompt_template_sha rules_sha actions_sha system_sha".split(),digest(["cli"])))
    model_launcher=dict(launcher,os_user="fixture-step",account="acct",argv=["adapter"],model="fixture",
        effort="high",bundle_sha=None,cli_sha=step_agent["cli_sha256"],adapter_sha=digest(["adapter"]),prompt_delivery_sha=digest(["delivery"]))
    model_key=evidence(study,"v1",model_launcher)
    missing_row=row("b-h000",step_agent,physical,"heldout:H000",phase=5,purpose="stage_b",launcher=model_key,canary="model-control")
    bound_jobs,bound_episodes,bound_reports=[],[],[]
    bound_vectors, reset_rows=[],[]
    constants=dict(profile=asdict(C.DEFAULT),bit_ticks=C.BIT_TICKS,bit_fuel_pct=C.BIT_FUEL_PCT,ore_mass=C.ORE_MASS,
                   market_floor=C.MARKET_FLOOR,market_step=C.MARKET_STEP)
    constants_hash=evidence(study,"v1",constants)
    prereg=put(study+"/prereg.json",dict(**registration,dev_authority=audit_source,canary=canary,
        selected_scripts=["expert","expert"],controllers=[],model_ids=[step_agent["model"],"fixture-b"],
        planner_codes=[run["result"]["code_hash"] for run in runs],suite_sha=suite_sha,constants_hash=constants_hash,
        budget_s=600,a7_flagged=[],q10={"question":"Q-10","gating_scope":"durable"}))
    # Both halves of the registered canary binding are present even before the live report exists.
    preflight_agent=dict(step_agent,canary_run_id=None)
    preflight_row=row("preflight-step",preflight_agent,physical,"dev:000",purpose="preflight",
                      launcher=evidence("preflight","v1",model_launcher))
    preflight=batch("preflight",0,[preflight_row])
    for y,cost in ((77,800),(82,0)):
        cargo=(0,0,0,0,0,10); sold=(0,0,0,0,0,30)
        ore=default_world.ore0.copy(); ore[50,:8]=6
        terrain=default_world.terrain0.copy();terrain[50,:8]=4
        s=E.initial_state(default_world,cfg,rig=replace(physical.rig,y=y,credits=1500,cargo=cargo,tiers=(0,0,4,1,0)),
                          sold_surface=sold,ore=ore,terrain=terrain)
        start=dict(y=y,credits=1500,cargo=cargo,sold_surface=sold,shield_tier=1,hold_tier=4)
        numeric=dict(ore_counts=[0,0,0,0,0,8],prices=s.world.rules.price,start=start,lp=None)
        inputs=dict(numeric,inputs_sha=digest(numeric),reset_hash=state_hash(s),constants_hash=constants_hash,certificate_sha=None)
        price=s.world.rules.price[5]
        revenue=sum(C.unit_price(price,i) for i in range(14))+4*C.unit_price(price,30)
        bound_vectors.append(dict(y=y,world_seed=0,map_ore=[[x,50,4,6] for x in range(8)],inputs=inputs,
                                  unpaid_shield=cost,ub_market=1500-cost+revenue,ub_list=1500-cost+18*price))
        # An opaque ID may be reused in the study and the external dev audit.
        job_id = "P_A-straight-full" if y == 77 else "bound-"+str(y)
        registered=row(job_id,agent,s,"fixture:bound-"+str(y),purpose="planner")
        bound_jobs.append(registered)
        log_job(registered,s,dict(type="moves",seq="D"*(C.DEFAULT.depot_row-y)),run=study,indexed=bound_episodes,reports=bound_reports)
        reset_rows.append(dict(logical_ref="dev:000",job_id=job_id,config_hash=digest(asdict(cfg)),initial_state_hash=state_hash(s),
            reset_hash=state_hash(s),inputs_sha=inputs["inputs_sha"],constants_hash=constants_hash,ore_counts=numeric["ore_counts"],
            prices=numeric["prices"],start=start,checkpoint_parent_sha=None,reset_ok=True,bound_inputs_ok=True,lineage_ok=True))
    membership=base_seeds["membership_sha"]
    bound_head=batch(study,0,bound_jobs)
    bound_manifest=put(study+"/manifests/{sha}.json",dict(manifest,run_id=study,episodes=bound_episodes,
        prereg_sha=bound_head["sha256"],registry_sha=bound_head["sha256"]))
    held_head=batch(study,4,[held],parent=bound_head["sha256"],prereg=prereg["sha256"])
    b_head=batch(study,5,[missing_row],held_head["sha256"],prereg["sha256"])
    reset_sha=evidence(study,"v1",dict(membership_sha=membership,rows=reset_rows))
    cert_sha=evidence(study,"v2",dict(membership_sha=membership,ref_frozen_hash=None,reached_slots=["dev:000"],
        checks=dict(c0=None,c1=None,c2=None,c3=None,c5=True),portable_coverage=None,status="pending"))
    links=dict(audit_source=audit_source,reset_audit_sha=reset_sha,membership_sha=membership,tiny_report_sha=tiny_sha,
               independence_sha=independence_sha,certification_sha=cert_sha,reached_slots=["dev:000"],cold_violations_A=[],
               cold_violations_B=[],uncovered=[],trajectories=[])
    def evidence_index(entries):
        return dict(schema="deephaul.phase_evidence/0.2",kind="evidence",files=sorted(entries,key=lambda r:r["name"]))
    def relative_entries(run, entries):
        return [dict(f,path=str(Path(f["path"]).relative_to(run))) for f in entries]
    dev_entries = valid + [dict(name="manifest",**audit_manifest),dict(name="grant/read-map",**grant_ref)]
    # The phase-zero vector runs at the collection root. The nested index travels with its own run.
    index=put(dev+"/evidence.json",evidence_index(dev_entries))
    nested_index=evidence_index(relative_entries(dev, dev_entries))
    archived=put(study+"/evidence/v1/{sha}.json",nested_index)
    study_index=put(study+"/bound-evidence.json",evidence_index(relative_entries(study, bound_reports + [
        dict(name="manifest",**bound_manifest),dict(name="audit_evidence",**archived)])))
    result=dict(files=files,logs=logs,run_ids=[dev,study],audit_source=audit_source,reference_evidence=links,
                stub_openings=stub_openings,planner_runs=runs,continuation=later,bound_head=bound_head,bound_manifest=bound_manifest,a4=a4,bounds=bound_vectors,prestudy=first,dev_head=second,
                held_head=held_head,b_head=b_head,study=prereg,dev_index=index,dev_seeds=seed_manifest,
                preflight_registry=preflight,audit_index=archived,bound_index=study_index,
                launcher=dict(registration=registration,key=key,canary=canary,model_key=model_key,
                              model_canary=dict(canary,canary_run_id="model-control",launcher_key=model_key),
                              enabled=dict(controller_track="enabled",controller_reason=None),
                              checks=[dict(case=n,key=k,age_days=age,passed=p,expected=out) for n,k,age,p,out in (
                                  ("enabled",key,7,True,"launch"),("wrong_launcher",model_key,1,True,"hold"),
                                  ("stale_canary",key,8,True,"hold"),("required_failure",key,1,False,"preflight_failed"))]),
                truth_requests=[dict(projection=p,what=q,allowed=a) for p,q,a in (
                    ("ordinary",["rules"],False),("random",["rules"],False),("rules",["rules"],True),("rules",["map"],False),
                    ("rules+hazards",["hazards","rules"],True),("map",["hazards","map"],True),("map",["rules"],False),
                    ("singleton",["map","rules","hazards"],True),("singleton",[],False),("singleton",["map","map"],False))])
    (output/"reference_vectors.json").write_bytes(canon(result)+b"\n")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-openings", type=Path, help="write the 40+8 dual-variant commitments at the real-engine handoff")
    args = parser.parse_args()
    if args.real_openings:
        from deephaul.core import engine
        args.real_openings.write_bytes(canon(commitments(engine))+b"\n")
    else:
        main()
