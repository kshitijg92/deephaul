"""Offline phase envelopes, decision branches and common-budget arithmetic fixtures."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from deephaul.core.canon import canon

DATA=Path("deephaul/testing/fixtures")
def digest(obj):
    return sha256(canon(obj)).hexdigest()


def main(output=DATA):
    ref=json.loads((output/"reference_vectors.json").read_bytes())
    files={}
    def put(path,obj):
        sha=digest(obj)
        path=path.replace("{sha}",sha)
        files[path]=obj
        return dict(path=path,sha256=sha)
    def index(kind,**refs):
        obj=dict(schema="deephaul.phase_evidence/0.2",kind=kind,files=[dict(name=k,**r) for k,r in sorted(refs.items())])
        return put("indices/{sha}.json",obj)
    def job(phase,op,inputs):
        return dict(phase=phase,operation=op,run_dir=".",inputs=inputs,output_path=op+".result.json")
    def result(status,reason,outputs,next="none"):
        return dict(status=status,reason=reason,outputs=outputs,next=next)
    study=ref["study"]
    dev=dict(authority=ref["prestudy"],registry=ref["dev_head"])
    initial=job(0,"dev",dev)
    dev_ok=result("ok",None,dict(seeds=ref["dev_seeds"],evidence=ref["dev_index"]))
    dev_index=ref["files"][ref["dev_index"]["path"]]
    dev_files={f["name"]:dict(path=f["path"],sha256=f["sha256"]) for f in dev_index["files"]}
    a7_evidence=index("evidence",**dev_files,frp_offline_controls=put("frp-offline.json",True),
                      strength=put("strength.json",{"measurable":False}))
    a7_job=job(0,"a7",dict(dev,seeds=ref["dev_seeds"],jobs=dev_files["manifest"],evidence=a7_evidence))
    ca=ref["launcher"]
    preflight=index("preflight",canary=put("canary.json",dict(bindings=sorted([ca["model_canary"],ca["canary"]],
        key=lambda v:(v["canary_run_id"],v["launcher_key"])))),calibration=put("calibration.json",dict(account="acct",accepted=True)))
    admission=deepcopy(ref["files"][ref["dev_seeds"]["path"]])
    member=admission["rows"][0];member["logical_ref"]="heldout:H000"
    admission["salt_commitment"]="sha256:"+digest(["fixture-salt"])
    admission["membership_sha"]=digest([[member["logical_ref"],member["source_index"],member["seed_commitment"],member["world_attempt"]]])
    # The phase input models a frozen eligible K2. Measurements here are fixture values.
    original=deepcopy(member)
    admission["rows"]=[]
    slot_pairs=[]
    reached=[]
    for i in range(192):
        slot=f"heldout:H{i:03d}"
        item=dict(original,logical_ref=slot,source_index=i,seed_commitment="sha256:"+sha256(i.to_bytes(8,"big")).hexdigest())
        if i<96:
            item.update(h_ref=10,h_cold=10,h_rand={"fog":0,"full":0},qualification={"status":"ok","reason":None},
                cold_jobs={k:f"{p}-cold-{i}" for k,p in (("pa_standard","pa"),("pa_retained","pa"),("pb_standard","pb"),("pb_retained","pb"))})
            reached.append([slot,10])
        admission["rows"].append(item)
        slot_pairs.append([slot,i,item["seed_commitment"],0])
    admission["membership_sha"]=digest(slot_pairs)
    admission["candidates_used"]=len(slot_pairs)
    freeze=digest(reached)
    for item in admission["rows"][:96]:
        item["ref_frozen_hash"]=freeze
    seeds=put("heldout-seeds.json",admission)
    audit_anchor=ref["audit_source"]
    study_jobs=deepcopy(ref["files"][audit_anchor["run_id"]+"/manifests/"+audit_anchor["manifest_sha"]+".json"])
    study_jobs.update(run_id="synthetic-study",prereg_sha=study["sha256"],registry_sha=ref["held_head"]["sha256"],
                      episodes=[],seed_set_hash=admission["membership_sha"])
    jobs=put("study-jobs.json",study_jobs)
    controls=dict(audit_evidence=ref["audit_index"],
        validity=put("validity.json",dict.fromkeys(
            "integrity_tests a1_a6 a7_released a8_reviewed canary leak_tests frp_isolated freeze".split(),True)),
        operations=put("operations.json",dict(ready=True,closed=False)),
        bound_controls=put("bound-controls.json",dict(toy_equal=64,tiny_at_least_optimum=40)))
    inputs=dict(study=study,registry=ref["held_head"],seeds=seeds,jobs=jobs,evidence=index("evidence",manifest=jobs,**controls))
    envelopes=[]
    def decision(name,phase,next,reason,inputs,freeze):
        basis=dict(run_id="synthetic-study",phase=phase,ref_frozen_hash=freeze,next=next,
                   **{k+"_sha":v["sha256"] for k,v in inputs.items()})
        basis_ref=put("basis/{sha}.json",basis)
        evaluated=put("calculations/{sha}.json",dict(reason=reason,look=96,ref_frozen_hash=freeze))
        decision_ref=index("decision",basis=basis_ref,result=evaluated)
        output=result("ok",None,dict(decision=decision_ref),next)
        envelopes.append(dict(name=name,job=job(phase,"clause1",inputs),result=output))
        return put("authorization/{sha}.json",output)
    decision("invalid-stage-a",4,"finish","global_validity",inputs,None)
    decision("inconclusive",4,"extend_k1","k1x",inputs,freeze)
    auth=decision("release-b",4,"run_stage_b","eligible",inputs,freeze)
    after=dict(inputs,registry=ref["b_head"])
    bjobs=put("study-b-jobs.json",dict(study_jobs,registry_sha=ref["b_head"]["sha256"]))
    controls["operations"]=put("closed-operations.json",dict(ready=True,closed=True))
    after.update(jobs=bjobs,evidence=index("evidence",manifest=bjobs,**controls))
    decision("post-b",5,"finish","harness_limited",after,freeze)
    envelopes+= [
        dict(name="phase-zero",job=initial,result=dev_ok),
        dict(name="held-registration",job=job(0,"acceptance",dict(dev,seeds=ref["dev_seeds"],evidence=ref["dev_index"])),
             result=result("blocked","missing_prereg_evidence",{})),
        dict(name="bad-log",job=job(4,"polish",dict(authority=study,registry=inputs["registry"],seeds=seeds,jobs=jobs,evidence=inputs["evidence"])),
             result=result("error","integrity_failure",{})),
        dict(name="stage-b",job=job(5,"stage_b",dict(study=study,registry=ref["b_head"],seeds=seeds,authorization=auth,preflight=preflight)),
             result=result("ok",None,dict(jobs=bjobs,evidence=after["evidence"])))]
    ids=[f"b-{model}-H{i:03d}" for model in ("first","second") for i in range(26)]
    snapshots=[]
    for stage,uncovered,clause2,verdict in (("complete",[],"FALSE","SURVIVE"),
                ("65-step-final-commit",["heldout:H012"],"untested","NO-VERDICT"),
                ("portable-repair",[],"FALSE","SURVIVE"),("outside-k2",["heldout:H026"],"FALSE","SURVIVE")):
        snapshots.append(dict(stage=stage,global_valid=True,launched=ids,completed=ids,clause1="FALSE",clause2=clause2,
            verdict=verdict,uncovered=uncovered,failed_slots=[r for r in uncovered if r<="heldout:H025"],
            reason="k2_reference_failed" if clause2=="untested" else None,
            cumulative_violations=[] if stage=="complete" else ["heldout:H012"]+(["heldout:H026"] if stage=="outside-k2" else [])))
    zero=[True,0];miss=[False,0];win=[True,10]
    quals=[dict(case=name,standard=standard,retained=retained,budget=b,escalation=4*b,random=dict(fog=fog,full=full),
           expected_ok=ok,escalate=which) for name,standard,retained,b,fog,full,ok,which in (
        ("zero-arrivals",[zero,zero],[zero,zero],600,[0]*8,[0]*8,False,["P_A","P_B"]),
        ("exact-margin",[win,win],[win,win],600,[1]*8,[1]*8,True,[]),
        ("fog-anchor",[win,win],[win,win],600,[2]*8,[0]*8,False,["P_A","P_B"]),
        ("full-anchor",[win,win],[win,win],600,[0]*8,[2]*8,False,["P_A","P_B"]),
        ("fixed-feasibility",[miss,win],[win,win],60,[0]*8,[1]*8,True,["P_A"]))]
    for r in quals:
        r["audit"] = dict(zip(r["escalate"], [r["retained"][("P_A","P_B").index(p)] for p in r["escalate"]]))
        ids4 = {}
        for i, key in enumerate(("pa","pb")):
            ids4[key+"_standard"] = key+"-"+r["case"]+"-standard"
            ids4[key+"_retained"] = (key+"-"+r["case"]+"-audit" if r["retained"][i] != r["standard"][i]
                                     else ids4[key+"_standard"])
        r["cold_jobs"] = ids4
    row_example = deepcopy(admission["rows"][0])
    row_example.update(cold_jobs=quals[0]["cold_jobs"], h_cold=0, h_rand={"fog":0,"full":0},
                       qualification=dict(status="reference_failed",reason="zero-credit arrivals"))
    data=dict(files=files,envelopes=envelopes,a7_job=a7_job,study_hold=dict(phase=1,missing=["Q-10"],reason="missing_prereg_evidence"),
              qualification=quals,seed_row_example=row_example,convergence=[
                  dict(standard=[miss,win],extended=[zero,win],rung=600,next_rung=1200,reason="new_arrival"),
                  dict(standard=[miss,win],extended=[zero,win],rung=2400,next_rung=None,dev="block_preregistration",heldout="check_2_failed")],
              k2=snapshots,late_true=dict(clause1="TRUE",completed=ids,clause2="FALSE",verdict="KILL"))
    (output/"gate_vectors.json").write_bytes(canon(data)+b"\n")


if __name__=="__main__":
    main()
