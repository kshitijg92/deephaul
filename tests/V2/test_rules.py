"""Frozen oracle examples and exact boundaries from §§8–9 (T39 and T40)."""
from fractions import Fraction as F
from itertools import product
import json
from math import inf
from pathlib import Path

import numpy as np
import pytest

from deephaul.killtest import a7, certify as c, killtest as k
from deephaul.killtest.report import gap_decomposition

DATA = Path(__file__).resolve().parents[2]/"deephaul/testing/fixtures"
G = json.loads((DATA/"gate_vectors.json").read_bytes())


@pytest.mark.parametrize("a,b,verdict,label",json.loads(Path(__file__).with_name("verdict_cells.json").read_bytes()))
def test_all_cells(a,b,verdict,label):
    assert type(k.VERDICT_TABLE) is dict
    assert set(k.VERDICT_TABLE)==set(product(k.C1_STATES,k.C2_STATES))
    v = k.lookup_verdict(k.ClauseResult(a,96),k.ClauseResult(b,26))
    assert (v["verdict"],v["label"])==(verdict,label)


@pytest.mark.parametrize("n",[26,64,96,192])
def test_identical_joint_draws(n):
    columns=np.random.default_rng(784).integers(0,100,(n,4))
    idx=np.random.default_rng(0).integers(0,n,(10000,n))
    assert np.array_equal(k.bootstrap_sums(columns),columns[idx].sum(1))


@pytest.mark.parametrize("s,f,expected,n",[(950,980,"TRUE",96),(700,950,"FALSE",96),
                                           (850,900,"INFORMATION-LIMITED",192)])
def test_reference_fixture(s,f,expected,n):
    ref=[1000]*192
    result=k.clause1([[s,s]]*192,ref,[[f,f]]*192,certified=True,upper_bound=[1010]*192,bounds_validated=True)
    assert (result.state,result.n,result.extended)==(expected,n,n==192)
    assert result.diagnostics["U_ci"]==[[F(s,f)]*2]*2


@pytest.mark.parametrize("kzero,ref",[(5,180),(13,360),(19,460),(21,500),(22,380)])
def test_equality_panels(kzero,ref):
    result=k.clause2([13]*26,[[0,0]]*kzero+[[13,13]]*(26-kzero),[ref]*26,[0]*26,
                     invalid_outputs=[0,0],outputs=[26,26])
    assert result.state=="power-limited"
    assert F(1,40) in (result.diagnostics["lower95"][0],result.diagnostics["upper97_5"][0])


@pytest.mark.parametrize("n,zero",[(96,3738),(192,3642)])
def test_empty_draws(n,zero):
    r=[100]+[0]*(n-1)
    s=[[0,60]]+[[0,0]]*(n-1)
    result=k.clause1_look(s,r,[[100,0]]+[[0,0]]*(n-1),random_haul=[[0,0]]*n)
    d=result.diagnostics
    assert d["U_zero_draws"]==[zero,10000]
    assert d["U_ci"]==[[0,inf],[inf,inf]]
    assert d["G"] is d["L_ci"] is d["UB_over_ref"] is None
    assert d["qualified_count"]==1
    assert k.display(d)["U"]==[0,"+inf"]


def test_resolve_before_certification_and_extension():
    m=[[950,950]]*96
    out=k.clause1(m,[1000]*96,[[500,500]]*96,upper_bound=[1000]*96,bounds_validated=True,certified=False)
    assert (out.state,out.n,out.extended)==("REFERENCE-LIMITED",96,False)
    s=[[850,850]]*96+[[300,300]]*96
    assert k.clause1(s,[1000]*192,[[900,900]]*192,certified=False).state=="FALSE"
    # Once 192 slots were reached the original first look is never revisited for stopping.
    s[:96]=[[950,950]]*96
    assert k.clause1(s,[1000]*192,[[900,900]]*192,certified=True,already_extended=True,
                     upper_bound=[1000]*192,bounds_validated=True).n==192


def test_incompatible_predicates_raise_and_exact_interpolation():
    with pytest.raises(RuntimeError,match="TRUE and FALSE both"):
        k.bracket_state([[.9,.9],[.96,.96]],[[.8,.8],[.899,.92]])
    assert k.percentile([1,inf],0)==1
    assert k.percentile([1,inf],1)==inf
    assert k.percentile([-inf,1],50)==-inf
    assert k.percentile([0,1],F(5,2))==F(1,40)
    with pytest.raises(ValueError): k.normalise(1,1,1)
    with pytest.raises(ValueError): k.normalise(float("nan"),0,1)
    assert k.normalise(0,F(1,8),1)==F(-1,7)


def test_exact_marginal_means_and_uncertified_bound():
    big=10**30
    s=[[9*big,9*big]]*96
    d=k.clause1_look(s,[10*big]*96,[[big,big]]*96,upper_bound=[10*big]*96,
                     bounds_validated=False,random_haul=[[1,0]]*96)
    assert d.diagnostics["mean_norm"][0]<F(9,10)==d.diagnostics["mean_norm"][1]
    assert d.marginal_reasons==("ratio/mean-normalisation disagreement",)
    assert d.diagnostics["G"] is d.diagnostics["UB_over_ref"] is None
    assert k.clause1(s*2,[10*big]*192,[[big,big]]*192,certified=True).state=="REFERENCE-LIMITED"
    with pytest.raises(ValueError,match="below"):
        k.clause1_look(s,[10*big]*96,[[1,1]]*96,upper_bound=[10*big-1]*96)


@pytest.mark.parametrize("d,expected",[(F(1,10),"TRUE"),(F(1,40),"power-limited"),(0,"FALSE"),(-1,"FALSE")])
def test_c2_fixed_endpoint(d,expected):
    assert k.clause2_look([[d,d]]*26).state==expected
    with pytest.raises(ValueError): k.clause2_look([[d,d]]*16)


def episode(job_id,agent,slot,variant,haul,*,stage=False):
    job=dict(job_id=job_id,agent=agent,seed_ref=slot,config=dict(mode="haul",variant=variant),
             purpose="stage_b" if stage else "policy")
    return c.Episode(job,dict(variant=variant),{},[dict(valid=True)],[],dict(
        haul=haul,outcome="arrived" if haul else "destroyed",tick=1,calls=1))


def b_fixture():
    episodes,registry={},{}
    rows=[dict(logical_ref=s,h_ref=100,h_rand={"fog":0},qualification={"status":"ok"}) for s in k.slot_ids(96)]
    ids=("first","second")
    for r in rows[:26]:
        s=r["logical_ref"]
        for v in k.VARIANTS:
            ep=episode("expert-"+s+v,{"kind":"script","name":"expert"},s,v,50)
            episodes[ep.job["job_id"]]=ep
        for m in ids:
            key="b-"+m+"-"+s[-4:]
            ep=episode(key,dict(kind="llm_step",model=m),s,"fog",51,stage=True)
            registry[key]=ep.job
            episodes[key]=ep
    return rows,registry,episodes,ids


def test_revision_after_all_jobs():
    rows,registry,episodes,models=b_fixture()
    for snap in G["k2"]:
        a=k.ClauseResult("FALSE",96)
        step,b=k.stage_b(a,rows,[dict(logical_ref=s) for s in snap["uncovered"]],registry,episodes,models,closed=True)
        assert step=="finish" and b.state==snap["clause2"]
        assert b.diagnostics["completed"]==sorted(snap["completed"])
        assert b.diagnostics.get("failed_slots",[])==snap["failed_slots"]
        assert k.lookup_verdict(a,b)["verdict"]==snap["verdict"]
    _,b=k.stage_b(k.ClauseResult("TRUE",96),rows,[],registry,episodes,models,closed=True)
    assert b.state=="FALSE"


def test_harness_join_precedes_statistics():
    rows,reg,eps,models=b_fixture()
    call=lambda:k.stage_b(k.ClauseResult("FALSE",96),rows,[],reg,eps,models,closed=True)[1]
    key=next(iter(reg))
    eps[key].steps[0]["valid"]=False
    assert call().state=="FALSE"  # 1 / 26
    eps[list(reg)[2]].steps[0]["valid"]=False
    assert call().state=="harness-limited" # 2 / 26 for one model
    for key in reg:
        eps[key].steps.clear()
    assert call().state=="harness-limited"
    del eps[key]
    assert call().diagnostics["reason"]=="missing_pairs"
    rows[0]["qualification"]["status"]="reference_failed"
    assert call().state=="untested"


def test_operational_holds_and_skip():
    rows,reg,eps,models=b_fixture()
    eps={}
    a=k.ClauseResult("FALSE",96)
    assert k.stage_b(a,rows,[],reg,eps,models,closed=False)[0]=="run_stage_b"
    assert k.stage_b(a,rows,[],reg,eps,models,closed=False,operational_ready=False)==("none",None)
    assert k.stage_b(a,rows,[],reg,eps,models,closed=True)[1].state=="harness-limited"
    assert k.stage_b(k.ClauseResult("TRUE",96),rows,[],reg,eps,models,closed=True)[1].state=="untested"


@pytest.mark.parametrize("case",G["qualification"],ids=lambda r:r["case"])
def test_qualification(case):
    assert c.escalation(case["standard"],case["random"])==case["escalate"]
    assert (not c.escalation(case["retained"],case["random"]))==case["expected_ok"]


@pytest.mark.parametrize("case",G["convergence"])
def test_convergence_masks_and_exhaustion(case):
    cond=c.convergence([case["standard"]]*24,[case["extended"]]*24)
    assert not cond["passed"] and cond["arrival_change"]
    assert c.next_rung(case["rung"],False)==case["next_rung"]


def test_exact_convergence_violation_union_and_agreement():
    def panel(scores):return [[(True,h),(True,h)] for h in scores]
    assert c.convergence(panel([100]*24),panel([101]*24))["passed"]
    assert not c.convergence(panel([100]*24),panel([104]*3+[100]*21))["passed"]
    assert not c.convergence(panel([100]*23+[100000]),panel([100]*23+[101500]))["passed"]
    rows=[dict(logical_ref=s,h_cold=100,h_ref=101) for s in k.slot_ids(96)]
    slots=k.slot_ids(96)
    assert c.check3(rows,slots[:4],slots[:4])["passed"]
    assert not c.check3(rows,slots[:4],slots[4:5])["passed"]
    assert c.agreement([(90,100),(0,0),(89,100)])==dict(marked=[2],zero=[1],audits=[2])


@pytest.mark.parametrize("s,ch,passed,flagged",[
    ((89,89),[(100,100)],True,[]),((90,89),[(100,100)],True,["full"]),
    ((89,91),[(100,100)],True,["fog"]),((90,90),[(100,100)],False,["full","fog"]),
    ((91,91),[(100,100)],False,["full","fog"]),((89,89),[(100,98),(98,100)],True,[]),
    ((1,1),[(0,0)],False,["full","fog"])])
def test_a7_fixtures(s,ch,passed,flagged):
    res=a7.headroom(s,dict(enumerate(ch)))
    assert (res["passed"],res["flagged"])==(passed,flagged)


def test_a7_ties_and_zeros_and_gap():
    scores={"expert":[[80,80]]*64,"z":[[90,80]]*64,"é":[[90,80]]*64}
    assert a7.choose_scripts(scores,[200]*64)==("z","expert")
    d=a7.descriptive_ratio([F(1)]+[F(0)]*63,[F(0)]*64)
    assert d["point"]==inf and d["ci"] is None and d["zero"]==10000 and d["undefined"]>0
    assert a7.descriptive_ratio([F(1)]*64,[F(0)]*64)["ci"]==[inf,inf]
    gap=gap_decomposition([80],[70],[65],[85],[100])
    assert gap["selection"]==F(-1,10)
    assert sum(gap[k] for k in ("selection","rules","hazards","remaining"))==F(1,5)


def test_conflicting_joined_bootstrap_panels_raise():
    base=[1000]*96
    guarded=k.ratio_summary([F(950)]*96,base)["ci"]
    upper=k.ratio_summary([F(700)]*96,base)["ci"]
    as_pair=lambda ci:[[ci[0]]*2,[ci[1]]*2]
    with pytest.raises(RuntimeError,match="TRUE and FALSE both"):
        k.bracket_state(as_pair(guarded),as_pair(upper),guarded_ci=as_pair(guarded))


@pytest.mark.parametrize("n",[96,192])
def test_nonconstant_registered_ratio_endpoints(n):
    rng=np.random.default_rng(109)
    ref=rng.integers(900,1200,n)
    script=rng.integers(300,850,(n,2))
    frp=rng.integers(500,900,(n,2))
    idx=np.random.default_rng(0).integers(0,n,(10000,n))
    out=k.clause1_look(script,ref,frp,upper_bound=ref+20,bounds_validated=True).diagnostics
    draws=script[idx].sum(1)
    for name,den in [("U",frp[idx].sum(1)),("L",ref[idx].sum(1)[:,None]),("G",(ref+20)[idx].sum(1)[:,None])]:
        np.testing.assert_allclose(np.asarray(out[name+"_ci"],dtype=float),np.percentile(draws/den,[1.25,98.75],axis=0),
                                   rtol=1e-14)


def test_a7_oracle_is_not_a_challenger():
    slots=k.slot_ids(64,dev=True)
    panels={}
    for name,score in (("expert",90),("frp",90),("expert/rules+hazards",110)):
        panels[name]=[[episode(name+v+s,dict(kind="script",name=name),s,v,score) for v in k.VARIANTS] for s in slots]
        for pair in panels[name]:
            for ep in pair:
                ep.job.update(agent_tag="sha256:"+"a"*64)
                ep.metrics=dict(cpu_ns=123,bundle_sha="s",config_sha="c")
    out=a7.evaluate(panels,[120]*64,[],strength={"measurable":True},cold_check={"passed":True})
    assert not out["release"] and out["flagged"]==["full","fog"]
    assert out["information_increment"]["fog"]==F(1,6)
    assert out["agents"]["expert"]["full"]["sum"]==64*90


def test_nonconstant_c2_and_negative_scores():
    rng=np.random.default_rng(84)
    diffs=rng.normal(.1,.2,(26,2))
    idx=np.random.default_rng(0).integers(0,26,(10000,26))
    expected=np.percentile(diffs[idx].mean(1),[5,97.5],axis=0)
    actual=k.clause2_look(diffs).diagnostics
    np.testing.assert_allclose(np.asarray([actual["lower95"],actual["upper97_5"]],dtype=float),expected)


def test_heldout_budget_starts_at_adopted_dev_rung():
    cold=dict(pa_standard="a",pb_standard="b")
    row=dict(logical_ref="heldout:H000",cold_jobs=cold,planner_runs=[dict(job_id=k,budget_s=2400) for k in "ab"])
    assert c.current_budget([row],1200)==2400
    assert c.budget_decision(600,False,dev=True)==("regenerate_colds",1200)
    assert c.budget_decision(2400,False,dev=True)==("block_preregistration",None)
    assert c.budget_decision(2400,False,dev=False)==("check_2_failed",None)
    row["planner_runs"][0]["budget_s"]=600
    with pytest.raises(ValueError):c.current_budget([row],1200)
