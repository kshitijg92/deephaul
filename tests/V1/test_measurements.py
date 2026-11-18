import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from deephaul.core import constants as C, engine
from deephaul.core.canon import canon
from deephaul.core.types import UnsolvableSeed
from deephaul.harness.bundle import build_bundle
from deephaul.tools import acceptance as a, check_frp as frp, seedsets as s


def world(seed,cfg):
    return SimpleNamespace(attempt=0)


def test_t44_order_rejections_and_fixed_membership():
    visited = []
    def generate(seed,cfg):
        visited.append(seed)
        if seed in (0,192,1):
            raise UnsolvableSeed()
        return world(seed,cfg)
    manifest = s.admission(bytes(32),generate=generate,derive=lambda salt,k:k)
    assert visited[:6]==[0,192,193,1,194,2]
    assert manifest["candidates_used"]==195
    assert [r["source_index"] for r in manifest["rows"][:3]]==[193,194,2]
    assert [r["source_index"] for r in manifest["rejections"]]==[0,192,1]
    with pytest.raises(UnsolvableSeed):
        s.admission(generate=generate)
    with pytest.raises(ValueError,match="duplicate derived"):
        s.admission(bytes(32),generate=world,derive=lambda salt,k:42)
    def broken(*args):
        raise RuntimeError("I/O failure")
    with pytest.raises(RuntimeError,match="I/O"):
        s.admission(bytes(32),generate=broken)


def test_t44_cap_counts_attempts_including_rejections():
    attempts = []
    def never(seed,cfg):
        attempts.append(seed)
        raise UnsolvableSeed()
    with pytest.raises(ValueError, match="384"):
        s.admission(bytes(32),generate=never,derive=lambda salt,k:k)
    assert len(set(attempts))==384


def test_t12_real_structural_manifest_and_individual_qualification():
    m = s.admission()
    assert len(m["rows"])==128 and m["rejections"]==[] and m["candidates_used"]==128
    assert [r["logical_ref"] for r in m["rows"]]==[f"dev:{i:03d}" for i in range(128)]
    pair = {"P_A":dict(arrived=True,haul=1),"P_B":dict(arrived=True,haul=10)}
    anchors = {v:[1]*8 for v in s.VARIANTS}
    assert not s.failures(pair,anchors)
    assert s.failures(dict(pair,P_A=dict(arrived=True,haul=0)),anchors)==("P_A",)
    assert s.failures(pair,dict(anchors,fog=[2]+[1]*7))==s.PLANNERS
    with pytest.raises(ValueError):
        s.failures(pair,dict(anchors,full=[0]*7))
    before = [dict(arrived=False,haul=0),pair["P_B"]]
    after = [dict(arrived=True,haul=0),pair["P_B"]]
    assert not s.convergence([(before,after)]+[(after,after)]*23)


@pytest.mark.parametrize("n,limit",[(96,4),(192,9)])
def test_t13_late_violation_below_polished_value(n,limit):
    rows = [dict(logical_ref=f"heldout:H{i:03d}",h_cold=100,h_ref=101,ub_market=120,ub_list=125,ub_transport=None) for i in range(n)]
    for row in rows[:limit+1]:
        row["h_ref"] = 102
    def witness(i):
        return [dict(seed_ref=rows[i]["logical_ref"],agent=dict(kind="script"),config=dict(mode="haul")),
                dict(rec="final",haul=101)]
    logs = [witness(i) for i in range(limit)]
    stage_a = s.cold_violations(rows,logs)
    assert s.check_frozen(rows,logs,stage_a)
    stage_b = s.cold_violations(rows,[witness(0),witness(limit)],stage_a)
    assert not s.check_frozen(rows,logs,stage_b)
    over = witness(limit)
    over[-1]["haul"]=121
    with pytest.raises(ValueError):
        s.check_frozen(rows,[over],stage_b)


def test_a8_paid_events_at_committed_tick_and_strict_flags():
    log = [dict(rec="step",tick_before=9,delta={"ticks":4},reply_full=dict(events=[
        dict(e="dig"),dict(e="buy",item="comb",tier=None,qty=1,cost=200),dict(e="dig"),
        dict(e="buy",item="shield",tier=2,qty=1,cost=100),dict(e="buy",item="refuel",tier=None,qty=10,cost=3)]))]
    d = a.investment(log*2)
    assert d==dict(first={"comb":13,"shield.2":13,"refuel":13},stock_digs=1)
    f = a.frequencies([d]*19+[dict(first={},stock_digs=3)])
    rows = {r["sku"]:r for r in f["scopes"]["all paid"]}
    assert list(rows)==list(a.ALL_PAID) and not rows["refuel"]["high"] and rows["repair"]["zero"]
    t = a.frequencies([d]*31+[dict(first={},stock_digs=0)])
    rows = {r["sku"]:r for r in t["scopes"]["all paid"]}
    assert rows["refuel"]["high"] and not rows["shield.2"]["high"] and rows["comb"]["first_ticks"]==[13]*31+[None]


def test_acceptance_exact_thresholds_and_missing_denominators():
    row = dict(seed=0,open_loop=0,pa=100,restricted=70,winner_haul=100,winner_tick=200,sprint_tick=100,
               sprint_haul=50,expert={"full":{"enabled":100,"disabled":95},"fog":{"enabled":80,"disabled":68}},
               h_rand={"full":0,"fog":0},investment=dict(first={},stock_digs=0),winner_job="P_A")
    result = a.evaluate([row])
    assert a.passes(result) and result["Q-10"] is None
    for key, expected in (("pa",("A1","A4")),("sprint_tick",("A3",)),("winner_haul",("A3","A5"))):
        changed = dict(row,**{key:0})
        assert all(a.evaluate([changed])[k]["status"]=="UNMEASURABLE" for k in expected)
    miss = deepcopy(row)
    miss["expert"]["full"]["disabled"]+=1
    assert a.evaluate([miss])["A6"]["status"]=="FAIL"


@settings(max_examples=10,deadline=None)
@given(st.integers(0,7),st.sampled_from(s.VARIANTS),st.integers(0,31))
def test_t8_hidden_counterfactual(seed,variant,x):
    state = engine.reset(seed,engine.make_config(variant=variant))
    terrain, ore, hz = state.terrain.copy(),state.ore.copy(),state.hazard.copy()
    if variant=="fog":
        unseen = state.know.terrain_k==0
        terrain[unseen],ore[unseen]=2,0
    hz[terrain>=2] = 0
    rules = replace(state.world.rules,price=tuple(high for _,high in C.PRICE_RANGE))
    other = replace(state,world=replace(state.world,rules=rules,terrain0=terrain,ore0=ore,hazard0=hz),
                    terrain=terrain,ore=ore,hazard=hz)
    frp.public_equivalence(state,other,(x,5))


def test_t47_t48_enumerable_conditional_sampler_and_public_decisions():
    rng = np.random.default_rng(0)
    # Observe the left bit. The independent unobserved bit retains both completions.
    sample = ((1,int(x)) for x in rng.integers(0,2,size=100_000))
    report = frp.sampler_control(sample,{(1,0):.5,(1,1):.5},valid=lambda t:t[0]==1)
    assert report["passed"]
    assert not frp.sampler_control([0]*100_000,{0:.5,1:.5},valid=lambda _:True)["passed"]
    assert frp.fusion_control(lambda history,panel:history[-1] if history else min(panel))==[50,90]
    with pytest.raises(ValueError,match="blind"):
        frp.fusion_control(lambda history,panel:history[-1] if history else panel[0])


def test_t50_t51_singleton_each_seed_strict_strength_and_joint_intervals():
    scores = dict(frp=96,true=97,expert=95,cadence=95)
    panel = [dict(seed=i,h_ref=100, fog=scores.copy(),full=scores.copy()) for i in range(64,128)]
    panel[0]["fog"]["true"]=96
    for r in panel:
        r["full"]["cadence"]=96
    m = dict(calls=[dict(reported=dict(ess=12,proposals=5,accepted=2,completions=4,rebuilds=1,guard_hits=0))])
    report = frp.strength(panel,calibration_rows=[dict(event="reading",tier=0,predicted=.2,actual=False)],metrics=[m])
    assert report["measurable"] and report["variants"]["full"]["capacity_pass"]
    assert not report["variants"]["fog"]["capacity_pass"] and not report["variants"]["full"]["cadence_pass"]
    assert report["variants"]["fog"]["cadence_pass"] and report["variants"]["full"]["expert_pass"]
    assert report["variants"]["full"]["cadence"]["interval"]==[1,1]
    assert report["calibration"]["reading/0"]["observed"]==0


def pack_policy(root, source, *, kernel=None):
    return build_bundle(root,submission=source,api=s.PACKAGE/"testing/fixtures/stub_api/dh_api",
                        rules=s.PACKAGE.parent/"docs/RULES.md",api_doc=s.PACKAGE.parent/"docs/API.md",kernel=kernel)


def test_subset_real_registered_cli(tmp_path,monkeypatch):
    # Exercise the CLI's complete job graph with bounded deterministic planner work
    # and isolated one-action CPU test policies; these scores never enter phase 0.
    root = tmp_path/"subset"
    source = tmp_path/"source"
    source.mkdir()
    (source/"policy.py").write_text("class Policy:\n def reset(self, info): pass\n def act(self, obs): return {'type':'end_run'}\nmake_policy = Policy\n")
    random = pack_policy(tmp_path/"random",source)
    monkeypatch.setattr(s,"random_bundle",lambda root:random.root)
    for arm in ("enabled","disabled"):
        (source/"acceptance_config.json").write_bytes(canon(dict(a.FIXED,scans_enabled=arm=="enabled")))
        pack_policy(root/"bundles"/("expert-"+arm),source)
    for name in ("plan_a","plan_b"):
        fn = getattr(s,name)
        monkeypatch.setattr(s,name,lambda *args,fn=fn,**kw:fn(*args,stop_after_units=1,**kw))
    assert a.main(["--run-dir",str(root),"--seeds","0"])==1
    files = [strict_load for path in (root/"evidence/v1").glob("*.json")
             if isinstance(strict_load:=json.loads(path.read_bytes()),dict) and "A8" in strict_load]
    result, = files
    assert result["A8"]["seeds"]==[0] and result["A1"]["status"]=="UNMEASURABLE"
    assert all(x["draws"]==1 for x in result["A8"]["scopes"]["all paid"])


@pytest.mark.parametrize("variant",s.VARIANTS)
def test_t28_equal_public_refusal_after_an_executed_dig(variant):
    from deephaul.testing.fixtures import corpus

    case, = [c for c in corpus("regressions") if c["id"].startswith("fuel-refusal")]
    base = engine.reset(3, engine.make_config(variant=variant))
    t, o, h = [ar.copy() for ar in (base.terrain, base.ore, base.hazard)]
    # Dig snow first. The adjacent unlearned vent then costs more than the
    # remaining fuel under its public upper bound, throughout the hidden range.
    t[1:3,16], o[1:3,16], h[1:3,16] = [2,6], 0, 0
    histories = []
    for burn in case["input"]["burn_values"]:
        rules = replace(base.world.rules, burn=(1,2,3,5,burn,4))
        w = replace(base.world, terrain0=t, ore0=o, hazard0=h, rules=rules)
        opening = engine.initial_state(w, base.config, rig=replace(base.rig, x=16, fuel=case["input"]["fuel"]+1))
        first, receipt = engine.step(opening, {"type":"moves","seq":"D"})
        assert receipt["executed"]==1 and receipt["events"][0]["e"]=="dig"
        second, refused = engine.step(first, {"type":"moves","seq":"D"})
        macro, combined = engine.step(opening, {"type":"moves","seq":"DD"})
        assert refused["executed"]==0 and refused["interrupted"]==case["expected"]["interrupt"]
        assert combined["executed"]==1 and combined["interrupted"]==refused["interrupted"]
        assert macro.rig==second.rig
        histories.append((engine.observe(first), receipt, refused, combined, second.outcome))
    assert all(history==histories[0] for history in histories)


def test_real_exact_closure_rejects_omitted_move_even_with_valid_witness(tmp_path):
    from deephaul.testing.fixtures import tiny_world
    from deephaul.tools import exact_tiny, replay
    cfg = engine.make_config(profile="tiny-stub",variant="full",tick_budget=2,call_cap=1)
    initial = engine.initial_state(tiny_world("stub"),cfg)
    opening = engine.initial_state(initial.world,cfg,rig=replace(initial.rig,y=4,fuel=1))
    with exact_tiny.evidence_run(tmp_path, fixtures={"one-dig":s.state_hash(opening)}):
        result = exact_tiny.solve(opening)
    key = result["labels_sha"]
    table = json.loads((tmp_path/"evidence/x1"/(key+".json")).read_bytes())
    assert replay.verify_exact(opening,result,table)
    root = next(r for r in table["rows"] if r["id"]==table["root"])
    root["edges"].pop()
    with pytest.raises(ValueError, match="choices"):
        replay.verify_exact(opening,dict(result,labels_sha=s.digest(canon(table))),table)


def test_measured_brute_force_market_and_independence_controls(tmp_path):
    assert s.toy_bounds()==64
    opening = engine.reset(0,engine.make_config())
    bounds = s.verified_bound_inputs(tmp_path,opening,fresh=True)
    constants = (tmp_path/"evidence/v1"/(bounds["constants_hash"]+".json")).read_bytes()
    assert s.digest(constants)==bounds["constants_hash"]
    controls = s.brute_controls(tmp_path)
    assert len(controls)==5 and all(row["agrees"] for row in controls)
    session = SimpleNamespace(root=tmp_path,files={})
    s.independence(session)
    result = s.run.document(tmp_path,session.files["independence"])
    assert all(result[key] for key in ("t20_ok","pb_isolated_ok","distinct_authors","disjoint_caches"))


@pytest.mark.parametrize("call_cap",[1,2])
def test_e013_convert_final_coordinate_commit_from_a_verified_opening(call_cap):
    from deephaul.testing.fixtures import tiny_world

    world = tiny_world("long-macro")
    starts = {}
    for variant in s.VARIANTS:
        cfg = engine.make_config(profile="tiny-long-macro",variant=variant,call_cap=call_cap)
        base = engine.initial_state(world,cfg)
        terrain = base.terrain.copy()
        terrain[1:66,1] = 1
        starts[variant] = engine.initial_state(world,cfg,terrain=terrain,ore=np.zeros_like(base.ore),
                                               rig=replace(base.rig,y=1,fuel=200))
    opening = starts["full"]
    action = dict(type="move_to",confirm=True,x=1,y=66)
    end, receipt = engine.step(opening,action)
    assert receipt["executed"]==65 and end.outcome=="arrived"
    log = [dict(initial_state_hash=s.state_hash(opening)),
           dict(rec="step",parsed=action,reply_full=receipt,state_hash=s.state_hash(end)),
           dict(rec="final",outcome=end.outcome,haul=engine.haul(end),tick=end.tick,calls=end.calls,hash="1"*64)]
    if call_cap==1:
        with pytest.raises(ValueError,match="capacity"):
            s.convert(log,opening,starts["fog"])
    else:
        incumbent, tips = s.convert(log,opening,starts["fog"])
        assert incumbent["actions"]==[dict(type="moves",seq="D"*64),dict(type="moves",seq="D")]
        assert set(tips)==set(s.VARIANTS)
        log[1]["state_hash"] = s.state_hash(opening)
        with pytest.raises(ValueError,match="receipt"):
            s.convert(log,opening,starts["fog"])
