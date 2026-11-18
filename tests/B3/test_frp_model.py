from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from deephaul.core import engine
from deephaul.testing.fixtures import corpus


def compare(frp,s,a):
    view=engine.knowledge_view(s)
    world=s.world.rules
    scenario=frp.kernel.Scenario(view.profile,s.terrain,s.ore,s.hazard,world.price,world.burn,
                                 world.gas_dmg,world.cave_dmg,world.heat_rate)
    m=frp.model.Model(scenario,frp.model.rig_state(view,s.config.action_set))
    res=m.step(a)
    end,reply=engine.step(s,a)
    assert (m.rig,m.tick,m.calls,m.sold,m.outcome)==(end.rig,end.tick,end.calls,end.sold_surface,end.outcome)
    assert (res.executed,res.interrupted,res.error)==(reply["executed"],reply["interrupted"],reply["error"])
    for attr in ("terrain","ore","hazard"):
        np.testing.assert_array_equal(getattr(end,attr),getattr(m,attr))
    assert m.burn_hi==end.know.burn_hi


CASES=[r for r in corpus("regressions") if r["id"].startswith(("shield-4","heat-order","fuel-refusal","fall-budget"))]
CASES += [r for r in corpus("boundaries") if r["id"].startswith("consumables-")]



@pytest.mark.parametrize("case",CASES,ids=lambda c:c["id"])
def test_corpus(frp,case,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"integration"))
    from v1_checkpoints import checkpoint
    name,data=case["id"],case["input"]
    a=data.get("action",{"type":"moves","seq":"D"})
    if name.startswith("heat-order"):
        a={"type":"use","item":data["item"]}
    elif name.startswith("fall-budget"):
        a={"type":"moves","seq":"R"}
    compare(frp,checkpoint(name),a)


@pytest.mark.parametrize("frp",["tiny-long-macro"],indirect=True)
def test_long_macro(frp,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"integration"))
    from v1_checkpoints import checkpoint
    case, = corpus("long_macro")
    s = checkpoint(case["id"])
    compare(frp,s,case["input"]["action"])
    view=engine.knowledge_view(s)
    known=replace(view.know,terrain_k=np.ones_like(s.terrain),ore_k=np.zeros_like(s.ore))
    assert frp.model.safe_prefix(replace(view,know=known),"D"*65)=="D"*64


@pytest.mark.parametrize("bit",range(4))
@pytest.mark.parametrize("a",[{"type":"moves","seq":"UDDU"},{"type":"sell","items":{"n":3}},
    {"type":"jettison","items":{"n":1}},{"type":"buy","item":"repair","qty":3},
    {"type":"use","item":"charge","dir":"D"},{"type":"switch_bit","bit":"auger"},
    {"type":"buy","item":"tank"},{"type":"sell","items":{"n":12}}])
def test_bits_lift_transactions(frp,bit,a):
    cfg=engine.make_config(variant="full")
    s=engine.reset(0,cfg)
    rig=replace(s.rig,bit_active=bit,bits_owned=15,tiers=(0,2,4,0,0),hull=80,
                items=(1,1,1,1),cargo=(0,0,0,0,0,10),y=1 if a["type"]=="moves" else 0)
    initial=engine.initial_state(s.world,cfg,rig=rig,sold_surface=(0,0,0,0,0,29))
    compare(frp,initial,a)


def test_last_call_and_tick(frp,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"integration"))
    from v1_checkpoints import checkpoint
    s=checkpoint("last-arrival")
    v=engine.knowledge_view(s)
    assert frp.model.safe_prefix(v,"DDDU")=="DD"
    assert frp.model.safe_prefix(v,"DDDU","primitive")=="D"
    compare(frp,s,{"type":"moves","seq":"DD"})
    compare(frp,s,{"type":"moves","seq":"D"})
    compare(frp,s,{"type":"scan"})


def test_financing_circuit_requires_its_actual_surface_column(frp):
    s=engine.reset(0,engine.make_config(variant="full"))
    view=engine.knowledge_view(s)
    rules=s.world.rules
    world=frp.kernel.Scenario(view.profile,s.terrain,s.ore,s.hazard,rules.price,rules.burn,
                              rules.gas_dmg,rules.cave_dmg,rules.heat_rate)
    runner=frp.rollout.Corridor(world,frp.model.rig_state(view,"macro"))
    road=frp.rollout.Road("","R"*19,"D"*119,(12,0),(31,0))
    assert runner.play(road,"",{"max_trips":12})==0


def test_hazard_closes_batch_and_fall_rejoins(frp):
    s=engine.reset(0,engine.make_config(variant="full"))
    t,o,h=(a.copy() for a in (s.terrain,s.ore,s.hazard))
    t[5:9,14:21]=1
    o[5:9,14:21]=0
    h[5:9,14:21]=0
    t[5,16]=2
    h[5,16]=2
    s=engine.initial_state(s.world,s.config,rig=replace(s.rig,x=14,y=5),terrain=t,ore=o,hazard=h)
    w=s.world.rules
    scenario=frp.kernel.Scenario("default",t,o,h,w.price,w.burn,w.gas_dmg,w.cave_dmg,w.heat_rate)
    runner=frp.rollout.Corridor(scenario,frp.model.rig_state(engine.knowledge_view(s),"macro"))
    assert runner.traverse("RRRR")
    for seq in ("RRRR","UUU","RR"):
        s,_=engine.step(s,{"type":"moves","seq":seq})
    assert (runner.model.rig,runner.model.tick,runner.model.calls)==(s.rig,s.tick,s.calls)


def test_move_scan_reads_only_after_an_admitted_scan(frp):
    s=engine.reset(0,engine.make_config(variant="full"))
    view=engine.knowledge_view(s)
    t,o,h=(a.copy() for a in (s.terrain,s.ore,s.hazard))
    t[5,12:15]=(1,5,9)
    o[5,12:15]=h[5,12:15]=0
    rules=s.world.rules
    world=frp.kernel.Scenario(view.profile,t,o,h,rules.price,rules.burn,
                              rules.gas_dmg,rules.cave_dmg,rules.heat_rate)
    rig=replace(view.rig,x=12,y=5)
    rs=frp.model.rig_state(replace(view,rig=rig),"macro")
    blocked=frp.rollout.Option("move_scan",{"type":"moves","seq":"RR"})
    m=frp.rollout.simulate_option(world,rs,blocked)
    assert m.tick-rs.tick>=frp.rules.SCAN_TICKS and not m.scanned
    admitted=frp.rollout.Option("move_scan",{"type":"moves","seq":"R"})
    assert frp.rollout.simulate_option(world,rs,admitted).scanned


def test_fall_rejoin_consumes_route_margins(frp):
    # Two independent possible drops. Either rejoin fits. Two cannot fit.
    step=(0.,.5,0,8,0,0,2,2,1)
    assert frp.rollout.survival_dp(100,0,100,[step,step],(2,2,1))==.75
    assert frp.rollout.survival_dp(100,0,100,[step,step],(1,2,1))==.25
    assert frp.rollout.survival_dp(100,0,100,[step,step],(4,4,2))==1.


@pytest.mark.parametrize("degraded",["empty","guard"])
def test_fallback_finances_crossing_before_departure(frp,monkeypatch,degraded):
    rule=frp.rules
    cfg=engine.make_config(variant="fog")
    s=engine.reset(0,cfg)
    rig=replace(s.rig,credits=2400,bit_active=3,bits_owned=9)
    s=engine.initial_state(s.world,cfg,rig=rig,tick=2250)
    policy=frp.policy.make_policy()
    policy.reset(dict(mode=cfg.mode,variant=cfg.variant,profile=cfg.profile,width=32,height=120,
                      action_set=cfg.action_set,tick_budget=cfg.tick_budget,call_cap=cfg.call_cap,
                      rules_version=cfg.rules_version))
    def no_posterior(*args):
        if degraded=="guard":
            raise frp.policy.WorkLimit
        return False
    monkeypatch.setattr(frp.belief.Belief,"update",no_posterior)
    purchases=[]
    from deephaul.core.wire import public_reply
    obs=engine.observe(s)
    for _ in range(20):
        action=policy.act(obs)
        if action["type"]=="moves":
            break
        s,reply=engine.step(s,action)
        assert reply["ok"]
        purchases.append(action.get("item"))
        obs=engine.observe(s)|{"last_receipt":public_reply(reply)}
    assert action["type"]=="moves"
    assert purchases.count("shield")>=rule.mandatory_shield_tier(rule.profile(cfg.profile))
    assert s.rig.tiers[3]==max(level for _,_,level in rule.profile(cfg.profile).heat_bands)
    assert s.rig.fuel+s.rig.items[0]*rule.CELL_FU>s.rig.fuel
    assert "repair_kit" in purchases


@pytest.mark.parametrize("voi_scans",[True,False])
def test_unseen_keel_survey_covers_every_compatible_pair(frp,voi_scans):
    s=engine.reset(0,engine.make_config())
    v=engine.knowledge_view(s)
    p=frp.rules.profile(v.profile)
    band=p.keel_rows[-1]
    r=replace(v.rig,x=6,y=band[0]-1,tiers=(0,0,0,3,0),bit_active=3,bits_owned=9)
    t=np.zeros_like(v.know.terrain_k)
    t[r.y,r.x]=1
    t[list(band),r.x-2:r.x+3]=9
    k=replace(v.know,terrain_k=t,ore_k=np.zeros_like(t))
    plan=frp.rollout.ArrivalPlan(voi_scans=voi_scans)
    plan.departed=True
    assert plan.plan(replace(v,rig=r,know=k),"macro")=={"type":"scan"}
    _,_,masks=frp.sampler.gap_law(p.width)
    compatible=~masks[:,r.x-2:r.x+3].any(axis=1)
    disk=(np.arange(p.width)-r.x)**2+1<=frp.rules.SCAN_R[0]**2
    assert compatible.any() and masks[compatible][:,disk].any(axis=1).all()


def test_single_credit_service_does_not_request_a_full_tank(frp):
    s=engine.reset(0,engine.make_config())
    v=engine.knowledge_view(s)
    r=replace(v.rig,fuel=70,credits=1,bit_active=3,bits_owned=9)
    assert frp.rollout.ArrivalPlan().plan(replace(v,rig=r),"macro")==dict(type="buy",item="refuel",qty=5)
    r=replace(r,fuel=300,hull=1,credits=3)
    assert frp.rollout.ArrivalPlan().plan(replace(v,rig=r),"macro")==dict(type="buy",item="repair",qty=1)


def test_low_liquidity_prefers_a_bankable_known_load(frp):
    state=engine.reset(0,engine.make_config(variant="fog"))
    view=engine.knowledge_view(state)
    r=replace(view.rig,credits=40,bit_active=3,bits_owned=9,tiers=(0,0,0,1,0))
    t=np.zeros_like(view.know.terrain_k)
    t[0]=1
    t[0,12:20]=10
    t[1:4,16]=2
    o=np.zeros_like(view.know.ore_k)
    o[1:4,16]=4
    plan=frp.rollout.ArrivalPlan()
    plan.banked_trip=100
    plan.net_rate=0.
    action=plan.plan(replace(view,rig=r,tick=1300,know=replace(view.know,terrain_k=t,ore_k=o)), "macro")
    assert action["type"]=="moves" and action["seq"].startswith("D")
    assert not plan.slack and plan.admit is None


def test_funded_rig_can_depart_from_the_field(frp):
    state=engine.reset(0,engine.make_config(variant="full"))
    view=engine.knowledge_view(state)
    t=view.know.terrain_k.copy()
    t[:,16]=1
    o=np.zeros_like(view.know.ore_k)
    r=replace(view.rig,y=82,x=16,tiers=(0,0,0,3,0),credits=0,items=(1,1,0,0))
    plan=frp.rollout.ArrivalPlan()
    action=plan.plan(replace(view,rig=r,tick=2770,know=replace(view.know,terrain_k=t,ore_k=o)),"macro")
    assert plan.departed and plan.can_finish
    assert action["type"]=="moves" and action["seq"].startswith("D")


def test_damaged_departure_can_pay_for_a_safe_repair_detour(frp):
    state=engine.reset(0,engine.make_config(variant="full"))
    view=engine.knowledge_view(state)
    t=view.know.terrain_k.copy()
    t[:85,16]=1
    t[98:100,16]=4
    t[100:119,:]=7
    o=np.zeros_like(view.know.ore_k)
    r=replace(view.rig,x=16,y=84,hull=10,credits=450,bit_active=3,bits_owned=9,
              tiers=(0,0,0,3,0),items=(2,0,0,0))
    plan=frp.rollout.ArrivalPlan()
    plan.departed=True
    action=plan.plan(replace(view,rig=r,tick=1700,know=replace(view.know,terrain_k=t,ore_k=o)),"macro")
    assert plan.service_return and plan.kind=="return"
    assert action["type"]=="moves" and set(action["seq"])=={"U"}


def test_paid_excavation_can_replace_an_unaffordable_cell(frp):
    state=engine.reset(0,engine.make_config(variant="full"))
    v=engine.knowledge_view(state)
    p=frp.rules.profile(v.profile)
    t=np.full_like(v.know.terrain_k,4)
    t[0]=1
    t[0,12:20]=10
    t[-1]=11
    for band in p.keel_rows:
        t[list(band)]=9
        for x in (6,7,22,23):
            t[list(band),x]=4
    o=np.zeros_like(t)
    k=replace(v.know,terrain_k=t,ore_k=o,burn_lo=(2,4,6,6,6,10),burn_hi=(2,4,6,6,6,10))
    rig=replace(v.rig,credits=70,bit_active=3,bits_owned=9,tiers=(0,0,0,3,0))
    plan=frp.rollout.ArrivalPlan()
    action=plan.plan(replace(v,rig=rig,know=k,tick=1200),"macro")
    assert action["type"]=="moves" and plan.excavation and not plan.departed
    prefix=plan.excavation[(rig.x,rig.y)]
    assert len(prefix)>1 and prefix.startswith(action["seq"])


def test_selected_pickup_rejoins_before_another_detour(frp):
    state=engine.reset(0,engine.make_config(variant="full"))
    v=engine.knowledge_view(state)
    t=np.ones_like(v.know.terrain_k)
    o=np.zeros_like(t)
    v=replace(v,rig=replace(v.rig,x=6,y=50,tiers=(0,0,0,3,0)),know=replace(v.know,terrain_k=t,ore_k=o))
    p=frp.rollout.ArrivalPlan()
    p.departed=True
    p.finish="D"*69
    p.begin_collect(v,frp.rollout.Option("collect",{"type":"moves","seq":"R"},"RR"))
    def act(x,executed):
        return p.plan(replace(v,rig=replace(v.rig,x=x)),"macro",dict(executed=executed,events=[]))
    assert act(7,1)=={"type":"moves","seq":"R"}
    assert act(8,1)=={"type":"moves","seq":"LL"}
    assert act(6,2)["seq"].startswith("D")
    assert p.detour is None and not p.options
