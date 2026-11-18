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
