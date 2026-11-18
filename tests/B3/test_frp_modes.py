"""Reset projections, counterfactual rollouts, scan ablation and deployment."""
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from deephaul.core.wire import public_reply
from dev_panel import CADENCES, PolicySandbox, deploy, deploy_cadence, deploy_rungs, engine


def info(state):
    cfg = asdict(state.config)
    return {k:v for k,v in cfg.items() if k not in ("view_radius","obs_format")} | dict(
        height=state.terrain.shape[0],width=state.terrain.shape[1])


@pytest.fixture(scope="module")
def opening():
    return engine.reset(0,engine.make_config(variant="fog"))


def projection(frp,state,mode):
    r,w = frp.rules,state.world
    rules = asdict(w.rules)
    rules.update(price=dict(zip(r.ORE_GLYPHS,w.rules.price)),burn=dict(zip(r.TERRAIN_GLYPHS[2:8],w.rules.burn)))
    def sparse(grid,decode):
        return [[int(x),int(y),decode(grid[y,x])] for y,x in zip(*np.nonzero(grid))]
    terrain = ["".join(r.TERRAIN_GLYPHS[t] for t in row) for row in w.terrain0]
    data = dict(map=dict(terrain=terrain,ores=sparse(w.ore0,lambda t:r.ORE_GLYPHS[t-1]),
                         veins=sparse(w.vein_id0,int)),hazards=sparse(w.hazard0,lambda t:("gas","unstable")[t-1]))
    if mode=="singleton":
        data["rules"] = rules
    return data


@pytest.mark.parametrize("mode",["singleton","map"])
def test_truth_at_reset_and_in_outer_and_inner_worlds(frp,opening,mode):
    policy = frp.policy.make_policy()
    policy.reset(info(opening) | dict(oracle=projection(frp,opening,mode)))
    belief,world = policy.belief,opening.world
    public = engine.knowledge_view(opening)
    assert np.any(public.know.terrain_k==0)
    view = belief.project(public)
    belief.update(view,None,None,policy.rng,lambda:None)
    np.testing.assert_array_equal(belief.original.veins,world.vein_id0)
    np.testing.assert_array_equal(view.know.terrain_k,world.terrain0)
    np.testing.assert_array_equal(view.know.ore_k,world.ore0)
    limits = policy.cfg
    assert [limits[k] for k in ("particles","beam","outer","inner")]==limits["ladder"][1]
    outer = belief.draw(policy.rng,limits["outer"])
    assert len(outer)==limits["outer"]
    if mode=="singleton":
        assert len(belief.particles)==1 and belief.weights.tolist()==[1.]
        assert belief.particles[0].multipliers==(world.rules.gas_mult_pct,world.rules.cave_mult_pct)
    else:
        assert (view.know.price_lo,view.know.price_hi)==tuple(zip(*frp.rules.PRICE_RANGE))
        assert (view.know.burn_lo,view.know.burn_hi)==tuple(zip(*frp.rules.BURN_RANGE))
        assert len({p.multipliers for p in belief.particles})>1
    action = frp.rollout.Option("scan",{"type":"scan"},sense=True)
    model = frp.rollout.simulate_option(outer[0],frp.model.rig_state(view,"macro"),action)
    assert model.scanned
    inner = frp.belief.ConditionalPanel(belief).conditional(model,action,policy.rng.random(world.ore0.shape),7,{})
    assert len(inner)==limits["inner"]
    for panel in (outer,inner):
        for sample in panel:
            np.testing.assert_array_equal(sample.terrain,world.terrain0)
            np.testing.assert_array_equal(sample.ore,world.ore0)
            np.testing.assert_array_equal(sample.hazard,world.hazard0)
        rules = {(w.price,w.burn,w.gas_dmg,w.cave_dmg,w.heat_rate) for w in panel}
        if mode=="singleton":
            r = world.rules
            assert rules=={(r.price,r.burn,r.gas_dmg,r.cave_dmg,r.heat_rate)}
        else:
            assert len(rules)>1
            assert all(all(lo<=n<=hi for n,(lo,hi) in zip((*price,*burn,gas,cave,heat),
                       (*frp.rules.PRICE_RANGE,*frp.rules.BURN_RANGE,frp.rules.GAS_DMG_RANGE,
                        frp.rules.CAVE_DMG_RANGE,frp.rules.HEAT_RATE_RANGE))) for price,burn,gas,cave,heat in rules)

    # The actual observation takes precedence after a dig/blast; original truth survives.
    terrain = public.know.terrain_k.copy()
    y,x = np.argwhere(world.hazard0!=0)[0]
    terrain[y,x] = 1
    after = belief.project(replace(public,know=replace(public.know,terrain_k=terrain)))
    belief.update(after,None,None,policy.rng,lambda:None)
    current, = belief.draw(policy.rng,1)
    assert (current.terrain[y,x],current.hazard[y,x])==(1,0)
    assert belief.original.hazard[y,x]==world.hazard0[y,x]!=0
    policy.reset(info(opening))
    assert policy.belief is None and policy.plan.known_hazard is None


def test_only_two_closed_projections_and_default_profile(frp,opening):
    policy = frp.policy.make_policy()
    fields = ("rules","map","hazards","seed")
    for n in range(5):
        for keys in combinations(fields,n):
            if set(keys) not in ({"rules","map","hazards"},{"map","hazards"}):
                with pytest.raises(ValueError):
                    policy.reset(info(opening) | dict(oracle=dict.fromkeys(keys)))
    for bad in (None,[],{"map":None,"hazards":None}):
        update = {"profile":"tiny-stub"} if isinstance(bad,dict) else {}
        with pytest.raises(ValueError):
            policy.reset(info(opening) | dict(oracle=bad,**update))
    with pytest.raises(ValueError):
        policy.reset(info(opening) | dict(oracle={"map":{},"hazards":[]},seed_ref="dev:000"))


def test_cadence_counts_executed_ticks_even_after_public_truncation(frp,opening):
    clock = frp.policy.ScanCadence(24)
    v = engine.knowledge_view(opening)
    # Forty open steps and two extra lift/dig ticks, then two uncommanded fall ticks.
    receipt = dict(ok=True,executed=40,d=dict(ticks=44,pos=[[1,3],[1,5]]),events=[{"e":"more","count":4}])
    action = {"type":"moves","seq":"LR"*20+"D"}
    clock.observe(v,receipt,action)
    clock.observe(v,receipt,action)
    assert clock.ticks==42 and clock.due(v)
    for limited in (replace(v,rig=replace(v.rig,y=70)), replace(v,rig=replace(v.rig,fuel=4)),
                    replace(v,tick=v.tick_budget-6),replace(v,calls=v.call_cap-1)):
        assert not clock.due(limited)
    for call,(a,ok) in enumerate((({"type":"buy"},True),({"type":"scan"},False)),1):
        clock.observe(replace(v,calls=call),dict(ok=ok),a)
        assert clock.ticks==42
    clock.observe(replace(v,calls=3),dict(ok=True),{"type":"scan"})
    assert clock.ticks==18 and not clock.due(v)


def set_scan_config(frp,tmp_path,monkeypatch,scan):
    config = json.loads((frp.bundle.root/"submission/frp_config.json").read_bytes())
    if scan is None:
        del config["scan_policy"]
    else:
        config["scan_policy"] = scan
    (tmp_path/"frp_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(frp.policy,"__file__",str(tmp_path/"frp.py"))


@pytest.mark.parametrize("scan",[{"cadence":24},"never"])
def test_real_financing_boundaries(frp,opening,tmp_path,monkeypatch,scan):
    set_scan_config(frp,tmp_path,monkeypatch,scan)
    # Exercise the incumbent even on a failed update; reserve and scheduling are live.
    monkeypatch.setattr(frp.belief.Belief,"update",lambda *args:False)
    policy = frp.policy.make_policy()
    policy.reset(info(opening))
    state,obs,ticks,scans = opening,engine.observe(opening),0,0
    for _ in range(65):
        a = policy.act(obs)
        assert not policy.plan.departed
        safe = policy.plan.cadence_safe
        if scan!="never":
            assert policy.cadence.ticks==ticks
        if a["type"]=="scan":
            assert scan!="never" and ticks>=24 and safe
            scans+=1
            ticks%=24
        elif scan!="never" and ticks>=24 and safe and a["type"]=="moves":
            v = engine.knowledge_view(state)
            after = replace(v,tick=v.tick+6,calls=v.calls+1,rig=replace(v.rig,fuel=v.rig.fuel-4))
            assert (not policy.cadence.due(v) or frp.model.safe_prefix(after,a["seq"])!=a["seq"])
        state,result = engine.step(state,a)
        assert result["ok"]
        ticks+=sum(e["ticks"] for e in result["events"] if e["e"] in ("dig","move"))
        obs=engine.observe(state) | {"last_receipt":public_reply(result)}
    assert bool(scans)==(scan!="never")


def test_explicit_voi_matches_implicit_history(frp,opening,tmp_path,monkeypatch):
    traces=[]
    for mode in (None,"voi"):
        set_scan_config(frp,tmp_path,monkeypatch,mode)
        p=frp.policy.make_policy()
        p.reset(info(opening))
        state,obs=opening,engine.observe(opening)
        trace=[]
        for _ in range(20):
            a=p.act(obs)
            trace.append((a,p.rng.bit_generator.state))
            state,reply=engine.step(state,a)
            obs=engine.observe(state)|{"last_receipt":public_reply(reply)}
        traces.append(trace)
    assert traces[0]==traces[1]


def test_ablation_removes_only_scan_proposals(frp,opening):
    r = opening.world.rules
    world = frp.kernel.Scenario("default",opening.terrain,opening.ore,opening.hazard,r.price,r.burn,
                                r.gas_dmg,r.cave_dmg,r.heat_rate)
    view = engine.knowledge_view(opening)
    def options(scan):
        return frp.rollout.site_options(view,[world],{"scan_policy":scan},"macro")[0]
    ordinary = options("voi")
    assert {o.kind for o in ordinary}>={"scan","move_scan","burn_probe"}
    expected = [o for o in ordinary if o.kind not in ("scan","move_scan")]
    assert options("never")==options({"cadence":24})==expected
    k = replace(view.know,terrain_k=np.zeros_like(view.know.terrain_k))
    blocked = replace(view,know=k)
    assert frp.model.fallback(blocked)=={"type":"scan"}
    assert frp.model.fallback(blocked,allow_scan=False)["type"]!="scan"


@pytest.mark.parametrize("invalid",[24,{"cadence":24.0},{"cadence":25},{"cadence":True},{"cadence":24,"seed":1}])
def test_invalid_scan_config_refused(frp,opening,tmp_path,monkeypatch,invalid):
    set_scan_config(frp,tmp_path,monkeypatch,invalid)
    with pytest.raises(ValueError):
        frp.policy.make_policy().reset(info(opening))


def test_all_bundle_variants_and_short_rung_episodes(tmp_path):
    scored=deploy(tmp_path/"scored")
    directory=Path("submission/frp_config.json")
    config=json.loads((scored.root/directory).read_bytes())
    for d in (*CADENCES,"never"):
        built=deploy_cadence(tmp_path/str(d),d)
        frozen=json.loads((built.root/directory).read_bytes())
        assert frozen==config | dict(scan_policy=d if d=="never" else {"cadence":d})
    for i,bundle in enumerate(deploy_rungs(tmp_path/"rungs")):
        frozen=json.loads((bundle.root/directory).read_bytes())
        assert frozen==config | dict(zip(("particles","beam","outer","inner"),config["ladder"][i],strict=True))
        assert (bundle.bundle_sha==scored.bundle_sha)==(i==1)
        state=engine.reset(0,engine.make_config(variant="fog",call_cap=8))
        obs=engine.observe(state)
        with PolicySandbox(bundle.root) as sandbox:
            assert sandbox.request("reset",{"info":info(state)}).frame["error"] is None
            while state.outcome=="running":
                reply=sandbox.request("act",{"obs":obs})
                assert reply.frame["error"] is None
                state,result=engine.step(state,reply.frame["result"])
                assert result["ok"]
                obs=engine.observe(state)|{"last_receipt":public_reply(result)}
        assert state.outcome=="call_cap" and state.calls==8
