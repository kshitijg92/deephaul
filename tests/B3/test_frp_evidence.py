from dataclasses import replace
from itertools import product
import json

import numpy as np
import pytest

from deephaul.core import engine
from deephaul.core.wire import public_reply
from deephaul.testing.fixtures import corpus


def test_negative_only_and_mixed_tier_bayes(frp):
    rule = frp.rules
    pos,neg = np.zeros((5,2,3),int),np.zeros((5,2,3),int)
    pos[1,0,1],neg[0,0,1],neg[4,0,1],neg[2,0,0] = 2,1,2,3
    obs = np.array([[-1,-1,0],[1,2,3]])
    g,c = .12,.08
    h,clear = frp.belief.scan_logs(pos,neg)
    ll,p = frp.belief.hazard_evidence(g*np.ones(obs.shape),c*np.ones(obs.shape),h,clear,obs)
    for idx in np.ndindex(obs.shape):
        masses = np.array([1-g-c,g,c])
        for tier,(fn,fp) in enumerate(zip(rule.FN_PERMILLE,rule.FP_PERMILLE)):
            hit = np.array([fp/1000,1-fn/1000,1-fn/1000])
            masses *= hit**pos[(tier,*idx)] * (1-hit)**neg[(tier,*idx)]
        if obs[idx]!=-1:
            allowed = ([False,True,True] if obs[idx]==3 else np.arange(3)==obs[idx])
            masses *= allowed
        assert np.exp(ll[idx])==pytest.approx(masses.sum())
        assert p[idx]==pytest.approx(masses[1:].sum()/masses.sum())


def test_tiny_multiplier_posterior_exact(frp):
    r = frp.rules
    terrain = np.full((7,5),4)
    ore,ring = np.zeros_like(terrain),np.zeros_like(terrain)
    ring[4] = [0,1,2,2,0]
    ore[4,3] = 1
    terrain[4,4] = 1
    obs = np.full_like(terrain,-1)
    obs[4,:3] = [0,2,-1]
    hs = np.zeros_like(terrain,float)
    cs = np.zeros_like(hs)
    hs[4,2],cs[4,2] = np.log(.55),np.log(.02)
    likelihood,expected = [],[]
    for g,c in product(range(40,201,10),repeat=2):
        pg,pc = frp.belief.probabilities(terrain,ore,ring,(g,c))
        rr = r.ring_permille(g,c)  # RING_BASE is 500 since 24518ae; was hard-coded as 400
        raw = (1-r.gas_ppm(4,g,7)/1e6-r.cave_ppm(4,c,7)/1e6)*(rr//2/1000*.4)
        expected.append(raw*(rr/1000*.55+(1-rr/1000)*.02))
        assert pg[4,3]==pg[4,4]==0
        ll,_ = frp.belief.hazard_evidence(pg,pc,hs,cs,obs)
        likelihood.append(ll.sum())
    np.testing.assert_allclose(frp.belief.normalise(likelihood),expected/np.sum(expected))


def test_original_ore_consumption_and_truncated_path(frp):
    s = engine.reset(0,engine.make_config(variant="full"))
    e = frp.belief.Evidence(s.terrain.shape)
    base = engine.knowledge_view(s)
    terrain = base.know.terrain_k.copy()
    ore = np.zeros_like(terrain)
    terrain[5,:10]=4
    ore[5,3]=2
    old = replace(base,rig=replace(base.rig,x=1,y=5),know=replace(base.know,terrain_k=terrain,ore_k=ore))
    e.observe(old,None,None)
    newterrain = terrain.copy()
    newterrain[5,2:6]=1
    now = replace(old,rig=replace(old.rig,x=5),calls=1,
                  know=replace(old.know,terrain_k=newterrain,ore_k=np.zeros_like(terrain)))
    receipt = {"ok":True,"kind":"result","executed":4,"interrupted":"hazard_damage",
               "events":[{"e":"dig","terrain":"#","pos":[2,5]},{"e":"more","n":5}]}
    e.observe(now,receipt,{"type":"moves","seq":"RRRRRR"})
    assert list(e.exposure[5,1:7])==[-1,0,-1,0,3,-1]
    assert e.ore[5,3]==2 and e.changed[5,3]
    assert np.all(e.original[5,2:6]==4)
    assert not e.observe(now,receipt,{"type":"moves","seq":"RRRRRR"})


def test_scan_tier_differencing_and_interventions(frp):
    s=engine.reset(0,engine.make_config())
    view=engine.knowledge_view(s)
    e=frp.belief.Evidence(s.terrain.shape)
    e.observe(view,None,None)
    for tier in (0,0,2):
        v=replace(view,rig=replace(view.rig,tiers=(0,0,0,0,tier)))
        e.view=v
        total,pos=v.know.hz_tot.copy(),v.know.hz_pos.copy()
        total[4,16]+=1
        if tier==2:
            pos[4,16]+=1
        view=replace(v,calls=v.calls+1,know=replace(v.know,hz_tot=total,hz_pos=pos))
        e.observe(view,dict(ok=True,kind="result",events=[]),{"type":"scan"})
    assert list(e.negative[:,4,16])==[2,0,0,0,0]
    assert list(e.positive[:,4,16])==[0,0,1,0,0]
    e.changed[4,16]=True
    e.observe(replace(view,calls=4,know=replace(view.know,hz_pos=view.know.hz_pos*0,
                                                hz_tot=view.know.hz_tot*0)),None,None)
    assert e.negative[0,4,16]==2 and e.positive[2,4,16]==1


def test_assays_exhaustively(frp):
    for lo,hi in (*frp.rules.PRICE_RANGE,*frp.rules.BURN_RANGE,frp.rules.HEAT_RATE_RANGE):
        for value in range(lo,hi+1):
            last = (lo,hi)
            for buckets in frp.rules.ASSAY_BUCKETS:
                n=min(buckets,hi-lo+1)
                group = [a for a in range(lo,hi+1) if (a-lo)*n//(hi-lo+1)==(value-lo)*n//(hi-lo+1)]
                a,b=frp.rules.assay_interval(value,lo,hi,buckets)
                assert (a,b)==(group[0],group[-1])
                last=max(last[0],a),min(last[1],b)
                assert last[0]<=value<=last[1]
            assert last==(value,value)


def test_spine_public_ties(frp):
    for case in corpus("regressions"):
        if case["id"].startswith("spine-tie"):
            data=case["input"]
            grid=np.array([[frp.rules.TERRAIN_GLYPHS.index(c) for c in row] for row in data["terrain"]])
            trace=frp.sampler.spine(grid,tuple(data["start"]))
            assert [[x,y] for y,x in trace]==case["expected"]["expected"]


def test_gap_prior_conditioned_on_gap_and_keel(frp):
    rows=np.zeros((2,32),int)
    rows[0,5]=4
    rows[1,7]=9
    rng=np.random.default_rng(137)
    for _ in range(200):
        pair,mask=frp.sampler.gap_draw(rows,rng)
        assert mask[5] and not mask[7] and mask.sum()==4 and abs(pair[0]-pair[1])>=8


def test_manifest_and_protocol(frp):
    cfg=frp.rules.profile("default")
    info=dict(mode="haul",variant="full",profile="default",width=cfg.width,height=cfg.height,
              action_set="macro",tick_budget=3000,call_cap=400,rules_version="dh-0.2.1")
    p=frp.policy.make_policy()
    p.reset(info)
    for key in ("oracle","seed","seed_ref","baseline_rng_state"):
        with pytest.raises(ValueError):
            p.reset(info|{key:{}})
    assert not hasattr(p,"answer_probe")
    manifest=json.loads((frp.bundle.root/"submission/frp_public_prior.json").read_bytes())
    assert manifest["rules_manifest"]==frp.rules.RULES_MANIFEST
    assert manifest["kernel"]["source_sha256"]==frp.bundle.kernel_source_sha


def test_no_strategy_fusion(frp):
    scores=np.asarray([[100,0],[0,100]])
    blind=frp.rollout.choose_continuation(scores)
    assert scores[blind].mean()==50
    informed=[scores[frp.rollout.choose_continuation(scores[:,i:i+1]),i]-10 for i in range(2)]
    assert np.mean(informed)==90


def test_kit_heat_and_rare_fatal_risk(frp):
    dp=frp.rollout.survival_dp
    assert dp(3,1,100,[(.001,.01,50,60,0,5)])==0.
    assert dp(10,0,100,[(.001,.01,50,60,0,0)])==pytest.approx(.989)
    assert dp(10,1,100,[(.001,.01,50,60,0,5)])==pytest.approx(1.)


def test_particle_draws_respect_every_exact_public_rule_value(frp):
    from types import SimpleNamespace
    r=frp.rules
    s=engine.reset(0,engine.make_config())
    v=engine.knowledge_view(s)
    shape=(6,5)
    terrain=np.full(shape,4,np.uint8)
    zero=np.zeros(shape,np.uint8)
    b=frp.belief.Belief(v,{"particles":1})
    b.data=frp.belief.Evidence(shape)
    b.data.lh=b.data.lc=np.zeros(shape)
    geom=SimpleNamespace(terrain=terrain,ore=zero,ring=zero)
    b.particles=[frp.belief.Particle(geom,(100,100))]
    b.weights=np.ones(1)
    gen=np.random.default_rng(5)
    all_bounds=(*r.PRICE_RANGE,*r.BURN_RANGE,r.GAS_DMG_RANGE,r.CAVE_DMG_RANGE,r.HEAT_RATE_RANGE)
    for offset in range(max(hi-lo+1 for lo,hi in all_bounds)):
        selected=tuple(lo+offset%(hi-lo+1) for lo,hi in all_bounds)
        price,burn=selected[:6],selected[6:12]
        know=replace(v.know,terrain_k=terrain,ore_k=zero,price_lo=price,price_hi=price,
                     burn_lo=burn,burn_hi=burn,dmg_seen=selected[12:14],heat_rate_seen=selected[-1])
        b.data.view=replace(v,know=know)
        out,=b.draw(gen,1)
        assert (*out.price,*out.burn,out.gas_dmg,out.cave_dmg,out.heat_rate)==selected


def test_same_observation_history_and_variant_are_reproducible(frp):
    from deephaul.testing.fixtures import tiny_world
    for variant in ("fog","full"):
        profile="tiny-stub"
        p=frp.rules.profile(profile)
        cfg=engine.make_config(profile=profile,variant=variant)
        first=engine.initial_state(tiny_world("stub"),cfg)
        info=dict(mode="haul",variant=variant,profile=profile,width=p.width,height=p.height,
                  action_set="macro",tick_budget=cfg.tick_budget,call_cap=cfg.call_cap,rules_version=cfg.rules_version)
        trace=[]
        for _ in range(2):
            policy=frp.policy.make_policy()
            policy.reset(info)
            obs=engine.observe(first)
            acts=[]
            current=first
            for _ in range(3):
                a=policy.act(obs)
                acts.append(a)
                current,reply=engine.step(current,a)
                if current.outcome!="running":
                    break
                obs=engine.observe(current)|{"last_receipt":public_reply(reply)}
            trace.append(acts)
        assert trace[0]==trace[1]


def test_selection_uses_integer_variant_sums_at_one_percent():
    from dev_panel import select_rung
    assert select_rung([dict(fog=0,full=100),dict(fog=1,full=101),dict(fog=1,full=102)])==1
    assert select_rung([dict(fog=0,full=100),dict(fog=0,full=101),dict(fog=2,full=99)])==0
    assert select_rung([dict(fog=0,full=100),dict(fog=0,full=102),dict(fog=1,full=102)])==2


def test_single_ancestor_inner_panel_refreshes_unseen_map(frp):
    from deephaul.testing.fixtures import tiny_world
    s=engine.initial_state(tiny_world("stub"),engine.make_config(profile="tiny-stub",variant="fog"))
    view=engine.knowledge_view(s)
    b=frp.belief.Belief(view,dict(particles=1,terrain_beta=.5,inner=8,geometry_attempts=2))
    rng=np.random.default_rng(2923)
    assert b.update(view,None,None,rng,lambda:None)
    scenario,=b.draw(rng,1)
    opt=frp.rollout.Option("return",{"type":"moves","seq":"L"})
    m=frp.rollout.simulate_option(scenario,frp.model.rig_state(view,"macro"),opt)
    panel=frp.belief.ConditionalPanel(b)
    noise=np.zeros(scenario.terrain.shape)
    worlds=panel.conditional(m,opt,noise,200,{})
    same=panel.conditional(m,opt,1-noise,200,{})
    assert len({w.terrain.tobytes() for w in worlds})>1
    for a,c in zip(worlds,same,strict=True):
        np.testing.assert_array_equal(a.terrain,c.terrain)
        np.testing.assert_array_equal(a.terrain[:3],scenario.terrain[:3])
