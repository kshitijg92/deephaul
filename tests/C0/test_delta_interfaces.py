from dataclasses import asdict, replace
from decimal import Decimal, localcontext
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from deephaul.core import constants as C
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.parse import parse_envelope
from deephaul.core.state import EngineBackend, KnowledgeOps
from deephaul.core.types import Config, SchemaError
from deephaul.core.wire import knowledge_view_equal
from deephaul.schemas.validate import _load,validate,validate_action
from deephaul.testing import stub_engine as E, stub_knowledge as K, stub_market, stub_probes as P, stub_trip_kernel as T
from deephaul.testing.fixtures import materialize, recorded_observations, recorded_views, tiny_world, tiny_world_cases
from deephaul.testing.stub_rpc import RpcError, make_client
from deephaul.testing.stub_seeds import make_store
from deephaul.tools.build_dh_api import build

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"deephaul/testing/fixtures"
def load(name):
    return json.loads((DATA/(name+".json")).read_bytes())


def test_exact_retry_identity_and_bad_action():
    vector=load("recovery_vectors")["overflow"]
    a,b,c=(strict_loads(vector[k]) for k in ("request","retry","conflict"))
    validate("rpc_play_act_request",dict(method="play.act",id=1,jsonrpc="2.0",params=a))
    assert request_canon(a)==request_canon(b)!=request_canon(c)
    assert sha256(request_canon(["play.act",a])).hexdigest()==vector["sha"]
    raw=request_canon(dict(action=a["action"])).decode()
    assert raw==vector["raw"] and not parse_envelope(raw,Config())["valid"]
    ex=[dict(method="play.act",params=a,result=vector["result"])]*2+[dict(method="play.act",params=c,error=vector["error"])]
    client=make_client(ex)
    result=client("play.act",a)
    assert client("play.act",b)==result and result["reply"]["error"]=="bad_action"
    assert result["observation"]["status"]["calls_used"]==1
    with pytest.raises(RpcError) as err:
        client("play.act",c)
    assert err.value.code==-32602
    with pytest.raises(AssertionError):
        client("play.act",c)
    with pytest.raises(AssertionError):
        make_client(ex)("play.act",c)
    with localcontext() as ctx:
        ctx.prec=2
        assert request_canon(strict_loads('[-0.00,12.3456789012300,1.2e-9]'))==b'[0,12.34567890123,0.0000000012]'
    digits = b"1" + b"2"*4999
    assert isinstance(strict_loads(digits), int) and request_canon(strict_loads(digits))==digits
    for malformed in (b'\xff',b'{"a":1,"\\u0061":0}',b'"\\ud900"',b'1 2',b'NaN',b'Infinity'):
        with pytest.raises(ValueError):
            strict_loads(malformed)


def test_schema_lookup_flags_and_boundaries():
    for alias,stem in zip(("deephaul.obs/0.2","deephaul.log/0.2","deephaul.run/0.2","deephaul.manifest/0.2",
                           "deephaul.probe/0.2","dh-rpc/0.2"),
                          ("observation","log","run_manifest","seed_manifest","probe_payload","rpc_request"),strict=True):
        assert _load(alias)==_load(stem)==_load(stem+".schema.json")==_load("deephaul."+stem+"/0.2")
    method=dict(jsonrpc="2.0",id=1,method="play.act",params=dict(episode_id="e-00000001",i=1,action=[None]))
    validate("rpc_play_act_request",method)
    for name in ("rpc_play_act_request","dh-rpc/0.2"):
        with pytest.raises(SchemaError) as err:
            validate(name,dict(method,params=dict(method["params"],**{"extra~/":2})))
        assert err.value.path=="/params/extra~0~1"
    for t in ("return_to_base","move_to"):
        a=dict(type=t,**(dict(x=2,y=0) if t=="move_to" else {}))
        b=dict(a,objective="fuel",avoid_flagged=True,confirm=False)
        cfg=E.make_config(profile="tiny-stub")
        s=E.initial_state(tiny_world("stub"),cfg)
        assert E.step(s,a)[1]==E.step(s,b)[1] and request_canon(a)!=request_canon(b)
        for k,v in (("objective",False),("avoid_flagged",1),("confirm",0)):
            assert validate_action(dict(a,**{k:v}),cfg)
    for n in (1,9999,10000,65535):
        validate("preview",dict(load("preview_example"),plan_id=f"p-{n:04d}"))


def test_cases_variants_and_injected_consumers(tmp_path):
    suite=load("tiny_cases")
    validate("tiny_cases",suite)
    validate("tiny_worlds",load("tiny_worlds"))
    hashes=load("reference_vectors")["stub_openings"]
    for case in suite["cases"]+suite["spares"]:
        fog,full=(materialize(case,backend=E,variant=v) for v in ("fog","full"))
        for s in (fog,full):
            assert state_hash(s)==hashes[case["name"]][s.config.variant]
            assert s.calls==len(case["prefix"]) and E.observe(s)["last_receipt"] is None
        for k in ("world","terrain","ore","hazard","rig","tick","calls","sold_surface"):
            assert state_record(getattr(fog,k))==state_record(getattr(full,k))
    case=suite["cases"][0];primary=materialize(case,backend=E)
    companion=materialize(case,backend=E,variant="full")
    ref="fixture:straight"
    store=make_store(physical={"dev:000":0},fixtures={(ref,s.config):s for s in (primary,companion)})
    assert store.fixture(ref) is primary and store.commitment(ref,config=companion.config)==state_hash(companion)
    with pytest.raises(ValueError):
        store.fixture(ref,config=replace(primary.config,call_cap=2))
    with pytest.raises(ValueError,match="opening tick"):
        make_store(physical={},fixtures={(ref,companion.config):replace(companion,tick=2),(ref,primary.config):primary})
    reordered=make_store(physical={},fixtures={(ref,companion.config):companion,(ref,primary.config):primary})
    assert reordered.fixture(ref) is primary
    assert store.fixture("dev:000") is None and store.resolve("dev:000")==0
    with pytest.raises(KeyError):
        store.resolve(ref)
    from author_proofs import opening, proof
    s=opening(4,1,10)
    opened=replace(s,calls=s.calls+1,invalid_streak=0)
    moved,_,stop=E.primitive_step(opened,"U")
    assert stop is None and moved.calls==1 and moved.outcome=="running"
    refused,_,stop=E.primitive_step(moved,"D")
    assert refused is moved and stop=="insufficient_fuel"
    closed,reply=E.step(s,{"type":"moves","seq":"UD"})
    assert reply["executed"]==1 and closed.calls==1 and closed.outcome=="stranded"

    # The same startup contract can be passed straight to the wave-1 implementation.
    registry=load("reference_vectors")
    head=registry["files"][registry["prestudy"]["path"]]
    job=next(r for r in head["rows"] if r["job_id"]=="P_A-straight-fog")
    def make_dispatch(*,backend,seeds,run_dir,role,registry):
        def dispatch(request):
            params=request["params"]
            registered=next(r for r in registry["rows"] if r["job_id"]==params["job_id"])
            assert registered["config"]==params["config"] and registered["agent"]==params["agent"]
            start=seeds.fixture(params["seed_ref"],config=Config(**params["config"]))
            return dict(jsonrpc="2.0",id=request["id"],result=dict(episode_id="e-00000001",observation=backend.observe(start)))
        return dispatch
    if importlib.util.find_spec("deephaul.server.rpc"):
        from deephaul.server.rpc import make_dispatch
    dispatch=make_dispatch(backend=E,seeds=store,run_dir=tmp_path,role="harness",registry=head)
    response=dispatch(dict(jsonrpc="2.0",id=1,method="episode.start",params=dict(run_id=head["run_id"],
        job_id=job["job_id"],config=job["config"],agent=job["agent"],seed_ref=ref)))
    validate("rpc_episode_start_result",response)
    assert response["result"]["observation"]==E.observe(primary)
    def solve_with_backend(initial, *, backend, label_cap, cpu_cap_s):
        # The miniature proof enumerator is the wave-0 consumer of the X1 injection contract.
        assert label_cap >= 20 and cpu_cap_s > 0
        return proof("one-call",initial,backend=backend)[1]
    if importlib.util.find_spec("deephaul.tools.exact_tiny"):
        from deephaul.tools.exact_tiny import solve_with_backend
    report=solve_with_backend(s,backend=E,label_cap=500,cpu_cap_s=10)
    validate("exact_report",report)
    assert report["status"]=="OPTIMAL"


def test_callback_arguments_and_transition_literals():
    for protocol,module in ((KnowledgeOps,K),(EngineBackend,E)):
        for name,fn in vars(protocol).items():
            if name.startswith("_"):
                continue
            expect=inspect.signature(fn)
            assert inspect.signature(getattr(module,name))==expect.replace(parameters=list(expect.parameters.values())[1:])
    from deephaul.core import engine
    vectors=load("transition_vectors")
    for v in vectors["transitions"]:
        s=materialize(v["case"],backend=engine)
        assert state_hash(s)==v["state_hashes"][0]
        for i,(a,expected) in enumerate(zip(v["actions"],v["expected"],strict=True),1):
            before=state_hash(s)
            next_state,reply=engine.step(s,a)
            assert state_hash(s)==before and reply==expected and state_hash(next_state)==v["state_hashes"][i]
            validate("reply_full",reply)
            s=next_state
    deposit,lethal=vectors["callbacks"]
    s=materialize(deposit["case"],backend=E)
    credits,_,lines=stub_market.sell(*(tuple(v) for v in deposit["settle_args"]))
    assert credits==deposit["expected"]["credits"]-s.rig.credits and lines[0]["unit_prices"][0]==s.world.rules.price[0]
    assert tuple(deposit["settle_args"][2])!=s.sold_surface
    s=materialize(lethal["case"],backend=E)
    k=K.initial_knowledge(s.terrain,s.ore,s.rig,replace(s.config,variant="fog"))
    revealed,n=K.reveal_passive(k,s.terrain,s.ore,0,0,2)
    assert n and not revealed.terrain_k.flags.writeable
    scanned,info=K.apply_scan(k,s.terrain,s.ore,s.hazard,2,3,0,1,22,s.world.rules.price,s.world.rules.burn)
    assert info["positive"]==1 and info["tiles_read"]==1
    synced=K.sync_tiles(scanned,s.terrain,s.ore,[(2,4)],True)
    assert scanned.hz_tot[4,2]==1 and synced.hz_tot[4,2]==0
    k=K.learn_burn(k,8,2);k=K.learn_price(k,2,17);k=K.learn_damage(k,"gas",27);k=K.learn_heat_rate(k,9)
    assert (k.burn_lo[0],k.burn_hi[0],k.price_hi[1],k.dmg_seen,k.heat_rate_seen)==(2,2,17,(27,-1),9)
    # A consumer can run these vectors directly against the injected kernel at handoff.
    if importlib.util.find_spec("deephaul.core.physics"):
        from deephaul.core.physics import make_primitive
        from unittest.mock import Mock
        for vector in (deposit,lethal):
            calls=Mock()
            knowledge=Mock(wraps=K);sell=Mock(wraps=stub_market.sell)
            calls.attach_mock(knowledge,"knowledge");calls.attach_mock(sell,"sell")
            s=materialize(vector["case"],backend=E)
            after,_,_=make_primitive(knowledge,sell)(s,vector["direction"])
            seen=[c[0].split(".")[-1] for c in calls.mock_calls]
            assert after.outcome==vector["expected"]["outcome"]
            if vector is deposit:
                sell.assert_called_once_with(*(tuple(a) for a in deposit["settle_args"]))
                assert sorted(vector["ordered"],key=seen.index)==vector["ordered"]
            else:
                assert all(seen.index(n)<seen.index("learn_damage") for n in vector["before_damage"])
                assert not set(seen)&set(vector["forbidden_after"])


def test_public_package_in_isolation_and_active_builds(tmp_path):
    package=DATA/"stub_api/dh_api"
    dest=tmp_path/"dh_api"
    shutil.copytree(package,dest,ignore=shutil.ignore_patterns("__pycache__"))
    observations=recorded_observations()
    rows=load("public_paths")
    frames=tmp_path/"public.json"
    pairs=[[observations[r["index"]],r] for r in rows]
    for v in load("band_paths"):
        validate("observation",v["observation"])
        assert state_record(E.decode_obs(v["observation"]))==v["view"]
        pairs.append([v["observation"],dict(target=v["target"],objective="fuel",avoid_flagged=True,expected=v["expected"])])
    # Each fixture launcher carries default geometry plus its one active profile.
    for profile in ("tiny-stub", "tiny-route-merge"):
        package = dest if profile == "tiny-stub" else build(tmp_path / profile, active_profile=profile)
        frames.write_bytes(canon([p for p in pairs if p[0]["profile"] in ("default", profile)]))
        subprocess.run([sys.executable,"-I","-B","-c",'''
import sys,json
sys.path.insert(0,sys.argv[1])
from dh_api.policy import Policy,EpisodeInfo,Action,Obs
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
from dh_api.public_rules import profile
for obs,row in json.load(open(sys.argv[2])):
    kv=decode_obs(obs)
    assert plan_path(kv,tuple(row["target"]),row["objective"],row["avoid_flagged"])==row["expected"]
assert plan_path(kv,(-1,-1)) is None
for fn in (lambda:decode_obs({}),lambda:profile("default-a4")):
    try: fn()
    except ValueError: pass
    else: raise AssertionError("unknown fixture accepted")
assert not any(n.startswith("deephaul") for n in sys.modules)
''',str(package.parent),str(frames)],cwd=tmp_path,check=True)
    for profile in (None,"default-a4"):
        installed=build(tmp_path/str(profile),active_profile=profile)
        subprocess.run([sys.executable,"-I","-B","-c",'''
import json,sys
sys.path.insert(0,sys.argv[1])
from dh_api import public_rules as r, constants as c
assert not hasattr(c,"PROFILES") and not hasattr(r,"stream")
assert set(r.__all__)=={k for k in vars(r) if not k.startswith("_")}
assert set(r.RULES_MANIFEST)>=set(r.__all__)-{"RULES_SHA256","RULES_MANIFEST"}
assert r.profile("default").band_terrains==((2,3),(2,3,4),(3,4,5),(6,),(5,7))
try: p=r.profile("default-a4")
except ValueError: assert sys.argv[2]=="None"
else: assert sys.argv[2]==p.name and tuple(map(len,p.tier_price))==(2,1,1,3,1)
assert "deephaul" not in sys.modules
''',str(installed.parent),str(profile)],check=True)
    for obs,kv in zip(observations,recorded_views(),strict=True):
        assert knowledge_view_equal(E.decode_obs(obs),kv)
    invalid=((),((3,2),)*5,((2,2),)*5,((1,),)*5,((True,),)*5)
    for terrains in invalid:
        with pytest.raises(ValueError):
            replace(C.DEFAULT,band_terrains=terrains)


def test_trip_alternatives_and_budget():
    s=E.initial_state(tiny_world("stub"),E.make_config(profile="tiny-stub"))
    r=s.world.rules
    scn=T.Scenario(s.config.profile,s.terrain,s.ore,s.hazard,r.price,r.burn,r.gas_dmg,r.cave_dmg,r.heat_rate)
    rs=T.RigState(s.rig,0,0,20,10,"macro",s.sold_surface,s.know.burn_hi)
    kw=dict(objective="haul",beam=2,max_trips=2,max_plans=2,work_units=12,seed=1)
    plans=T.complete(scn,rs,**kw)
    assert [[t.ends for t in p.trips] for p in plans]==[["arrival"],["base","arrival"]]
    for p in plans:
        state=s
        for trip in p.trips:
            for action in trip.actions:
                state,reply=E.step(state,action)
                assert reply["ok"]
        assert (state.tick,state.calls,E.haul(state))==(p.arrival_tick,p.calls,p.haul)
    assert len(T.complete(scn,rs,**dict(kw,work_units=11)))==1
