"""Independent action expectations with reproducible, complete fixture openings."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from deephaul.core.hashing import canon,state_hash,state_record
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import materialize,tiny_world

DATA=Path("deephaul/testing/fixtures")
Z=(0,)*6

def make_case(name,**rig):
    cfg=E.make_config(profile="tiny-stub",variant="full",call_cap=10,tick_budget=20)
    r=replace(E.initial_state(tiny_world("stub"),cfg).rig,**rig)
    return dict(name=name,config=asdict(cfg),world="stub",rig=asdict(r),terrain=None,ore=None,hazard=None,
                tick=0,sold_surface=[30,0,0,0,0,0],prefix=[])

def receipt(action,start,end,events,*,fuel=0,ticks=0,credits=0,cargo=None,error=None,executed=0,interrupt=None,learned=None):
    return dict(kind="result",ok=error is None,error=error,action=action,events=events,executed=executed,
                interrupted=interrupt,learned=learned or {},revealed_tiles=0,d=dict(pos=[start,end],ticks=ticks,
                fuel=fuel,credits=credits,cargo=cargo or {},hull=0))

def main():
    vectors=[]
    def add(case,actions,expected):
        s=materialize(case,backend=E)
        hashes=[state_hash(s)]
        for a,r in zip(actions,expected,strict=True):
            s,observed=E.step(s,a)
            assert observed==r,(observed,r)
            hashes.append(state_hash(s))
        vectors.append(dict(case=case,actions=actions,expected=expected,state_hashes=hashes))
    base=make_case("move-refuse")
    add(base,[dict(type="moves",seq="U"),dict(type="moves",seq="D")],[
        receipt("moves",[2,0],[2,0],[],interrupt="blocked"),
        receipt("moves",[2,0],[2,1],[dict(e="move",pos=[2,1],fuel=1,ticks=1)],fuel=-1,ticks=1,executed=1)])
    depot=make_case("depot",y=4,cargo=(2,0,0,0,0,0))
    price=tiny_world("stub").rules.price[0]
    units=[price,price*98//100];earned=sum(units)
    add(depot,[dict(type="moves",seq="D"),dict(type="scan")],[
        receipt("moves",[2,4],[2,5],[dict(e="move",pos=[2,5],fuel=1,ticks=1),dict(e="arrive",pos=[2,5]),
            dict(e="sell",market="depot",credits=earned,lines=[dict(ore="h",units=2,credits=earned,unit_prices=units)]),
            dict(e="end",outcome="arrived")],credits=earned,cargo={"h":-2},fuel=-1,ticks=1,executed=1,learned={"price":{"h":price}}),
        receipt(None,[2,5],[2,5],[],error="episode_over")])
    stranded=make_case("stranded-preview",y=2,fuel=0,cargo=(2,0,0,0,0,0))
    add(stranded,[dict(type="move_to",x=2,y=2)],[dict(ok=True,kind="preview",plan_id="p-0001",target=[2,2],steps=0,
        seq="",est_ticks=dict(lo=0,hi=0),est_fuel=dict(lo=0,mid=0,hi=0),est_heat_dmg=dict(lo=0,hi=0),
        unknown_tiles=0,flagged_tiles=0,ore_on_path={},mass_after=30,warnings=[],end=dict(e="end",outcome="stranded"),cargo_lost={"h":2})])
    lethal=make_case("lethal-before-depot",y=3,hull=1)
    w=tiny_world("stub")
    for key in ("terrain","hazard"):
        a=getattr(w,key+"0").copy()
        a[4,2]=4 if key=="terrain" else 1
        lethal[key]=state_record(a)
    callbacks=[
        dict(case=depot,direction="D",ordered=["sell","learn_price","reveal_passive"],settle_args=[w.rules.price,depot["rig"]["cargo"],Z],
             expected=dict(outcome="arrived",credits=400+earned,cargo=Z,sold_surface=depot["sold_surface"])),
        dict(case=lethal,direction="D",before_damage=["learn_burn","sync_tiles"],damage_args=["gas",w.rules.gas_dmg],
             forbidden_after=["sell","learn_price","reveal_passive"],expected=dict(outcome="destroyed",hull=0,credits=400))]
    (DATA/"transition_vectors.json").write_text(json.dumps(dict(transitions=vectors,callbacks=callbacks),indent=2)+"\n")

if __name__=="__main__":
    main()
