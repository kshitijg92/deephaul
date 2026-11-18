"""Independent action expectations with reproducible, complete fixture openings."""
from dataclasses import asdict, replace
import json
from pathlib import Path

from deephaul.core.hashing import canon,state_hash,state_record
from deephaul.core import engine as E
from deephaul.testing.fixtures import _materialize, tiny_world

DATA=Path("deephaul/testing/fixtures")
Z=(0,)*6

def make_case(name, world, **rig):
    cfg=E.make_config(profile="tiny-stub",variant="full",call_cap=10,tick_budget=20)
    r=replace(E.initial_state(world,cfg).rig,**rig)
    return dict(name=name,config=asdict(cfg),world="stub",rig=asdict(r),terrain=None,ore=None,hazard=None,
                tick=0,sold_surface=[30,0,0,0,0,0],prefix=[])

def main(output=DATA, world=None):
    w = tiny_world("stub") if world is None else world
    vectors = []
    def add(case, actions):
        state = _materialize(case, w, backend=E)
        hashes = [state_hash(state)]
        replies = []
        for action in actions:
            state, reply = E.step(state, action)
            replies.append(reply)
            hashes.append(state_hash(state))
        vectors.append(dict(case=case, actions=actions, expected=replies, state_hashes=hashes))
    base = make_case("move-refuse", w)
    add(base, [dict(type="moves", seq="U"), dict(type="moves", seq="D")])
    depot = make_case("depot", w, y=4, cargo=(2,0,0,0,0,0))
    add(depot, [dict(type="moves", seq="D"), dict(type="scan")])
    price = w.rules.price[0]
    earned = price + price*98//100
    stranded = make_case("stranded-preview", w, y=2, fuel=0, cargo=(2,0,0,0,0,0))
    add(stranded, [dict(type="move_to", x=2, y=2)])
    lethal=make_case("lethal-before-depot",w,y=3,hull=1)
    for key in ("terrain","hazard"):
        a=getattr(w,key+"0").copy()
        a[4,2]=4 if key=="terrain" else 1
        lethal[key]=state_record(a)
    callbacks=[
        dict(case=depot,direction="D",ordered=["sell","learn_price","reveal_passive"],settle_args=[w.rules.price,depot["rig"]["cargo"],Z],
             expected=dict(outcome="arrived",credits=400+earned,cargo=Z,sold_surface=depot["sold_surface"])),
        dict(case=lethal,direction="D",before_damage=["learn_burn","sync_tiles"],damage_args=["gas",w.rules.gas_dmg],
             forbidden_after=["sell","learn_price","reveal_passive"],expected=dict(outcome="destroyed",hull=0,credits=400))]
    (output/"transition_vectors.json").write_text(json.dumps(dict(transitions=vectors,callbacks=callbacks),indent=2)+"\n")

if __name__=="__main__":
    main()
