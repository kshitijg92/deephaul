"""Build the fixture launcher and freeze route pairs for the public frames."""
from dataclasses import replace
import json
from pathlib import Path

from deephaul.core import engine as E

import numpy as np
from deephaul.core.hashing import canon, state_record
from deephaul.tools.build_dh_api import build

DATA = Path("deephaul/testing/fixtures")


def estimate(target, seq, fuel, ticks, mass):
    return dict(target=list(target), seq=seq, steps=len(seq), est_ticks=dict(lo=ticks, hi=ticks),
                est_fuel=dict(lo=fuel, mid=fuel, hi=fuel), est_heat_dmg=dict(lo=0, hi=0),
                unknown_tiles=0, flagged_tiles=0, ore_on_path={}, mass_after=mass, warnings=[])


def main(output=DATA):
    build(output / "stub_api", active_profile="tiny-stub")
    observations = json.loads((output / "recorded_observations.json").read_bytes())
    examples = []
    for i in (0, 2, 6):
        kv = E.decode_obs(observations[i])
        x, y = kv.rig.x, kv.rig.y
        targets = [(x,y), (x,y+1)]
        if i == 2:
            targets.append((4,1))
        if i == 6:
            targets.append((26,53))
        for target in targets:
            for objective in ("fuel","ticks"):
                for avoid in (False,True):
                    expected = E.plan_path(kv, target, objective, avoid)
                    examples.append(dict(index=i, target=target, objective=objective,
                                         avoid_flagged=avoid, expected=expected))
    bands = []
    base = E.knowledge_view(E.reset(0,E.make_config()))
    # Stock at zero mass. Make only the start and its adjacent target passable.
    for name, y, direction, ticks, fuel, unknown in (
        ("surface",0,"U",(1,1),(1,1),0), ("crust",8,"D",(2,3),(1,4),1),
        ("shelf",20,"D",(2,4),(1,6),1), ("keel",30,"D",(4,4),(3,6),1),
        ("lode",49,"D",(3,6),(2,9),1), ("vent",75,"D",(5,5),(4,14),1),
        ("core",83,"D",(5,6),(4,14),1), ("depot",119,"D",(1,1),(1,1),0)):
        src_y = y+1 if direction=="U" else y-1
        known = base.know.terrain_k.copy()
        known.fill(9)
        known[src_y,16],known[y,16] = 1,0
        kv = replace(base,rig=replace(base.rig,y=src_y,tiers=(0,0,0,3,0)),
                     know=replace(base.know,terrain_k=known, ore_k=np.zeros_like(known)))
        obs = E.render(kv,"json",1)
        record = state_record(kv)
        e = estimate((16,y),direction,0,0,0)
        e.update(est_ticks=dict(zip(("lo","hi"),ticks)), est_fuel=dict(lo=fuel[0],hi=fuel[1],mid=sum(fuel)//2),
                 unknown_tiles=unknown,warnings=["unknown_ore"] if unknown else [])
        bands.append(dict(name=name,observation=obs,view=record,target=[16,y],expected=e))
    (output / "band_paths.json").write_bytes(canon(bands)+b"\n")
    (output / "public_paths.json").write_text(json.dumps(examples,indent=2)+"\n")


if __name__ == "__main__":
    main()
