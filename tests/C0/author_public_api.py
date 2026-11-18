"""Freeze the launcher-only lookup package from the public recording corpus."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deephaul.core.constants import cargo_mass
from deephaul.testing import stub_engine as E
from deephaul.core.hashing import canon, state_record
from deephaul.testing.fixtures import recorded_observations, recorded_views
from deephaul.tools.build_dh_api import build

DATA = Path("deephaul/testing/fixtures")
PACKAGE = DATA / "stub_api/dh_api"


def estimate(target, seq, fuel, ticks, mass):
    return dict(target=list(target), seq=seq, steps=len(seq), est_ticks=dict(lo=ticks, hi=ticks),
                est_fuel=dict(lo=fuel, mid=fuel, hi=fuel), est_heat_dmg=dict(lo=0, hi=0),
                unknown_tiles=0, flagged_tiles=0, ore_on_path={}, mass_after=mass, warnings=[])


def main():
    PACKAGE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        built = build(Path(tmp), active_profile="tiny-stub")
        for name in ("__init__", "constants", "types", "policy", "public_rules"):
            (PACKAGE / (name+".py")).write_bytes((built / (name+".py")).read_bytes())
    views, observations, paths = {}, {}, {}
    examples = []
    for i, (obs, kv) in enumerate(zip(recorded_observations(), recorded_views(), strict=True)):
        record = state_record(kv)
        key = sha256(canon(record)).hexdigest()
        views[key] = record
        observations[sha256(canon(obs)).hexdigest()] = key
        x,y = kv.rig.x, kv.rig.y
        mass = cargo_mass(kv.rig.cargo)
        estimates = [estimate((x,y), "", 0, 0, mass)]
        if y+1 < kv.height and kv.know.terrain_k[y+1,x] in (1,10,11):
            estimates.append(estimate((x,y+1), "D", 1, 1, mass))
        if kv.profile == "tiny-route-merge":
            estimates.append(estimate((4,1), "DRRRUU", 7, 6, 75))
        if i in (6,7):
            preview = json.loads((DATA / "preview_example.json").read_bytes())
            estimates.append({k:v for k,v in preview.items() if k not in ("plan_id","ok","kind")})
        for e in estimates:
            for obj in (("fuel",) if e["seq"] in ("UURR","DRRRUU") else ("fuel","ticks")):
                for avoid in ((True,) if e["seq"] == "UURR" else (False, True)):
                    query = [key,e["target"],obj,avoid]
                    paths[sha256(canon(query)).hexdigest()] = e
                    if i in (0,2,6):
                        examples.append(dict(index=i,target=e["target"],objective=obj,avoid_flagged=avoid,expected=e))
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
                     know=replace(base.know,terrain_k=known))
        obs = E.render(kv,"json",1)
        record = state_record(kv)
        key = sha256(canon(record)).hexdigest()
        views[key] = record
        observations[sha256(canon(obs)).hexdigest()] = key
        e = estimate((16,y),direction,0,0,0)
        e.update(est_ticks=dict(zip(("lo","hi"),ticks)), est_fuel=dict(lo=fuel[0],hi=fuel[1],mid=sum(fuel)//2),
                 unknown_tiles=unknown,warnings=["unknown_ore"] if unknown else [])
        paths[sha256(canon([key,[16,y],"fuel",True])).hexdigest()] = e
        bands.append(dict(name=name,observation=obs,view=record,target=[16,y],expected=e))
    (DATA / "band_paths.json").write_bytes(canon(bands)+b"\n")
    (PACKAGE / "vectors.json").write_bytes(canon(dict(views=views,observations=observations,paths=paths))+b"\n")
    (DATA / "public_paths.json").write_text(json.dumps(examples,indent=2)+"\n")


if __name__ == "__main__":
    main()
