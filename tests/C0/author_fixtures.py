from dataclasses import asdict, replace
from hashlib import sha256
import json
import argparse
from pathlib import Path

import numpy as np

from record_rpc import recording
from deephaul.core import constants as C
from deephaul.core.hashing import canon, obs_hash, state_hash, state_record
from deephaul.core.rng import seed_commitment
from deephaul.core.state import HiddenRules
from deephaul.core.types import Rig
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.core import engine as E
from deephaul.testing import stub_engine
from deephaul.testing.fixtures import _materialize, _world

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description="Regenerate §4 examples with the integrated engine and server.")
parser.add_argument("--output", type=Path, default=ROOT / "deephaul/testing/fixtures")
DIR = parser.parse_args().output
DIR.mkdir(parents=True, exist_ok=True)
Z = (0,) * 6
DEFAULT_RULES = HiddenRules((11, 23, 41, 137, 100, 280), (1, 3, 5, 7, 11, 11), 27, 20, 100, 100, 9)
def dump(name, data):
    (DIR / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",encoding="utf-8")

def default_rig(prof):
    return Rig(*prof.spawn, prof.start_fuel, prof.start_hull, prof.start_credits,
               Z, (0,) * 5, 1, 0, (0,) * 4)

def initial_maps(prof, fill):
    terrain = [[fill for _ in range(prof.width)] for _ in range(prof.height)]
    terrain[0] = ["$" if prof.base_x[0] <= x <= prof.base_x[1] else "." for x in range(prof.width)]
    terrain[-1] = ["_"] * prof.width
    return terrain

worlds, cases = {}, {}
checkpoints = dict(zip(C.CHECKPOINT_NAMES, (
    "late-upgrades", "armour", "cave-fall", "retained-cargo",
    "gas-interrupt", "saturation", "owned-bits", "hot-kit")))
for index, name in enumerate((*C.TINY_NAMES, *C.SPARE_NAMES)):
    prof = C.profile("tiny-" + name)
    desc = dict(profile=prof.name, world=checkpoints.get(name, name), config={"variant":"full" if index % 2 else "fog"})
    cases[name] = desc
    if name in checkpoints:
        continue
    t = initial_maps(prof, "X")
    x = prof.spawn[0]
    for y in range(1,prof.depot_row):
        t[y][x] = "^" if C.heat_level(y, prof) else ":" if (index + y) % 3 == 0 else "."
    if index < 3:
        for y in range(1,prof.depot_row):
            t[y][x] = "."
    if name=="charge-gap":
        t[1][x] = "X"
    if len(t)>6:
        t[2][x+1],t[3][x+1] = "=", "#"
        if not C.heat_level(3,prof):
            t[4][x+1] = "."
    if prof.heat_bands:
        for y in range(1, prof.depot_row):
            for tx, glyph in enumerate(t[y]):
                if glyph in ":=#":
                    t[y][tx] = "^" if C.heat_level(y, prof) else "&" if y >= 5 else glyph
    n_ores = 0 if index < 4 or name == "charge-gap" else 1 + index % (2 if len(t)==6 else 4)
    ore = []
    ore_candidates = [(x,y) for y in range(1,prof.depot_row)
                      if not C.heat_level(y,prof) and not (name in {"gas-odd","cave-stop","gas-interrupt","cave-fall","armour"} and y==4)]
    for i,(ox,oy) in enumerate(ore_candidates[:n_ores]):
        t[oy][ox] = "&" if prof.heat_bands and oy >= 5 else ":"
        ore.append([ox,oy,"hctaqn"[(index+i)%6]])
    hazards = []
    if name in {"gas-odd","gas-interrupt","armour","cave-stop","cave-fall"}:
        y = 4
        t[y][x] = "#"
        hazards.append([x,y,2 if name.startswith("cave") else 1])
        if name == "cave-fall":
            ore = [item for item in ore if item[1] not in (5,6,7)]
            for fy in (5,6,7):
                t[fy][x] = "."
    worlds[name] = dict(terrain=["".join(row) for row in t], ores=ore, hazards=hazards,
                        spine=[[x,y] for y in range(prof.height)] if name != "charge-gap" else [],
                        rules=asdict(replace(DEFAULT_RULES, gas_dmg=27 if index%2 else 28,
                                             heat_rate=9 if "hot" in name else 4+index%6)),
                        noise_key=5000+index)
    rig = default_rig(prof)
    if name in {"lift-80","partial-sale","depot-cargo","retained-cargo","lift-400"}:
        rig = replace(rig, cargo=(4,1,0,0,0,0))
        if name == "lift-400":
            rig = replace(rig, cargo=(0,0,0,0,0,10),tiers=(0,0,4,0,0))
    elif name in {"hot-kit","hot-recall","return-from-core"}:
        rig = replace(rig,y=5 if name=="return-from-core" else 4,hull=20 if name=="hot-kit" else 32,
                      tiers=(0,0,0,2,0),items=(0,1,0,1))
    elif name in {"base-switch","owned-bits"}:
        rig = replace(rig,bits_owned=7,bit_active=2)
    elif name in {"fuel-upper","tight-fuel"}:
        rig = replace(rig,fuel=1)
        t = [list(row) for row in worlds[name]["terrain"]]
        t[1][x] = ":"
        worlds[name]["terrain"] = ["".join(row) for row in t]
    elif name=="gas-odd":
        rig = replace(rig,y=3,tiers=(0,1,0,0,0))
    elif name == "elective-recall":
        rig = replace(rig,y=4,items=(0,0,0,1))
    if rig.y and worlds[name]["terrain"][rig.y][rig.x] != ".":
        desc["tiles"] = [[rig.x, rig.y, "."]]
    if rig != default_rig(prof):
        desc["rig"]=asdict(rig)
    if name in {"saturation","sell-rounding"}:
        desc["sold_surface"]=(29,30,31,0,0,0)

for i,name in enumerate(C.CHECKPOINT_NAMES):
    prof=C.profile("tiny-"+name)
    rig=replace(default_rig(prof),y=4 if name in {"consumed-gas","hot-checkpoint"} else 2,
                fuel=23-i,hull=18+i,credits=30+i,cargo=(1+i%3,0,0,0,0,0))
    if name=="switched-bit":
        rig=replace(rig,bits_owned=11,bit_active=3)
    if name=="hot-checkpoint":
        rig=replace(rig,tiers=(0,0,0,2,0),items=(0,1,0,1))
    cases[name].update(rig=asdict(rig),tick=8+i,
        tiles=[[1,1,"."],[1,rig.y,"."]])

def named_map(name):
    prof=C.profile("tiny-"+name)
    return prof,initial_maps(prof,"X")

prof,t=named_map("route-merge")
for x,y in ((1,2),(2,3),(3,3),(4,3),(4,2),(4,1)):
    t[y][x]="."
t[2][2],t[3][1]=":","="
worlds["route-merge"]=dict(terrain=["".join(row) for row in t],ores=[[2,2,"h"]],hazards=[],
                          spine=[],rules=asdict(replace(DEFAULT_RULES,burn=(1,2,5,7,11,11))),noise_key=0)
prof,t=named_map("long-macro")
for y in range(1,65):
    t[y][1]=":"
worlds["long-macro"]=dict(terrain=["".join(row) for row in t],
                         ores=[[1,y,"h"] for y in range(1,65,2)],hazards=[],spine=[],
                         rules=asdict(DEFAULT_RULES),noise_key=0)
prof,t=named_map("receipt-example")
for y in range(1,41):
    t[y][7]="."
t[41][7],t[42][7]="=","#"
worlds["receipt-example"]=dict(terrain=["".join(row) for row in t],ores=[],hazards=[[7,42,1]],
                              spine=[],rules=asdict(DEFAULT_RULES),noise_key=0)
prof = C.profile("tiny-stub")
stub = stub_engine._open_world(0, prof)
worlds["stub"] = dict(terrain=["".join(C.TERRAIN_GLYPHS[t] for t in row) for row in stub.terrain0],
                      ores=[], hazards=[], spine=stub.spine.tolist(), rules=asdict(stub.rules), noise_key=stub.noise_key)
world_records = {}
for name, raw in worlds.items():
    terrain = np.array([[C.TERRAIN_GLYPHS.index(g) for g in row] for row in raw["terrain"]], dtype="u1")
    ore, hazard, veins = (np.zeros_like(terrain) for _ in range(3))
    for x,y,g in raw["ores"]:
        ore[y,x] = C.ORE_GLYPHS.index(g)+1
    for x,y,code in raw["hazards"]:
        hazard[y,x] = code
    world_records[name] = dict(terrain0=state_record(terrain), ore0=state_record(ore), hazard0=state_record(hazard),
                               vein_id0=state_record(veins), rules=raw["rules"], noise_key=raw["noise_key"],
                               spine=state_record(np.array(raw["spine"],dtype="i2").reshape((-1,2))), attempt=0)
dump("tiny_worlds", {"worlds": [dict(name=n, world=w) for n,w in world_records.items()]})
cases["excavated"]["prefix"] = [dict(type="moves", seq="U")]
cases["lift-400"]["sold_surface"] = [0,0,0,0,0,30]
for name, desc in cases.items():
    world = world_records[desc["world"]]
    tiles = desc.pop("tiles", [])
    desc.update(name=name, config=asdict(E.make_config(profile=desc.pop("profile"), **desc["config"])))
    for key in ("terrain","ore","hazard"):
        desc[key] = None
        if tiles:
            raw = world[key+"0"]
            a = np.array(raw["values"], dtype="u1").reshape(raw["shape"])
            for x,y,g in tiles:
                a[y,x] = C.TERRAIN_GLYPHS.index(g) if key == "terrain" else 0
            desc[key] = state_record(a)
    for key, default in (("rig",None),("tick",0),("sold_surface",Z),("prefix",[])):
        desc.setdefault(key,default)
dump("tiny_cases", dict(cases=[cases[n] for n in C.TINY_NAMES], spares=[cases[n] for n in C.SPARE_NAMES]))

def tiny_world(name):
    return _world(world_records[name])


def opening(case, *, backend, variant=None):
    return _materialize(case, tiny_world(case["world"]), backend=backend, variant=variant)


openings = {name: opening(cases[name], backend=E) for name in C.TINY_NAMES}

action_examples = [
    dict(type="move_to", x=26,y=53,confirm=False,objective="fuel",avoid_flagged=True),
    dict(type="move_to",plan_id="p-0119",confirm=True),
    dict(type="return_to_base",confirm=True),
    dict(type="return_to_base",plan_id="p-0119",confirm=True),
    dict(type="moves",seq="DDDLLR"),dict(type="scan"),dict(type="sell"),dict(type="sell",items={"q":3}),
    dict(type="buy",item="hold"),dict(type="buy",item="punch"),dict(type="buy",item="fuel_cell",qty=2),
    dict(type="buy",item="refuel",qty=200),dict(type="switch_bit",bit="stock"),dict(type="use",item="charge",dir="D"),
    dict(type="use",item="repair_kit"),dict(type="jettison",items={"h":2}),dict(type="end_run")]
dump("action_examples",action_examples)
dump("envelope_example",dict(action=action_examples[4],notes="Return before fuel runs low."))

parser_cases = []
for name, raw, action, notes in (
    ("after-unmatched", 'prose { {"action":{"type":"scan"}}', {"type":"scan"}, None),
    ("quoted", 'prose "{"action":{"type":"sell"}}".', {"type":"sell"}, None),
    ("last-valid", '{"action":{"type":"scan"}} {"action":{"type":"sell"},"notes":""} {"action":0}',
     {"type":"sell"}, ""),
    ("skip-array", '[{"action":{"type":"scan"}}]', None, None),
    ("fraction", '{"action":{"type":"buy","item":"refuel","qty":1.0000000000000000001}}', None, None),
    ("int-exponent", '{"action":{"type":"buy","item":"refuel","qty":2e0}}',
     {"type":"buy","item":"refuel","qty":2}, None),
    ("duplicate", '{"action":{"type":"moves","type":"scan"}}', None, None),
):
    parser_cases.append(dict(id=name, input=raw, expected=dict(action=action, notes=notes,
                             valid=action is not None, error=None if action is not None else "invalid_envelope")))
dump("parser_examples", parser_cases)

# The macro is submitted once. The gas pocket interrupts it on the second dig.
receipt_start = E.initial_state(tiny_world("receipt-example"), E.make_config(profile="tiny-receipt-example"),
                                rig=replace(default_rig(C.profile("tiny-receipt-example")), y=40))
_, printed = E.step(receipt_start, dict(type="moves", seq="DDD"))
dump("receipt_example", printed)

long_config = dict(profile="tiny-long-macro", variant="full")
rig = replace(default_rig(C.profile("tiny-long-macro")), tiers=(0,0,4,0,0))
long_start = E.initial_state(tiny_world("long-macro"), E.make_config(**long_config), rig=rig)
long_action = dict(type="moves", seq="D"*64)
_, long_full = E.step(long_start, long_action)
dump("long_macro", dict(world="long-macro", config=long_config, rig=asdict(rig),
                        action=long_action, full=long_full, public=public_reply(long_full)))

merge_prof=C.profile("tiny-route-merge")
merge_state=E.initial_state(tiny_world("route-merge"), E.make_config(profile=merge_prof.name,variant="full"),
        rig=replace(default_rig(merge_prof),y=2,cargo=(0,0,0,3,0,0),bits_owned=3,bit_active=1))
merge_state=replace(merge_state,know=replace(merge_state.know,burn_lo=merge_state.world.rules.burn,
                                           burn_hi=merge_state.world.rules.burn))
dump("route_merge",dict(world="route-merge",observation=E.observe(merge_state), target=[4,1], objective="fuel",
    expected=dict(seq="DRRRUU",fuel=7), dominated_if_one_label=dict(seq="RDRRUU",fuel=8)))

initial=E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub"))
state=initial
recorded, views = [], []
def record(state, reply=None, fmt=None):
    recorded.append(enrich_observation(E.observe(state, fmt), public_reply(reply) if reply else None))
    views.append(state_record(E.knowledge_view(state)))

record(initial)
record(initial, fmt="json")
record(merge_state)
for action in ({"type":"moves","seq":"DD"},{"type":"scan"},{"type":"moves","seq":"DDD"}):
    state, full=E.step(state,action)
    record(state, full)
# Record both viewport formats from real engine transitions on small, reproducible openings.
for seed in range(142):
    cfg_sample = E.make_config(profile="tiny-stub", variant="fog" if seed % 2 else "full",
                               obs_format="ascii_json" if seed % 3 else "json", view_radius=seed % 6 + 1)
    # Distinct public checkpoints exercise mass, prices, clipping and counters.
    rig_sample = replace(initial.rig, cargo=(seed % 6,0,0,0,0,0), fuel=150 + seed,
                         bits_owned=1 | (1 << (seed % 4)), bit_active=seed % 4)
    terrain = initial.world.terrain0.copy()
    terrain[2:4, 3] = 2 + seed % 3
    ore = initial.world.ore0.copy()
    ore[2,3] = 1 + seed % 6
    sample = E.initial_state(initial.world, cfg_sample, terrain=terrain, ore=ore, rig=rig_sample, tick=seed * 12,
                             sold_surface=(seed % 34,0,0,0,0,0))
    record(sample)
    for action in ({"type":"moves","seq":"R"},{"type":"moves","seq":"D"},{"type":"scan"},
                   {"type":"moves","seq":"D"},{"type":"scan"},{"type":"moves","seq":"DDD"}):
        sample, full_reply = E.step(sample, action)
        record(sample, full_reply)


cfg = E.make_config()
run = recording()
example_obs = run["obs"]
dump("obs_example", example_obs)
dump("preview_example", run["preview"])
dump("probe_example", run["probe"])
(DIR / "log_example.jsonl").write_bytes(run["log"])
log_rows = [json.loads(line) for line in run["log"].splitlines()]
header, log_final = log_rows[0], log_rows[-1]
log_probe = next(row for row in log_rows if row["rec"] == "probe")
(DIR / "log_abort_example.jsonl").write_bytes(run["abort_log"])
abort_header, att_final = [json.loads(line) for line in run["abort_log"].splitlines()]
hashes_cases = {"stub-reset": initial, "route-merge": merge_state,
                "heated-checkpoint": openings["hot-checkpoint"]}
golden = dict(states=[dict(name=name, state_record=state_record(st), digest=state_hash(st))
                      for name, st in hashes_cases.items()],
              observation=dict(value=example_obs, digest=obs_hash(example_obs)))

# Complete the published mid-game illustration from its two public views.
# Cells outside both the observations and the stated scan disk remain unknown.
spec = (ROOT / "docs/SPEC.md").read_text()
section = spec.split("### 4.5 Observation", 1)[1].split("### 4.6", 1)[0]
view = section.split("```text\n")[1].split("\n```")[0]
printed_obs = json.loads(section.split("```json\n")[1].split("\n```")[0])
rows = [list("~" * C.DEFAULT.width) for _ in range(C.DEFAULT.height)]
rows[:2] = map(list, printed_obs["known_terrain"][:2])
for y in range(2, 61):
    rows[y][22] = "."
totals = {}
for y,row in printed_obs["scan_tot"].items():
    totals[int(y)] = row[:]
for line in view.splitlines()[2:-2]:
    y = int(line[:3])
    for x, cell in enumerate(line[5:].split(), 19):
        rows[y][x] = "." if cell[0] == "@" else cell[0]
        if cell[2] != "-":
            row = totals.setdefault(y, [0] * C.DEFAULT.width)
            row[x] = row[x] or 2
        elif y in totals:
            totals[y][x] = 0
# Complete the scanner disk outside the printed viewport; 123 solid readings.
unprinted = []
for y in range(48, 63):
    for x in range(17, 32):
        if (x-24)**2 + (y-55)**2 > 49:
            continue
        if rows[y][x] == "~":
            unprinted.append((x, y))
        elif rows[y][x] not in (".", "X"):
            totals.setdefault(y, [0] * C.DEFAULT.width)[x] = totals.get(y, [0]*32)[x] or 1
for x,y in unprinted:
    if y == 57:
        rows[y][x] = "X"
    else:
        rows[y][x] = "#"
        totals.setdefault(y, [0] * C.DEFAULT.width)[x] = totals.get(y, [0]*32)[x] or 1
for x,y in unprinted:
    solid = sum(rows[yy][xx] not in (".", "X") for yy in range(48,63) for xx in range(17,32)
                if (xx-24)**2 + (yy-55)**2 <= 49)
    if solid <= 123:
        break
    if rows[y][x] == "#" and y not in (53,55):
        rows[y][x] = "."
        totals[y][x] = 0
printed_obs.update(view=view, known_terrain=["".join(row) for row in rows],
                   scan_tot={str(y):row for y,row in sorted(totals.items()) if any(row)})
# Preserve readings outside the viewport that were explicit in the excerpt.
for y, counts in printed_obs["scan_tot"].items():
    for x, count in enumerate(counts):
        if count and printed_obs["known_terrain"][int(y)][x] == "~":
            rows[int(y)][x] = "#"
printed_obs["known_terrain"] = ["".join(row) for row in rows]
mid_view = E.decode_obs(printed_obs)
# The published route regression is a public checkpoint. Render it through the
# engine and submit the coordinate action on exactly that knowledge snapshot.
worked = replace(E.reset(0, cfg), know=mid_view.know, rig=mid_view.rig, tick=mid_view.tick,
                 calls=mid_view.calls, sold_surface=mid_view.sold_surface)
printed_obs = E.observe(worked)
_, preview = E.step(worked, dict(type="move_to", x=26, y=53))
recorded[6:6] = [printed_obs, E.observe(worked, "json")]
views[6:6] = [state_record(E.knowledge_view(worked))] * 2
edge, edge_reply = E.step(initial, {"type": "scan"})
# An excavated checkpoint gives the interior rendering pair nonempty ores,
# positive readings and clipped scan rows on a physical default world.
base = E.reset(0, cfg)
terrain, ore, hazard = (a.copy() for a in (base.terrain, base.ore, base.hazard))
terrain[55,24], ore[55,24], hazard[55,24] = 1, 0, 0
interior = E.initial_state(base.world, cfg, terrain=terrain, ore=ore, hazard=hazard,
                           rig=replace(base.rig, x=24, y=55, tiers=(0,0,0,0,1)))
interior, interior_reply = E.step(interior, {"type":"scan"})
golden["renderings"] = {name: {"value":obs, "digest":obs_hash(obs)} for name,obs in (
    ("edge_ascii", enrich_observation(E.observe(edge), edge_reply)),
    ("edge_json", enrich_observation(E.observe(edge, "json"), edge_reply)),
    ("interior_ascii", enrich_observation(E.observe(interior), public_reply(interior_reply))),
    ("interior_json", enrich_observation(E.observe(interior, "json"), public_reply(interior_reply))))}
dump("golden_hashes", golden)
(DIR / "recorded_observations.json").write_bytes(canon(recorded[:1000]) + b"\n")
(DIR / "recorded_views.json").write_bytes(canon(views[:1000]) + b"\n")

episode = header["episode_id"]
config = header["config"]
agent = header["agent"]
probe_payload = run["probe"]["payload"]
rpc_methods = ("session.hello", "episode.start", "episode.resume", "play.act", "harness.act",
               "harness.probe_truth", "harness.log_probe", "harness.state_hash",
               "harness.reveal_truth", "harness.abort", "episode.finalize")
request, response, _, _ = run["rpc"]["play.act"]
dump("rpc_act_example", dict(request=request, response=response))
dump("rpc_protocol_examples", {"errors": list(run["errors"].values()), "dispatch": run["dispatch"],
                               "registry": run["registry"], "transcript": run["transcript"]})

# Collect each event branch directly from real action histories.
events = [*printed["events"], *long_full["events"]]
for row in log_rows:
    if row["rec"] == "step":
        events.extend(row["reply_full"].get("events", []))
for name, actions in (
    ("straight", [dict(type="moves", seq="DDDDD")]),
    ("base-switch", [dict(type="switch_bit", bit="comb"), dict(type="buy", item="tank")]),
    ("partial-sale", [dict(type="jettison", items={"h":1}), dict(type="sell")]),
    ("hot-kit", [dict(type="use", item="repair_kit")]),
    ("elective-recall", [dict(type="use", item="recall")]),
    ("cave-fall", [dict(type="moves", seq="DDDD")]),
):
    state = openings[name]
    for action in actions:
        state, reply = E.step(state, action)
        events.extend(reply["events"])
event_kinds = ("dig", "gas", "move", "arrive", "sell", "end", "scan", "pickup",
               "cave", "fall", "heat", "buy", "switch_bit", "use", "jettison")
unique_events = {kind: next(e for e in events if e["e"] == kind) for kind in event_kinds}
def terminal_pairs():
    order=("destroyed","arrived","abandoned","invalid_streak","stranded","timeout","call_cap")
    return [{"conditions":[a,b],"expected":a} for i,a in enumerate(order) for b in order[i+1:]]
boundaries = {
    "quantity":[dict(action=dict(type="buy",item="fuel_cell",qty=n),valid=n>=1) for n in (0,1,3,4,65535)],
    "moves":[dict(action=dict(type="moves",seq="D"*n),valid=1<=n<=64) for n in (0,1,64,65)],
    "notes":[dict(length=n,valid=n<=2000) for n in (1999,2000,2001)],
    "calls":[dict(value=n,valid=1<=n<=65535) for n in (0,1,399,400,401,65535,65536)],
    "consumables":[dict(name="atomic-quantity",action=dict(type="buy",item="fuel_cell",qty=2),carried=2,error="item_max"),
        dict(name="cell-overflow",action=dict(type="use",item="fuel_cell"),fuel=299,expected_gained=1,expected_wasted=149),
        dict(name="refuel-clamp",action=dict(type="buy",item="refuel",qty=200),fuel=290,expected_gained=10,expected_cost=2),
        dict(name="kit-overflow",action=dict(type="use",item="repair_kit"),hull=93,expected_gained=7,expected_wasted=63)],
}
regressions={
    "shield-4-gas":[dict(raw=raw,hull_tier=t,shield_tier=4,damage=C.armour(C.gas_after_shield(raw,4),t))
                    for raw in (26,27) for t in range(1,5)],
    "heat-order":[dict(item="repair_kit",hull=20,shield=2,row=78,raw_heat=9,outcome="destroyed"),
                  dict(item="recall",hull=100,shield=2,row=78,raw_heat=4,expected_heat=80,expected_pos=[16,0])],
    "fuel-refusal":[dict(tile="^",bit="stock",fuel=13,burn_hi=14,burn_values=[4,13],interrupt="fuel_low")],
    "fall-budget":[dict(remaining=n,open_below=3,expected_falls=min(n,3),end_if_exhausted=n<=3) for n in range(5)],
    "lode-type":[dict(draws=[[4,4,4,4,5,5],[4,3,6,4,4,5]],accepted=[4,3,6,4,4,5],occupancy_redrawn=False)],
    "spine-tie":[dict(terrain=[".$.","...","___"],start=[1,0],expected=[[1,0],[1,1],[1,2]])],
    "ring-overlap":[dict(mult=[100,100],base=1,draws=[399,6],shelf=True,lode=True,expected=2),
                    dict(mult=[100,100],base=2,draws=[400,0],shelf=True,lode=True,expected=0)],
}
def case(name, value, expected):
    return dict(id=name, input=value, expected=expected)


def schema_vectors(schema, values):
    vectors = []
    for i, item in enumerate(values):
        name = item.get("e", item.get("type", item.get("rec", schema)))
        vectors.extend([case(f"{name}-{i}-valid", item, {"schema": schema, "valid": True}),
                        case(f"{name}-{i}-invalid", {**item, "extra": True}, {"schema": schema, "valid": False})])
    return vectors


vectors = dict(action=schema_vectors("action", action_examples),
               event=schema_vectors("event", unique_events.values()),
               log=schema_vectors("log", [header, log_rows[1], log_probe, log_final, att_final]),
               terminal=[case("-".join(row["conditions"]), row["conditions"], row["expected"]) for row in terminal_pairs()],
               boundaries=[], regressions=[], rpc=[], observation=[], hash=[], path=[])
for method in rpc_methods:
    req, response, invalid, error = run["rpc"][method]
    vectors["rpc"].append(case(method + "-valid", req, {"valid": True, "result": response}))
    vectors["rpc"].append(case(method + "-invalid", invalid, {"valid": False, "code": error["code"]}))
for name, examples in boundaries.items():
    for i,row in enumerate(examples):
        expected = {k:v for k,v in row.items() if k.startswith("expected") or k in ("error", "valid")}
        vectors["boundaries"].append(case(f"{name}-{i}", {k:v for k,v in row.items() if k not in expected}, expected))
for name, examples in regressions.items():
    for i,row in enumerate(examples):
        expected = {k:v for k,v in row.items() if k.startswith("expected") or k in
                    ("outcome", "damage", "interrupt", "accepted", "occupancy_redrawn", "end_if_exhausted")}
        vectors["regressions"].append(case(f"{name}-{i}", {k:v for k,v in row.items() if k not in expected}, expected))
for kind in ("long_macro", "route_merge"):
    data = json.loads((DIR / f"{kind}.json").read_text())
    result_keys = ("full", "public") if kind == "long_macro" else ("expected", "dominated_if_one_label")
    vectors[kind] = [case(kind, {k:v for k,v in data.items() if k not in result_keys},
                          {k:data[k] for k in result_keys})]
vectors["path"] = [case("two-route-merge", {"observation": E.observe(merge_state), "target": [4,1]},
                        {"seq":"DRRRUU", "fuel":7}),
                   case("worked-preview", {"observation": printed_obs, "target":[26,53]},
                        {k:v for k,v in preview.items() if k not in ("ok","kind","plan_id")})]
vectors["hash"] = [case(item["name"], item["state_record"], item["digest"]) for item in golden["states"]]
vectors["observation"] = [case(name, item["value"], item["digest"]) for name,item in golden["renderings"].items()]
dump("corpus", vectors)

member = ["dev:000", 0, seed_commitment(0), header["world_attempt"]]
registry_sha = sha256(canon(run["registry"])).hexdigest()
run_manifest = dict(schema="deephaul.run/0.2", run_id=header["run_id"], rules_version=C.RULES_VERSION,
    engine_git=header["engine_git"], registry_sha=registry_sha, prereg_sha=registry_sha,
    numpy=header["numpy"], python=header["python"], started_utc=header["started_utc"],
    ended_utc=header["started_utc"], ledger_sha=sha256(b"").hexdigest(), episodes=[
        dict(job_id=header["job_id"],metrics_sha=None,episode_id=episode,agent_tag="sha256:" + sha256(canon(agent)).hexdigest(),seed_ref=header["seed_ref"],variant="fog",mode="haul",
             rollout=None,log="log_example.jsonl",status="final",final_hash=log_final["hash"])],
    invocations=dict(stage_b_reserved=0,shared_reserved=0,preflight_reserved=0),
    reference_set_hash=None,seed_set_hash=sha256(canon([member])).hexdigest())
run_manifest["episodes"].append(dict(job_id=abort_header["job_id"], metrics_sha=None,
    episode_id=abort_header["episode_id"], agent_tag="sha256:" + sha256(canon(abort_header["agent"])).hexdigest(),
    seed_ref=abort_header["seed_ref"], variant="fog", mode="haul", rollout=None,
    log="log_abort_example.jsonl", status=att_final["reason"], final_hash=att_final["hash"]))
dump("run_manifest_example",run_manifest)
dump("seed_manifest_example", dict(schema="deephaul.manifest/0.2", salt_commitment=None,
    candidates_used=1, rows=[dict(logical_ref=member[0], source_index=0, seed_commitment=member[2],
        world_attempt=0, config_hash=sha256(canon(config)).hexdigest(), planner_runs=[], cold_jobs=None, h_cold=None,
        h_rand=None, ub_market=None, ub_list=None, ub_transport=None, ub_inputs=None, a_ref=None,
        a_ref_reason=None, qualification=dict(status="pending", reason=None), h_ref=None, ref_source=None,
        ref_frozen_hash=None, exposed=False)], membership_sha=sha256(canon([member])).hexdigest(),
    rejections=[], parent_sha=None, reference_evidence=None))
dump("runner_examples",[
    dict(request=dict(id=1,method="reset",params=dict(info=dict(mode="haul",variant="fog",
        profile="tiny-stub",action_set="macro",width=5,height=6,tick_budget=3000,call_cap=400,rules_version=C.RULES_VERSION))),
         response=dict(id=1,result=None,error=None)),
    dict(request=dict(id=2,method="act",params=dict(obs=recorded[0])),
         response=dict(id=2,result={"type":"moves","seq":"D"},error=None)),
    dict(request=dict(id=3,method="probe",params=dict(obs=recorded[0],probe=probe_payload)),
         response=dict(id=3,result=None,error="timeout")),
])

# All derived recordings use this run's descriptors and examples. The E2 KAT
# and the wave-0 synthetic proof controls are independent, frozen inputs.
from author_gates import main as write_gates
from author_public_api import main as write_public_api
from author_reference import commitments, main as write_reference
from author_transitions import main as write_transitions

write_transitions(DIR, tiny_world("stub"))
write_public_api(DIR)
write_reference(DIR, opening=opening)
write_gates(DIR)
(DIR / "real_openings.json").write_bytes(canon(commitments(E, directory=DIR, opening=opening)) + b"\n")
(DIR / "known_worlds.json").write_bytes((ROOT / "tests/E2/kat_worlds.json").read_bytes())
