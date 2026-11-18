from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from deephaul.core.canon import request_canon
from deephaul.core import constants as C
from deephaul.core.hashing import canon, obs_hash, state_hash, state_record
from deephaul.core.rng import seed_commitment
from deephaul.core.state import HiddenRules
from deephaul.core.types import Rig
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import tiny_world, tiny_world_cases

DIR = Path("deephaul/testing/fixtures")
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
stub = E._open_world(0, prof)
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

preview=dict(ok=True,kind="preview",plan_id="p-0119",target=[26,53],steps=4,seq="UURR",
             est_ticks=dict(lo=18,hi=18),est_fuel=dict(lo=24,mid=24,hi=24),est_heat_dmg=dict(lo=0,hi=0),
             unknown_tiles=0,flagged_tiles=0,ore_on_path={"a":1},mass_after=147,warnings=[])
dump("preview_example",preview)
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

def receipt(act, events, *, pos=(0,0), end=None, ticks=0, fuel=0, hull=0, credits=0, cargo=None,
            executed=0, interrupt=None, learned=None, revealed=0, error=None):
    return dict(ok=error is None,kind="result",action=act,executed=executed,interrupted=interrupt,
                d=dict(ticks=ticks,fuel=fuel,hull=hull,credits=credits,cargo=cargo or {},
                       pos=[list(pos),list(end if end is not None else pos)]),events=events,learned=learned or {},
                revealed_tiles=revealed,error=error)

printed = receipt("moves", [
    dict(e="dig",pos=[7,41],terrain="=",ticks=3,fuel=3,burn=3),
    dict(e="dig",pos=[7,42],terrain="#",ticks=4,fuel=5,burn=5),
    dict(e="gas",pos=[7,42],raw_dmg=27,dmg=27)],pos=(7,40),end=(7,42),ticks=7,fuel=-8,hull=-27,
    executed=2,interrupt="hazard_damage",learned={"dmg":{"gas":27}},revealed=9)
dump("receipt_example",printed)

long=[]
for y in range(1,65):
    long.append(dict(e="dig",pos=[1,y],terrain=":",ticks=2,fuel=1,burn=1))
    if y%2:
        long.append(dict(e="pickup",pos=[1,y],ore="h",mass=15))
long_full=receipt("moves",long,pos=(1,0),end=(1,64),ticks=128,fuel=-64,cargo={"h":32},executed=64,
                  learned={"burn":{":":1}})
dump("long_macro",dict(world="long-macro",config=dict(profile="tiny-long-macro",variant="full"),
    rig=asdict(replace(default_rig(C.profile("tiny-long-macro")),tiers=(0,0,4,0,0))),
    action=dict(type="moves",seq="D"*64),full=long_full,public=public_reply(long_full)))

merge_prof=C.profile("tiny-route-merge")
merge_state=E.initial_state(tiny_world("route-merge"), E.make_config(profile=merge_prof.name,variant="full"),
        rig=replace(default_rig(merge_prof),y=2,cargo=(0,0,0,3,0,0),bits_owned=3,bit_active=1))
merge_state=replace(merge_state,know=replace(merge_state.know,burn_lo=merge_state.world.rules.burn,
                                           burn_hi=merge_state.world.rules.burn))
dump("route_merge",dict(world="route-merge",observation=E.observe(merge_state), target=[4,1], objective="fuel",
    expected=dict(seq="DRRRUU",fuel=7), dominated_if_one_label=dict(seq="RDRRUU",fuel=8)))

initial=E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub"))
state=initial
recorded=[E.observe(initial),E.observe(initial,"json"),E.observe(merge_state)]
for action in ({"type":"moves","seq":"DD"},{"type":"scan"},{"type":"moves","seq":"DDD"}):
    state, full=E.step(state,action)
    recorded.append(enrich_observation(E.observe(state), public_reply(full)))
# Deterministic stub transcripts for wave-1 consumers and later dh_api comparisons.
for seed in range(142):
    cfg_sample = E.make_config(profile="tiny-stub", variant="fog" if seed % 2 else "full",
                               obs_format="ascii_json" if seed % 3 else "json", view_radius=seed % 6 + 1)
    # Distinct public checkpoints exercise mass, prices, clipping and counters.
    rig_sample = replace(initial.rig, cargo=(seed % 6,0,0,0,0,0), fuel=150 + seed,
                         bits_owned=1 | (1 << (seed % 4)), bit_active=seed % 4)
    sample = E.initial_state(initial.world, cfg_sample, rig=rig_sample, tick=seed * 12,
                             sold_surface=(seed % 34,0,0,0,0,0))
    recorded.append(E.observe(sample))
    for action in ({"type":"moves","seq":"R"},{"type":"moves","seq":"D"},{"type":"scan"},
                   {"type":"moves","seq":"D"},{"type":"scan"},{"type":"moves","seq":"DDD"}):
        sample, full_reply = E.step(sample, action)
        recorded.append(enrich_observation(E.observe(sample), public_reply(full_reply)))


cfg=E.make_config()
obs_state=E.reset(0,cfg)
initial_obs=E.observe(obs_state)
prior=[{"type":"moves","seq":"R"*8+"D"*55},{"type":"scan"}]
for action in prior:
    obs_state,_=E.step(obs_state,action)
obs_state, scan=E.step(obs_state,{"type":"scan"})
example_obs=enrich_observation(E.observe(obs_state),public_reply(scan))


hashes_cases = {"stub-reset":initial,"route-merge":merge_state,
                "heated-checkpoint":dict(tiny_world_cases(backend=E))["hot-checkpoint"]}
dump("golden_hashes",dict(states=[dict(name=name,state_record=state_record(st),digest=state_hash(st))
                               for name,st in hashes_cases.items()],
                         observation=dict(value=example_obs,digest=obs_hash(example_obs))))

# Complete the published mid-game illustration from its two public views.
# Cells outside both the observations and the stated scan disk remain unknown.
spec = Path("docs/SPEC.md").read_text()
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
mid_receipt = printed_obs["last_receipt"]
mid_json = enrich_observation(E.render(mid_view, "json"), mid_receipt)
dump("obs_example", printed_obs)
golden = json.loads((DIR / "golden_hashes.json").read_text())
edge, edge_reply = E.step(initial, {"type": "scan"})
golden["renderings"] = {name: {"value":obs, "digest":obs_hash(obs)} for name,obs in (
    ("edge_ascii", enrich_observation(E.observe(edge), edge_reply)),
    ("edge_json", enrich_observation(E.observe(edge, "json"), edge_reply)), ("interior_ascii", printed_obs),
    ("interior_json", mid_json))}
dump("golden_hashes", golden)
recorded[6:8] = [printed_obs, mid_json]
(DIR / "recorded_observations.json").write_bytes(canon(recorded[:1000]) + b"\n")

(DIR / "recorded_views.json").write_bytes(canon([state_record(E.decode_obs(o)) for o in recorded[:1000]]) + b"\n")

H="a"*64
PH="sha256:"+H
episode="e-9c1d02ab"
config=asdict(cfg)
agent=dict(kind="script",name="expert",config_sha256=None,rollout=None)
probe_payload=dict(schema="deephaul.probe/0.2",seq="DD",questions=["fuel_to_surface","p_hazard","hold_value"])
probe_truth=dict(fuel_to_surface=None,fuel_reason="no_route",hazard_on_path=0,hold_value=0)
probe=dict(i=1,tick=obs_state.tick,seq="DD",payload=probe_payload,user_sha=None,raw=None,
           prior_forecast=dict.fromkeys(probe_payload["questions"]),expert_forecast=dict.fromkeys(probe_payload["questions"]),
           answers=None,truth=probe_truth,scores=dict(fuel_rel_err=None,brier=1,log_loss=-math.log(0.01),value_rel_err=1,
                                                     malformed=probe_payload["questions"]),tokens=None,attempts=[])
dump("probe_example",dict(payload=probe_payload,answer=dict(fuel_to_surface=10,p_hazard=0.5,hold_value=0),truth=probe_truth))
attempt=dict(invocation_id=1,attempt=1,started_utc="2026-11-20T10:01:00Z",model_reported="example",user_sha=H,outcome="ok",
             error=None,exit_code=0,stdout_sha=H,tokens=None,latency_ms=12,reservation="action")
prov=dict(runner=None,raw='{"action":{"type":"scan"}}',stdout_sha=H,valid=True,notes_sha=H,system_sha=H,user_sha=H,
          prompt_bytes=100,effort="high",exit_code=0,tool_attempts=0,overhead_tokens=0,quota=None,
          cred_rewritten=False,tokens=None,usage_missing=True,latency_ms=12,retries=0,model_reported="example",
          attempts=[attempt])
rpc_params={
    "session.hello":{}, "episode.start":dict(run_id="kt1",job_id="expert-dev000-fog",config=config,seed_ref="dev:000",agent=agent),
    "episode.resume":dict(run_id="kt1",episode_id=episode),
    "play.act":dict(episode_id=episode,i=118,action={"type":"scan"}),
    "harness.act":dict(episode_id=episode,i=3,action={"type":"scan"},provenance=prov),
    "harness.probe_truth":dict(episode_id=episode,seq="DD"),
    "harness.log_probe":dict(episode_id=episode,record=probe),
    "harness.state_hash":dict(episode_id=episode),
    "harness.reveal_truth":dict(episode_id=episode,what=["rules","hazards","map"]),
    "harness.abort":dict(episode_id=episode,reason="aborted",detail="example",attempts=[attempt]),
    "episode.finalize":dict(episode_id=episode),
}
truth_rules=asdict(DEFAULT_RULES)
truth_rules.update(price=dict(zip(C.ORE_GLYPHS,DEFAULT_RULES.price)),burn=dict(zip(C.TERRAIN_GLYPHS[2:8],DEFAULT_RULES.burn)))
rpc_results={
    "session.hello":dict(protocol="dh-rpc/0.2",engine="abc123",rules=C.RULES_VERSION),
    "episode.start":dict(episode_id=episode,observation=initial_obs),
    "episode.resume":dict(episode_id=episode,observation=example_obs,calls=3,done=False,notes="",last_probe_i=None,history=[scan]),
    "play.act":dict(reply=mid_receipt,observation=printed_obs,done=False,outcome="running"),
    "harness.act":dict(reply=scan,observation=example_obs,done=False,outcome="running"),
    "harness.probe_truth":probe_truth,"harness.log_probe":{"ok":True},"harness.state_hash":{"hash":state_hash(obs_state)},
    "harness.reveal_truth":dict(rules=truth_rules,hazards=[],map=dict(terrain=E.observe(E.reset(0,E.make_config(variant="full")))["known_terrain"],
                                                                    ores=[],veins=[])),
    "harness.abort":{"ok":True},
    "episode.finalize":dict(outcome="arrived",haul=400,ticks=119,calls=2,max_depth=119,log="example.jsonl",final_hash=H),
}
rpc_cases=[]
for method,params in rpc_params.items():
    request={"jsonrpc":"2.0","id":57,"method":method,"params":params}
    response={"jsonrpc":"2.0","id":57,"result":rpc_results[method]}
    if method=="play.act":
        dump("rpc_act_example",dict(request=request,response=response))
    rpc_cases.append(dict(method=method,valid=request,result=response,
        invalid=dict(request,params=dict(params,extra=True)),error=-32602))
rpc_error_cases=[]
for code,message in ((-32700,"parse error"),(-32600,"invalid request"),(-32601,"unknown method"),
    (-32602,"bad params"),(-32001,"forbidden method for this role"),(-32002,"unknown episode"),
    (-32003,"episode still running"),(-32004,"episode aborted")):
    rpc_error_cases.append({"jsonrpc":"2.0","id":None if code in (-32700,-32600) else 57,"error":dict(code=code,message=message)})

rpc_dispatch = [
    dict(name="malformed-json",raw="{",code=-32700),
    dict(name="unknown-method",role="public",request=dict(jsonrpc="2.0",id=57,method="unknown",params={}),code=-32601),
    dict(name="forbidden-before-bad-params",role="public",request=dict(jsonrpc="2.0",id=57,
         method="harness.abort",params={}),code=-32001),
    dict(name="held-out-ref-in-dev",role="dev",request=dict(jsonrpc="2.0",id=57,
         method="episode.start",params=dict(rpc_params["episode.start"],seed_ref="heldout:H000")),code=-32602),
    dict(name="invalid-game-action-counts",role="public",request=dict(jsonrpc="2.0",id=57,
         method="play.act",params=dict(episode_id=episode,i=1,action={"type":"nonsense"})),receipt_error="bad_action"),
]

dump("rpc_protocol_examples", {"errors": rpc_error_cases, "dispatch": rpc_dispatch})

def chain(rec, prev):
    rec=dict(rec,prev=prev)
    return dict(rec,hash=sha256((request_canon if rec["rec"] == "probe" else canon)(rec)).hexdigest())
header=chain(dict(rec="header",schema="deephaul.log/0.2",episode_id=episode,run_id="kt1",seed_ref="fixture:stub",job_id="expert-fixture-stub",
    seed_commitment=state_hash(initial),world_attempt=0,config=asdict(initial.config),engine_git="abc123",numpy=np.__version__,
    python="3.12.3",agent=agent,initial_state_hash=state_hash(initial),initial_observation=E.observe(initial),
    started_utc="2026-11-20T10:00:00Z"),"0"*64)
log_rows=[header]
prev=header["hash"]
follow=initial
for action in ({"type":"scan"},{"type":"moves","seq":"DDDDD"}):
    next_,full=E.step(follow,action)
    pub=public_reply(full)
    observation=enrich_observation(E.observe(next_),pub)
    log_step=chain(dict(rec="step",i=next_.calls,runner=None,
        request_sha=sha256(request_canon(["play.act",dict(episode_id=episode,i=next_.calls,action=action)])).hexdigest(),tick_before=follow.tick,
        raw=request_canon({"action":action}).decode(),parsed=action,valid=True,reply_full=full,
        reply_public=pub,delta=full["d"],observation=observation,state_hash=state_hash(next_),
        obs_hash=obs_hash(observation),notes_sha=None,system_sha=None,user_sha=None,prompt_bytes=None,
        tokens=None,usage_missing=False,latency_ms=None,retries=0,model_reported=None,effort=None,exit_code=None,
        tool_attempts=None,overhead_tokens=None,quota=None,cred_rewritten=False,stdout_sha=None,attempts=[]),prev)
    log_rows.append(log_step)
    prev=log_step["hash"]
    follow=next_
log_final=chain(dict(rec="final",outcome=follow.outcome,tick=follow.tick,calls=follow.calls,haul=follow.rig.credits,
                     max_depth=follow.max_depth,ledger=json.loads(canon(asdict(follow.ledger))),
                     final_state_hash=state_hash(follow)),prev)
log_rows.append(log_final)
(DIR/"log_example.jsonl").write_bytes(b"\n".join(canon(r) for r in log_rows)+b"\n")
log_probe=chain(dict(rec="probe",**probe),log_step["hash"])
att_final=chain(dict(rec="attempt_final",reason="harness_error",detail="example timeout",calls=1,tick=6,
                     state_hash=log_rows[1]["state_hash"],attempts=[]),log_rows[1]["hash"])

events=[*printed["events"],*log_rows[-2]["reply_full"]["events"],scan["events"][0],
    dict(e="pickup",pos=[1,1],ore="h",mass=15),dict(e="cave",pos=[1,4],raw_dmg=20,dmg=18,rubble=[[1,3]]),
    dict(e="fall",pos=[1,5],dmg=8),dict(e="heat",y=78,ticks=2,raw_rate=9,dmg=18),
    dict(e="buy",item="hold",qty=1,cost=600,tier=1),dict(e="switch_bit",bit="auger"),
    dict(e="use",item="charge",dir="D",gained=0,wasted=0,cleared=4,ore_destroyed={"t":1}),
    dict(e="jettison",items={"h":1})]
unique_events={v["e"]:v for v in events}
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
for row in rpc_cases:
    vectors["rpc"].append(case(row["method"] + "-valid", row["valid"], {"valid": True, "result": row["result"]}))
    vectors["rpc"].append(case(row["method"] + "-invalid", row["invalid"], {"valid": False, "code": -32602}))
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

run_manifest = dict(schema="deephaul.run/0.2", run_id="kt1", rules_version=C.RULES_VERSION,
    engine_git="abc123", registry_sha=H, prereg_sha=H, numpy=np.__version__, python="3.12.3",
    started_utc=header["started_utc"], ended_utc="2026-11-20T10:01:00Z", ledger_sha=sha256(b"").hexdigest(), episodes=[
        dict(job_id=header["job_id"],metrics_sha=None,episode_id=episode,agent_tag="sha256:" + sha256(canon(agent)).hexdigest(),seed_ref=header["seed_ref"],variant="fog",mode="haul",
             rollout=None,log="log_example.jsonl",status="final",final_hash=log_final["hash"])],
    invocations=dict(stage_b_reserved=0,shared_reserved=0,preflight_reserved=0),
    reference_set_hash=None,seed_set_hash=H)
dump("run_manifest_example",run_manifest)
member = ["dev:000", 0, seed_commitment(0), 0]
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
