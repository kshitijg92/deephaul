import json
from pathlib import Path
import re
from typing import get_args

from deephaul.core import constants as C, types as T

directory = Path("deephaul/schemas")
schemas = {}
def write(name, schema):
    schemas[name] = schema
def ref(name):
    return {"$ref": name + ".schema.json"}
def one(*values):
    return {"oneOf": list(values)}
def enum(values):
    return {"enum": list(values)}
def lit(value):
    return {"const": value}
def pattern(expression):
    return {"type": "string", "pattern": expression}
def anchored(expression):
    return pattern("^" + expression + "$(?![\\s\\S])")
def obj(fields, optional=()):
    return {"type": "object", "properties": fields,
            "required": [key for key in fields if key not in optional], "additionalProperties": False}
def array(item, low=None, high=None, **kw):
    return {"type": "array", "items": item,
            **({"minItems": low} if low is not None else {}),
            **({"maxItems": high} if high is not None else {}), **kw}
def pair(*items):
    return array(False, len(items), len(items), prefixItems=list(items))
def integer(lo=None, hi=None):
    return {"type": "integer", **({"minimum": lo} if lo is not None else {}),
            **({"maximum": hi} if hi is not None else {})}
def number(lo=None, hi=None):
    return {"type": "number", **({"minimum": lo} if lo is not None else {}),
            **({"maximum": hi} if hi is not None else {})}
def nullable(item):
    return one(item, {"type": "null"})
def glyphmap(glyphs, value, full=False):
    return obj(dict.fromkeys(glyphs, value), () if full else glyphs)
def tagged(key, tag, fields=None, optional=()):
    return obj({key: lit(tag), **(fields or {})}, optional)
S = {"type": "string"}
B = {"type": "boolean"}
I, N, P = integer(), integer(0), integer(1)
U16 = integer(0, 65535)
SHA = anchored("[0-9a-f]{64}")
PREFIX_SHA = anchored("sha256:[0-9a-f]{64}")
EPISODE = anchored("e-[0-9a-f]{8}")
SEED = anchored("(?:dev:(?:0[0-9]{2}|1[01][0-9]|12[0-7])|heldout:H(?:0[0-9]{2}|1[0-8][0-9]|19[01])|fixture:[^\\s]+)")
Pos = pair(N, N)
Range = pair(N, N)
G, TERRAINS, BURNS = C.ORE_GLYPHS, C.TERRAIN_GLYPHS, C.TERRAIN_GLYPHS[2:8]
ORE, BIT, DIR = enum(G), enum(C.BITS), enum(get_args(T.Direction))
MODE, VARIANT = enum(get_args(T.Mode)), enum(get_args(T.Variant))
OUTCOME = enum(get_args(T.Outcome))
TERMINAL = enum(get_args(T.Outcome)[1:])
PLAN_ID = anchored(r"p-(?:(?!0000)[0-9]{4}|[1-5][0-9]{4}|6[0-4][0-9]{3}|65[0-4][0-9]{2}|655[0-2][0-9]|6553[0-5])")
RUN_ID = anchored("[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
UTC = anchored(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])T(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|\+00:00)")
U64 = integer(0, (1 << 64) - 1)
PROBE_SEQ = anchored("[UDLR]{0,12}")
SEQ = anchored("[UDLR]*")
PROFILE = enum(C.PROFILES)
items = {**glyphmap(G, P), "minProperties": 1, "maxProperties": 6}
options = {"confirm": B, "objective": enum(("fuel", "ticks")), "avoid_flagged": B}
commit = {"plan_id": PLAN_ID, "confirm": lit(True)}
action = [
    tagged("type", "move_to", {"x": N, "y": N, **options}, options),
    tagged("type", "move_to", commit),
    tagged("type", "return_to_base", options, options),
    tagged("type", "return_to_base", commit),
    tagged("type", "moves", {"seq": anchored("[UDLR]{1,64}")}),
    tagged("type", "scan"),
    tagged("type", "sell", {"items": items}, ("items",)),
    tagged("type", "buy", {"item": enum(C.LINES + C.BITS[1:])}),
    tagged("type", "buy", {"item": enum(C.ITEMS + ("refuel", "repair")), "qty": P}, ("qty",)),
    tagged("type", "use", {"item": lit("charge"), "dir": DIR}),
    tagged("type", "use", {"item": enum(("fuel_cell", "repair_kit", "recall"))}),
    tagged("type", "jettison", {"items": items}),
    tagged("type", "end_run"),
    tagged("type", "switch_bit", {"bit": BIT}),
]
write("action", one(*action))
write("envelope", obj({"action": ref("action"), "notes": {**S, "maxLength": 2000}}, ("notes",)))
write("config", obj(dict(rules_version=lit(C.RULES_VERSION), profile=PROFILE, mode=MODE,
                         variant=VARIANT, tick_budget=P, call_cap=integer(1, 65535),
                         obs_format=enum(get_args(T.ObsFormat)), view_radius=N,
                         action_set=enum(get_args(T.ActionSet)))))
write("delta", obj(dict(ticks=N, fuel=I, hull=I, credits=I, cargo=glyphmap(G, {**I, "not": lit(0)}),
                        pos=pair(Pos, Pos))))
learned_fields = dict(price=glyphmap(G, N), burn=glyphmap(BURNS, N),
                      dmg=glyphmap(("gas", "cave"), N), heat_rate=N,
                      assay=obj(dict(price=glyphmap(G, Range), burn=glyphmap(BURNS, Range))))
write("learned", obj(learned_fields, learned_fields))
write("sale_line", obj(dict(ore=ORE, units=P, unit_prices=array(N, 1), credits=N)))
events = {
    "move": dict(pos=Pos, ticks=N, fuel=N),
    "dig": dict(pos=Pos, terrain=enum(TERRAINS[2:9]), ticks=N, fuel=N, burn=N),
    "pickup": dict(pos=Pos, ore=ORE, mass=N),
    "gas": dict(pos=Pos, raw_dmg=N, dmg=N),
    "cave": dict(pos=Pos, raw_dmg=N, dmg=N, rubble=array(Pos, 0, 2)),
    "fall": dict(pos=Pos, dmg=N),
    "heat": dict(y=N, ticks=P, raw_rate=N, dmg=N),
    "scan": dict(tiles_read=N, positive=N, revealed=N),
    "sell": dict(market=enum(("surface", "depot")), lines=array(ref("sale_line")), credits=N),
    "buy": dict(item=enum(C.LINES + C.BITS[1:] + C.ITEMS + ("refuel", "repair")),
                qty=P, cost=N, tier=nullable(integer(1, 4))),
    "switch_bit": dict(bit=BIT),
    "use": dict(item=enum(C.ITEMS), dir=nullable(DIR), gained=N, wasted=N, cleared=N, ore_destroyed=glyphmap(G, P)),
    "jettison": dict(items=items),
    "arrive": dict(pos=Pos),
    "end": dict(outcome=TERMINAL),
}
event_schemas = [tagged("e", key, fields) for key, fields in events.items()]
write("event", one(*event_schemas))
more = tagged("e", "more", {"count": integer(2)})
receipt_fields = dict(kind=lit("result"), action=nullable(enum(get_args(T.ActionType))), executed=N,
                      interrupted=nullable(enum(get_args(T.Interrupt))), d=ref("delta"),
                      learned=ref("learned"), revealed_tiles=N)
for suffix, event_array in (
    ("full", array(ref("event"))),
    ("public", one(array(ref("event"), 0, 40),
                   pair(*[ref("event")] * 39, more))),
):
    def receipt(ok, error):
        return obj({**receipt_fields, "ok": lit(ok), "error": error, "events": event_array})
    write("receipt_" + suffix, one(receipt(True, lit(None)), receipt(False, enum(get_args(T.Error)))))
    write("reply_" + suffix, one(ref("preview"), ref("receipt_" + suffix)))
estimate = dict(target=Pos, steps=N, seq=SEQ, est_ticks=obj(dict(lo=N, hi=N)),
                est_fuel=obj(dict(lo=N, mid=N, hi=N)), est_heat_dmg=obj(dict(lo=N, hi=N)),
                unknown_tiles=N, flagged_tiles=N, ore_on_path=glyphmap(G, P), mass_after=N,
                warnings=array(enum(get_args(T.Warning)), 0, 5, uniqueItems=True))
write("plan_estimate", obj(estimate))
preview = dict(ok=lit(True), kind=lit("preview"), plan_id=PLAN_ID, **estimate)
write("preview", one(obj(preview), obj(dict(preview, end=tagged("e", "end", {"outcome": TERMINAL}),
                                            cargo_lost=glyphmap(G, P)))))
write("status", obj({
    **dict.fromkeys(("tick", "tick_budget", "calls_used", "call_cap", "depth", "fuel",
                     "fuel_cap", "hull", "hull_cap", "cargo_mass", "cargo_cap", "credits"), N),
    "armour_pct": integer(60, 100), "pos": Pos, "at_base": B, "outcome": OUTCOME,
    "cargo": glyphmap(G, N, True), "sold_surface": glyphmap(G, N, True),
    "tiers": glyphmap(C.LINES, integer(0, 4), True),
    "bits": obj(dict(owned=array(BIT, 1, 4, uniqueItems=True), active=BIT)),
    "items": glyphmap(C.ITEMS, N, True), "prices": glyphmap(G, Range, True),
    "burn": glyphmap(BURNS, Range, True), "surface_market_pct": glyphmap(G, integer(40, 100), True),
    "damage_seen": obj(dict(gas=nullable(N), cave=nullable(N))), "heat_rate_seen": nullable(N),
}))
glyph_pattern = anchored("[" + re.escape(TERRAINS) + "]+")
obs_fields = dict(schema=lit("deephaul.obs/0.2"), profile=PROFILE, mode=MODE, variant=VARIANT,
                  status=ref("status"), last_receipt=nullable(ref("reply_public")),
                  known_terrain=array(glyph_pattern), scan_tot={"type": "object", "additionalProperties": False,
                  "patternProperties": {"^(?:0|[1-9][0-9]*)$(?![\\s\\S])": array(U16)}},
                  ores=array(pair(N, N, ORE)), hz=array(pair(N, N, P, U16)))
geometry = {}
for prof in C.PROFILES.values():
    geometry.setdefault((prof.width, prof.height), []).append(prof.name)
schemas["config"]["allOf"] = [
    {"if": {"properties": {"profile": enum(names)}},
     "then": {"properties": {"view_radius": integer(0, max(w, h))}}}
    for (w, h), names in geometry.items()
]
geometry_rules = []
for (w, h), names in geometry.items():
    col, row = integer(0, w-1), integer(0, h-1)
    geometry_rules.append({
        "if": {"properties": {"profile": enum(names)}, "required": ["profile"]},
        "then": {"properties": {
            "known_terrain": array({**glyph_pattern, "minLength": w, "maxLength": w}, h, h),
            "scan_tot": obj({str(y): array(U16, w, w) for y in range(h)}, tuple(str(y) for y in range(h))),
            "ores": array(pair(col, row, ORE)), "hz": array(pair(col, row, P, U16)),
            "view_tiles": array(pair(col, row, enum(TERRAINS), nullable(ORE), U16, U16)),
        }},
    })
write("observation", {**one(obj({**obs_fields, "view": S}),
                           obj({**obs_fields, "view_tiles": array(pair(N, N, enum(TERRAINS), nullable(ORE), U16, U16))})),
                      "allOf": geometry_rules})
question_names = get_args(T.Question)
write("probe_payload", obj(dict(schema=lit("deephaul.probe/0.2"), seq=PROBE_SEQ, questions=lit(list(question_names)))))
probe_answer = dict(fuel_to_surface=number(0), p_hazard=number(0, 1), hold_value=number(0))
write("probe_answer", obj(probe_answer))
write("probe_truth", obj(dict(fuel_to_surface=nullable(N), fuel_reason=nullable(enum(("no_route", "bound"))),
                             hazard_on_path=enum((0, 1)), hold_value=N)))
write("tokens", obj(dict.fromkeys(("in", "out", "cached_in", "reasoning"), nullable(N))))
window = obj(dict(used_pct=number(0, 100), reset_utc=nullable(UTC)))
write("quota", obj(dict(five_hour=nullable(window), seven_day=nullable(window))))
attempts_fields = dict(invocation_id=N, attempt=N, started_utc=UTC, model_reported=nullable(S), user_sha=SHA,
                       outcome=enum(("ok", "crash", "timeout", "transport", "acceptance", "refusal",
                                     "tool_attempt", "model_changed", "quota")),
                       error=nullable(S), exit_code=nullable(I), stdout_sha=nullable(SHA),
                       tokens=nullable(ref("tokens")), latency_ms=N,
                       reservation=enum(("action", "probe", "shared", "preflight")))
write("cli_attempt", obj(attempts_fields))
attempts = array(ref("cli_attempt"))
provenance_fields = dict(raw=S, stdout_sha=SHA, valid=B, notes_sha=SHA, system_sha=SHA, user_sha=SHA, prompt_bytes=N,
                         effort=S, exit_code=I, tool_attempts=lit(0), overhead_tokens=nullable(I),
                         quota=nullable(ref("quota")), cred_rewritten=B, tokens=nullable(ref("tokens")),
                         usage_missing=B, latency_ms=N, retries=N, model_reported=S, attempts=attempts)
failure = obj(dict(error=enum(("timeout", "crash", "exception", "bad_json")),
                   raw=nullable(S), bytes_sha=nullable(SHA)))
provenance_fields["runner"] = lit(None)
cli_provenance = {**obj(provenance_fields), "allOf": [
    {"if": {"properties": {"tokens": lit(None)}}, "then": {"properties": {"usage_missing": lit(True)}},
     "else": {"properties": {"usage_missing": lit(False)}}}]}
synthetic = {key: lit(None) for key in provenance_fields}
synthetic.update(raw=S, valid=B, runner=nullable(failure), usage_missing=lit(False),
                 cred_rewritten=lit(False), retries=lit(0), attempts=lit([]))
write("call_provenance", one(cli_provenance, obj(synthetic)))
agents = {
    "llm_step": dict(cli=S, cli_version=S, cli_sha256=SHA, model=S, effort=S, argv=array(S),
                     environment_keys=array(S), config_sha=SHA, tools_disabled_evidence_sha=SHA,
                     prompt_template_sha=SHA, rules_sha=SHA, actions_sha=SHA, system_sha=SHA, canary_run_id=RUN_ID),
    "controller": dict(name=S, policy_sha256=SHA, author=obj(dict(vendor=S, model=S))),
    "script": dict(name=enum(("random", "dive", "greedy", "expert")), config_sha256=nullable(SHA), rollout=nullable(N)),
    "frp": dict(bundle_sha256=SHA, config_sha256=SHA),
    "planner": dict(name=enum(("P_A", "P_B")), phase=enum(("cold", "polish", "audit", "rescue")),
                    objective=MODE, budget_s=number(0), search_seed=U64, code_sha256=SHA),
    "diagnostic": dict(base=enum(("expert", "frp")), oracle=enum(("rules", "rules+hazards", "map", "singleton")),
                       config_sha256=SHA),
    "native": dict(cli=S, model=S),
}
write("agent", one(*(tagged("kind", kind, fields) for kind, fields in agents.items())))
write("ledger", obj({**dict.fromkeys(("fuel_burned", "fuel_added", "fuel_wasted", "hull_lost", "hull_restored",
                                      "credits_earned", "credits_spent"), N),
                     **dict.fromkeys(("ore_mined", "ore_sold", "ore_jettisoned", "ore_blasted", "ore_lost"),
                                     array(N, 6, 6))}))
def log_record(kind, fields):
    return tagged("rec", kind, {**fields, "prev": lit("0" * 64) if kind == "header" else SHA, "hash": SHA})
write("log_header", log_record("header", dict(schema=lit("deephaul.log/0.2"), episode_id=EPISODE,
        run_id=RUN_ID, job_id=S, seed_ref=SEED, seed_commitment=PREFIX_SHA, world_attempt=integer(0, 7), config=ref("config"),
        engine_git=S, numpy=S, python=S, agent=ref("agent"), initial_state_hash=PREFIX_SHA,
        initial_observation={"allOf": [ref("observation"), {"properties": {"last_receipt": lit(None)}}]}, started_utc=UTC)))
step_body = dict(i=P, request_sha=SHA, tick_before=N, parsed=nullable(ref("action")),
                 reply_full=ref("reply_full"), reply_public=ref("reply_public"), delta=ref("delta"),
                 observation=ref("observation"), state_hash=PREFIX_SHA, obs_hash=PREFIX_SHA)
cli_step = log_record("step", {**step_body, **provenance_fields})
cli_step["allOf"] = cli_provenance["allOf"]
write("log_step", one(cli_step, log_record("step", {**step_body, **synthetic})))
write("probe_record", obj(dict(i=P, tick=N, seq=PROBE_SEQ, payload=ref("probe_payload"),
        user_sha=nullable(SHA), raw=nullable(S), answers=nullable(obj({k: nullable(v) for k,v in probe_answer.items()})),
        truth=ref("probe_truth"), scores=obj(dict(fuel_rel_err=nullable(number(0, 1)), brier=number(0, 1),
        log_loss=number(0), value_rel_err=nullable(number(0, 1)), malformed=array(enum(question_names), 0, 3, uniqueItems=True))),
        tokens=nullable(ref("tokens")), attempts=attempts)))
write("log_probe", log_record("probe", schemas["probe_record"]["properties"]))
write("log_final", log_record("final", dict(outcome=TERMINAL, tick=N, calls=N, haul=N, max_depth=N,
        ledger=ref("ledger"), final_state_hash=PREFIX_SHA)))
write("log_attempt_final", log_record("attempt_final", dict(reason=enum(("harness_error", "aborted")),
        detail=S, calls=N, tick=N, state_hash=PREFIX_SHA, attempts=attempts)))
write("log", one(*(ref("log_" + kind) for kind in ("header", "step", "probe", "final", "attempt_final"))))
write("run_manifest", obj(dict(schema=lit("deephaul.run/0.2"), run_id=RUN_ID, rules_version=lit(C.RULES_VERSION),
        engine_git=S, prereg_sha=SHA, numpy=S, python=S, started_utc=UTC, ended_utc=UTC,
        ledger_sha=SHA, episodes=array(obj(dict(job_id=S, metrics_sha=nullable(SHA), episode_id=EPISODE, agent_tag=PREFIX_SHA, seed_ref=SEED, variant=VARIANT, mode=MODE,
                                rollout=nullable(N), log=S, status=enum(("final", "harness_error", "aborted")),
                                final_hash=SHA))),
        invocations=obj(dict(stage_b_reserved=N, shared_reserved=N, preflight_reserved=N)),
        reference_set_hash=nullable(SHA), seed_set_hash=SHA)))
curve = obj(dict(cpu_s=number(0), work_units=N, haul=N, arrival_tick=nullable(P)))
plan = dict(objective=MODE, arrived=B, outcome=OUTCOME, haul=N, arrival_tick=nullable(P), calls=N,
            initial_state_hash=PREFIX_SHA, config_hash=SHA, cpu_s=number(0), work_units=N,
            code_hash=SHA, world_hash=SHA, cpu_model=S, schedule=enum(("standard", "audit")),
            checkpoint_parent_sha=nullable(SHA), search_seed=U64, checkpoint_id=nullable(SHA), curve=array(curve))
write("plan_result", obj(dict(plan, actions=array({"allOf": [ref("action"), {"properties": {
    "type": enum(("moves", "scan", "buy", "sell", "switch_bit", "use", "jettison", "end_run"))}}]}))))
planner_run = obj(dict(planner=enum(("P_A", "P_B")), phase=agents["planner"]["phase"], objective=MODE,
                       budget_s=number(0), search_seed=U64, result=obj(plan), log=S, log_final_hash=SHA,
                       job_id=S, schedule=plan["schedule"], replay_hashes=obj(dict(fog=SHA, full=SHA)),
                       checkpoint_parent_sha=nullable(SHA)))
logical_ref = anchored("(?:dev:(?:0[0-9]{2}|1[01][0-9]|12[0-7])|heldout:H(?:0[0-9]{2}|1[0-8][0-9]|19[01]))")
lp = obj(dict(width=P, height=P, depot_row=P, tick_budget=P, call_cap=P,
              ore_cells=array(pair(N, N, integer(2, 7), integer(1, 6))),
              burn=array(P, 6, 6), hold_caps=array(P, 5, 5), hold_costs=array(N, 5, 5),
              gate_cost=N, cell_price=P, cell_fuel=P, initial_fuel=N, initial_credits=N))
ub_inputs = obj(dict(ore_counts=array(N, 6, 6), prices=array(N, 6, 6), reset_hash=PREFIX_SHA,
                     constants_hash=SHA, inputs_sha=SHA, certificate_sha=nullable(SHA), lp=nullable(lp)))
qualification = one(obj(dict(status=enum(("pending", "ok")), reason=lit(None))),
                    obj(dict(status=lit("reference_failed"), reason=S)))
source = one(tagged("kind", "planner", {"index": N}),
             tagged("kind", "nonportable", dict(job_id=S, variant=VARIANT, final_hash=SHA)))
slot = obj(dict(logical_ref=logical_ref, source_index=N, seed_commitment=PREFIX_SHA, world_attempt=integer(0, 7),
                config_hash=SHA, planner_runs=array(planner_run), h_cold=nullable(N),
                h_rand=nullable(obj(dict(fog=number(0), full=number(0)))),
                ub_market=nullable(N), ub_list=nullable(N), ub_transport=nullable(N),
                ub_inputs=nullable(ub_inputs), a_ref=nullable(P),
                a_ref_reason=nullable(enum(("not_scheduled","no_sprint_reference"))),
                qualification=qualification, h_ref=nullable(N), ref_source=nullable(source),
                ref_frozen_hash=nullable(SHA), exposed=B))
evidence = obj(dict(membership_sha=SHA, tiny_report_sha=SHA, independence_sha=SHA, certification_sha=nullable(SHA),
                    reached_slots=array(logical_ref), cold_violations_A=array(logical_ref), cold_violations_B=array(logical_ref),
                    uncovered=array(obj(dict(logical_ref=logical_ref, job_id=S, variant=VARIANT, final_hash=SHA, haul=N))),
                    trajectories=array(S)))
write("seed_manifest", obj(dict(schema=lit("deephaul.manifest/0.2"), salt_commitment=nullable(PREFIX_SHA),
        rows=array(slot), candidates_used=N, membership_sha=SHA, parent_sha=nullable(SHA), reference_evidence=nullable(evidence),
        rejections=array(obj(dict(source_index=N, reason=lit("UnsolvableSeed")))))))
rng_state = obj(dict(bit_generator=lit("PCG64"), state=obj(dict(state=integer(0,(1<<128)-1), inc=integer(0,(1<<128)-1))),
                     has_uint32=enum((0, 1)), uinteger=integer(0,(1<<32)-1)))
episode = dict(episode_id=EPISODE)
act = dict(**episode, i=P, action=True)
obs_result = dict(**episode, observation=ref("observation"))
act_result = obj(dict(reply=ref("reply_public"), observation=ref("observation"), done=B, outcome=OUTCOME))
truth_fields = dict(rules=obj(dict(price=glyphmap(G, N, True), burn=glyphmap(BURNS, N, True),
                                   gas_dmg=N,cave_dmg=N,gas_mult_pct=N,cave_mult_pct=N,heat_rate=N)),
                    hazards=array(pair(N, N, enum(("gas", "unstable")))),
                    map=obj(dict(terrain=array(glyph_pattern), ores=array(pair(N, N, ORE)),
                                 veins=array(pair(N, N, integer(1,12))))))
rpc = {
    "session.hello": (obj({}), obj(dict(protocol=lit("dh-rpc/0.2"), engine=S, rules=lit(C.RULES_VERSION)))),
    "episode.start": (obj(dict(run_id=RUN_ID, job_id=S, config=ref("config"), seed_ref=SEED, agent=ref("agent"),
                           baseline_rollout=integer(0,7)), ("baseline_rollout",)),
                      obj(dict(**obs_result, baseline_rng_state=rng_state), ("baseline_rng_state",))),
    "episode.resume": (obj(dict(run_id=RUN_ID, **episode)), obj(dict(**obs_result, calls=N, done=B, notes={**S, "maxLength": 2000}, history=array(ref("reply_public"), 0, 12)))),
    "play.act": (obj(act), act_result),
    "harness.act": (obj(dict(**act, provenance=ref("call_provenance"))), act_result),
    "harness.probe_truth": (obj(dict(**episode, seq=PROBE_SEQ)), ref("probe_truth")),
    "harness.log_probe": (obj(dict(**episode, record=ref("probe_record"))), obj(dict(ok=lit(True)))),
    "harness.state_hash": (obj(episode), obj(dict(hash=PREFIX_SHA))),
    "harness.reveal_truth": (obj(dict(**episode, what=array(enum(truth_fields), 1, 3, uniqueItems=True))),
                             {**obj(truth_fields, truth_fields), "minProperties": 1}),
    "harness.abort": (obj(dict(**episode, reason=enum(("harness_error", "aborted")), detail=S, attempts=attempts)), obj(dict(ok=lit(True)))),
    "episode.finalize": (obj(episode), obj(dict(outcome=TERMINAL, haul=N, ticks=N, calls=N, max_depth=N, log=S, final_hash=SHA))),
}
rpc_id = I
for method, (params, result) in rpc.items():
    slug = "rpc_" + method.replace(".", "_")
    write(slug + "_request", obj(dict(jsonrpc=lit("2.0"), id=rpc_id, method=lit(method), params=params)))
    write(slug + "_result", obj(dict(jsonrpc=lit("2.0"), id=rpc_id, result=result)))
write("rpc_request", one(*(ref("rpc_" + method.replace(".", "_") + "_request") for method in rpc)))
write("rpc_act_ingress", one(*(obj(dict(jsonrpc=lit("2.0"), id=rpc_id, method=lit(method),
    params=obj(dict(params["properties"], action=True)))) for method, (params, _) in rpc.items()
    if method in ("play.act", "harness.act"))))
write("rpc_result", {"anyOf": [ref("rpc_" + method.replace(".", "_") + "_result") for method in rpc]})
errors = {-32700: "parse error", -32600: "invalid request", -32601: "unknown method",
          -32602: "bad params", -32001: "forbidden method for this role", -32002: "unknown episode",
          -32003: "episode still running", -32004: "episode aborted"}
write("rpc_error", obj(dict(jsonrpc=lit("2.0"), id=nullable(I),
        error={**obj(dict(code=enum(errors), message=S)), "allOf": [
            {"if": {"properties": {"code": lit(code)}}, "then": {"properties": {"message": lit(label)}}}
            for code, label in errors.items()]})))
write("rpc_response", one(ref("rpc_result"), ref("rpc_error")))
info = obj(dict(mode=MODE, variant=VARIANT, profile=PROFILE, action_set=enum(get_args(T.ActionSet)), width=P, height=P, tick_budget=P, call_cap=integer(1, 65535),
               rules_version=lit(C.RULES_VERSION), oracle=truth_fields["rules"], baseline_rng_state=rng_state),
           ("oracle", "baseline_rng_state"))

info["properties"]["oracle"] = {**obj(truth_fields, truth_fields), "minProperties": 1}
info["allOf"] = [{"if": {"properties": {"profile": enum(names)}}, "then": {"properties": {"width": lit(w), "height": lit(h)}}} for (w,h), names in geometry.items()]
runner = {"reset": (dict(info=info), lit(None)),
          "act": (dict(obs=ref("observation")), nullable(ref("action"))),
          "probe": (dict(obs=ref("observation"), probe=ref("probe_payload")), nullable(obj({key: True for key in probe_answer}, probe_answer)))}
for method,(params,result) in runner.items():
    write("runner_" + method + "_request", obj(dict(id=I, method=lit(method), params=obj(params))))
    write("runner_" + method + "_response", one(obj(dict(id=I, result=result, error=lit(None))),
                            obj(dict(id=I,result=lit(None), error=enum(("timeout", "crash", "exception", "bad_json"))))))
write("runner_request", one(*(ref(f"runner_{m}_request") for m in runner)))
write("runner_response", {"anyOf": [ref(f"runner_{m}_response") for m in runner]})

artifacts = {"type": "object", "additionalProperties": False,
             "patternProperties": {"^[\\s\\S]*$": obj(dict(path=S, sha256=SHA))}}
write("phase_job", obj(dict(phase=integer(0, 5),
        operation=enum(("dev", "qualify", "preflight", "author", "acceptance", "a7", "polish", "clause1", "stage_b", "report")),
        run_dir=S, inputs=artifacts, output_path=S)))
write("phase_result", obj(dict(status=enum(("ok", "blocked", "error")), reason=nullable(S),
        outputs=artifacts, next=enum(("none", "extend_k1", "run_stage_b", "finish")))))

for name, schema in schemas.items():
    package_id = f"deephaul.{name}/0.2"
    (directory / f"{name}.schema.json").write_text(json.dumps(
        {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": package_id, **schema},
        indent=2, ensure_ascii=False) + "\n")
