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
commit = {"plan_id": ref("plan_id"), "confirm": lit(True)}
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
write("config", obj(dict(rules_version=enum(C.RULES_VERSIONS), profile=PROFILE, mode=MODE,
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
preview = dict(ok=lit(True), kind=lit("preview"), plan_id=ref("plan_id"), **estimate)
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
attempts = array({"allOf": [ref("cli_attempt"), {"properties": {"user_sha": SHA}}]})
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
                     prompt_template_sha=SHA, rules_sha=SHA, actions_sha=SHA, system_sha=SHA, canary_run_id=nullable(RUN_ID)),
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

# Wave-0 evidence contracts. Reuse the very same roots in manifests, spools and RPC.
def require(fields, **extra):
    fields["properties"].update(extra)
    fields["required"].extend(extra)


nonempty = {**S, "minLength": 1}
six = array(N, 6, 6)
status = enum(("OPTIMAL", "NO_ARRIVAL", "UNKNOWN"))
grant = enum(("action", "probe", "shared", "preflight"))
purpose = enum(("step", "probe", "setup", "smoke", "canary", "positive_control", "quota_calibration"))
projection = enum(("rules", "rules+hazards", "map", "singleton"))
write("plan_id", PLAN_ID)
write("recorded_probe_answer", obj({k: nullable(v) for k,v in probe_answer.items()}))
write("probe_scores", obj(dict(fuel_rel_err=nullable(number(0,1)), brier=number(0,1),
      log_loss=number(0), value_rel_err=number(0,1), malformed=array(enum(question_names),0,3,uniqueItems=True))))
forecasts = dict(prior_forecast=ref("recorded_probe_answer"), expert_forecast=ref("recorded_probe_answer"))
record = schemas["probe_record"]
record["properties"].update(answers=nullable(ref("recorded_probe_answer")), scores=ref("probe_scores"))
require(record, **forecasts)
write("log_probe", log_record("probe", record["properties"]))
schemas["runner_probe_response"]["oneOf"][0]["properties"]["result"] = nullable({"type":"object"})
require(rpc["episode.resume"][1], last_probe_i=nullable(N))
require(schemas["run_manifest"], registry_sha=SHA)

attempts_fields.update(invocation_id=P, attempt=P, user_sha=nullable(SHA))
interrupted = dict(attempts_fields, outcome=lit("interrupted"), error=lit("interrupted"))
interrupted.update(dict.fromkeys(("started_utc","model_reported","exit_code","stdout_sha","tokens","latency_ms"),lit(None)))
write("cli_attempt", one(obj(attempts_fields), obj(interrupted)))
reserve = tagged("rec","reserve",dict(invocation_id=P,reserved_utc=UTC,reservation=grant,purpose=purpose,
    vendor=S,account=S,job_id=nullable(nonempty),seed_ref=nullable(SEED),i=nullable(P),attempt=P,
    system_sha=nullable(SHA),user_sha=nullable(SHA)))
reserve["allOf"] = [{"if":{"properties":{"purpose":enum(("step","probe"))}},
                     "then":{"properties":dict(job_id=nonempty,seed_ref=SEED,i=P,system_sha=SHA,user_sha=SHA)}}]
finish = tagged("rec","finish",dict(invocation_id=P,attempt=ref("cli_attempt"),
    system_bytes=nullable(N),user_bytes=nullable(N),delivered_system_sha=nullable(SHA),
    delivered_user_sha=nullable(SHA),evidence_sha=nullable(SHA)))
finish["allOf"] = [{"if":{"properties":{part+"_bytes":lit(None)}},
                    "then":{"properties":{"delivered_"+part+"_sha":lit(None)}},
                    "else":{"properties":{"delivered_"+part+"_sha":SHA}}} for part in ("system","user")]
write("invocation_record",one(reserve,finish))
accepted = one(tagged("method","harness.act",dict(params=rpc["harness.act"][0])),
               tagged("method","probe.answer",dict(params=obj(dict(raw=nullable(S),tokens=nullable(ref("tokens")))))))
write("completion_spool",obj(dict(finish=finish,accepted=nullable(accepted))))
write("pending_call",obj(dict(job_id=nonempty,episode_id=EPISODE,kind=enum(("step","probe")),i=P,
    system_sha=SHA,user_sha=SHA,notes=S,invocation_ids=array(P,uniqueItems=True),active_ms=N,active_since=nullable(UTC),
    paused_until=nullable(UTC),accepted=nullable(accepted),forecasts=nullable(obj(forecasts)),pending_probe=nullable(ref("probe_record")))))
write("pending_probe",obj(dict(i=N,seq=PROBE_SEQ,**forecasts,answer_raw=nullable(S),answer_ready=B,
                               record=nullable(ref("probe_record")))))

write("job_row",obj(dict(job_id=nonempty,phase=integer(0,5),agent=ref("agent"),agent_tag=PREFIX_SHA,
    seed_ref=SEED,seed_commitment=PREFIX_SHA,config=ref("config"),rollout=nullable(integer(0,7)),
    grant=one(tagged("kind","ordinary"),tagged("kind","random",dict(rollout=integer(0,7))),
              tagged("kind","diagnostic",dict(bundle_sha=SHA,projection=projection))),
    launcher_key=nullable(SHA),canary_run_id=nullable(RUN_ID),
    purpose=enum("policy qualification planner planner_replay tiny a1 a4 acceptance tuning diagnostic preflight stage_b".split()),
    replay_of=nullable(nonempty))))
write("job_registry",obj(dict(schema=lit("deephaul.job_registry/0.2"),run_id=RUN_ID,phase=integer(0,5),
                                parent_sha=nullable(SHA),prereg_sha=nullable(SHA),rows=array(ref("job_row")))))
write("grant_evidence",obj(dict(job_id=nonempty,bundle_sha=SHA,projection=projection,
    reads=array(obj(dict(state_hash=PREFIX_SHA,what=array(enum(truth_fields),1,3,uniqueItems=True),result_sha=SHA))),init_sha=SHA)))
write("launcher_key",obj(dict(account=nullable(S),os_user=nonempty,harness_git=nonempty,argv=array(S),
    model=nullable(S),effort=nullable(S),**dict.fromkeys(
    "os_image_sha environment_sha prompt_delivery_sha harness_sha server_sha sandbox_sha adapter_sha cli_sha bundle_sha".split(),nullable(SHA)))))
write("canary_binding",obj(dict(canary_run_id=RUN_ID,launcher_key=SHA,passed=B,completed_utc=UTC)))
write("canary_renewal",obj(dict(job_id=nonempty,first_invocation_id=P,launcher_key=SHA,canary_run_id=RUN_ID)))
write("controller_registration",one(obj(dict(controller_track=lit("enabled"),controller_reason=lit(None))),
    obj(dict(controller_track=lit("omitted_controller_outage"),controller_reason=nonempty))))
write("q10_decision",obj(dict(question=lit("Q-10"),gating_scope=enum(("durable","all paid")))))

# The result envelope has no operation field. Validate it jointly with its job at dispatch.
operations = (
    ((0,), "dev", "authority registry", "seeds evidence", "none"),
    ((0,), "acceptance", "authority registry seeds evidence", "acceptance", "none"),
    ((0,4,5), "polish", "authority registry seeds jobs evidence", "seeds evidence", "none"),
    ((0,), "a7", "authority registry seeds jobs evidence", "a7", "none"),
    ((0,), "preflight", "authority registry a7 release", "preflight", "none"),
    ((0,), "author", "authority registry preflight", "controllers", "none"),
    ((2,4), "qualify", "study registry seeds", "seeds evidence", "none"),
    ((4,5), "clause1", "study registry seeds jobs evidence", "decision", "extend_k1 run_stage_b finish"),
    ((5,), "stage_b", "study registry seeds authorization preflight", "jobs evidence", "none"),
    ((5,), "report", "study registry seeds jobs evidence decision", "report", "finish"),
)
artifact = obj(dict(path=S,sha256=SHA))
def named(keys):
    return obj(dict.fromkeys(keys.split(),artifact))
def phase_result(status, reason, outputs, next_values):
    return obj(dict(status=lit(status),reason=reason,outputs=named(outputs),next=enum(next_values.split())))
jobs, results = [], []
for phases, op, inputs, outputs, nexts in operations:
    job = obj(dict(phase=enum(phases),operation=lit(op),run_dir=S,inputs=named(inputs),output_path=S))
    jobs.append(job)
    outcomes = [phase_result("ok",lit(None),outputs,nexts),phase_result("error",nonempty,"","none"),
                phase_result("blocked",nonempty,"","none")]
    if op == "a7":
        outcomes.append(phase_result("blocked",lit("a7_hold"),"a7","none"))
        outcomes[2]["properties"]["reason"] = {**nonempty, "not":lit("a7_hold")}
    write("phase_result_"+op,one(*outcomes))
    results.append(ref("phase_result_"+op))
write("phase_job",one(*jobs))
write("phase_result",{"anyOf":results})
write("phase_evidence",obj(dict(schema=lit("deephaul.phase_evidence/0.2"),
    kind=enum("evidence acceptance a7 release preflight controllers decision report".split()),
    files=array(obj(dict(name=nonempty,path=S,sha256=SHA))))))
nexts = enum(("extend_k1","run_stage_b","finish"))
basis = obj(dict(run_id=RUN_ID,phase=enum((4,5)),study_sha=SHA,registry_sha=SHA,seeds_sha=SHA,jobs_sha=SHA,
                 evidence_sha=SHA,ref_frozen_hash=nullable(SHA),next=nexts))
basis["allOf"] = [{"if":{"properties":{"next":lit("run_stage_b")}},"then":{"properties":{"ref_frozen_hash":SHA}}}]
write("decision_basis",basis)

write("plan_summary",obj(plan))
write("replay",obj(dict(job_id=nonempty,log=S,final_hash=SHA,initial_state_hash=PREFIX_SHA,config_hash=SHA)))
planner = dict(planner_run["properties"])
del planner["replay_hashes"]
planner.update(result=ref("plan_summary"),cpu_s_total=number(0),work_units_total=N,work_units_this_run=N,
               replays=obj(dict(fog=ref("replay"),full=ref("replay"))))
write("planner_run",obj(planner))
slot["properties"]["planner_runs"] = array(ref("planner_run"))
require(slot,cold_jobs=nullable(obj(dict.fromkeys(("pa_standard","pb_standard","pa_retained","pb_retained"),nonempty))))
write("bound_start",obj(dict(y=N,credits=N,cargo=six,sold_surface=six,hold_tier=N,shield_tier=N)))
require(ub_inputs,start=nullable(ref("bound_start")))
write("ub_inputs",ub_inputs)
slot["properties"]["ub_inputs"] = nullable(ref("ub_inputs"))
write("audit_source",obj(dict(run_id=RUN_ID,manifest_sha=SHA,registry_sha=SHA,authority_sha=SHA)))
require(evidence,audit_source=ref("audit_source"),reset_audit_sha=nullable(SHA))

def state_array(dtype):
    return obj(dict(dtype=lit(dtype),shape=pair(N,N),values=array(
        {"u1":integer(0,255),"u2":U16,"i2":integer(-32768,32767)}[dtype])))
rig = obj(dict(x=N,y=N,fuel=N,hull=N,credits=N,cargo=six,tiers=array(N,5,5),bits_owned=N,bit_active=N,items=array(N,4,4)))
rules = obj(dict(price=six,burn=six,**dict.fromkeys(("gas_dmg","cave_dmg","gas_mult_pct","cave_mult_pct","heat_rate"),N)))
world = obj(dict(**dict.fromkeys(("terrain0","ore0","hazard0","vein_id0"),state_array("u1")),
                 rules=rules,spine=state_array("i2"),noise_key=U64,attempt=N))
know = obj(dict(terrain_k=state_array("u1"),ore_k=state_array("u1"),hz_pos=state_array("u2"),hz_tot=state_array("u2"),
     price_lo=six,price_hi=six,burn_lo=six,burn_hi=six,dmg_seen=pair(I,I),heat_rate_seen=I))
write("world_record",world)
write("tiny_worlds",obj(dict(worlds=array(obj(dict(name=nonempty,world=ref("world_record")))))))
write("case",obj(dict(name=nonempty,config=ref("config"),world=nonempty,rig=nullable(rig),
     **dict.fromkeys(("terrain","ore","hazard"),nullable(state_array("u1"))),tick=N,sold_surface=six,prefix=array(ref("action")))))
write("tiny_cases",obj(dict(cases=array(ref("case"),40,40),spares=array(ref("case"),8,8))))
write("state_record",obj(dict(config=ref("config"),world=ref("world_record"),rig=rig,know=know,
    **dict.fromkeys(("terrain","ore","hazard"),state_array("u1")),sold_surface=six,
    **dict.fromkeys(("know_rev","tick","calls","scan_index","invalid_streak","max_depth"),N),
    outcome=OUTCOME,plan=nullable(obj(dict(plan_id=ref("plan_id"),seq=SEQ,tick=N,know_rev=N))),ledger=ref("ledger"))))
report = dict(fixture=nonempty,initial_state_hash=PREFIX_SHA,config_hash=SHA,code_hash=SHA,
    unique_labels=N,expanded_labels=N,successor_count=N,cpu_s=number(0))
write("exact_report",one(*(obj(dict(report,status=lit(s),optimum=o,witness_actions=w,labels_sha=h,cap_reason=c))
    for s,o,w,h,c in (("OPTIMAL",N,array(ref("action")),SHA,lit(None)),("NO_ARRIVAL",lit(None),lit(None),SHA,lit(None)),
                      ("UNKNOWN",lit(None),lit(None),lit(None),enum(("label_cap","cpu_cap")))))))
batch = one(tagged("mode","idle",dict(start=lit(None),prefix=lit(""),remaining=lit(0))),
            tagged("mode","open",dict(start=ref("state_record"),prefix=anchored("[UDLR]{1,63}"),remaining=integer(1,63))))
choice = one(tagged("kind","act",dict(action=ref("action"))),tagged("kind","extend",dict(dir=DIR)),tagged("kind","close"))
edge = obj(dict(choice=choice,successor=SHA,dominated_by=nullable(SHA)))
label = obj(dict(id=SHA,key=obj(dict(state=ref("state_record"),batch=batch)),edges=array(edge)))
write("exact_labels",obj(dict(fixture=nonempty,initial_state_hash=PREFIX_SHA,root=SHA,rows=array(label,1))))
write("brute_force",array(obj(dict(fixture=nonempty,exact_digest=SHA,arrived=B,optimum=nullable(N),agrees=B)),5,5))
write("tiny_report",obj(dict(suite_sha=SHA,brute_force_sha=SHA,rows=array(obj(dict(fixture=nonempty,
    initial_state_hash=PREFIX_SHA,exact_status=status,optimum=nullable(N),exact_digest=SHA,closure_ok=B,
    pa_job_id=nullable(nonempty),pb_job_id=nullable(nonempty))),40,40))))
write("independence",obj(dict(pa_author=S,pb_author=S,pa_code_sha=SHA,pb_code_sha=SHA,pa_cache_root=S,pb_cache_root=S,
    distinct_authors=B,disjoint_caches=B,import_graph_sha=SHA,t20_ok=B,pb_isolated_ok=B,cache_audit_sha=SHA)))
write("reset_audit",obj(dict(membership_sha=SHA,rows=array(obj(dict(logical_ref=logical_ref,job_id=nonempty,
    config_hash=SHA,initial_state_hash=PREFIX_SHA,reset_hash=PREFIX_SHA,inputs_sha=SHA,constants_hash=SHA,ore_counts=six,
    prices=six,start=nullable(ref("bound_start")),checkpoint_parent_sha=nullable(SHA),reset_ok=B,bound_inputs_ok=B,lineage_ok=B))))))
checks = ("c0","c1","c2","c3","c5")
cert = obj(dict(membership_sha=SHA,ref_frozen_hash=nullable(SHA),reached_slots=array(logical_ref),
                checks=obj(dict.fromkeys(checks,nullable(B))),portable_coverage=nullable(B),
                status=enum(("pending","passed","failed"))))
cert["allOf"] = [{"if":{"properties":{"status":lit("passed")}},"then":{"properties":dict(
    ref_frozen_hash=SHA,checks=obj(dict.fromkeys(checks,lit(True))),portable_coverage=lit(True))}}]
write("certification",cert)
def when(condition, yes, no=None):
    return {"if":{"properties":condition}, "then":{"properties":yes},
            **({"else":{"properties":no}} if no is not None else {})}

def nested(**properties):
    return {"properties":properties}

study = obj(dict(
    controller_track=enum(("enabled", "omitted_controller_outage")), controller_reason=nullable(nonempty),
    controllers=array(nonempty, uniqueItems=True), selected_scripts=pair(nonempty, nonempty),
    model_ids=array(nonempty, 2, 2, uniqueItems=True), planner_codes=array(SHA, 2, 2),
    suite_sha=SHA, constants_hash=SHA, budget_s=enum((600, 1200, 2400)),
    a7_flagged=enum(([], ["full"], ["fog"], ["full", "fog"])),
    q10=ref("q10_decision"), dev_authority=ref("audit_source"), canary=nullable(ref("canary_binding"))),
    optional=("canary",))
study["allOf"] = [when(dict(controller_track=lit("enabled")),
    dict(controllers=array(nonempty, 4, 4, uniqueItems=True), controller_reason=lit(None)),
    dict(controllers=lit([]), selected_scripts=lit(["expert", "expert"]), controller_reason=nonempty))]
write("study_projection", study)
write("validity", obj(dict.fromkeys(
    "integrity_tests a1_a6 a7_released a8_reviewed canary leak_tests frp_isolated freeze".split(), B)))
write("operations", obj(dict(ready=B, closed=B)))
write("bound_controls", obj(dict(toy_equal=integer(0, 64), tiny_at_least_optimum=integer(0, 40))))
write("frp_offline_controls", B)
# V1 owns the measured §6.6 columns. Only this decision field is projected by V2.
write("strength", {**obj(dict(measurable=B)), "additionalProperties": True})

# Entries in the nested index are relative to the audit run, including its sealed manifest.
segment = r"(?![.]{1,2}(?:/|$))[^/\\\x00]+"
audit_path = anchored(segment + "(?:/" + segment + ")*")
audit_file = obj(dict(name=nonempty, path=audit_path, sha256=SHA))
write("audit_evidence", {"allOf": [ref("phase_evidence"), nested(kind=lit("evidence"),
    files={**array(audit_file), "contains":nested(name=lit("manifest"))})]})

job_rules = [
    when(dict(purpose=lit("planner_replay")),dict(replay_of=nonempty,agent=nested(kind=lit("planner"))),dict(replay_of=lit(None))),
    when(dict(agent=nested(kind=lit("diagnostic"))),dict(grant=nested(kind=lit("diagnostic")))),
    when(dict(agent={"properties":dict(kind=lit("script"),name=lit("random")),"required":["name"]}),
         dict(grant=nested(kind=lit("random")))),
    when(dict(grant=nested(kind=lit("random"))),dict(agent=nested(kind=lit("script"),name=lit("random")),
         rollout=integer(0,7),seed_ref={"not":pattern("^fixture:")}),dict(rollout=lit(None))),
    when(dict(launcher_key=lit(None)),dict(canary_run_id=lit(None))),
    when(dict(agent=nested(kind=lit("llm_step")), canary_run_id=lit(None)),
         dict(agent=nested(canary_run_id=lit(None)))),
    when(dict(agent=nested(kind=lit("llm_step")), canary_run_id=RUN_ID),
         dict(agent=nested(canary_run_id=RUN_ID))),
    when(dict(purpose=lit("stage_b"), agent=nested(kind=lit("llm_step"))),
         dict(launcher_key=SHA, canary_run_id=RUN_ID)),
    when(dict(seed_ref=pattern("^heldout:"),agent=nested(kind=enum(("frp","controller","llm_step")))),
         dict(launcher_key=SHA,canary_run_id=RUN_ID)),
    when(dict(config=nested(profile=lit("default-a4")),seed_ref={"not":pattern("^fixture:")}),
         dict(phase=lit(0),purpose=enum(("a4","planner_replay")),agent=nested(kind=lit("planner")),
              seed_ref=anchored("dev:0(?:[0-2][0-9]|3[01])")))]
for i in range(8):
    job_rules.append(when(dict(grant=nested(kind=lit("random"),rollout=lit(i))),dict(rollout=lit(i),agent=nested(rollout=lit(i)))))
for pr in projection["enum"]:
    job_rules.append(when(dict(grant=nested(kind=lit("diagnostic"),projection=lit(pr))),
                     dict(agent=nested(kind=lit("diagnostic"),oracle=lit(pr),base=lit("frp" if pr in ("map","singleton") else "expert")))))
schemas["job_row"]["allOf"] = job_rules
schemas["job_registry"]["allOf"] = [when(dict(phase=lit(i)),dict(rows=array(nested(phase=lit(i))))) for i in range(6)]
schemas["job_registry"]["allOf"].append(when(dict(phase=lit(0)),dict(prereg_sha=lit(None))))
schemas["pending_call"]["allOf"] = [
    when(dict(kind=lit("step")),dict(forecasts=lit(None),pending_probe=lit(None),accepted=nullable(accepted["oneOf"][0])),
         dict(accepted=nullable(accepted["oneOf"][1])))]

schemas["completion_spool"]["allOf"] = [when(dict(finish=nested(attempt=nested(outcome={"not": lit("ok")}))),
                                                dict(accepted=lit(None)))]
def file_named(name):
    return obj(dict(name=lit(name),path=S,sha256=SHA))
phase_files = dict(acceptance=("results",),a7=("results",),preflight=("calibration","canary"),
                   decision=("basis","result"),report=("report",))
schemas["phase_evidence"]["allOf"] = [
    when(dict(kind=lit(kind)),dict(files=pair(*(file_named(n) for n in names)))) for kind,names in phase_files.items()
] + [when(dict(kind=lit("release")),dict(files=array(file_named("owner_decision"),0,1))),
     when(dict(kind=lit("controllers")),dict(files=array(obj(dict(name=anchored("bundle/.+"),path=S,sha256=SHA)))))]
for name, schema in schemas.items():
    package_id = f"deephaul.{name}/0.2"
    (directory / f"{name}.schema.json").write_text(json.dumps(
        {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": package_id, **schema},
        indent=2, ensure_ascii=False) + "\n")
