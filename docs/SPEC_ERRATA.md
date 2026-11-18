# DeepHaul dh-0.2.1 errata

The reference implementation follow-up in the fix list records the upstream code changes needed for conformance with §9.3. V2 can implement the patched contract directly.

## E-001: which §9.3 oracle wins

`docs/reviews/sol_rule_oc2/verdict_ref.py` is an upstream input, not the normative contract. Where it and §9.3 / §§4.7, 6.4 disagree, **the patched spec text wins**, specifically on the four items listed under "Reference implementation follow-up" in `docs/FIXLIST.md`:

1. exact rational comparison of endpoints and marginal-label means (the five exact-margin panels of §9.3 must return `power-limited`);
2. a missing or unaudited UB is reported as unavailable (null, with a reason), never as `UB_over_ref = 1.0`; `+inf` for zero FRP resamples; extended-real percentile interpolation;
3. clause-2 job joining, K2 eligibility and per-model harness gates come before array allocation; certification uses the §6.4 certificate checks and the cumulative union of cold violations at the reached look (not the reference's older `certify_reference` helper);
4. retries and setup use the shared-reservation entry point; the 400 preflight launches have a separate ledger; reservations survive restart.

V2 reuses from `verdict_ref.py` unchanged: the 20 verdict/reason cells, the registered joint draws (B = 10,000, `default_rng(0)`), and the percentile ranks. V2's tests must cover both the `verdict_ref.py` fixtures that are still valid and the five exact-margin panels.

The following entries apply to dh-0.2.1. Each wave number identifies the first delivery affected. Later handoffs are named in the entry. In wire declarations, braces list exactly the required object keys unless marked optional. Arrays retain their specified order. `N` means a nonnegative JSON integer, `SHA` a bare lowercase 64-hex SHA-256, `StateHash` a `sha256:`-prefixed SHA as at lines 895–901, and `T?` a required field of type `T` or JSON null. `[T;n]` is an array of exactly n entries. A schema stem `s` denotes `schemas/s.schema.json` and package ID `deephaul.s/0.2`. Field lists that cite an existing type include every field of that type.

## E-003 — D7 purchase frequencies and the A8 decision

**Lines 224–256, 417–421, 462–468, 2247–2251, 2262, 2339. Owners C0, V1. Wave 0 for the reporting contract, wave 4 for A8.**

The build proceeds. The econ ledger and A8 each report two populations using the exact scope strings `"durable"` and `"all paid"`. Within each population count each paid SKU at most once per winning draw, regardless of quantity or repeat purchases. Durable SKUs in order are `tank.1` through `tank.4`, then the four tiers each of `hull`, `hold`, `shield` and `scanner` in that order, then `comb,punch,auger`. All paid appends `fuel_cell,repair_kit,charge,recall,refuel,repair`. Report every SKU including count zero. Starting ownership, free switches, uses and sales contribute no purchase. Report Stock dig use separately. Record paid shield tiers 1 and 2 but exempt them from the strict high-frequency test in both scopes.

For the ledger use one model winner on each of the 128 rule draws **per variant** at 417 and 464, including a non-arriving winner. For A8 use the single rank-winning unrestricted standard cold trajectory on each of the 32 seeds as at 2262 (P_A first on a complete tie). Use the first matching paid `buy` event in the full log, committed action end tick, or null. For each scope report rows `{sku:str,count:N,draws:N,zero:bool,high:bool}` in SKU order. Frequency is exactly `count/draws`. `zero` means count = 0, `high` means nonexempt and 20 × count > 19 × draws. A8 also reports the first-tick-or-null vector in seed order for each row. Preserve the existing bit-dominance test.

`"durable"` is the provisional D7 gating scope. The ledger’s earlier exit status describes only its historical coverage. A8 presents both sets of flags for review before tuning. Until then publish all-paid frequencies as measurements. C0 produces the supplementary ledger from the frozen economic inputs under `spec_checks/econ_rerun/`. A zero count is an A8 review flag. The D7 frequency gate uses the strict high flag.

## E-004 — Independently executable wave-1 interfaces

**Lines 599, 785–875, 1243–1252, 1395, 1778–1809, 2098–2107, 2135–2168, 2180–2187, 2201. Owners C0, E1, E2, E3, E4, E5, S1, H1, H2, H3, X1, P1, P2, V1. Wave 0.**

C0 owns the following wave-0 test artifacts. All load with the wave-1 business packages absent. Modules under `testing/` are test dependencies only. Production owners receive the same callable interfaces through their entry points. Module objects can implement these protocols.

| C0 artifact | Exact callable surface and wave-1 use |
|---|---|
| `testing/stub_knowledge.py` | Implement `initial_knowledge, reveal_passive, apply_scan, sync_tiles, learn_price, learn_burn, learn_damage, learn_heat_rate` with the exact parameter names, order, annotations and results of 819–835. Use immutable fixture arrays, return the declared reveal count/scan object, and make learning observable on the test vectors. E1 tests the order and arguments of injected calls. |
| `testing/stub_market.py` | `sell(prices, counts, sold) -> tuple[int,tuple[int,...],list[SaleLine]]` with all three inputs integer tuples (804–806). Use the §1.9 unit-price rule and ore order. The depot callback receives six zero counters even after prior surface sales. E1 applies credits, cargo, knowledge, ledger and events exactly once. |
| `testing/stub_engine.py` | `make_config,reset,initial_state,step,observe,knowledge_view,probe_truth` exactly as 785–793, plus `haul(state:GameState)->int` at 838. Support immutable tiny open-space transitions, a refused move, arrival with depot settlement, terminal replies and deterministic observations. Record expected full replies and hashes as independent literals. Also supply `generate_world(seed:int,config:Config)->World` as a deterministic fixture-world provider for a default physical start, and E-005’s opening fixtures. |
| `testing/fixtures.py` | Retain 864–868. Add keyword-only `backend=None` to `tiny_world_cases` and `tiny_world_spares`. Materialize each descriptor with that backend’s `initial_state` and `step`. Only the omitted/None production path lazily imports the real engine. `tiny_world(name)`, public recorded observations and corpus reads are literal-data paths. Add `recorded_views()->list[KnowledgeView]` in the same order as `recorded_observations()`. For E3/E4 supply complete `KnowledgeView` vectors and expected render/decode/plan pairs from public fields alone. |
| `testing/stub_seeds.py` | `make_store(*,physical:dict[str,int],fixtures:dict[tuple[str,Config],GameState])->SeedStore`. Return the configured physical seed or fixture checkpoint through E-005’s SeedStore methods. Use 1551/1561 for commitments. |
| `testing/stub_probes.py` | The five E-008 functions and the paired public forecast fixture with identical signatures. Deterministic schedule, saved observation-to-sequence vectors, payload, partial-answer and scoring examples. Trusted H1/H3 accept this module as `probes`. The isolated child sees runner pipes only. |
| `testing/stub_rpc.py` | `make_client(exchanges:list[dict])->Callable[[str,dict],dict]`. Each exchange is `{method:str,params:object,result:object}` or `{method:str,params:object,error:{code:int,message:str}}`. Consume the next expected request, compare canonical params per E-006, return its result or raise `RpcError(code:int,message:str)`. Mismatch/exhaustion raises `AssertionError`. H1/H3’s trusted loops take `rpc(method,params)` and `probes` as keyword dependencies. H1 also takes `invoke(system:bytes,user:bytes)->CallProvenance` for accepted-output prompt tests (the adapter/budget unit tests simulate individual outcomes). |
| `testing/stub_trip_kernel.py` | `Scenario,RigState,TripPlan,EpisodePlan,propose,complete` exactly as 1781–1809, including keyword-only budgets. Return correctly nested deterministic fixture proposals and completions for the recorded inputs. |
| `testing/fixtures/stub_api/dh_api/` | Standalone test-only import root. Export the four modules and names at 1247–1252 as amended by E-012, with `Policy,EpisodeInfo,Obs,Action` and callable `decode_obs(obs)` and `plan_path(kv,target,objective="fuel",avoid_flagged=True)` on the recorded public vectors. Match by value, return the recorded result, raise `ValueError` on an unknown vector. This directory can be copied into H3’s test launcher without the repository, engine, or any `deephaul` import. |

C0 declares private `KnowledgeOps` (the eight signatures above), `SellFn` (the sell signature above), `PrimitiveFn` (702), and `EngineBackend` (the eight functions at 870 plus `generate_world`) in `core/state.py`. In wave 1 **E1** owns `core.physics.make_primitive(knowledge:KnowledgeOps, settle:SellFn)->PrimitiveFn`. Its returned callable has exactly the `primitive_step(state,direction)` ABI at 796. Keep `core.macros.execute(state,seq,primitive_fn)` at 799. Unit tests construct the kernel explicitly, including a callback spy for arrival and lethal pre-settlement damage. Importing the factory and executing these tests must work before E3 exists. E1 also tests its real `market.sell` independently.

S1 provides `server.rpc.make_dispatch(*,backend:EngineBackend,seeds:SeedStore,run_dir:Path,role:str,registry:JobRegistry)->Callable[[dict],dict]`, receiving a literal test registry and `testing.stub_seeds.make_store` implementing 1555–1558 as amended by E-005. Leave the transport entry point in `server.main`. X1’s public `solve` keeps the line-1903 signature. Its internal `solve_with_backend(initial,*,backend,label_cap,cpu_cap_s)` takes the engine surface plus a `primitive_step` callback with the 796 signature for open batches. C0 supplies that callback on `stub_engine` too. In production supply an adapter over `core.engine`, `core.worldgen.generate_world` and `core.scoring.haul`, adding `core.physics.primitive_step` for X1. Unit tests can pass a scripted transition implementation and load `tiny_world_cases(backend=stub_engine)`. E3 and E4 run independently on the supplied views. E3 tests scans with literal map/noise-key inputs in wave 1. Cross-check E2’s emitted generation/scan vectors at the wave-2 integration gate. E5 uses literal final states. P1/P2 use fixture arrays.

For H1/H3, compile the ordinary trusted driver with constructor keywords `rpc:Callable[[str,dict],dict]`, `probes:ProbeOps` (five signatures in E-008) and `forecasts:Callable[[Obs,ProbePayload],tuple[RecordedProbeAnswer,RecordedProbeAnswer]]` (prior, expert). The parent passes the forecasts provider its current post-action public snapshot. The provider may keep the public history for that job. C0 adds `testing.stub_probes.forecasts(obs,payload)` over recorded vectors. The test setup supplies all three explicitly. The sandboxed runner imports none of these providers. Bind production forecasts to the real prior/expert as those estimators arrive in wave 3.

In wave 2 bind the E1 kernel to real E3 knowledge and E1 sell, integrate real E2/E3/E4/E5 in the engine, inject the real engine/store into S1, and wire trusted clients to S1. C0 builds the real standalone `dh_api` from E3/E4 and runs parity. H2 delivers its five pure entry points for real binding at that integration barrier. H2’s full T10 and scored-track integration remain wave 3. Use the real backend for X1 measurement in wave 3. Wave-1 exit depends only on C0 fixtures and each builder’s own code. At the wave-2 integration gate V1 tests the full T24 RPC/log/replay case. C0 regenerates complete machine-readable §4 examples from recorded actions into `deephaul/testing/fixtures/` in wave 2. They supersede the printed excerpts. E-002 governs all document writes.

## E-005 — Identical physical and fixture starts

**Lines 157–167, 185, 245–246, 409–411, 623–638, 755, 785–789, 864–885, 1011–1013, 1406–1418, 1554–1561, 1694, 1758, 1918–1919, 2186, 2251–2258. Owners C0, E1, E2, E3, E4, S1, X1, P1, P2, V1. Wave 0.**

Add `RulesProfile.band_terrains:tuple[tuple[int,...],...]` parallel to `bands`. Each inner tuple is nonempty with distinct natural terrain codes 2–7 in ascending order. Defaults in band order are `((2,3),(2,3,4),(3,4,5),(6,),(5,7))`. Hand-built profiles supply every band. Use 1013’s surface, depot and unknown-keel overrides before this field. The private registry contains `default`, `default-a4` (411, 2251), and all named tiny profiles. Apply line 409 to primitive arrival, recall, charge centre/footprint bounds and the fall stop above the depot.

S1 start and V1 independent replay use the same closed dispatch on the registered row. For a physical ordinary job call `reset(resolved_seed,config)`. Only for the restricted arm of a registered phase-0 A4 planner job (including its linked variant replay) on `dev:000`–`dev:031`, use `world=generate_world(seed,replace(config,profile="default"))` and `initial_state(world,config)` with `config.profile="default-a4"`. Both arms and A1’s true-world replay retain normal server execution, validation, call/tick charges and start hashes. Reject a physical start with any other non-default profile or unauthorized A4 configuration as bad params (−32602). Direct `reset` and `generate_world` keep their default-only precondition.

Use one fixture representation. `tiny_cases.json` is `{cases:[Case],spares:[Case]}`, lengths 40 and 8, in frozen suite order. `Case` is `{name:str,config:Config,world:str,rig:Rig?,terrain:Array?,ore:Array?,hazard:Array?,tick:N,sold_surface:[N;6],prefix:[Action]}` with full config and world name, complete Rig as at 653–659 and arrays encoded per 897. Case names are unique. Encode omitted overrides as null, omitted tick as 0, prior sales as six zeros and prefix as `[]` in this file. Use the world named by `world` in `tiny_worlds.json`, a closed `{worlds:[{name:str,world:WorldRecord}]}` with unique names and the complete `state_record(s).world` encoding of 897. Then call 786–788 with the overrides. Initialize from 875 and execute each legal prefix action in order (engine `step` once each). The resulting state, including prefix history effects, is the exact start. Raw serialized checkpoint alternatives at 1918 are withdrawn. Freeze its full `state_hash` as fixture commitment before certification. `SeedStore.fixture` resolves this start only for the registered config. For a dual replay derive each variant from the same descriptor with only `config.variant` replaced **before** initialization and prefix execution, and register each resulting start/commitment separately. Require equal physical opening world, maps, rig, tick, calls and sale counters for such a pair. The matching variant’s knowledge and state hash may differ.

Extend the private store methods to `fixture(seed_ref:str,*,config:Config|None=None)->GameState|None` and `commitment(seed_ref:str,*,config:Config|None=None)->str`. Omitting config selects the descriptor’s original config on a fixture. An explicitly registered companion may differ in variant only. Unsupported fixture/config pairs raise `ValueError`, mapped to −32602 on start. Physical commitments use the resolved seed. A header begins at the materialized checkpoint. For a prefixed fixture the first logged action index is `opening.calls+1`, final calls are absolute, and the initial observation has null last receipt. Prefix actions used to construct the opening have no corresponding delivered replies in this episode. V1 rebuilds them before comparing the header.

T9 permits all terminal/accounting effects of 885–886 on any call. Include a running opening outside base with zero fuel, no cell/recall, an adjacent open candidate, cargo, and spare tick/call budget. A current-position preview on call 1 ends `stranded`, forfeits the cargo and clears the plan.

## E-006 — Exact request identities and local schema lookup

**Lines 844, 895–901, 911, 981–985, 999, 1038, 1240, 1352–1357, 1408–1409, 1421–1423, 1436, 1529, 1535, 2210, 2231. Owners C0, E1, S1, H1, H3, V1. Wave 0.**

Return planning uses the same optional fields as coordinate planning, `confirm:bool=false`, `objective:"fuel"|"ticks"="fuel"`, `avoid_flagged:bool=true`. Validate but do not insert omitted keys in the request identity. Preview and both commit schemas use the same whole-string ID, ASCII `"p-" + decimal(n).zfill(4)` for integers 1..65535, with exactly that spelling.

C0 exports `strict_loads(data:bytes|str)` and `request_canon(value)->bytes` from stdlib-only `core/canon.py`. Decode strict UTF-8 and one complete JSON value, retaining exact base-ten numbers. Reject duplicate decoded keys, unpaired surrogates and non-JSON constants as at 911. Use the 895 string/boolean/null/array/object encoding, sorting keys by Unicode code point. For each number use its exact positional base-ten spelling with no exponent, no plus sign, no leading integer zeros except the single digit zero, no trailing fractional zeros and no empty decimal point. Zero of either sign is `0`. Use arbitrary precision, including during normalization. An integral token is an integer at every schema integer boundary. A fractional near-integer fails an integer slot. Apply this before any binary floating conversion. Protocol digests use decoded request values, with all supplied fields and array order preserved.

Use `SHA256(request_canon([method,params]))` for stored request identities and `request_canon({"action":submitted}).decode("utf-8")` for synthetic raw. Original CLI raw remains exact text. A wrapper accepting arbitrary JSON passes even an unknown action with out-of-range or fractional values to the single game parser. A failed envelope yields `parsed=null,valid=false`, one counted `bad_action` in a running episode. Malformed UTF-8 or malformed JSON at RPC ingress gives −32700, invalid request structure −32600, invalid method params −32602, subject to 1434 authorization. Preserve 895–899 for state and observation hashing.

C0 ships the input params `{"episode_id":"e-00000001","i":1.0,"action":{"type":"unknown","v":1e309,"near":1.0000000000000001}}` under `play.act`. Expected request SHA is `91f14c7e67609559459588b9d3b486cb4e4f1e9161ddb6eb4ae61381ae3f974b`. A reordered retry using `i:1` returns the cached bad-action result. Replacing `near` by `1` at the spent index gives −32602.

| Protocol alias | Root stem |
|---|---|
| `deephaul.obs/0.2` | `observation` |
| `deephaul.log/0.2` | `log` (one JSONL record) |
| `deephaul.run/0.2` | `run_manifest` |
| `deephaul.manifest/0.2` | `seed_manifest` |
| `deephaul.probe/0.2` | `probe_payload` |
| `dh-rpc/0.2` | `rpc_request` |

Each stem, its `.schema.json` filename, its package ID and any listed alias resolve locally to the same root. Apply the RPC method suffix convention at 901 and RFC 6901 errors to all roots.

## E-007 — Resume cursors, abort and lost probe acknowledgements

**Lines 1342–1346, 1383–1385, 1407–1415, 1421–1425, 1434–1437, 1529–1532, 2212–2214. Owners C0, S1, H1, H3, V1. Wave 0.**

Add required `last_probe_i:N?` to the successful resume result, null until the first committed probe, otherwise the greatest committed probe index. Return the current notes and the last `min(12,number of committed steps since header)` public replies, oldest first, one per counted index, including previews. Exclude probe records. A due probe belongs after its step and before the next counted step. Under the writer lock, identical probe content at the same episode/index returns the original acknowledgement. Conflicting content or a fresh probe for a stale index gives −32602. Compare the client record before adding chain fields.

After role and episode checks, exact cached retries retain their reply. Reusing a committed key with different params gives −32602. Add RPC error `-32004` with literal message `episode aborted` for resume, finalize or fresh act/probe on an `attempt_final` episode. An identical abort remains idempotent. Keep −32003 for finalize on a running episode and the ordinary uncounted `episode_over` for a fresh act on a gameplay terminal.

Persist the complete pending probe submission before sending it. On resume compare calls, `last_probe_i` and the original pending index. Resubmit the exact retained record at its original index for an unacknowledged send, including a cached acknowledgement. If committed and no pending send remains, skip it. If due and uncommitted, complete the existing diagnostic using its retained forecasts, output and attempts before launching any new attempt or accepting another action. For a controller probe the trusted H3 supervisor alone writes `runs/<run_id>/pending_probes/<episode_id>.json`, closed `{i:N,seq:str,prior_forecast:RecordedProbeAnswer,expert_forecast:RecordedProbeAnswer,answer_raw:str?,answer_ready:bool,record:ProbeRecord?}`. Atomically replace and fsync it before truth and again when output or the complete record arrives. Reuse a ready answer or retained record on retry. Preserve the §4.6 no-replacement rule if the parent policy process died. T35 loses the probe acknowledgement at call 20 and recovers one record, one original grant and the original notes/history.

## E-008 — Probe runner, normalization and forecasts

**Lines 1264–1268, 1277–1285, 1384–1395, 1410–1411, 1530, 1586, 1634–1654, 1714–1721, 1972, 2187, 2214, 2411. Owners C0, H1, H2, H3, B2, S1, V1, V2. Wave 0.**

The successful runner probe result accepts any strict JSON object or null. Preserve unknown keys and partial or invalid siblings in that raw object. A serializable non-object answer yields null. Use the existing error branch for a failed frame, exception, crash, timeout or non-serializable result. The action response grammar is separate. For a runner object the trusted parent supplies H2 its `request_canon(result)` UTF-8 text. Keep the exact final message for a step-model probe. `ProbeAnswer` at 1644 describes the requested answer.

```text
Track = "step" | "controller"
RecordedProbeAnswer = {fuel_to_surface:number?, p_hazard:number?, hold_value:number?}
ProbeScores = {fuel_rel_err:number?, brier:number, log_loss:number,
               value_rel_err:number, malformed:[question name]}
due(previous_tick:int,new_tick:int,calls:int,running:bool,track:Track) -> bool
choose_seq(obs:Obs) -> str
build_payload(seq:str) -> ProbePayload
parse_answer(raw:str|null) -> RecordedProbeAnswer|null
score(answers:RecordedProbeAnswer|null,truth:ProbeTruth) -> ProbeScores
```

Require `running` and `calls>0`. For step use `calls % 20 == 0`. For controller use `new_tick // 150 > previous_tick // 150` and the caller checks `answer_probe` capability. Use 1638–1644 for route, questions and bounds. Parse one entire strict JSON value. A malformed input, non-object or absent reply yields null. For objects normalize only the three named fields. Keep finite nonnegative numeric values (booleans fail), also requiring hazard probability ≤1. Use null for each missing/invalid value. Evaluate bounds on exact decoded values. Keep accepted decimals exactly in normalized probe fields. For a probe log row compute its chain digest from `request_canon(row without hash)` so large finite answers round-trip. Other record kinds retain line 1495. For computed binary64 scores/forecasts, convert the finite shortest round-trip decimal spelling to an exact decimal for this encoding. Score by 1646–1652. In `malformed` report affected keys in payload order.

Add two required fields `prior_forecast:RecordedProbeAnswer` and `expert_forecast:RecordedProbeAnswer` to both ProbeRecord and the log row. Each has all three keys with null for any unavailable estimate. Both trusted parents secure the 1654 prior and B2’s 1972 expert estimate on the same post-action public observation, frozen public history, and chosen payload **before** requesting truth. H1 may obtain the expert result through the trusted H3 parent. No forecast, truth or probe answer enters the next gameplay prompt. Bind the snapshot by job and counted index. V1 rebuilds forecasts, route, truth and scores at that index. V2 derives S3 from the recorded, validated forecasts.

For T37, denied or exhausted **action** grants close the episode as missing. A denied or exhausted **probe** logs exactly one due diagnostic miss (raw/answers null, scores per 1652, actual prior attempts only), then gameplay continues. Denial spends no grant and invents no attempt. Test a partial object with `p_hazard=0.2` and an invalid sibling, a non-object, a denied probe, and a denied action.

## E-009 — Spent invocations and crash recovery

**Lines 1364–1370, 1377–1386, 1421–1423, 1487–1491, 1529–1538, 1541–1547, 1721, 2124, 2213–2214. Owners C0, H1, S1, V1, V2. Wave 0.**

H1 owns `invocations.jsonl` at 1385. Each LF-terminated record validates against `invocation_record` with exactly one of the following shapes. `utc` means RFC 3339 UTC. `Grant` is `action|probe|shared|preflight`. `Purpose` is `step|probe|setup|smoke|canary|positive_control|quota_calibration`.

```text
{rec:"reserve", invocation_id:int≥1, reserved_utc:utc, reservation:Grant,
 purpose:Purpose, vendor:str, account:str, job_id:str?, seed_ref:str?,
 i:int≥1|null, attempt:int≥1, system_sha:SHA?, user_sha:SHA?}
{rec:"finish", invocation_id:int≥1, attempt:CliAttempt,
 system_bytes:N?, user_bytes:N?, delivered_system_sha:SHA?,
 delivered_user_sha:SHA?, evidence_sha:SHA?}
```

Allocate IDs from 1 in run-lock reservation order. Account is the registered pseudonym. `i` is the action index being requested, or the completed action index of the probe. Set episode linkage and both intended prompt digests for episode-owned step/probe invocations. Standalone grants carry null for inapplicable linkage or prompt fields. `attempt` on reserve is the chronological reservation ordinal for that logical request (starts at 1, includes quota responses). T37’s 12-attempt limit counts only non-quota attempts. Mirror the reserve ID, ordinal, grant and intended `user_sha` in its CliAttempt. Permit `CliAttempt.user_sha=null` only for a standalone grant without that prompt. Never reuse a spent first grant after a quota pause or interruption.

Lengths are counts of delivered octets, zero for a delivered empty part, null if delivery of that part is unknown. A delivered digest and length are present together. H1 retains intended and delivered prompt bytes and sanitized adapter acceptance evidence under `runs/<run_id>/blobs/<bare SHA>`. A digest names the exact stored byte sequence. Validate length and digest on retrieval. For normal finishes retain §4.7 per-call evidence, including the observed vendor result even for a failure where available. `evidence_sha` is null only if no evidence was retained.

H1 maintains `runs/<run_id>/pending/<episode_id>.json`, schema `pending_call`, by atomic replace, file and directory fsync, while holding the job lock. It has the following required keys.

```text
{job_id:str, episode_id:str, kind:"step"|"probe", i:int≥1,
 system_sha:SHA, user_sha:SHA, notes:str, invocation_ids:[int≥1],
 active_ms:N, active_since:utc?, paused_until:utc?,
 accepted:({method:"harness.act",params:<harness.act params>}
           |{method:"probe.answer",params:{raw:str?,tokens:Tokens?}})?,
 forecasts:{prior_forecast:RecordedProbeAnswer,expert_forecast:RecordedProbeAnswer}?,
 pending_probe:ProbeRecord?}
```

`notes` is the public notes at prompt assembly. Save the two digests and exact prompt blobs before launch. Persist `active_ms` accumulated before the current active interval, `active_since` at its start and `paused_until` for quota suspension. Count elapsed active time across restarts and apply 1381–1385 and the calendar cap. For probes persist both forecasts before truth. Keep accepted output, complete delivery params and final attempt evidence durably before transmission. Write the complete accepted adapter completion (the finish row plus the accepted subobject) to an H1-owned atomic spool `pending/inv-<invocation_id>.json` with keys `{finish,accepted}` before appending its finish. A completed failure has null accepted. Recover a surviving spool exactly once, finalize its journal entry, and promote its accepted output into the pending call. Persist a completed probe’s `pending_probe` before log submission. Retire pending data only after durable reconciliation with the S1 cursor. Serialize grant/recovery against any live original worker.

Recover each reserve lacking both finish and a retained completion by fsyncing a single finish. Set `attempt.outcome="interrupted"`, `error="interrupted"`, use the original linkage and grant. Set `started_utc,model_reported,exit_code,stdout_sha,tokens,latency_ms` to null for this disposition, likewise the two lengths, delivered digests and evidence SHA when unobserved. `started_utc` and `latency_ms` are nullable for interrupted attempts. An unknown launch is one spent grant and one non-quota failed attempt of its pending request. Keep it separate from confirmed CLI starts. Rebuild `invocation_ids` from durable reserves in ordinal order, including a reserve written immediately before a checkpoint update. With retained acceptance, finish the original submission first. Otherwise retry within the remaining bounds. First-attempt reservation denial creates no ledger row.

Require exactly one finish per reserve at a sealed barrier and exactly one matching appearance of every episode-owned attempt in the eventual step, probe or attempt_final. Compare full CliAttempt values and IDs. Standalone controls remain ledger-only. V1 validates interrupted finishes under the same rule. H1/V2 count reservations by class directly from reserves. Cover loss after reserve, after spool, after finish, and after committed act/probe with a lost acknowledgement.

## E-010 — Registered jobs and phase handoffs

**Lines 1386, 1406, 1417–1426, 1454–1466, 1541–1547, 1561–1584, 1690–1695, 1721–1723, 2098, 2105–2115, 2122–2135, 2291–2307, 2329–2339. Owners C0, H1, H3, S1, V1, V2. Wave 0.**

**Job authority.** H1 owns immutable `runs/<run_id>/registries/<sha>.json`. The file is the exact bytes of `canon(JobRegistry)`, without a trailing LF. A registry is an append-only **batch of new rows**, with a digest link to the preceding batch. Bind each head digest in an independent append-only phase commitment *before its first launch*. The committed chain also covers short dev witnesses, tiny jobs, dual replays, interventions, calibration and mechanically triggered audits, rescues and extensions. Ordinary unscored interactive authoring play stays in its dev namespace. It grants no study job, oracle projection or score.

```text
JobRegistry = {schema:"deephaul.job_registry/0.2",run_id:str,phase:0..5,
               parent_sha:SHA?,prereg_sha:SHA?,rows:[JobRow]}
JobRow = {job_id:str,phase:0..5,agent:Agent,agent_tag:StateHash,seed_ref:str,
          seed_commitment:StateHash,config:Config,rollout:(0..7)?,
          grant:GrantSpec,launcher_key:SHA?,canary_run_id:str?,purpose:JobPurpose,replay_of:str?}
GrantSpec = {kind:"ordinary"} | {kind:"random",rollout:0..7}
          | {kind:"diagnostic",bundle_sha:SHA,projection:"rules"|"rules+hazards"|"map"|"singleton"}
JobPurpose = "policy"|"qualification"|"planner"|"planner_replay"|"tiny"|
             "a1"|"a4"|"acceptance"|"tuning"|"diagnostic"|"preflight"|"stage_b"
```

Use unique nonempty opaque job IDs within a run, sorted by UTF-8 bytes within each batch. Every row has the batch’s phase. Use the run ID grammar at 1545. `agent_tag` is exactly 1545, `config` all nine fields, and seed/fixture commitment is per 1551, 1561 and E-005. Row phase is the §9.1 phase, not a build wave. First head has null parent. Each later head extends the last committed head for the same run. Duplicate job IDs, even identical rows in later batches, are invalid. A planner replay has `replay_of` equal to its primary planner job ID in the same or an earlier batch. Match Agent, seed ref, non-variant config and opposite variant. Every other row has null `replay_of`. Precommit the initial phase-0 dev registry independently of dev outcomes. Add contingent batches only under the declared schedule and record the authorizing phase result. Phase 1 commits the dev head and §9.1 study design. Held-out rows require its exact `prereg_sha` and structurally admitted slot commitments before execution. For a new run of held-out jobs the first head may start a new chain under that registration. Archive every head and barrier.

`rollout` is null except for a registered random script. Random requires `script.name="random"` and identical grant, Agent and start `baseline_rollout` values. Reject random on fixtures. Diagnostic requires `Agent.kind="diagnostic"`, the identical `agent.oracle`, the registered deployed bundle digest and the specified base: expert for rules/rules+hazards, FRP for map/singleton. Allowed `what` sets are subsets of `[rules]`, `[rules,hazards]`, `[map,hazards]` and `[rules,hazards,map]` respectively. The map-only diagnostic gets original terrain/ores/veins and live hazards as required by 1466. Set comparison ignores request order, rejects duplicates and empty requests. Only the trusted injector supplies these projections. Ordinary grants admit neither privileged reset field. All starts compare exact registered agent, config, seed ref and rollout. Unauthorized method/privileged truth access gives −32001. Registered-start mismatch gives −32602. Roles are checked before lookup. For diagnostic jobs V1’s trusted injector stores `grant/<job_id>` in the validation evidence index. Its closed content is `{job_id:str,bundle_sha:SHA,projection:str,reads:[{state_hash:StateHash,what:[str],result_sha:SHA}],init_sha:SHA}`, preserving actual read order, each exact returned object’s canonical digest and the canonical digest of the oracle init value passed to the bundle. V1 reconstructs those reads and initialization from the registered projection and states, then checks the evidence against the row. S1 enforces the grant on every read. An ordinary grant on a diagnostic or random agent is an invalid registration. `launcher_key` and `canary_run_id` follow E-015.

Add required `registry_sha:SHA` to the run manifest, the committed head covering all its indexed jobs. Before phase 1 `prereg_sha` in a registry is null. For the pre-study run manifest and V1 `validate(...,prereg_sha=...)` use the digest of the **independently committed phase-0 authority** (the first dev registry head). For held-out validation use the signed phase-1 preregistration digest. In both cases add required keyword `registry_sha: str` to `validate`, supplied from the independent barrier along with `manifest_sha`. Resolve the exact row through that head. S1 receives the authorized head out of band, never from a policy request. Never trust a head chosen by a log writer alone. H1 closes and anchors the manifest and ledger before V1 validates a batch. H1 archives the exact sealed ledger prefix under `runs/<run_id>/ledgers/<ledger_sha>.jsonl` so later appends cannot invalidate a prior barrier. Missing registered B jobs are detectable by left join even when there is no episode row. H1 and V1 compare scored policy tuple uniqueness per 1386, preserving distinct registered reference jobs.

**Subprocess envelope.** Use the closed line-2131 wrappers `phase_job` and `phase_result`. `phase` is int 0..5, `operation` one of the table names, `run_dir,output_path` strings, each named input/output exactly `{path:str,sha256:SHA}`. Resolve relative artifact paths against `run_dir`, absolute paths as supplied by the trusted dispatcher. Check the SHA of exact bytes before consuming a file. Producer atomically writes the result envelope to `output_path` and emits the same JSON on stdout. No other stdout frames. Exit 0 for a valid ok/blocked result, nonzero for error. Invalid input, tool failure, malformed stdout or a digest mismatch is error. H1 treats a missing result as `{status:"error",reason:"invalid_handoff",outputs:{},next:"none"}`. The C0 entry point launches S1 via `python -m deephaul.server.main` as a subprocess.

The table fixes **named keys** (space-separated) and producer modules relative to `deephaul.`. Key `registry` uses `job_registry`, `seeds` uses `seed_manifest`, `jobs` uses `run_manifest`, `authorization` uses `phase_result`, and `study` is the exact phase-1 `prereg.json` bytes. `authority` is the phase-0 first head (schema `job_registry`) or the phase-1 study bytes by phase. Other keys use the evidence index `phase_evidence` below. Bare file hashes in these envelopes always name files, including the study. H1 supplies all inputs shown, and no others.

| Phase | Operation | Module | Inputs | Successful outputs | Successful next |
|---|---|---|---|---|---|
| 0 | `dev` | `tools.seedsets` | authority registry | seeds evidence | none |
| 0 | `acceptance` | `tools.acceptance` | authority registry seeds evidence | acceptance | none |
| 0, 4, 5 | `polish` | `tools.seedsets` | authority registry seeds jobs evidence | seeds evidence | none |
| 0 | `a7` | `killtest.a7` | authority registry seeds jobs evidence | a7 | none |
| 0 | `preflight` | `harness.cli_adapters` (H1 supervisor invokes `tools.canary`) | authority registry a7 release | preflight | none |
| 0 | `author` | `harness.authoring` | authority registry preflight | controllers | none |
| 2, 4 | `qualify` | `tools.seedsets` | study registry seeds | seeds evidence | none |
| 4, 5 | `clause1` | `killtest.killtest` | study registry seeds jobs evidence | decision | extend_k1, run_stage_b or finish |
| 5 | `stage_b` | `harness.step_loop` | study registry seeds authorization preflight | jobs evidence | none |
| 5 | `report` | `killtest.report` | study registry seeds jobs evidence decision | report | finish |

`phase_evidence = {schema:"deephaul.phase_evidence/0.2",kind:K,files:[{name:str,path:str,sha256:SHA}]}`. `K` is the matching table key `evidence,acceptance,a7,release,preflight,controllers,decision,report`. Paths follow the job rules. Sorted unique file names identify the following contents. `evidence` includes `manifest` (anchored run manifest) when episodes are consumed, `validation/<job_id>` (line-1586 Report per consumed log), and any applicable reference artifacts under their E-011 stems. List accepted policy sidecars as `metrics/<job_id>`. For `acceptance` name the eight-section suite file `results` (A1–A6 and A8, with Q-10 as the decision section). For `a7` use `results` (2270–2275 report). For `preflight` use `canary` and `calibration` per 1664–1673 and 2299. `controllers` contains `bundle/<candidate name>` for each frozen enabled candidate. `release` is empty on A7 pass, or contains `owner_decision` with recorded maintainer release for the current failed A7 digest. `decision` has `result`, the §9.3 reached calculation and reason codes. `report` has `report`, the final §9.3 report. Consumer checks the required evidence for the reached operation before measuring. For direct cross-run references include their run and barrier anchors as specified in E-011.

In phase 0 H1 registers and sequences dev sub-batches per 2293–2300. V1 supplies admission, validation and reference evidence. Each capture of scored logs follows register → execute → H1 seal → V1 validate → consume. Use this sequence inside dev/qualification tools across sub-batches as well. V1 commits structural held-out membership before H1 registers measured qualification jobs. `qualify` accepts the admission-only seed manifest. H1 owns the phase-1 preregistration and phase-3 manifest barriers and schedules phase-4 policy collection under the committed registry. A passing preflight gates enabled authoring and scored launchers. After B, polish/rescue and invoke `clause1` at phase 5, evaluate clause 2 on retained eligible B pairs in that same invocation, then `report`. Use phase 5 for final reporting even when B was skipped.

Ordinary ok has null reason. An inconclusive numerical first look authorizes `extend_k1` (also on a post-B revision at 96). H1 then qualifies the extension and returns to stage A at 192. A stage-A resolved clause 1 requiring eligible, as-yet-unstarted B with its operational gates released returns `run_stage_b`. H1 pins this successful result envelope plus its decision digest and input reference/registry anchors as the only B authorization, atomically before spending. The `decision` index includes a required `basis` file of schema `decision_basis` with `{run_id:str,phase:4|5,study_sha:SHA,registry_sha:SHA,seeds_sha:SHA,jobs_sha:SHA,evidence_sha:SHA,ref_frozen_hash:SHA?,next:str}`. For a global integrity stop before a valid reference freeze, `basis.ref_frozen_hash` is null. For a B authorization it is required and non-null. The five input hashes must equal the corresponding `clause1` job inputs. `stage_b` verifies the archived successful `clause1` result, decision and basis against H1’s independent commitment and matches `run_id`, study and current eligible reference before any first grant. The execution registry must equal or descend from the authorizing head. Require `basis.next` to equal the result’s `next` and validate both against the table enum. Only original authorized jobs can be resumed under that grant. All other resolved looks return `finish` under E-013 and §9.3, including completed B. A missing eligible B outcome *at closure* is data for the harness gate. An unclosed operational hold returns blocked. `blocked` has nonempty reason, `next="none"` and no outputs except that a redesign hold from `a7` returns its measured `a7` artifact. `error` has nonempty reason, empty outputs, next none. Use `a7_hold`, `acceptance_hold`, `preflight_failed`, `missing_prereg_evidence` and `operational_hold` for the corresponding gates. The collection/validation tool reports `error` with `reason="integrity_failure"` for a closed invalid required stage-A log. H1 seals the failed job and V1’s invalid Report (or the registered missing job) in the barrier. At that barrier V2’s `clause1` emits an ok `decision` with `next="finish"` and the §9.3 NO-VERDICT (global validity) result before consuming any scores. Phase 1 waits for due evidence, including Q-10. Preserve reference failures in their slots in phase 2, and preserve valid missing stage-B episodes for the phase-5 gate. A closed unrecoverable required stage-A log invokes the global validity stop. A registered episode may resume only under its original identity.

## E-011 — Replayable planner and exact-search evidence

**Lines 895–901, 1541–1547, 1563–1586, 1721–1723, 1732–1775, 1895–1903, 1915–1933, 2113–2115, 2200, 2215–2216. Owners C0, X1, P1, P2, V1, V2, H1, S1. Wave 0 for schemas, waves 1–3 for producers.**

**Addresses.** Each producer publishes canonical JSON bytes (895, no LF) in `runs/<run_id>/evidence/<producer>/<bare SHA>.json` where producer is `x1`, `v1` or `v2` as assigned below. Each file’s stem in the schema registry is given below. V1 owns the joined reports, X1 the search certificates and label tables. Verify bytes on every lookup. Add required `audit_source:{run_id:str,manifest_sha:SHA,registry_sha:SHA,authority_sha:SHA}` to non-null `reference_evidence`. This independently committed barrier locates the tiny/independence artifacts and planner job IDs, including when the audit ran in a separate dev run. For a same-run audit use its sealed audit batch. Store stage-specific reset evidence in the current reference snapshot’s V1 evidence directory. Add required `reset_audit_sha:SHA?` to `reference_evidence`, null until available. Anchor and archive the run manifest bytes under `runs/<run_id>/manifests/<manifest_sha>.json` (H1). The primary study barrier authenticates each cited external audit barrier.

**PlannerRun.** The closed schema `planner_run` replaces 1570.

```text
{planner:"P_A"|"P_B",phase:"cold"|"polish"|"audit"|"rescue",
 objective:"haul"|"sprint",budget_s:number≥0,search_seed:uint64,
 schedule:"standard"|"audit",job_id:str,log:str,log_final_hash:SHA,
 checkpoint_parent_sha:SHA?,result:PlanSummary,
 cpu_s_total:number≥0,work_units_total:N,work_units_this_run:N,
 replays:{fog:Replay,full:Replay}}
Replay = {job_id:str,log:str,final_hash:SHA,initial_state_hash:StateHash,config_hash:SHA}
PlanSummary = every PlanResult field at 1741–1755 except actions
```

Freeze a row only when its dual execution and validation are complete. Archive incomplete jobs separately. `log` is run-relative. `final_hash` is the chain tip. Each Replay’s distinct registered job binds its exact config and initial state. The replay corresponding to the originating variant repeats the top-level job/log/tip. The companion row has `purpose="planner_replay"` and `replay_of=job_id` of the source. It replays the same actions and non-variant config from the corresponding initial state. Same `arrived` and integer Haul are required. Each result’s hashes, phase, schedule, budget, search seed and code must match its registered planner and source start where applicable. Parents in summary and row agree, null for fresh or warm-restart runs, otherwise the exact prior checkpoint-file digest for that planner/slot. A warm start can have an incumbent without a checkpoint parent. Record invocation CPU in `result.cpu_s`, cumulative deterministic work in `result.work_units=work_units_total`. Total CPU and work add this invocation to the checkpoint parent, or start at zero. Check the 1761 rank from validated actions on complete ties. Count a search once even though two episode logs verify its resulting actions.

**ExactReport and its proof.** `tools.exact_tiny.solve` returns the closed schema `exact_report`. `fixture` is the registered suite name. Derive it from the frozen initial hash for the fixture report. Use the same report layout with a registered test-case name in unit tests.

```text
{fixture:str,initial_state_hash:StateHash,config_hash:SHA,code_hash:SHA,
 status:"OPTIMAL"|"NO_ARRIVAL"|"UNKNOWN",optimum:N?,witness_actions:[Action]?,
 labels_sha:SHA?,unique_labels:N,expanded_labels:N,successor_count:N,
 cpu_s:number≥0,cap_reason:("label_cap"|"cpu_cap")?}
```

`OPTIMAL` requires an arriving witness, its integer Haul (including zero), a table digest and null cap reason. `NO_ARRIVAL` requires a completed table, null optimum/witness and null cap reason. `UNKNOWN` has null optimum/witness/table and one cap reason (label cap first if both hit together). It supplies no certificate. X1 stores this report and `exact_labels` table at their respective content addresses. An arriving optimum of zero requires each planner to replay an arrival at zero for Q-06. A proof of no arrival does not demonstrate attainment of an arriving optimum on the 40-case suite.

```text
exact_labels = {fixture:str,initial_state_hash:StateHash,root:SHA,rows:[LabelRow]}
LabelRow = {id:SHA,key:Key,edges:[Edge]}
Key = {state:StateRecord,batch:Batch}
Batch = {mode:"idle",start:null,prefix:"",remaining:0}
      | {mode:"open",start:StateRecord,prefix:str,remaining:N}
Edge = {choice:Choice,successor:SHA,dominated_by:SHA?}
Choice = {kind:"act",action:Action} | {kind:"extend",dir:"U"|"D"|"L"|"R"}
       | {kind:"close"}
```

`StateRecord` is exactly the complete recursive 897 serialization, including knowledge, plan, counters, ledger, world and config. `id` is SHA of `canon(key)`. Root is the idle key of the exact opening state. Rows are unique and ascending by id, edges unique and ascending by `canon(choice)` bytewise. For an open batch, `start` is the full idle pre-call state, `prefix` the nonempty attempted directions so far, and `remaining=64−len(prefix)`. Charge the call once on opening, run primitives under 795–800, and defer action-level cap/terminal accounting until closure per 1775. For an open key start from `replace(start,calls=start.calls+1,invalid_streak=0)`, apply the primitive kernel for the prefix in order, and carry its resulting state. Leave action-final plan invalidation, knowledge revision, forfeiture and cap precedence to the single batch close. Only an uninterrupted running prefix of length 1..63 can be an open row. In primitive action mode force closure after one direction. On refusal, interruption, terminal primitive or exhausted capacity, force closure to the exact idle state of `step(start,{"type":"moves","seq":prefix})`. Do not reopen or charge again. At any other open node enumerate voluntary close and each one-direction extension. At idle enumerate one-direction extensions (opening a batch) and all legal non-movement planner choices per 1748, 1776 and 1903. A voluntary close is the same single engine call on the stored prefix. Terminal rows have no edges. End-run may close a failing trace. Preserve terminal rows including zero-credit arrivals.

Use canonical representatives for equivalent quantity actions. Enumerate sell/jettison for every nonempty feasible ore-count submap in ore-id order. Buy every affordable legal unit count and distinct positive clipped refuel/repair quantity. Charges in each legal direction, other uses and switches by listed item/bit. Represent a full sale with omitted items and a full service fill with omitted qty, unit consumable with omitted qty. For a proper service subset or multi-unit consumable use explicit qty. Include scans and legal scanner buys in the certificate enumeration. Exclude zero-progress schema/semantic refusals as standalone actions. An interrupted open prefix still closes through the engine. For those equivalences V1 accepts the same representative set. A reported optimal witness uses the §6.4 terminal rank among these representations.

`successor` always hashes the **actual regenerated successor key**. With null `dominated_by` it must resolve to a row. Otherwise the kept ID must resolve to a reachable row whose future-relevant state, resources, packing mode and prefix satisfy 1775 relative to the regenerated successor. Preserve the preferred complete action prefix on rank ties. A cited dominator must itself be reachable from the root through exact, undominated edges. A dominance claim cannot establish its own reachability. Recover completed action prefixes from those paths when checking rank ties. V1 traverses from the root, regenerates the full choice set, replays every edge, independently verifies every dominance comparison and closure, rejects spurious/unreachable rows, and recomputes the best reachable terminal rank and witness. It checks `unique_labels=len(rows)`, `expanded_labels` = number of nonterminal expanded rows, `successor_count` = total edges for a completed proof (on UNKNOWN these are counts to date). A missing quantity or open-prefix edge fails, even if the witness itself replays. Internal lookup/compression and pruning may differ, but a completed proof must expose this independently checkable closure.

**Consumer evidence.** The following V1-owned schemas are closed.

```text
tiny_report = {suite_sha:SHA,brute_force_sha:SHA,rows:[{fixture:str,initial_state_hash:StateHash,
 exact_status:"OPTIMAL"|"NO_ARRIVAL"|"UNKNOWN",optimum:N?,exact_digest:SHA,
 closure_ok:bool,pa_job_id:str?,pb_job_id:str?}]}
independence = {pa_author:str,pb_author:str,pa_code_sha:SHA,pb_code_sha:SHA,
 pa_cache_root:str,pb_cache_root:str,distinct_authors:bool,disjoint_caches:bool,
 import_graph_sha:SHA,t20_ok:bool,pb_isolated_ok:bool,cache_audit_sha:SHA}
reset_audit = {membership_sha:SHA,rows:[{logical_ref:str,job_id:str,
 config_hash:SHA,initial_state_hash:StateHash,reset_hash:StateHash,inputs_sha:SHA,
 constants_hash:SHA,ore_counts:[N;6],prices:[N;6],start:BoundStart?,
 checkpoint_parent_sha:SHA?,reset_ok:bool,bound_inputs_ok:bool,lineage_ok:bool}]}
```

`suite_sha` is SHA of `canon([[fixture,initial_state_hash],…])` for the frozen 40 in C0 order. One row per fixture. Each exact digest locates the X1 report. Attach independently replay-validated 30-second P_A/P_B job IDs against that fixture. Use null for an unavailable planner job ID. V1 sets `closure_ok=true` only after validating the entire X1 proof. Resolve results by joining job → registered Agent/config/commitment → anchored episode → valid_final → arrived and integer Haul. Keep the matched initial hash for the fixture variant. Check each planner separately. Verify the five brute-force controls at 1903/1926 before setting check 1. Record their outcomes as V1 evidence `brute_force`, an ordered array of five `{fixture:str,exact_digest:SHA,arrived:bool,optimum:N?,agrees:bool}`. Include its file digest as required `brute_force_sha:SHA` in `tiny_report`.

For independence V1 checks separate authors, disjoint cache roots, P_B’s allowed imports and operation with routing/P_A absent. `import_graph_sha` and `cache_audit_sha` locate V1 evidence files of canonical sorted UTF-8 string pairs `[importer,imported]` and `[planner,absolute_resolved_cache_path]` respectively, under the same address convention. The reset rows are sorted by `(logical_ref,job_id)`, one per reached registered planner source/variant replay used for a bound or reference. Rebuild the opening from the registered start, verify its exact state, UB inputs and each checkpoint parent. `initial_state_hash` binds this job’s actual variant. `reset_hash` binds the opening used for `ub_inputs` (default fog for the shared physical bound). Reconstruct both when their variants differ. Match E-016’s `start` and the independently committed run manifest/registry for that snapshot. Include every violating tip through the job-ID join of 1582–1584. V2 checks file hashes, suite coverage/order, conditional fields, job identities, audit flags, parents, joins and arithmetic from validated files alone. Missing or mismatched required evidence leaves its check unestablished. A disproved asserted bound triggers the existing global-validity rule. T12 and cold-job retention are specified in E-014.

V2 owns `runs/<run_id>/evidence/v2/<certification_sha>.json`, schema `certification`, with `{membership_sha:SHA,ref_frozen_hash:SHA?,reached_slots:[str],checks:{c0:bool?,c1:bool?,c2:bool?,c3:bool?,c5:bool?},portable_coverage:bool?,status:"pending"|"passed"|"failed"}`. Order slots as in 1582. Use null for `ref_frozen_hash` only before the first reference freeze. A null check denotes unavailable evidence. Set passed only with all five checks and coverage true. Before policy evidence is due use pending for incomplete checks unless a check has already failed. At the reached certification barrier any false or unestablished requirement fails certification. V1 links V2’s returned file digest in the successor seed manifest. The certificate refers to the membership and frozen reference, so its digest has no cycle through that successor.

## E-012 — Public placement constants and profile access

**Lines 352–388, 623–638, 753–782, 1245–1252, 1338, 1350, 1971, 2014–2018, 2100–2110, 2222. Owners C0, E2, E3, E4, B2, B3, P1, H3, V1. Wave 0.**

Use immutable Python tuples with the following literal values in `core.constants` and in the generated `dh_api.public_rules`. Integers are Python `int`. All row ordering below is part of the ABI. Numeric categorical weights are per thousand in the listed draw order. Band-indexed arrays have five entries in `crust,shelf,lode,vent,core` order, including a vent entry. Indices identify the default law. Use the active profile’s `bands` and `band_terrains` for local path estimates.

```python
# Rows of (terrain code, weight).
BAND_MIX = (((2,700),(3,300)), ((2,150),(3,550),(4,300)),
            ((3,200),(4,550),(5,250)), ((6,1000),), ((7,600),(5,400)))
KEEL_GAP_LEFT = (1,2,3,4,5,6,7,8,9,22,23,24,25,26,27,28,29)
KEEL_GAP_MIN_SEP = 8
KEEL_GAP_WIDTH = 2
POCKET_COUNT = (3,5,4,0,6)
POCKET_CENTRE_X = (1,30)
POCKET_HALF_W = (1,4)
POCKET_HALF_H = (1,3)
# (last excluded top row, keel-row margin, gap-row margin,
#  first excluded bottom row, (protected x lo, hi), last protected spawn row)
POCKET_EXCLUSIONS = (2,1,1,116,(15,17),6)
POCKET_ATTEMPTS = 20
# (band name, inclusive rows, count, inclusive size, ordered (ore id,weight),
#  minimum tile-to-spine distance, minimum centre-to-spawn-column offset)
VEIN_SPEC = (
    ("crust",(3,16),3,(5,8),((1,500),(2,500)),3,3),
    ("shelf",(18,45),3,(10,16),((2,500),(3,500)),4,5),
    ("lode",(46,69),6,(14,28),((4,350),(5,300),(3,250),(6,100)),6,3))
VEIN_FILL_PERMILLE = 800
VEIN_CENTRE_ATTEMPTS = 50
LODE_CENTRE_SEP = 6
LODE_MIN_TYPES = 3
LODE_TYPE_ATTEMPTS = 20
SCATTER_PERMILLE = (30,30,20,0,25)
SCATTER_MIX = (((1,700),(2,300)), ((1,300),(2,450),(3,250)),
               ((2,300),(3,400),(4,200),(5,100)), (),
               ((3,400),(4,300),(5,200),(6,100)))
HAZARD_MIN_ROW = 4
RING_DIST = (1,2)
RING_GAS_PERMILLE = 600
SPINE_DIRECTIONS = ("D","L","R")
SPINE_POP_KEY = ("cost","steps","y","x")
SPINE_RELAX_KEY = ("cost","steps")
```

Footprints must fit the band and map, with all exclusions checked against the whole ellipse. Gap tiles are silicate rock. Follow the strict improvement/keep-first-predecessor rule and first nonstale depot pop at 364. The public law at 1338 includes these rules and the listed retry counts. Preserve the prescribed RNG consumption, including both ring draws at 388.

The `dh_api.public_rules` export list consists of all names in the declaration above and the names below.

```text
LINES BITS ITEMS ORE_GLYPHS TERRAIN_GLYPHS RulesProfile profile
BIT_TICKS BIT_FUEL_PCT ARMOUR_PCT FALL_DMG FALL_MAX RUBBLE_MAX ORE_MASS
PRICE_RANGE BURN_RANGE GAS_DMG_RANGE CAVE_DMG_RANGE MULT_RANGE HEAT_RATE_RANGE
SCAN_TICKS SCAN_FUEL PASSIVE_R SCAN_R FN_PERMILLE FP_PERMILLE ASSAY_BUCKETS
CELL_FU KIT_HP USE_TICKS SELL_TICKS SERVICE_TICKS SWITCH_TICKS
MARKET_FLOOR MARKET_STEP INVALID_STREAK_MAX MOVES_MAX EVENTS_PUBLIC_MAX
dig_ticks dig_fuel burn_slot lift_fuel lift_ticks heat_level armour
gas_after_shield gas_ppm cave_ppm ring_permille assay_interval cargo_mass
unit_price mandatory_shield_tier RULES_SHA256 RULES_MANIFEST
```

`profile(name:str)->RulesProfile` returns immutable public geometry/tables. Scored/default packages accept `"default"`. In a fixture or acceptance launcher build, include the single additional active public profile when required, including `"default-a4"` for A4. Raise `ValueError` on unavailable names. Build each package from public literals, with no private PROFILES registry, seed, arrays from a World, stream code, or step-9 validation parameters deployed. `RULES_SHA256:str` is the bare digest of the exact generated RULES.md bytes. `RULES_MANIFEST:dict[str,int]` is the generated name → one-based RULES line map at 1350. Each published game constant resolves to its declaration or governing rule in those bytes. Metadata digests and the line map need no self-referential digest inside RULES. C0 tests table types, order, export names and public-package isolation. E2 and B3 consume the same public placement law.

## E-013 — K2 eligibility at every reached reference freeze

**Lines 1576–1584, 1763–1765, 1928, 1933–1934, 2305–2307, 2331–2339, 2373–2376, 2403–2405, 2422, 2450. Owners V1, V2, H1, P1, P2. Wave 1 for V2 fixtures, wave 4 for evaluation.**

After applying the global validity gate and the existing reached-look clause-1 bracket and certification rules, derive `failed_slots` in ascending K2 order from the current snapshot. Include every H000–H025 slot whose immutable qualification status differs from `ok` or whose logical ref occurs in the current `uncovered` array. A pending required snapshot cannot authorize B. On a closed look with nonempty `failed_slots`, set clause 2 to `untested` with reason `k2_reference_failed` and those slots, before the missing-pair gate or numerical arrays. Apply this also after partial or complete B. Preserve all 20 verdict-table cells and apply the matching cell with the structured reason. Retain actual B launch/completion counts and the earlier authorization and results. Eligibility is required per K2 slot even when clause 1 is numerically FALSE. Overall certification failure elsewhere leaves eligible K2 available to clause 2.

For T39, global validity is passed for the eligibility edge cases. The reference-failure reason supplements the existing table cell even if that cell’s historical wording describes a skipped B.

If eligibility is restored in an authorized reference revision, reuse the originally registered B pairs and apply the per-model harness gates before any numerical comparison. An eligible closed run with missing required pairs is `harness-limited`. A pre-B resolved TRUE still skips unstarted B. A revised TRUE with completed eligible B still evaluates those pairs at the revised reference. Preserve Q-09, including an uncovered original score and its cold violation. For each authorized rescue at 1928/2307, use the strongest successfully converted new witness by 1761. If the best new witness is unconvertible, include earlier feasible portable incumbents in selecting the strongest portable input, and run cold when there is none. Each planner gets at most one registered rescue per affected slot/stage. Recompute certification on the cumulative union even if the reference values did not move. A numerical clause-1 FALSE stands.

T39 includes 52 completed jobs, one newly uncovered K2 slot after a final-call 65-step commit, its later portable repair, and a late violation outside K2. Check eligibility, preservation of all original jobs, the two clause states and the table verdict at each snapshot.

## E-014 — Cold qualification and the common budget ladder

**Lines 1570–1576, 1614–1617, 1866–1870, 1925–1929, 1935–1937, 2189, 2294–2296, 2301–2303. Owners C0, H1, V1, V2, P1, P2. Wave 0 for the manifest, wave 1 for arithmetic fixtures.**

Use one standard Haul budget ladder, in CPU seconds per planner per seed, `(600,1200,2400)`. Start at 600. Only check-2 failure advances the standard rung. The held-out ladder starts at the rung adopted on dev. At 2400 a failed dev convergence pre-check blocks phase 1. A failed held-out convergence check fails check 2. No additional doubling. On advancement regenerate all affected standard Haul colds at the new rung, requalify those slots and repeat the own-checkpoint comparison. The dev 32–63 feasibility witnesses are a fixed exception. Start each at 60 s, allow its single check-0 escalation at 240 s, and retain the better independent result for each planner. Standard rung changes do not schedule those witnesses again.

For check 0 and T12, require *each* retained cold planner to arrive with integer Haul ≥1, and in *each* variant require eight validated random scores and `10 × sum(eight Hauls) ≤ 8 × H_cold`. Use §6.4’s one fresh audit-schedule escalation at 4 × that slot’s initial budget, seed 1, for a failing planner, both for an anchor failure. Rank the retained jobs independently by 1761, preferring an arrival to failure and the earlier job on an exact tie. If a planner’s standard and escalation runs both fail to arrive, retain that planner’s standard terminal failure. Freeze `H_cold=max(retained Hauls)`. Unresolved dev failures block release and held-out failures keep their slot. Add `cold_jobs` to each seed row, null when unmeasured, otherwise `{pa_standard:str,pb_standard:str,pa_retained:str,pb_retained:str}` giving the four PlannerRun job IDs. Retained may equal standard. Preserve prior-rung snapshots.

Check 2 uses each planner’s own **standard** checkpoint on dev 0–23 or H000–H023 and 3b additional seconds to reach 4b. Keep all existing gain inequalities, exact arithmetic and promotion of improvements. Additionally fail if *either planner* changes from no arrival at b to an arrival at 4b, even at zero Haul or with an unchanged paired maximum. Check the per-planner flags before aggregating Hauls. The §9.2 job count continues to count each conditional extra run when reached.

## E-015 — Canary evidence for enabled launchers

**Lines 1291–1300, 1454–1466, 1541–1545, 1664–1673, 2233, 2298–2301, 2339. Owners C0, H1, H3, V1, V2. Wave 0 for the registry link, wave 1 for the offline launcher tests.**

Record `controller_track:"enabled"|"omitted_controller_outage"` in the phase-1 study registration, with required `controller_reason:str?`, nonempty only for omission. A declared controller-only outage before preregistration omits its controller bundle checks, authoring launcher audit and authoring sessions. Use the expert for both selected scripts as at 2339. Require the isolated FRP, its offline bundle/launcher controls before initial A7, the unchanged A7 headroom calculation and all checks for every enabled launcher. After A7 release run the matching live canaries for enabled launchers before preregistration. A failed required preflight holds registration. After registration apply the global gate to an invalid scored launcher, suspend a changed launcher per 1664, and apply the existing harness gate to missing eligible B pairs at operational closure.

For each launcher freeze a private `launcher_key` file with exactly `{account,os_user,harness_git,os_image_sha,argv,environment_sha,prompt_delivery_sha,harness_sha,server_sha,sandbox_sha,adapter_sha,cli_sha,model,effort,bundle_sha}`. `os_user,harness_git` are nonempty strings, `account,model,effort` are strings or null, `argv` an ordered array of registered template strings, and SHA fields bare SHA or null when inapplicable. Include the deployed bundle digest for CPU launchers. Bind `harness_sha` to the frozen harness source, and `environment_sha` to the registered sanitized environment template. V1 stores its canonical bytes at `runs/<run_id>/evidence/v1/<launcher_key>.json`, addressed by their bare SHA. The E-010 row’s `launcher_key` is this digest. `canary_run_id` selects V1’s matching canary report. H1 pins the canonical V1 report in the preflight index’s `canary` file, whose `bindings` array is sorted by `(canary_run_id,launcher_key)`. The binding `{canary_run_id:str,launcher_key:SHA,passed:bool,completed_utc:utc}` in that report is checked against the job and 1664’s seven-day start window. Validate all applicable controls in the full underlying report. For `llm_step` also require agreement with the existing Agent field. For held-out FRP/controller and any other launcher subject to a matching canary both registry fields are required non-null. Join each episode through its header job ID. For offline dev/fixtures with no live check due, the canary ID is null. For a job without a keyed launcher both fields are null. A preflight job may have a null canary ID while producing that evidence. For a permitted mid-run requalification, retain the original job row and store the new binding as a canonical H1 blob in the phase evidence index under `renewal/<job_id>/<first_invocation_id>`, with content `{job_id:str,first_invocation_id:int≥1,launcher_key:SHA,canary_run_id:str}` before the next affected grant. V1 applies bindings in ascending first-invocation order, checks the replacement report and enforces the pinned study settings. A change that needs fresh preregistration follows §9.1.

## E-016 — Opening row for a checkpoint-relative upper bound

**Lines 786–788, 1574, 1872–1882, 1894–1899, 1918, 2215. Owners C0, X1, P1, P2, V1, V2. Wave 0.**

Use `BoundStart={y:N,credits:N,cargo:[N;6],sold_surface:[N;6],hold_tier:N,shield_tier:N}`, copied from the verified opening rig and surface counters. Require `0≤y≤depot_row` and tiers in profile range. Keep `start=null` for a fresh ordinary reset. It uses the profile spawn, start credits, empty cargo/counters and zero tiers. Add required `start:BoundStart?` to `ub_inputs` at 1574. `ore_counts` counts map ore only. For either start, compute

```text
required = max({0} ∪ {heat_level(r, profile) − 1 for y < r ≤ profile.depot_row})
gate_cost = sum(profile.tier_price[shield][k] for shield_tier < k ≤ required)
```

Here `shield` is the index in LINES. If a required tier is absent the profile admits no such crossing by purchase. In that case conservatively deduct zero shield cost. Tiers already owned cost zero. Use current credits, held plus remaining ore, prior surface counters and incremental hold costs at 1882 for each reachable final hold tier. Below the gate the mandatory shield deduction is zero. The mandatory market bound uses the same numeric record and serialized profile tables for X1 and V2. For the closed `ub_inputs` at 1574 compute `inputs_sha=SHA256(canon({ore_counts,prices,start,lp}))`, `reset_hash=state_hash(opening)` and `constants_hash` per 1574 with `profile` the complete serialized active profile. V1 publishes those exact canonical constants bytes at `runs/<run_id>/evidence/v1/<constants_hash>.json`. V2 loads the tables there and checks the independently registered constants. Authenticate and check the digests independently. V1 regenerates all physical inputs, V2 independently computes the bound and applies E-001 to unavailable evidence. T38 uses two equal-resource checkpoints on opposite sides of the level-3 entry with a lower shield tier and verifies the different unpaid deductions, plus the 400 kg/prior-sales case. The optional transport bound retains its fresh-default-only domain.

## E-017 — Latched expert with an unavailable descent estimate

**Lines 1011–1013, 1969–1974, 1977–1988, 1992–2000, 2219, 2256, 2259–2260. Owners B2, V1, H1. Wave 3, before any tuning.**

Evaluate the deadline inequality only when `est_last_leg` exists. Preserve the existing terminal, emergency and needed RETURN actions. When ENDGAME is already latched and `est_last_leg` is unavailable, retain the latch. In this case choose the first available action from the list below, before evaluating rule 5.

1. At base with any cargo, `{"type":"sell"}`. Recompute on the next observation.
2. Use the existing rule-8 positive financing target, with its feasibility, tie and invalidation rules. Otherwise take the reachable gap/exploration move prescribed by rule 9 with the real rig. For multiple known gap candidates use smallest `(route.steps,y,x)` among nonempty, feasible public paths. Apply rule 9’s scan only with scans enabled and with the reserve test of rule 7. In full, use the known gap move when available.
3. At a blocked keel crossing, use a carried charge on a legal adjacent centre if its footprint clears a known blocking keel tile in the next keel band below. Choose the first qualifying direction in `D,L,R,U` order. Re-evaluate after the effect.
4. With none available submit `{"type":"end_run"}`.

Here an available move has a nonempty reachable public path with an admissible first primitive and a target still valid under 1993. When rule 9 first latches with no route or target, apply this guard on that same call. While processing the guard, skip rule 9’s instruction to latch again. A projected route becoming available resumes rule 5 from the current observation. Procurement and any depot move still require the actual rule-5 preconditions, including the gate kit before a depot move. B2 freezes a golden full-hold case with all known gaps blocked by ore. The first action at base is a whole-hold sell. Replan with the empty hold on the next call. Also freeze a scan-disabled, empty-hold case with no feasible financing, gap, exploration or charge. Expect `end_run`.

## Q-10 — Which D7 purchase scope gates?

E-003 provisionally gates on `"durable"` and reports both scopes with item frequencies. Sections 3 and 8.3 apply.

## E-018: import table clarifications from T20

**Owners V1, H1, H2, H3, B1 and E1. Applies from wave 3.**

1. **`core.canon` is importable by H1, H2 and the H3 trusted parent.** `core.canon` is stdlib-only and carries no game state, and V2 may already import it. §7.1's "May import" column for H1, H2 and H3 (trusted parent) therefore gains `core.canon`. The isolated runner and dev client still import only stdlib, NumPy and `dh_api`. V1's T20 allowed-edge table adds these edges.
2. **B1 baselines are standalone modules.** Each B1 baseline is packed and run as its own bundle, so `agents.dive` and `agents.greedy` must NOT import `agents.random_agent` or each other. The §7.2 phrase "their own files" means files inside that policy's own bundle. Shared helpers are duplicated or come from `dh_api`.
3. **No exceptions are added for the other T20 findings.** `core.physics` must not import `core.wire`; only the foundation modules, E1 market and E3 knowledge are allowed. Production `server/*` must not import `deephaul.testing`; a fixture loader that serves registered `fixture:<name>` starts reads the C0 fixture JSON bytes as data and does not import the testing package. Each owner fixes its own edge.

## E-019: replacement of the exact tiny suite

**Lines §6.4 1903–1926, E-005, E-011. Owners C0, X1, P1, P2, V1. Wave 3.**

On the real engine, 39 of the 40 registered tiny openings and all 8 spares exceeded the 2,000,000-label E-011 cap, so the exact solver returned UNKNOWN (X1-05). The specified suite therefore could not be certified.

**What was done.** C0 and X1 froze a replacement suite with ordered SHA `2e3a7c35469e7daabb5ebc17cf9340e090e4cc06717b97956dd9a99903f5cf4c`, recorded in `deephaul/testing/fixtures/frozen_tiny_suite.json`.
- It keeps the same 40 names, maps, hidden rules and order, with shorter horizons and explicit E-005 checkpoint endowments.
- Every case has an OPTIMAL ExactReport.

**Results.** Both planners are individually exact on all 40 cases in both variants at the 30 CPU-second budget (P1 and P2 check 1, 80/80 each).

**What the replacement loses** (C0-18, C0-19):
- Most openings now allow only one or a few calls.
- Multi-trip coverage is gone on `surface` and `return-from-core`.
- The live purchase on `late-upgrades` is gone.
- Sale, switch and charge sequences are shorter.
- None of the 8 spares is viable.

Check 1 on this suite is therefore **weaker evidence of planner exactness** than §6.4 intended.

**Status.** The replacement is provisional. It is acceptable for phase 0.
