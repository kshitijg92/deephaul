from copy import deepcopy
from dataclasses import asdict, fields, replace
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from hypothesis import given, strategies as st
import numpy as np
import pytest

from deephaul.core import constants as C
from deephaul.core.hashing import canon, obs_hash, state_hash, state_record
from deephaul.core.parse import apply_envelope_notes, parse_envelope
from deephaul.core.rng import draw, draw_array, heldout_seed, salt_commitment, seed_commitment, splitmix64, stream
from deephaul.core.types import Config, SchemaError
from deephaul.core.wire import enrich_observation, knowledge_view_equal, public_reply, state_delta
from deephaul.schemas.validate import validate, validate_action
from deephaul.testing import stub_engine as E, stub_trip_kernel as K
from deephaul.testing.fixtures import corpus, recorded_observations, tiny_world, tiny_world_cases
from deephaul.tools.build_dh_api import build
from deephaul.tools.check_spec_numbers import counts
from deephaul.tools.generate_rules import render_rules

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "deephaul/testing/fixtures"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def test_default_shape_and_tables():
    prof = C.profile("default")
    assert (prof.width, prof.height, prof.spawn, prof.base_x, prof.depot_row) == (32, 120, (16, 0), (12, 19), 119)
    assert prof.budgets == ((3000, 400), (2400, 150))
    assert prof.bit_price == (0, 165, 390, 210)
    assert (prof.tier_price[3], prof.tier_value[2]) == ((0, 350, 800, 180, 220), (100, 140, 230, 360, 560))
    assert C.mandatory_shield_tier(prof) == 2
    assert [C.heat_level(y, prof) for y in (69, 70, 74, 78, 82)] == [0, 1, 2, 3, 0]
    assert len(fields(Config)) == 9
    assert E.make_config("sprint").tick_budget == 2400
    assert E.make_config("sprint").call_cap == 150
    with pytest.raises(ValueError):
        C.profile("unregistered")


@pytest.mark.parametrize("tile,bit", list(product(range(2, 9), range(4))))
def test_dig_matrix_and_ceiling(tile, bit):
    slot = 0 if tile == 8 else tile - 2
    assert C.burn_slot(tile) == slot
    assert C.dig_ticks(tile, bit) == C.BIT_TICKS[bit][slot]
    lo, hi = C.BURN_RANGE[slot]
    for burn in range(lo, hi + 1):
        assert C.dig_fuel(burn, tile, bit) == math.ceil(burn * C.BIT_FUEL_PCT[bit][slot] / 100)


@pytest.mark.parametrize("tile", [0, 1, 9, 10, 11])
def test_nondiggable_codes(tile):
    with pytest.raises(ValueError):
        C.dig_ticks(tile, 0)


@given(value=st.integers(0, 400), span=st.integers(1, 401))
def test_assays_contain_truth_and_narrow(value, span):
    lo = 31
    hi = lo + span - 1
    truth = lo + value % span
    low, high = lo, hi
    for buckets in C.ASSAY_BUCKETS:
        left, right = C.assay_interval(truth, lo, hi, buckets)
        low, high = max(low, left), min(high, right)
        assert lo <= left <= low <= truth <= high <= right <= hi
    assert low == high == truth


def test_worked_numeric_examples():
    assert C.assay_interval(137, 30, 180, 2) == (106, 180)
    assert C.assay_interval(137, 30, 180, 4) == (106, 143)
    assert C.assay_interval(137, 30, 180, 8) == (125, 143)
    assert C.armour(C.gas_after_shield(27, 4), 1) == 13
    assert [C.armour(8, t) for t in range(5)] == [8, 8, 7, 6, 5]
    assert [C.lift_fuel(m) for m in (79, 80, 399, 400)] == [0, 1, 4, 5]
    assert [C.lift_ticks(m) for m in (79, 80, 399, 400)] == [0, 0, 0, 1]
    assert [C.ring_permille(p, p) for p in (40, 100, 200)] == [160, 400, 600]


def test_rng_draw_and_seed_known_answers():
    rng = stream(0, "rules")
    assert [draw(rng, *bounds) for bounds in C.PRICE_RANGE] == [13, 37, 72, 114, 56, 401]
    generator = stream(17, "air", 4)
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence([17, 4, 4])))
    assert np.array_equal(draw_array(generator, 0, 50, (2, 4)),
                          expected.integers(0, 50, (2, 4), endpoint=True, dtype=np.int64))
    assert draw_array(generator, 9, 9, (1,)).dtype == np.dtype(np.int64)
    assert draw(generator, 7, 7) == 7
    assert splitmix64(0) == 0xE220A8397B1DCDAF
    assert splitmix64(1) == 0x910A2DEC89025CC1
    salt = bytes(range(32))
    assert heldout_seed(salt, 7) == int(sha256(salt + b"heldout\x00\x00\x00\x07").hexdigest()[:16], 16)
    assert salt_commitment(salt) == "sha256:" + sha256(salt).hexdigest()
    assert seed_commitment(1) == "sha256:" + sha256(bytes(7) + b"\x01").hexdigest()


def test_rng_uses_four_explicit_seed_words():
    seed = 0xfedcba9876543210
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence([0x76543210, 4, 7, 0xfedcba98])))
    assert draw_array(stream(seed, "air", 7), 0, 999, (3, 5)).tolist() == (
        expected.integers(0, 999, (3, 5), endpoint=True, dtype=np.int64).tolist())


@pytest.mark.parametrize("case", corpus("action") + corpus("event") + corpus("log"), ids=lambda c: c["id"])
def test_schema_vectors(case):
    expect = case["expected"]
    if expect["valid"]:
        validate(expect["schema"], case["input"])
    else:
        with pytest.raises(SchemaError):
            validate(expect["schema"], case["input"])


@pytest.mark.parametrize("case", corpus("rpc"), ids=lambda c: c["id"])
def test_rpc_method_contracts(case):
    request = case["input"]
    stem = "rpc_" + request["method"].replace(".", "_")
    if case["expected"]["valid"]:
        validate("dh-rpc/0.2", request)
        validate(stem + "_request", request)
        validate(stem + "_result", case["expected"]["result"])
    else:
        with pytest.raises(SchemaError):
            validate("rpc_request", request)


@pytest.mark.parametrize("value", [True, -1, 0, 1.25, float("nan"), float("inf"), "1"])
def test_ordinary_integer_constraints(value):
    cfg = Config()
    assert validate_action({"type": "buy", "item": "fuel_cell", "qty": value}, cfg) is not None


def test_registered_geometry_and_semantic_refusals_are_distinct():
    default = Config()
    tiny = replace(default, profile="tiny-stub", action_set="primitive")
    assert validate_action({"type": "move_to", "x": 31, "y": 119}, default) is None
    assert validate_action({"type": "move_to", "x": 5, "y": 5}, tiny) is not None
    assert validate_action({"type": "move_to", "x": 4, "y": 5}, tiny) is None
    assert validate_action({"type": "moves", "seq": "D" * 64}, tiny) is None
    assert validate_action({"type": "moves", "seq": "D\n"}, default) is not None
    assert validate_action({"type": "moves", "seq": "D" * 65}, default) is not None


def test_rpc_ingress_can_count_invalid_game_action_and_errors_are_closed():
    request = fixture("rpc_act_example")["request"]
    for action in [None, [], 0, True, {"type": "nonsense"}]:
        invalid_game_action = {**request, "params": {**request["params"], "action": action}}
        validate("rpc_act_ingress", invalid_game_action)
        validate("rpc_request", invalid_game_action)
    case = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "bad params"}}
    validate("rpc_error", case)
    with pytest.raises(SchemaError) as exc:
        validate("rpc_error", {**case, "error": {**case["error"], "secret": "forbidden field"}})
    assert exc.value.path == "/error/secret"


def test_observation_shapes_and_clipped_viewport():
    observations = recorded_observations()
    assert len(observations) == 1000
    for obs in observations:
        validate("observation", obs)
    observations = observations[:6]
    observations.append(fixture("obs_example"))
    for obs in observations:
        validate("deephaul.obs/0.2", obs)
        assert obs["status"]["cargo_mass"] == C.cargo_mass(tuple(obs["status"]["cargo"][g] for g in C.ORE_GLYPHS))
        for path in ("known_terrain", "scan_tot"):
            bad = deepcopy(obs)
            if path == "known_terrain":
                bad[path][0] = "?"
            else:
                bad[path]["001"] = [0]
            with pytest.raises(SchemaError):
                validate("observation", bad)
    obs = E.observe(E.reset(3, E.make_config()), "json")
    assert len(obs["view_tiles"]) == 66
    assert len(obs["known_terrain"]) == 120
    with pytest.raises(SchemaError):
        validate("observation", {**obs, "view": "duplicate viewport"})


@pytest.mark.parametrize("raw", [
    '{"action":{"type":"moves","type":"scan"}}',
    '{"action":{"type":"buy","item":"refuel","qty":NaN}}',
    '{"action":{"type":"buy","item":"refuel","qty":Infinity}}',
    '{"action":{"type":"buy","item":"refuel","qty":1.00000000000000001}}',
    '{"action":{"type":"scan"}',
    '{"action":{"type":"scan"},"notes":"\\ud800"}',
    '{"action":{"type":"scan"},"notes":null}',
    '{"action":{"type":"scan"},"extra":0}',
])
def test_parser_strictness_and_no_note_update(raw):
    out = parse_envelope(raw, Config())
    assert out["action"] is None and out["notes"] is None and not out["valid"] and out["error"]
    assert apply_envelope_notes("previous", raw, Config()) == "previous"


def test_parser_last_valid_candidate_and_unicode_length():
    cfg = Config()
    preceding = 'The prompt had {"status":{"tick":0}}. {"action":{"type":"scan"},"notes":"old"}'
    valid = canon({"action": {"type": "moves", "seq": "DD"}, "notes": 'x } { " \\ y'}).decode()
    trailing = '{"action":{"type":"move_to","x":32,"y":0}}'
    parsed = parse_envelope(preceding + valid + trailing, cfg)
    assert parsed == {"action": {"type": "moves", "seq": "DD"}, "notes": 'x } { " \\ y', "valid": True, "error": None}
    assert apply_envelope_notes("old", '{"action":{"type":"scan"}}', cfg) == "old"
    assert apply_envelope_notes("old", '{"action":{"type":"scan"},"notes":""}', cfg) == ""
    for length in (1999, 2000, 2001):
        raw = canon({"action": {"type": "scan"}, "notes": "🧊" * length}).decode()
        assert parse_envelope(raw, cfg)["valid"] == (length <= 2000)
    assert parse_envelope('{"action":{"type":"buy","item":"recall","qty":2e0}}', cfg)["action"]["qty"] == 2


def test_canon_and_state_hashes():
    from deephaul.core import engine as E
    assert canon({"β": (True, None, -2), "a": 1}) == '{"a":1,"β":[true,null,-2]}'.encode()
    with pytest.raises(ValueError):
        canon({"x": float("nan")})
    known = fixture("golden_hashes")
    assert len(known["states"]) == 3
    for item in known["states"]:
        assert "sha256:" + sha256(canon(item["state_record"])).hexdigest() == item["digest"]
        assert len(item["state_record"]["ledger"]) == 12
        assert item["state_record"]["world"]["spine"]["dtype"] == "i2"
    cases = {"stub-reset": E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub")),
             "heated-checkpoint": dict(tiny_world_cases(backend=E))["hot-checkpoint"]}
    for item in known["states"]:
        if item["name"] in cases:
            assert state_record(cases[item["name"]]) == item["state_record"]
            assert state_hash(cases[item["name"]]) == item["digest"]
    assert obs_hash(known["observation"]["value"]) == known["observation"]["digest"]
    big = cases["stub-reset"]
    be = replace(big, world=replace(big.world, spine=big.world.spine.astype(">i2")))
    assert state_hash(be) == state_hash(big)


def test_golden_hashes_across_processes():
    script = """
from dataclasses import replace
from deephaul.core.hashing import state_hash, obs_hash
from deephaul.core.wire import enrich_observation
from deephaul.core import engine as E
from deephaul.testing.fixtures import tiny_world, tiny_world_cases
from deephaul.core.types import Rig
e = E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub"))
print(state_hash(e))
world = tiny_world("route-merge")
s = E.initial_state(world,E.make_config(profile="tiny-route-merge", variant="full"),
    rig=Rig(1,2,300,100,400,(0,0,0,3,0,0),(0,0,0,0,0),3,1,(0,0,0,0)))
s = replace(s, know=replace(s.know,burn_lo=world.rules.burn,burn_hi=world.rules.burn))
print(state_hash(s))
print(state_hash(dict(tiny_world_cases(backend=E))["hot-checkpoint"]))
s = E.reset(0,E.make_config())
for seq in ("LR"*32, "RL"*32, "LR"*4, "DDDDD"):
    s, _ = E.step(s, {"type":"moves", "seq":seq})
s, r = E.step(s, {"type":"scan"})
print(obs_hash(enrich_observation(E.observe(s),r)))
"""
    expected = fixture("golden_hashes")
    for seed in ("1", "23"):
        actual = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, text=True,
                                         env={**os.environ, "PYTHONHASHSEED": seed})
        assert actual.splitlines() == [*(s["digest"] for s in expected["states"]), expected["observation"]["digest"]]


def test_public_truncation_and_enrichment_wire():
    good = fixture("long_macro")
    full = good["full"]
    assert full["executed"] == 64 and len(full["events"]) == 96
    assert public_reply(full) == good["public"]
    assert good["public"]["events"] == full["events"][:39] + [{"e": "more", "count": 57}]
    validate("receipt_full", full)
    validate("receipt_public", good["public"])
    with pytest.raises(SchemaError):
        validate("receipt_full", good["public"])
    over = {**full, "events": full["events"][:41]}
    assert public_reply(over)["events"][-1] == {"e": "more", "count": 2}
    limit = {**full, "events": full["events"][:40]}
    assert public_reply(limit) is limit
    preview = fixture("preview_example")
    assert public_reply(preview) is preview
    validate("preview", preview)
    obs = recorded_observations()[0]
    merged = enrich_observation(obs, public_reply(full))
    assert obs["last_receipt"] is None and obs_hash(obs) != obs_hash(merged)
    validate("observation", merged)


def test_complete_log_and_rpc_examples():
    from deephaul.core import engine as E
    from deephaul.core.canon import log_record_hash, log_record_loads
    for action in fixture("action_examples"):
        validate("action", action)
    validate("envelope", fixture("envelope_example"))
    validate("receipt_full", fixture("receipt_example"))
    rpc = fixture("rpc_act_example")
    validate("rpc_request", rpc["request"])
    validate("rpc_play_act_result", rpc["response"])
    prev = "0" * 64
    episode = None
    for line in (FIXTURES / "log_example.jsonl").read_bytes().splitlines():
        row = log_record_loads(line)
        validate("log", row)
        assert row["prev"] == prev and log_record_hash(row) == row["hash"]
        prev = row["hash"]
        if row["rec"] == "header":
            assert row["seed_ref"] == "dev:000"
            episode = E.reset(0, Config(**row["config"]))
            assert state_hash(episode) == row["initial_state_hash"]
        if row["rec"] == "step":
            parsed = parse_envelope(row["raw"], episode.config)
            assert parsed["action"] == row["parsed"] and parsed["valid"] == row["valid"]
            episode, full = E.step(episode, parsed["action"])
            assert full == row["reply_full"]
            obs = enrich_observation(E.observe(episode), public_reply(full))
            assert obs == row["observation"] and obs_hash(obs) == row["obs_hash"]
            assert state_hash(episode) == row["state_hash"]
        if row["rec"] == "final":
            assert state_hash(episode) == row["final_state_hash"]


def test_stub_is_pure_and_delivers_terminal_messages():
    cfg = E.make_config(profile="tiny-stub", tick_budget=5, call_cap=1)
    initial = E.initial_state(tiny_world("stub"), cfg)
    start_hash = state_hash(initial)
    done, reply = E.step(initial, {"type": "moves", "seq": "D" * 5})
    assert done.calls == 1 and done.tick == 5 and done.outcome == "arrived"
    assert reply["events"][-1] == {"e": "end", "outcome": "arrived"}
    assert state_delta(initial, done) == reply["d"]
    assert state_hash(initial) == start_hash
    validate("receipt_full", reply)
    same, refused = E.step(done, None)
    assert same is done and refused["error"] == "episode_over"
    assert knowledge_view_equal(E.knowledge_view(initial), E.knowledge_view(E.initial_state(tiny_world("stub"), cfg)))
    assert not knowledge_view_equal(E.knowledge_view(initial), E.knowledge_view(done))
    assert all(not arr.flags.writeable for arr in (initial.terrain, initial.ore, initial.hazard,
                                                    initial.know.terrain_k, initial.know.hz_tot))
    invalid = initial
    for _ in range(10):
        invalid, reply = E.step(replace(invalid, config=replace(cfg, call_cap=20)), None)
    assert invalid.outcome == "invalid_streak" and reply["error"] == "bad_action"


def test_stub_trip_calls_match_the_stub_engine_on_open_space():
    initial = E.initial_state(tiny_world("stub"), E.make_config(profile="tiny-stub"))
    rules = initial.world.rules
    scenario = K.Scenario(initial.config.profile, initial.terrain, initial.ore, initial.hazard, rules.price, rules.burn,
                          rules.gas_dmg, rules.cave_dmg, rules.heat_rate)
    rs = K.RigState(initial.rig, 0, 0, 20, 5, "macro", initial.sold_surface, initial.know.burn_hi)
    (plan,) = K.propose(scenario, rs, objective="haul", max_plans=10, route_alts=4, work_units=30, seed=0)
    assert not K.propose(scenario, rs, objective="haul", max_plans=10, route_alts=4, work_units=4, seed=0)
    assert K.complete(scenario, rs, objective="haul", beam=2, max_trips=2, max_plans=1, work_units=30, seed=0) == [K.EpisodePlan((plan,), plan.est_tick, plan.est_calls, plan.est_haul)]
    for action in plan.actions:
        initial, _ = E.step(initial, action)
    assert initial.outcome == "arrived" and initial.tick == plan.est_tick and initial.calls == plan.est_calls
    assert initial.rig.credits == plan.est_haul


def test_tiny_suite_count_geometry_and_shapes():
    suite = dict(tiny_world_cases(backend=E))
    assert tuple(suite) == C.TINY_NAMES
    desc = fixture("tiny_cases")
    assert [c["name"] for c in desc["cases"] + desc["spares"]] == list(C.TINY_NAMES + C.SPARE_NAMES)
    for name, state in suite.items():
        prof = C.profile(state.config.profile)
        shape = (prof.height, prof.width)
        assert state.world.terrain0.shape == shape == state.know.terrain_k.shape
        assert state.hazard.dtype == np.uint8 and not state.world.ore0.flags.writeable
        if name in C.CHECKPOINT_NAMES:
            assert state.tick > 0 and state.rig.cargo != E.ZEROS
            continue
        mutable = (state.world.terrain0 >= 2) & (state.world.terrain0 <= 8)
        if prof.item_max[2]:
            mutable |= state.world.terrain0 == 9
        if name in C.MICRO_NAMES:
            assert prof.width <= 4 and prof.height <= 6 and state.config.tick_budget <= 48
            assert np.count_nonzero(mutable) <= 8 and np.count_nonzero(state.world.ore0) <= 4
        else:
            assert prof.width <= 8 and prof.height <= 14 and state.config.tick_budget <= 96
            assert np.count_nonzero((state.terrain != 9) | bool(prof.item_max[2])) <= 24
            assert np.count_nonzero(mutable) <= 12 and np.count_nonzero(state.world.ore0) <= 6
    for name in C.SPARE_NAMES:
        assert not tiny_world(name).terrain0.flags.writeable


def test_public_rules_generated_and_no_private_algorithm():
    text, manifest = render_rules()
    assert (ROOT / "docs/RULES.md").read_text() == text
    assert json.loads((ROOT / "docs/rules_manifest.json").read_text()) == manifest
    assert "splitmix" not in text and "jitter" not in text and "840" not in text
    lines = text.splitlines()
    assert "per thousand" in lines[manifest["RING_BASE"] - 1]
    assert counts()["stage_b_hard_max"] == 22000


def test_dh_api_build_uses_only_vendored_sources():
    with TemporaryDirectory() as directory:
        source = Path(directory)
        core = source / "deephaul/core"
        core.mkdir(parents=True)
        docs = source / "docs"
        docs.mkdir()
        for name in ("RULES.md", "rules_manifest.json"):
            (docs / name).write_bytes((ROOT / "docs" / name).read_bytes())
        for module in ("types", "constants"):
            (core / f"{module}.py").write_bytes((ROOT / f"deephaul/core/{module}.py").read_bytes())
        with pytest.raises(FileNotFoundError, match="observe.py"):
            build(source, root=source)
        (core / "observe.py").write_text("from deephaul.core.types import Knowledge\ndef decode_obs(obs): return obs\n")
        (core / "pathing.py").write_text("from deephaul.core import constants\ndef plan_path(*a): return None\n")
        package = build(source, root=source)
        assert set(path.stem for path in package.glob("*.py")) == {
            "__init__", "types", "constants", "observe", "pathing", "policy", "obs", "local_preview", "public_rules"
        }
        subprocess.run([sys.executable, "-c", """
import sys
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
from dh_api.public_rules import RULES_SHA256, RULES_MANIFEST
from dh_api import constants, public_rules, types
from hashlib import sha256
from pathlib import Path
assert RULES_SHA256 == sha256(Path("docs/RULES.md").read_bytes()).hexdigest()
assert "PROFILES" not in vars(constants) and "PROFILES" not in vars(public_rules)
assert not {"SeedStore", "HiddenRules", "GameState", "Incumbent"} & vars(types).keys()
assert decode_obs({}) == {} and plan_path() is None and len(RULES_SHA256) == 64 and RULES_MANIFEST
assert not any(name == "deephaul" or name.startswith("deephaul.") for name in sys.modules)
"""], cwd=source, check=True)
        (core / "observe.py").write_text("from . import state\n")
        with pytest.raises(ValueError, match="private module"):
            build(source, root=source)


def test_manifest_and_controller_runner_examples():
    validate("deephaul.run/0.2", fixture("run_manifest_example"))
    validate("deephaul.manifest/0.2", fixture("seed_manifest_example"))
    for case in fixture("runner_examples"):
        method = case["request"]["method"]
        validate(f"runner_{method}_request", case["request"])
        validate(f"runner_{method}_response", case["response"])


def test_open_spec_edges_are_reproducible():
    preview = dict(fixture("preview_example"), plan_id="p-10000")
    validate("preview", preview)
    assert validate_action({"type": "move_to", "plan_id": "p-10000", "confirm": True},
                           Config(call_cap=65535)) is None
    recovered = parse_envelope('prefix { {"action":{"type":"scan"}}', Config())
    assert recovered["valid"] and recovered["action"] == {"type": "scan"}
