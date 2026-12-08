"""dh-0.3: one recall use per game, named rejection reasons, the dh-0.3 prompt assets, dh-0.2.1 unchanged."""
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random

import pytest

from deephaul.core import engine, physics
from deephaul.core.canon import canon
from deephaul.core.hashing import state_record
from deephaul.core.parse import parse_envelope
from deephaul.core.state import GameState, GameState03
from deephaul.core.types import KnowledgeView
from deephaul.harness.reasons import CAUSES, PHRASES, SUFFIX, action_code, reply_code
from deephaul.schemas.validate import validate, validate_action

ROOT = Path(__file__).resolve().parents[2]
SEED = 9000
V03, V021, LOOP = "dh-0.3", "dh-0.2.1", "dh-0.3-loop"


def cfg(version=V03, variant="fog"):
    return engine.make_config(variant=variant, rules_version=version)


def play(state, *actions):
    replies = []
    for action in actions:
        state, reply = engine.step(state, action)
        replies.append(reply)
    return state, replies


def rich(state, credits=5000):
    """Enough credits that a refusal can only come from the rule under test."""
    return replace(state, rig=replace(state.rig, credits=credits))


def recalled_once():
    """dh-0.3: buy a recall, walk down four rows, recall home (with spare credits)."""
    state, replies = play(rich(engine.reset(SEED, cfg())), {"type": "buy", "item": "recall"},
                          {"type": "moves", "seq": "DDDD"}, {"type": "use", "item": "recall"})
    assert all(r["ok"] for r in replies) and state.rig.y == 0 and state.recalls_used == 1
    return state


def assert_refused(before, action, error="recall_limit"):
    after, reply = engine.step(before, action)
    assert reply["ok"] is False and reply["error"] == error
    assert after.tick == before.tick and reply["d"]["ticks"] == 0               # refusals take zero ticks
    assert (after.rig, after.recalls_used, after.invalid_streak) == (before.rig, before.recalls_used, 0)
    assert after.calls == before.calls + 1                                        # a counted call
    validate("reply_full", reply)
    return after


# ---------------------------------------------------------------- the cap
def test_config_accepts_dh03_and_only_known_versions():
    assert cfg().rules_version == V03 and engine.make_config().rules_version == V021
    assert cfg(LOOP).rules_version == LOOP
    with pytest.raises(ValueError):
        engine.make_config(rules_version="dh-0.4")


def test_first_use_succeeds_and_is_counted():
    state = engine.reset(SEED, cfg())
    assert type(state) is GameState03 and state.recalls_used == 0
    recalled_once()


def test_second_use_refused_with_named_reason_and_zero_ticks():
    assert_refused(recalled_once(), {"type": "use", "item": "recall"})


def test_second_use_refused_even_with_a_recall_aboard():
    # Not reachable in the default profile (carry limit 1, purchase refused), so inject the state:
    # the cap is checked before the item, and the recall stays aboard.
    state = recalled_once()
    state, _ = play(state, {"type": "moves", "seq": "DD"})
    rig = replace(state.rig, items=state.rig.items[:3] + (1,))
    assert_refused(replace(state, rig=rig), {"type": "use", "item": "recall"})


def test_purchase_after_use_refused_at_base_and_away():
    state = recalled_once()
    state = assert_refused(state, {"type": "buy", "item": "recall"})
    state = assert_refused(state, {"type": "buy", "item": "recall", "qty": 1})
    state, _ = play(state, {"type": "moves", "seq": "DD"})
    assert_refused(state, {"type": "buy", "item": "recall"})                      # not not_at_base


def test_purchase_before_use_is_unaffected():
    state, (reply,) = play(engine.reset(SEED, cfg()), {"type": "buy", "item": "recall"})
    assert reply["ok"] and state.rig.items[3] == 1 and state.recalls_used == 0
    state, (reply,) = play(state, {"type": "buy", "item": "recall"})
    assert reply["error"] == "item_max"                                           # carry limit as before


def test_other_items_unaffected_after_the_recall_is_spent():
    state = recalled_once()
    state, replies = play(state, {"type": "buy", "item": "fuel_cell"}, {"type": "buy", "item": "repair_kit"})
    assert all(r["ok"] for r in replies) and state.rig.items[:2] == (1, 1)


def test_dh021_keeps_the_loop_legal():
    state, replies = play(rich(engine.reset(SEED, cfg(V021))),
                          *[{"type": "buy", "item": "recall"}, {"type": "moves", "seq": "DDDD"},
                            {"type": "use", "item": "recall"}] * 3)
    assert all(r["ok"] for r in replies) and type(state) is GameState


def test_observation_shows_recalls_used():
    state = engine.reset(SEED, cfg())
    assert engine.observe(state)["status"]["recalls_used"] == 0
    obs = engine.observe(recalled_once())
    assert obs["status"]["recalls_used"] == 1
    assert engine.decode_obs(obs).recalls_used == 1                              # round trip (bots decode it)
    assert "recalls_used" not in engine.observe(engine.reset(SEED, cfg(V021)))["status"]
    assert type(engine.knowledge_view(engine.reset(SEED, cfg(V021)))) is KnowledgeView


def test_prompt_shows_recalls_used():
    rp = runner()
    tmpl, rules = rp.prompt_assets(V03)
    state = recalled_once()
    obs = engine.observe(state)
    _, user = rp.build_prompt(tmpl, rules, rp.ACTS, "", [], obs, state.config)
    assert b'"recalls_used":1' in user


def test_stranded_ignores_a_spent_recall():
    state, _ = play(recalled_once(), {"type": "moves", "seq": "DD"})
    rig = replace(state.rig, fuel=0, items=(0, 0, 0, 1))
    assert not physics.stranded(replace(state, rig=rig, recalls_used=0))
    assert physics.stranded(replace(state, rig=rig))


def test_dh021_states_and_records_unchanged():
    state = engine.reset(SEED, cfg(V021))
    assert type(state) is GameState and "recalls_used" not in state_record(state)
    assert "recalls_used" in state_record(engine.reset(SEED, cfg()))


# ---------------------------------------------------------------- planner and bot models
def test_planner_a_walk_respects_the_cap():
    from deephaul.planners.a import plan as pa
    from deephaul.planners.a.trip_kernel import RigState, RigState03, _Walk, _Work
    fresh = engine.reset(SEED, cfg())
    scn, rs = pa._scenario(fresh)
    assert type(rs) is RigState03 and (rs.recalls_used, rs.recall_cap) == (0, 1)
    walk = _Walk(scn, rs, _Work(10 ** 6))
    assert walk.transaction({"type": "buy", "item": "recall"})
    assert walk.move("D") is None and walk.move("D") is None
    assert walk.transaction({"type": "use", "item": "recall"}) and walk.recalls == 1
    assert not walk.transaction({"type": "buy", "item": "recall"})
    scn, rs = pa._scenario(recalled_once())
    walk = _Walk(scn, rs, _Work(10 ** 6))
    assert walk.recall_spent() and not walk.transaction({"type": "buy", "item": "recall"})
    _, rs021 = pa._scenario(engine.reset(SEED, cfg(V021)))
    assert type(rs021) is RigState and not _Walk(scn, rs021, _Work(1)).recall_spent()


def test_planner_b_model_respects_the_cap():
    from deephaul.planners.b.model import Sim
    sim = Sim.of(recalled_once())
    assert sim.recall_spent()
    assert sim.act({"type": "buy", "item": "recall"})[0] == "recall_limit"
    assert sim.act({"type": "use", "item": "recall"})[0] == "recall_limit"
    sim = Sim.of(engine.reset(SEED, cfg()))
    assert sim.act({"type": "buy", "item": "recall"})[0] is None
    sim.act({"type": "moves", "seq": "DD"})
    assert sim.act({"type": "use", "item": "recall"})[0] is None and sim.recall_spent()
    assert Sim.of(engine.reset(SEED, cfg(V021))).rcap is None


def test_planner_b_cache_key_separates_recall_counts():
    from deephaul.planners.b.exact import state_key
    state = recalled_once()
    assert state_key(state, b"w") != state_key(replace(state, recalls_used=0), b"w")


# ---------------------------------------------------------------- named rejection reasons
ENV = lambda action, **extra: json.dumps({"action": action, **extra})  # noqa: E731

REPLIES = [
    ("", "empty_reply"),
    ("   \n", "empty_reply"),
    ("I will dig down now.", "no_json"),
    ('{"action":{"type":"moves","seq":"DDDD RRR".replace(" ","")}}', "bad_json"),
    ('{"action":{"type":"moves","seq":"LLLL RUDD".replace":""}}', "bad_json"),     # unbalanced quotes
    ('{"action": {"type": "moves", "seq": "DD"', "bad_json"),                      # cut off
    ('{"action":{"type":"scan"},"action":{"type":"scan"}}', "bad_json"),           # duplicate key
    ('{"notes":"plan"}', "no_action"),
    (ENV("moves"), "no_action"),
    (ENV({"type": "scan"}, thoughts="x"), "top_field"),
    (ENV({"type": "scan"}, notes=7), "notes_type"),
    (ENV({"type": "scan"}, notes="n" * 2001), "notes_long"),
    (ENV({"type": "dig"}), "unknown_type"),
    (ENV({"seq": "DD"}), "unknown_type"),
    (ENV({"type": "moves"}), "missing_field"),
    (ENV({"type": "use", "item": "charge"}), "missing_field"),
    (ENV({"type": "move_to", "x": 3}), "missing_field"),
    (ENV({"type": "scan", "radius": 3}), "extra_field"),
    (ENV({"type": "use", "item": "recall", "dir": "D"}), "extra_field"),
    (ENV({"type": "buy", "item": "hold", "qty": 1}), "extra_field"),
    (ENV({"type": "buy", "item": "fuel_cell", "qty": "2"}), "field_type"),
    (ENV({"type": "move_to", "x": 3.5, "y": 2}), "field_type"),
    (ENV({"type": "move_to", "x": 3, "y": 2, "confirm": "true"}), "field_type"),
    (ENV({"type": "moves", "seq": ["D"]}), "field_type"),
    (ENV({"type": "moves", "seq": "DD RR"}), "seq_chars"),
    (ENV({"type": "moves", "seq": "ddrr"}), "seq_chars"),
    (ENV({"type": "moves", "seq": ""}), "seq_length"),
    (ENV({"type": "moves", "seq": "D" * 65}), "seq_length"),
    (ENV({"type": "buy", "item": "stock"}), "bad_name"),
    (ENV({"type": "switch_bit", "bit": "drill"}), "bad_name"),
    (ENV({"type": "use", "item": "charge", "dir": "X"}), "bad_name"),
    (ENV({"type": "move_to", "x": 3, "y": 2, "objective": "speed"}), "bad_name"),
    (ENV({"type": "sell", "items": {"z": 1}}), "bad_name"),
    (ENV({"type": "move_to", "x": 32, "y": 2}), "out_of_range"),
    (ENV({"type": "move_to", "x": 3, "y": 120}), "out_of_range"),
    (ENV({"type": "move_to", "x": -1, "y": 2}), "out_of_range"),
    (ENV({"type": "buy", "item": "refuel", "qty": 0}), "out_of_range"),
    (ENV({"type": "jettison", "items": {"h": 0}}), "out_of_range"),
    (ENV({"type": "sell", "items": {}}), "items_empty"),
    (ENV({"type": "move_to", "plan_id": "p-0001", "confirm": False}), "commit_form"),
    (ENV({"type": "move_to", "plan_id": "p-0000", "confirm": True}), "commit_form"),
    (ENV({"type": "return_to_base", "plan_id": "p-0001"}), "missing_field"),
    (ENV({"type": "return_to_base", "plan_id": "p-0001", "confirm": True, "objective": "fuel"}), "extra_field"),
    ('Thinking {"type":"moves"} then ' + ENV({"type": "moves", "seq": "D D"}), "seq_chars"),
    (ENV({"type": "moves", "seq": "D D"}) + ' and {"note": 1}', "seq_chars"),     # the object with action
    ('{"note": 1} ' + '{"action":{"type":"moves","seq":"D".replace}}', "bad_json"),
]


@pytest.mark.parametrize("raw,code", REPLIES)
def test_reply_reasons(raw, code):
    config = cfg()
    assert not parse_envelope(raw, config)["valid"]
    assert reply_code(raw, config) == code


def test_valid_replies_get_no_reason():
    config = cfg()
    for raw in (ENV({"type": "scan"}), ENV({"type": "scan"}, notes="n" * 2000),
                "prose " + ENV({"type": "moves", "seq": "D D"}) + " then " + ENV({"type": "moves", "seq": "DD"})):
        assert parse_envelope(raw, config)["valid"] and reply_code(raw, config) is None


def test_phrases_are_fixed_and_listed_in_the_rules():
    rules = (ROOT / "pilot/RULES_dh03.md").read_text()
    assert len(set(CAUSES.values())) == len(CAUSES)
    for code, cause in CAUSES.items():
        assert f'"{cause}"' in rules, code
        assert PHRASES[code] == cause + SUFFIX
    # The notes phrase is the reason arm's phrase word for word.
    assert PHRASES["notes_long"] == "notes exceed 2000 Unicode code points; the whole reply was ignored"


def _mutations(rng):
    """Valid actions and single-field perturbations of them."""
    base = [{"type": "moves", "seq": "DDLR"}, {"type": "scan"}, {"type": "end_run"}, {"type": "sell"},
            {"type": "sell", "items": {"h": 2, "q": 1}}, {"type": "jettison", "items": {"c": 1}},
            {"type": "buy", "item": "hold"}, {"type": "buy", "item": "comb"}, {"type": "buy", "item": "recall"},
            {"type": "buy", "item": "refuel", "qty": 40}, {"type": "use", "item": "charge", "dir": "L"},
            {"type": "use", "item": "fuel_cell"}, {"type": "switch_bit", "bit": "stock"},
            {"type": "move_to", "x": 31, "y": 119, "confirm": True, "objective": "ticks", "avoid_flagged": False},
            {"type": "return_to_base"}, {"type": "move_to", "plan_id": "p-0042", "confirm": True}]
    junk = [None, True, 0, 1, -1, 2.5, 64, 65, 120, 32, "", "D", "x", "DD RR", "D" * 70, [], {}, {"h": 0},
            "fuel", "ticks", "recall", "charge", "U", "p-0001", "hold", "stock", "auger"]
    keys = ["type", "seq", "items", "item", "qty", "dir", "bit", "x", "y", "confirm", "objective",
            "avoid_flagged", "plan_id", "extra"]
    for action in base:
        yield action
        for _ in range(60):
            a = dict(action)
            for _ in range(rng.randint(1, 2)):
                key = rng.choice(keys)
                if key in a and rng.random() < 0.3:
                    del a[key]
                else:
                    a[key] = rng.choice(junk)
            yield a


def test_action_codes_agree_with_validate_action():
    config, rng, named = cfg(), random.Random(3), 0
    for action in _mutations(rng):
        code = action_code(action, config)
        assert (code is None) == (validate_action(action, config) is None), action
        assert code != "other", action
        named += code is not None
    assert named > 500


def test_reply_codes_agree_with_parse_envelope():
    config, rng = cfg(), random.Random(5)
    for action in _mutations(rng):
        for raw in (json.dumps({"action": action}), json.dumps({"action": action, "notes": "ok"}),
                    "Plan: " + json.dumps({"action": action}) + "\n"):
            code = reply_code(raw, config)
            assert (code is None) == parse_envelope(raw, config)["valid"], raw
            assert code != "other", raw


# ---------------------------------------------------------------- runner assets and receipts
def runner():
    spec = importlib.util.spec_from_file_location("run_pilot_dh03_test", ROOT / "pilot/run_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dh021_prompt_assets_unchanged():
    rp = runner()
    tmpl, rules = rp.prompt_assets(V021)
    assert tmpl == (ROOT / "deephaul/harness/templates/step.txt").read_bytes() == rp.TMPL
    assert rules == (ROOT / "pilot/RULES_pilot.md").read_bytes() == rp.RULES
    # rules_sha as the pilot logged it (summary.jsonl, R1 arms) and the template.
    assert sha256(rules).hexdigest()[:16] == "065973202c90511a"
    assert sha256(tmpl).hexdigest()[:16] == "3aada78207bb5a9b"


def test_dh03_prompt_assets():
    rp = runner()
    tmpl, rules = rp.prompt_assets(V03)
    old = (ROOT / "deephaul/harness/templates/step.txt").read_bytes()
    changed = [(a, b) for a, b in zip(old.split(b"\n"), tmpl.split(b"\n"), strict=True) if a != b]
    goal = (b"Goal: reach the Floor Depot (row 119) within the budgets; only arrival scores, "
            b"and every other outcome scores zero Haul.")
    assert len(changed) == 1 and goal in changed[0][1] and changed[0][1].startswith(changed[0][0][:40])
    assert rules.startswith(b"# DeepHaul public rules (dh-0.3)\n") and b"recall_limit" in rules
    assert b"candidate R2c" not in rules
    system, _ = rp.build_prompt(tmpl, rules, rp.ACTS, "", [], engine.observe(engine.reset(SEED, cfg())), cfg())
    assert system.startswith(b"ROLE\nYou control a drilling rig in DeepHaul. Goal: reach the Floor Depot")


def test_receipts_name_the_reason_only_under_dh03():
    rp = runner()
    raw = ENV({"type": "scan"}, notes="n" * 2001)
    for version in (V021, V03):
        config = cfg(version)
        parsed = parse_envelope(raw, config)
        _, full = engine.step(engine.reset(SEED, config), None)
        pub = rp.receipt(full, parsed, raw, config)
        assert pub["error"] == "bad_action"
        if version == V021:
            assert pub == rp.public_reply(full) and "reason" not in pub
        else:
            assert pub == {**rp.public_reply(full), "reason": PHRASES["notes_long"]}
    ok = ENV({"type": "scan"})
    _, full = engine.step(engine.reset(SEED, cfg()), {"type": "scan"})
    assert "reason" not in rp.receipt(full, parse_envelope(ok, cfg()), ok, cfg())


def test_reason_reaches_history_and_observation():
    rp = runner()
    config = cfg()
    state = engine.reset(SEED, config)
    raw = '{"action":{"type":"moves","seq":"DD RR"}}'
    state, full = engine.step(state, None)
    pub = rp.receipt(full, parse_envelope(raw, config), raw, config)
    obs = rp.enrich_observation(engine.observe(state), pub)
    tmpl, rules = rp.prompt_assets(V03)
    _, user = rp.build_prompt(tmpl, rules, rp.ACTS, "", [pub], obs, config)
    assert user.count(canon(PHRASES["seq_chars"])) == 2                          # HISTORY and last_receipt


def test_dh03_assets_match_their_builder():
    spec = importlib.util.spec_from_file_location("build_rules_dh03", ROOT / "scripts/dh03/build_rules.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert (ROOT / "pilot/RULES_dh03.md").read_text() == builder.rules()
    assert (ROOT / "pilot/step_dh03.txt").read_bytes() == builder.template()
    assert (ROOT / "pilot/RULES_dh03loop.md").read_text() == builder.rules("dh-0.3-loop")


SCRIPT = ['{"action":{"type":"moves","seq":"DD RR"}}', '{"action":{"type":"buy","item":"recall"}}',
          '{"action":{"type":"moves","seq":"DDDD"}}', '{"action":{"type":"use","item":"recall"}}',
          '{"action":{"type":"buy","item":"recall"}}', '{"action":{"type":"end_run"}}']


PROBE_ANSWER = '{"fuel_to_surface": 0, "p_hazard": 0.1, "hold_value": 0}'


def run_scripted(tmp_path, monkeypatch, *extra, script=SCRIPT, probes=False):
    """The runner's main loop end to end, with a canned backend in place of a model."""
    rp = runner()
    seen = []

    def backend(args):
        replies = iter(script)

        def invoke(system, user, obs, config):
            seen.append((system, user))
            if "\nPROBE\n" in user:
                return PROBE_ANSWER, {}
            return next(replies), {}
        return invoke
    monkeypatch.setattr(rp, "ollama_backend", backend)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))     # the probe path builds dh_api in a temp dir
    monkeypatch.setattr("sys.argv", ["run_pilot.py", "ollama", "fake", str(SEED), "fog", str(tmp_path),
                                     "--probes", "1" if probes else "0", *extra])
    rp.main()
    rows = [json.loads(line) for line in open(next(tmp_path.glob("*.calls.jsonl")))]
    summary = json.loads((tmp_path / "summary.jsonl").read_text())
    return rp, rows, summary, seen


def test_runner_dh03_end_to_end(tmp_path, monkeypatch):
    rp, rows, summary, seen = run_scripted(tmp_path, monkeypatch, "--rules", V03)
    assert [r["error"] for r in rows] == ["bad_action", None, None, None, "recall_limit", None]
    assert rows[0]["reason"] == PHRASES["seq_chars"] and all(r["reason"] is None for r in rows[1:])
    assert rows[4]["tick"] == rows[3]["tick"]                                     # zero ticks
    assert b'"recalls_used":1' in seen[4][1].encode() and b'"recalls_used":0' in seen[3][1].encode()
    assert PHRASES["seq_chars"] in seen[1][1]                                     # the model sees the reason
    assert seen[0][0].startswith("ROLE\nYou control a drilling rig in DeepHaul. Goal: reach the Floor Depot")
    _, rules = rp.prompt_assets(V03)
    assert summary["tag"].endswith("_dh03") and summary["rules_version"] == V03 and summary["recalls_used"] == 1
    assert summary["rules_sha"] == sha256(rules).hexdigest()[:16]
    assert summary["sys_sha"] == sha256(seen[0][0].encode()).hexdigest()[:16]


def test_runner_default_path_unchanged(tmp_path, monkeypatch):
    rp, rows, summary, seen = run_scripted(tmp_path, monkeypatch)
    # No cap: the second purchase fails only for credits (400 - 220 < 220).
    assert [r["error"] for r in rows] == ["bad_action", None, None, None, "insufficient_credits", None]
    assert all("reason" not in r for r in rows) and "reason" not in seen[1][1]
    assert "recalls_used" not in seen[4][1]
    assert set(summary) == {"tag", "backend", "model", "think", "seed", "hint", "variant", "outcome", "haul",
                            "ticks", "calls", "invalid", "max_y", "wall_s", "tok_in", "tok_out", "rules_sha",
                            "exploratory"}
    assert summary["rules_sha"] == "065973202c90511a" and not summary["tag"].endswith("_dh03")
    system = seen[0][0].encode()
    assert system == rp.build_prompt(rp.TMPL, rp.RULES, rp.ACTS, "", [], engine.observe(
        engine.reset(SEED, cfg(V021))), cfg(V021))[0]


@pytest.mark.parametrize("depth", [400, 900, 3000])
def test_deeply_nested_replies_get_a_reason(depth):
    config = cfg()
    raw = '{"action":{"type":"scan","x":' + "[" * depth + "]" * depth + "}}"
    assert not parse_envelope(raw, config)["valid"]
    assert reply_code(raw, config) in CAUSES
    rp = runner()
    _, full = engine.step(engine.reset(SEED, config), None)
    assert rp.receipt(full, parse_envelope(raw, config), raw, config)["reason"] in PHRASES.values()


def test_runner_dh03_probe_path(tmp_path, monkeypatch):
    """Probes (every 20 calls, on by default for model backends) read a dh-0.3 observation whose
    status has recalls_used and whose last receipt carries a reason."""
    script = (SCRIPT[:4] + ['{"action":{"type":"scan"}}'] * 15 + ["{}"] + ['{"action":{"type":"scan"}}'] * 4
              + ['{"action":{"type":"end_run"}}'])
    rp, rows, summary, seen = run_scripted(tmp_path, monkeypatch, "--rules", V03, script=script, probes=True)
    assert len(rows) == 25 and rows[19]["reason"] == PHRASES["no_action"] and summary["recalls_used"] == 1
    probe_prompts = [u for _, u in seen if "\nPROBE\n" in u]
    assert len(probe_prompts) == 1
    assert '"recalls_used":1' in probe_prompts[0] and PHRASES["no_action"] in probe_prompts[0]
    (probe,) = [json.loads(line) for line in open(next(tmp_path.glob("*.probes.jsonl")))]
    assert probe["i"] == 20 and probe["answer"] is not None and probe["truth"]["fuel_to_surface"] == 0
    assert probe["prior"] is not None and probe["score"] is not None


def test_planner_b_recall_haul_policy_skips_a_spent_recall():
    from deephaul.planners.b.construct import POLICIES, trip_ops
    from deephaul.planners.b.model import Sim
    policy = next(p for p in POLICIES if p.name == "recall-haul")
    assert {"type": "buy", "item": "recall"} in trip_ops(Sim.of(rich(engine.reset(SEED, cfg()))), policy)
    assert not any(op.get("item") == "recall" for op in trip_ops(Sim.of(recalled_once()), policy))
    assert {"type": "buy", "item": "recall"} in trip_ops(Sim.of(rich(recalled_once_021())), policy)


def recalled_once_021():
    state, replies = play(rich(engine.reset(SEED, cfg(V021))), {"type": "buy", "item": "recall"},
                          {"type": "moves", "seq": "DDDD"}, {"type": "use", "item": "recall"})
    assert all(r["ok"] for r in replies)
    return state


# ---------------------------------------------------------------- dh-0.3-loop: dh-0.3's harness, dh-0.2.1's recall rule
def test_loop_engine_matches_dh021():
    loop_actions = [{"type": "buy", "item": "recall"}, {"type": "moves", "seq": "DDDD"},
                    {"type": "use", "item": "recall"}] * 3
    a, b = rich(engine.reset(SEED, cfg(LOOP))), rich(engine.reset(SEED, cfg(V021)))
    assert type(a) is GameState and type(engine.knowledge_view(a)) is KnowledgeView
    for action in loop_actions:
        a, ra = engine.step(a, action)
        b, rb = engine.step(b, action)
        assert ra["ok"] and canon(ra) == canon(rb) and canon(engine.observe(a)) == canon(engine.observe(b))
    assert "recalls_used" not in engine.observe(a)["status"] and "recalls_used" not in state_record(a)
    assert {k: v for k, v in state_record(a)["config"].items() if k != "rules_version"} == \
        {k: v for k, v in state_record(b)["config"].items() if k != "rules_version"}


@pytest.mark.parametrize("raw,code", REPLIES)
def test_loop_receipts_and_reasons_match_dh03(raw, code):
    rp = runner()
    pubs = []
    for version in (V03, LOOP):
        config = cfg(version)
        _, full = engine.step(engine.reset(SEED, config), None)
        pubs.append(rp.receipt(full, parse_envelope(raw, config), raw, config))
    assert pubs[0] == pubs[1] and pubs[1]["reason"] == PHRASES[code]


def test_loop_prompt_assets():
    rp = runner()
    tmpl03, rules03 = rp.prompt_assets(V03)
    tmpl, rules = rp.prompt_assets(LOOP)
    pilot = (ROOT / "pilot/RULES_pilot.md").read_bytes()
    assert tmpl == tmpl03 and rules.startswith(b"# DeepHaul public rules (dh-0.3-loop)\n")
    assert b"recall_limit" not in rules and b"recalls_used" not in rules and b"candidate R2c" not in rules
    recall_line = lambda text: next(l for l in text.split(b"\n") if l.startswith(b"Items ("))  # noqa: E731
    assert recall_line(rules) == recall_line(pilot) != recall_line(rules03)     # dh-0.2.1's recall text
    reject = next(l for l in rules03.split(b"\n") if l.startswith(b"A reply is rejected"))
    assert reject in rules.split(b"\n")                                         # dh-0.3's reasons paragraph
    assert rules.replace(b"(dh-0.3-loop)", b"(dh-0.3)") == rules03.replace(
        recall_line(rules03), recall_line(pilot))


def test_runner_loop_end_to_end(tmp_path, monkeypatch):
    rp, rows, summary, seen = run_scripted(tmp_path, monkeypatch, "--rules", LOOP)
    assert [r["error"] for r in rows] == ["bad_action", None, None, None, "insufficient_credits", None]
    assert rows[0]["reason"] == PHRASES["seq_chars"] and PHRASES["seq_chars"] in seen[1][1]
    assert all("recalls_used" not in u for _, u in seen)
    assert seen[0][0].startswith("ROLE\nYou control a drilling rig in DeepHaul. Goal: reach the Floor Depot")
    tmpl, rules = rp.prompt_assets(LOOP)
    assert summary["tag"].endswith("_dh03loop") and summary["rules_version"] == LOOP
    assert summary["recalls_used"] is None
    assert summary["rules_sha"] == sha256(rules).hexdigest()[:16]
    assert summary["tmpl_sha"] == sha256(tmpl).hexdigest()[:16]
    assert summary["sys_sha"] == sha256(seen[0][0].encode()).hexdigest()[:16]
