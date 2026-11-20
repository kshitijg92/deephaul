"""T42 (B2 part): golden observation -> action pairs for every branch, the five §6.5
policy fixtures, the two E-017 goldens, and one golden trace per configuration family."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import b2_cases
from b2_support import ROOT, config_by_name, dev_state, episode_info, load_fixture, run_inprocess

from deephaul.core import engine
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.schemas.validate import validate_action

CASES = b2_cases.cases()


def _policy(expert, family, state, prepare=None):
    policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(config_by_name(expert, family)))
    policy.reset(episode_info(state.config))
    if prepare:
        prepare(policy)
    return policy


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_observation_action_pair(expert, name):
    builder, family = CASES[name]
    state, prepare, expect = builder()
    policy = _policy(expert, family, state, prepare)
    action = policy.act(enrich_observation(engine.observe(state), None))
    assert validate_action(action, state.config) is None
    assert expect(action), action
    assert load_fixture("golden_pairs.json")[name] == action


def test_golden_pairs_cover_every_rule_and_both_e017_goldens():
    names = set(load_fixture("golden_pairs.json"))
    assert names == set(CASES)
    for prefix in ("rule1", "rule2", "rule3", "rule4", "rule5", "rule6", "rule7", "rule8", "rule9", "e017"):
        assert any(n.startswith(prefix) for n in names), prefix


def test_e017_full_hold_sells_whole_hold_then_replans(expert):
    """E-017 golden 1: gaps blocked by ore that cannot fit -> whole-hold sell, then rule 5."""
    builder, family = CASES["e017-full-hold-gaps-blocked-sells"]
    state, prepare, _ = builder()
    policy = _policy(expert, family, state, prepare)
    obs = enrich_observation(engine.observe(state), None)
    assert policy.act(obs) == {"type": "sell"}
    state, full = engine.step(state, {"type": "sell"})
    action = policy.act(enrich_observation(engine.observe(state), public_reply(full)))
    # With the empty hold the route exists again: procurement resumes (rule 5), not the guard.
    assert action["type"] == "buy" and policy.endgame == "procure", action


# --- the five policy fixtures of §6.5 line 2000 ----------------------------------

@pytest.mark.parametrize("variant", ("fog", "full"))
def test_fixture_full_resources_at_reset_no_refuel_loop(expert, variant):
    state = dev_state(1, variant)
    policy = _policy(expert, "acceptance", state)
    obs = enrich_observation(engine.observe(state), None)
    previous = None
    for i in range(30):
        action = policy.act(obs)
        prof = __import__("deephaul.core.constants", fromlist=["profile"]).profile("default")
        cap_fuel = prof.tier_value[0][state.rig.tiers[0]]
        cap_hull = prof.tier_value[1][state.rig.tiers[1]]
        if i == 0:
            assert action["type"] != "buy"                      # nothing to service at full resources
        if action.get("item") == "refuel":
            assert state.rig.fuel < cap_fuel and action != previous
        if action.get("item") == "repair":
            assert 10 * state.rig.hull < 9 * cap_hull and action != previous
        state, full = engine.step(state, action)
        reply = public_reply(full)
        assert reply.get("error") is None, (action, reply.get("error"))
        obs = enrich_observation(engine.observe(state), reply)
        previous = action


def test_fixture_full_hold_beside_valuable_ore_returns(expert):
    builder, family = CASES["rule3-return-full-hold-beside-ore"]
    state, prepare, _ = builder()
    assert state.ore[state.rig.y, state.rig.x + 1] == 6
    policy = _policy(expert, family, state)
    # EX4-04: the return may be sent as moves through open tiles.
    assert policy.act(enrich_observation(engine.observe(state), None))["type"] in ("return_to_base", "moves")
    assert policy.last.purpose == ("return",)


def test_fixture_low_reserve_with_profitable_target_returns(expert):
    builder, family = CASES["rule3-return-low-reserve-profitable-target"]
    state, prepare, _ = builder()
    policy = _policy(expert, family, state)
    obs = enrich_observation(engine.observe(state), None)
    assert policy.act(obs)["type"] in ("return_to_base", "moves") and policy.last.purpose == ("return",)
    # The target is profitable: with a full tank the same position targets it.
    full = replace(state, rig=replace(state.rig, fuel=300))
    policy = _policy(expert, family, full)
    action = policy.act(enrich_observation(engine.observe(full), None))
    assert action["type"] in ("move_to", "moves", "scan")


def test_fixture_endgame_trigger_underground_returns_then_procures(expert):
    state = b2_cases.make(depth=50, tick=2600, credits=3000, cargo=(0, 0, 0, 1, 0, 0))
    policy = _policy(expert, "acceptance", state)
    obs = enrich_observation(engine.observe(state), None)
    action = policy.act(obs)
    assert action["type"] in ("return_to_base", "moves") and policy.returning
    while not obs["status"]["at_base"]:
        state, full = engine.step(state, action)
        obs = enrich_observation(engine.observe(state), public_reply(full))
        action = policy.act(obs)
    # At the base the latched deadline becomes ENDGAME procurement (here: financing or the gate kit).
    assert policy.endgame == "procure"
    assert action["type"] in ("buy", "sell") and action.get("item", "shield") == "shield", action


def test_fixture_refused_target_is_invalidated_not_retried(expert):
    state = b2_cases.make(seed=1, depth=25)
    policy = _policy(expert, "acceptance", state)
    obs = enrich_observation(engine.observe(state), None)
    action = policy.act(obs)
    assert action["type"] in ("move_to", "moves") and policy.last.purpose[0] == "target"
    key = policy.last.purpose[1]
    # The engine refuses the same move from an empty tank (zero-progress fuel_low).
    starved = replace(state, rig=replace(state.rig, fuel=0))
    _, full = engine.step(starved, action)
    reply = public_reply(full)
    assert reply["interrupted"] == "fuel_low" and reply["executed"] == 0
    retry = policy.act(enrich_observation(engine.observe(state), reply))
    assert key in policy.invalid
    assert policy.last.purpose != ("target", key), retry
    cluster = next(c for c in policy_clusters(expert, policy, state) if c.key == key)
    assert not (retry["type"] == "move_to" and (retry["x"], retry["y"]) in cluster.tiles), retry


def policy_clusters(expert, policy, state):
    from dh_api.obs import decode_obs
    obs = enrich_observation(engine.observe(state), None)
    return expert.Ctx(policy, obs, decode_obs(obs)).clusters


# --- golden traces (one per configuration family) and determinism ----------------

def test_golden_traces_per_configuration_family(tmp_path):
    import b2_traces
    frozen = load_fixture("golden_traces.json")
    specs = b2_traces.trace_specs()
    assert {s["name"] for s in specs} == set(frozen)
    assert {s["family"] for s in specs} == set(__import__("b2_support").FAMILIES)
    got = b2_traces.run_all(tmp_path, specs)
    for name, trace in got.items():
        assert trace == frozen[name], name
        assert trace["bad"] == 0 and trace["repeats"] == 0
        assert trace["outcome"] != "running"


def test_determinism_across_processes_and_hash_seeds(public_api):
    script = """
import json, sys
from hashlib import sha256
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import b2_support as S
from deephaul.core.canon import canon
with S.expert_modules(__import__('pathlib').Path(sys.argv[1])) as expert:
    out = []
    for seed, variant in ((4, 'fog'), (6, 'full')):
        state, actions, _ = S.run_inprocess(expert, S.dev_state(seed, variant), S.config_by_name(expert, 'acceptance'),
                                            limit=50)
        out.append(sha256(canon(actions)).hexdigest())
print(json.dumps(out))
"""
    digests = []
    for seed in ("0", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(ROOT))
        run = subprocess.run([sys.executable, "-B", "-c", script, str(public_api), str(Path(__file__).parent)],
                             env=env, capture_output=True, text=True, check=True, cwd=ROOT)
        digests.append(json.loads(run.stdout.strip().splitlines()[-1]))
    assert digests[0] == digests[1]


def test_descent_zero_progress_repeat_ends_the_run(expert):
    """B2-13 / E-017 item 4: a descent move refused with zero progress is not resubmitted."""
    state = b2_cases.make(depth=100, tiers=(0, 0, 0, 2, 0), fuel=3, tick=2600)
    policy = _policy(expert, "acceptance", state, b2_cases._set(endgame="descend", left_base=True))
    obs = enrich_observation(engine.observe(state), None)
    first = policy.act(obs)
    assert first["type"] == "moves"
    after, full = engine.step(state, first)
    reply = public_reply(full)
    assert reply["executed"] == 0 and reply["interrupted"] == "fuel_low" and after.outcome == "running"
    assert policy.act(enrich_observation(engine.observe(after), reply)) == {"type": "end_run"}
