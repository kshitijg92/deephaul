"""Tests for the RL wrapper: no hidden-state leak, mask = engine admission, shaping, recall limit.

Run, from studies/learned_policies: python -m pytest -q rl/tests (needs pytest; no torch).
Four tests replay pilot game logs (set DH_RUNS to a folder holding R1step/); without them they are skipped.
"""
import inspect
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from deephaul.core import engine  # noqa: E402

TRAIN_SEEDS = [10_000_000 + i for i in (11, 12, 13)]
CODEX_LOG = (os.path.join(os.environ.get("DH_RUNS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs_build", "pilot"), "R1step") + "/"
             
             "codex_gpt-6.2-astra_high_9052160405723337084_fog.calls.jsonl")


NEEDS_LOGS = pytest.mark.skipif(not os.path.exists(CODEX_LOG), reason="needs the pilot game logs (DH_RUNS)")


def test_engine_is_pinned_r2c():
    assert engine_path.check_engine() in {engine_path.ENGINE_CORE_TREE} | engine_path.SAME_UNDER_DH021


def _rollout_states(seed, n, rng, env=None):
    """States along a move-biased random legal policy."""
    env = env or E.DeepHaulEnv()
    env.reset(seed)
    states = []
    for _ in range(n):
        states.append((env.state, E.Counters(**vars(env.ctr))))
        legal = np.flatnonzero(env.mask)
        p = np.where(legal < 4, 6.0, 1.0)
        a = rng.choice(legal, p=p / p.sum())
        _, done, _ = env.step(int(a))
        if done:
            break
    return env, states


def _obs(state, ctr, prof):
    kv = engine.knowledge_view(state)
    mp = np.zeros((E.MAP_CH, E.H, E.W), np.uint8)
    sc = np.zeros(E.scalar_len(), np.float32)
    E.encode(kv, prof, ctr, mp, sc)
    return mp, sc, E.legal_mask(kv, prof, ctr)


def test_observation_ignores_hidden_state():
    """Perturb every hidden tile, all hazards, the hidden rules and the world: obs and mask unchanged."""
    rng = np.random.default_rng(1)
    other_world = engine.generate_world(10_000_099, engine.make_config(mode="haul", variant="fog"))
    checked = 0
    for seed in TRAIN_SEEDS:
        env, states = _rollout_states(seed, 400, rng)
        for state, ctr in states[::25]:
            hidden = state.know.terrain_k == 0
            assert hidden.any()
            terrain = state.terrain.copy()
            ore = state.ore.copy()
            terrain[hidden] = rng.integers(2, 8, size=int(hidden.sum()))
            ore[hidden] = rng.integers(0, 7, size=int(hidden.sum()))
            hazard = rng.integers(0, 3, size=state.hazard.shape).astype(state.hazard.dtype)
            for a in (terrain, ore, hazard):
                a.flags.writeable = False
            rules = replace(state.world.rules, price=tuple(p + 1 for p in state.world.rules.price),
                            burn=tuple(b + 1 for b in state.world.rules.burn), gas_dmg=1, cave_dmg=1,
                            heat_rate=1)
            fake = replace(state, terrain=terrain, ore=ore, hazard=hazard,
                           world=replace(other_world, rules=rules))
            m0, s0, k0 = _obs(state, ctr, env.prof)
            m1, s1, k1 = _obs(fake, ctr, env.prof)
            # the route-home estimate (engine plan_path on the knowledge view) is public too
            assert (E.home_estimate(engine.knowledge_view(state), env.prof)
                    == E.home_estimate(engine.knowledge_view(fake), env.prof))
            assert np.array_equal(m0, m1) and np.array_equal(s0, s1) and np.array_equal(k0, k1)
            # the perturbation really changed hidden state
            assert not np.array_equal(state.terrain, fake.terrain)
            checked += 1
    assert checked >= 6


def test_encoders_take_knowledge_view_only():
    """Source check: the observation/mask code never touches GameState-only fields."""
    for fn in (E.encode, E._scalars, E.legal_mask, E.move_legal, E.code_tables, E._code_tables, E.engine_action,
               E.home_estimate, E.refresh_home):
        src = inspect.getsource(fn)
        for banned in ("state.", "world", "terrain0", "ore0", "hazard0", ".hazard", "rules.",
                       "kv.know.hz_pos[", "GameState"):
            if banned == ".hazard" and ".hazard" not in src:
                continue
            assert banned not in src or banned == "kv.know.hz_pos[", (fn.__name__, banned)
        assert "kv" in inspect.signature(fn).parameters


def _engine_accepts(state, act, prof):
    after, reply = engine.step(state, act)
    if reply.get("kind") != "result" or reply["error"] is not None:
        return False, after
    if act["type"] in ("moves", "return_to_base") and reply["executed"] == 0:
        return False, after
    if after.outcome == "timeout" and reply.get("interrupted") == "budget":
        return False, after
    return True, after


def test_mask_matches_engine_admission():
    """For every action at sampled states: mask True => engine accepts; mask False => engine refuses,
    except the documented prunes (return_to_base at base; recall-limit masks)."""
    rng = np.random.default_rng(2)
    n_states = 0
    mismatches = []
    for seed in TRAIN_SEEDS:
        env, states = _rollout_states(seed, 600, rng)
        for state, ctr in states[::3]:
            kv = engine.knowledge_view(state)
            mask = E.legal_mask(kv, env.prof, ctr)
            for i in range(E.A):
                if i == E.I_RTB and E._at_base(kv, env.prof):
                    continue   # intentional prune: moving along the base row is covered by L/R
                act = E.engine_action(i, kv, env.prof)
                ok, _ = _engine_accepts(state, act, env.prof)
                if ok != bool(mask[i]):
                    mismatches.append((seed, state.tick, E.ACTION_NAMES[i], bool(mask[i]), ok))
            n_states += 1
    assert n_states > 100
    # return_to_base may be unreachable (not masked: planning costs ~1 ms); report, don't hide
    hard = [m for m in mismatches if m[2] != "return_to_base"]
    print(f"states {n_states}, return_to_base mismatches {len(mismatches) - len(hard)}")
    assert not hard, hard[:10]


def _codex_actions():
    return [json.loads(line)["action"] for line in open(CODEX_LOG)]


@NEEDS_LOGS
@pytest.mark.parametrize("gamma", [1.0, 0.999])
def test_shaping_is_potential_based_on_an_arrived_game(gamma):
    """Replay an arrived Codex game through the env reward path. With Phi(terminal)=0 and
    Phi(s0)=0: sum_t gamma^t r_t == gamma^(T-1) * haul_scale * Haul."""
    rc = E.RewardCfg(gamma=gamma)
    env = E.DeepHaulEnv(reward=rc)
    seed = int(os.path.basename(CODEX_LOG).split("_")[-2])
    env.reset(seed)
    total, disc, t, info = 0.0, 0.0, 0, None
    for act in _codex_actions():
        r, done, info = env.step_engine(act)
        total += r
        disc += gamma ** t * r
        t += 1
        if done:
            break
    assert info["outcome"] == "arrived" and info["haul"] > 0
    assert disc == pytest.approx(gamma ** (t - 1) * rc.haul_scale * info["haul"], abs=1e-9)
    if gamma == 1.0:
        assert total == pytest.approx(rc.haul_scale * info["haul"], abs=1e-9)


def test_shaping_sums_to_zero_on_failure():
    rc = E.RewardCfg(gamma=1.0)
    rng = np.random.default_rng(3)
    env = E.DeepHaulEnv(reward=rc)
    env.reset(TRAIN_SEEDS[0])
    total = 0.0
    while True:
        legal = np.flatnonzero(env.mask)
        p = np.where(legal < 4, 6.0, 1.0)
        r, done, info = env.step(int(rng.choice(legal, p=p / p.sum())))
        total += r
        if done:
            break
    assert info["outcome"] != "arrived" and info["max_row"] > 0
    assert total == pytest.approx(0.0, abs=1e-9)


def _goto_base_buy(env, name):
    assert env.mask[E.IDX[name]], name
    env.step(E.IDX[name])


def test_recall_limit_masks():
    for limit in (None, 1):
        env = E.DeepHaulEnv(recall_limit=limit)
        env.reset(TRAIN_SEEDS[1])
        _goto_base_buy(env, "buy_recall")
        # recall_limit=1: holding one recall already uses the allowance
        assert env.mask[E.IDX["buy_recall"]] == False  # item_max for recall is 1 anyway  # noqa: E712
        for _ in range(3):
            env.step(E.IDX["move_D"])
        assert env.mask[E.I_USE_RECALL]
        env.step(E.I_USE_RECALL)
        assert env.ctr.recalls_used == 1 and env.kv.rig.y == 0
        # give the (public) view enough credits so only the recall rule decides
        rich = engine.knowledge_view(replace(env.state, rig=replace(env.state.rig, credits=5000)))
        assert E.legal_mask(rich, env.prof, env.ctr)[E.IDX["buy_recall"]] == (limit is None)
        assert E.legal_mask(rich, env.prof, env.ctr)[E.IDX["buy_fuel_cell"]]


def _codex_states(path):
    """Every intermediate single-letter state of a logged Codex game (routes expanded)."""
    from rl import replay_parity as RP
    rows = [json.loads(line) for line in open(path)]
    cfg = engine.make_config(mode="haul", variant="fog", call_cap=65535)
    state = engine.reset(int(os.path.basename(path).split("_")[-2]), cfg)
    out = []
    for row in rows:
        before = state
        state, reply = engine.step(state, row["action"])
        letters = RP.split_letters(before, row["action"], reply, "routes")
        if letters:
            s = before
            for d in letters:
                out.append(s)
                s, _ = engine.step(s, {"type": "moves", "seq": d})
        else:
            out.append(before)
    return out


@NEEDS_LOGS
@pytest.mark.parametrize("log", [CODEX_LOG, CODEX_LOG.replace("9052160405723337084", "4888384186593170927")])
def test_mask_matches_engine_on_deep_codex_states(log):
    prof = E.DeepHaulEnv().prof
    states = _codex_states(log)
    assert max(s.rig.y for s in states) >= 110
    bad, n, allowed = [], 0, np.zeros(E.A, int)
    for state in states[::2]:
        if state.outcome != "running":
            continue
        kv = engine.knowledge_view(state)
        mask = E.legal_mask(kv, prof, E.Counters())
        allowed += mask
        for i in range(E.A):
            if i == E.I_RTB and E._at_base(kv, prof):
                continue
            ok, _ = _engine_accepts(state, E.engine_action(i, kv, prof), prof)
            if ok != bool(mask[i]) and E.ACTION_NAMES[i] != "return_to_base":
                bad.append((state.tick, (state.rig.x, state.rig.y), E.ACTION_NAMES[i], bool(mask[i]), ok))
        n += 1
    print(f"{os.path.basename(log)[:40]}: {n} states; never-allowed actions:",
          [E.ACTION_NAMES[i] for i in range(E.A) if allowed[i] == 0])
    assert not bad, bad[:10]


def test_scalar_offsets_used_by_model():
    """model.py reads x, y, the shield-tier one-hot and the code tables at fixed offsets."""
    pytest.importorskip("torch")
    from rl import model as M
    env = E.DeepHaulEnv()
    env.reset(TRAIN_SEEDS[2])
    st = replace(env.state, rig=replace(env.state.rig, x=7, y=33, tiers=(0, 1, 2, 3, 4)))
    kv = engine.knowledge_view(st)
    mp = np.zeros((E.MAP_CH, E.H, E.W), np.uint8)
    sc = np.zeros(E.scalar_len(), np.float32)
    E.encode(kv, env.prof, env.ctr, mp, sc)
    assert round(sc[0] * 31) == 7 and round(sc[1] * 119) == 33
    so = M._shield_offset()
    assert list(sc[so:so + 5]) == [0, 0, 0, 1, 0]
    assert np.allclose(sc[-E.TABLE_LEN:], E.code_tables(kv))
    assert E.scalar_len() == len(sc)


def test_keep_terminal_potential_is_labelled_non_invariant():
    """The diagnostic variant keeps depth/sales credit at failure (sum r = Phi(s_T) at gamma=1)."""
    rc = E.RewardCfg(gamma=1.0, terminal_potential="keep")
    rng = np.random.default_rng(3)
    env = E.DeepHaulEnv(reward=rc)
    env.reset(TRAIN_SEEDS[0])
    total = 0.0
    while True:
        legal = np.flatnonzero(env.mask)
        p = np.where(legal < 4, 6.0, 1.0)
        r, done, info = env.step(int(rng.choice(legal, p=p / p.sum())))
        total += r
        if done:
            break
    assert total == pytest.approx(E.potential(env.ctr, rc), abs=1e-9) and total > 0


@NEEDS_LOGS
def test_econ_reward_accounting():
    """econ: sum r (gamma=1) == kappa * sales + bonus * arrived (depth potential telescopes to 0)."""
    rc = E.RewardCfg(gamma=1.0, mode="econ")
    env = E.DeepHaulEnv(reward=rc)
    env.reset(int(os.path.basename(CODEX_LOG).split("_")[-2]))
    total = 0.0
    for act in _codex_actions():
        r, done, info = env.step_engine(act)
        total += r
        if done:
            break
    assert info["outcome"] == "arrived"
    assert total == pytest.approx(rc.econ_kappa * info["earned"] + rc.econ_arrival_bonus, abs=1e-9)
    # a failure keeps its sales income but no depth credit
    rng = np.random.default_rng(4)
    env.reset(TRAIN_SEEDS[0])
    total = 0.0
    while True:
        legal = np.flatnonzero(env.mask)
        p = np.where(legal < 4, 6.0, 1.0)
        r, done, info = env.step(int(rng.choice(legal, p=p / p.sum())))
        total += r
        if done:
            break
    assert info["outcome"] != "arrived"
    assert total == pytest.approx(rc.econ_kappa * info["earned"], abs=1e-9)


@NEEDS_LOGS
def test_home_estimate_matches_return_to_base_preview():
    """At sampled states the observed estimate is the engine's own return_to_base preview."""
    env = E.DeepHaulEnv()
    states = _codex_states(CODEX_LOG)[50::150]
    for st in states:
        if st.outcome != "running" or st.rig.y == 0:
            continue
        kv = engine.knowledge_view(st)
        h = E.home_estimate(kv, env.prof)
        _, prev = engine.step(st, {"type": "return_to_base"})
        assert prev["kind"] == "preview"
        assert h[2] == pytest.approx(prev["est_fuel"]["hi"] / 1100.0)
        assert h[3] == pytest.approx(prev["est_ticks"]["hi"] / 3000.0)
