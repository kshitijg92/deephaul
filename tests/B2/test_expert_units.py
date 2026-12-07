"""Unit tests of the expert's beliefs and helpers (§6.5 lines 1965-1972) and probe answers."""
from dataclasses import replace
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

import b2_cases
from b2_support import config_by_name, dev_state, episode_info, run_inprocess

from deephaul.core import constants as C, engine, market
from deephaul.core.wire import enrich_observation, public_reply


def _kv(expert, state):
    from dh_api.obs import decode_obs
    return decode_obs(engine.observe(state))


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.integers(0, 200), st.integers(0, 200))
def test_price_and_burn_point_estimates(expert, lo, span):
    H = expert_helpers()
    hi = lo + span
    assert H.price_est(lo, hi) == (lo if lo == hi else (lo + hi) // 2)
    assert H.burn_est(lo, hi) == (lo if lo == hi else lo + (3 * (hi - lo) + 3) // 4)
    assert lo <= H.burn_est(lo, hi) <= hi


def test_beliefs_take_published_maxima_and_armour(expert):
    H = expert_helpers()
    state = b2_cases.make(tiers=(0, 2, 0, 4, 0))
    bel = H.make_beliefs(_kv(expert, state))
    assert (bel.gas, bel.cave, bel.heat) == (45, 30, 9)
    # hit_hp = armour(max(gas_after_shield(45, 4), 30), hull tier 2) = ceil(30 * 80 / 100)
    assert bel.hit_hp == C.armour(max(C.gas_after_shield(45, 4), 30), 2) == 24
    assert bel.price == tuple((lo + hi) // 2 for lo, hi in C.PRICE_RANGE)


def expert_helpers():
    import sys
    return sys.modules["deephaul.agents.expert_helpers"]


def test_clusters_are_four_connected_components_with_keys_and_ring_classes(expert):
    H = expert_helpers()
    state = b2_cases.make(ore_above=120, place_ore=((3, 50, 4), (4, 50, 4), (4, 51, 4), (5, 52, 4),
                                                     (10, 20, 2), (11, 20, 2), (10, 21, 2), (20, 8, 1)))
    kv = _kv(expert, state)
    geo = H.geometry(C.profile("default"))
    clusters = H.find_clusters(kv, geo)
    keys = [(c.key, c.glyph, len(c.tiles), c.ring) for c in clusters]
    assert keys == [((8, 20), "h", 1, 0), ((20, 10), "c", 3, 1), ((50, 3), "a", 3, 2), ((52, 5), "a", 1, 0)]
    rings = H.ring_class_map(kv, clusters)
    assert rings[48, 1] == 2 and rings[53, 6] == 2 and rings[47, 3] == 0
    assert rings[22, 12] == 1 and rings[8, 22] == 0


def test_multiplier_estimate_formula_and_clamp(expert):
    H = expert_helpers()
    geo = H.geometry(C.profile("default"))
    est = H.MultEstimator()
    state = b2_cases.make(variant="full", ore_above=120)
    kv = _kv(expert, state)
    rings = np.zeros((120, 32), dtype=np.int8)
    est.update(kv, geo, rings)
    assert est.value == 100
    # One R0 reading on an eligible rock tile at row 60, positive.
    pos, tot = kv.know.hz_pos.copy(), kv.know.hz_tot.copy()
    y, x = 60, 2
    assert kv.know.terrain_k[y, x] in (2, 3, 4, 5, 6, 7)
    pos[y, x], tot[y, x] = 1, 1
    know = replace(kv.know, hz_pos=pos, hz_tot=tot)
    est.update(replace(kv, know=know), geo, rings)
    h = C.gas_ppm(y, 100, 120) + C.cave_ppm(y, 100, 120)
    e = h * (1000 - 450) // 1000 + (10**6 - h) * 20 // 1000
    assert (est.P, est.E) == (1, e)
    assert est.value == min(200, max(40, (100 * 10**6 + e // 2) // e))


def test_tile_hazard_probability_matches_the_log_odds_rule(expert):
    H = expert_helpers()
    geo = H.geometry(C.profile("default"))
    state = b2_cases.make(ore_above=120)
    kv = _kv(expert, state)
    pos, tot = kv.know.hz_pos.copy(), kv.know.hz_tot.copy()
    pos[60, 2], tot[60, 2] = 2, 3
    kv = replace(kv, know=replace(kv.know, hz_pos=pos, hz_tot=tot))
    rings = np.zeros((120, 32), dtype=np.int8)
    bel = H.make_beliefs(kv)
    p = H.hazard_probability_map(kv, geo, rings, 150, bel)
    h = (C.gas_ppm(60, 150, 120) + C.cave_ppm(60, 150, 120)) / 1e6
    s, f = 1 - 0.45, 0.02
    z = math.log(h / (1 - h)) + 2 * math.log(s / f) + 1 * math.log((1 - s) / (1 - f))
    assert p[60, 2] == pytest.approx(1 / (1 + math.exp(-z)), rel=1e-12)
    assert p[2, 16] == 0 and p[75, 5] == 0          # rows < 4 and the vent band are ineligible
    assert p[60, 3] == pytest.approx(h)             # no readings: the scaled prior


def test_shaft_is_deepest_reachable_open_tile_ties_by_spawn_distance(expert):
    H = expert_helpers()
    geo = H.geometry(C.profile("default"))
    state = b2_cases.make(dig=[(14, y) for y in range(1, 9)] + [(18, y) for y in range(1, 9)] + [(5, 30)])
    assert H.shaft(_kv(expert, state), geo) == (14, 8)    # |14-16| == |18-16|: lower x; (5,30) unreachable


def test_financing_sale_sells_lowest_depot_minus_surface_per_kg_first(expert):
    H = expert_helpers()
    price = (12, 25, 42, 105, 80, 280)
    sold = (40, 0, 0, 0, 0, 0)              # Halvine is saturated at the surface (40%)
    sel = H.financing_sale((3, 2, 0, 1, 0, 0), price, sold, need=30)
    # (depot marginal - surface marginal) / kg: Corrite (24 - 25) / 20 < Aurelith 0 / 25 < Corrite
    # (25 - 24) / 20 < Halvine (11 - 4) / 15. One Corrite pays 25 < 30, so the Aurelith goes next.
    assert sel == (0, 1, 0, 1, 0, 0)
    proceeds = sum(C.unit_price(p, s + k) for p, n, s in zip(price, sel, sold) for k in range(n))
    assert proceeds >= 30


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.integers(0, 40), min_size=6, max_size=6), st.lists(st.integers(0, 60), min_size=6, max_size=6))
def test_sale_value_equals_the_market(expert, counts, sold):
    H = expert_helpers()
    prices = (11, 23, 40, 100, 70, 300)
    credits, _, _ = market.sell(prices, tuple(counts), tuple(sold))
    assert H.sale_value(prices, counts, sold) == credits


@pytest.mark.parametrize("seed,variant", [(0, "full"), (3, "fog"), (5, "full")])
def test_step_estimate_and_lower_bounds_agree_with_plan_path(expert, seed, variant):
    """B2-03/B2-04: the one-step estimate is plan_path's; the Dijkstra maps are lower bounds."""
    H = expert_helpers()
    from dh_api.local_preview import plan_path
    geo = H.geometry(C.profile("default"))
    state = b2_cases.make(seed=seed, variant=variant, depth=40)
    kv = _kv(expert, state)
    rig = kv.rig
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        tile = (rig.x + dx, rig.y + dy)
        if kv.know.terrain_k[tile[1], tile[0]] in (0, 9):
            continue
        ref = plan_path(kv, tile, "fuel", True)
        est = H.step_estimate(kv, geo, (rig.x, rig.y), tile, kv.know.terrain_k, kv.know.ore_k, 0)
        for k in ("seq", "steps", "est_ticks", "est_fuel", "ore_on_path", "mass_after"):
            assert est[k] == ref[k], (tile, k)
    ticks, fuel = H.entry_cost_maps(kv, geo)
    out_t = H.lower_bound_map(ticks, (rig.x, rig.y), 0, False)
    out_f = H.lower_bound_map(fuel, (rig.x, rig.y), 0, False)
    ret_t = H.lower_bound_map(ticks, geo.spawn, 0, True)
    ret_f = H.lower_bound_map(fuel, geo.spawn, 0, True)
    for target in ((3, 50), (28, 60), (16, 10), (rig.x + 3, rig.y + 2)):
        ref = plan_path(kv, target, "fuel", True)
        if ref is not None:
            assert 0 <= out_t[target[1], target[0]] <= ref["est_ticks"]["hi"]
            assert 0 <= out_f[target[1], target[0]] <= ref["est_fuel"]["mid"]
        moved = replace(kv, rig=replace(rig, x=target[0], y=target[1]))
        back = plan_path(moved, geo.spawn, "fuel", True)
        if back is not None:
            assert ret_t[target[1], target[0]] <= back["est_ticks"]["hi"]
            assert ret_f[target[1], target[0]] <= back["est_fuel"]["mid"]


def test_probe_answers_are_pure_and_match_the_definitions(expert):
    """§6.5 line 1972 / B2-09."""
    H = expert_helpers()
    state = b2_cases.make(depth=30, cargo=(0, 1, 2, 1, 0, 0))
    obs = enrich_observation(engine.observe(state), None)
    policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(config_by_name(expert, "acceptance")))
    policy.reset(episode_info(state.config))
    before = (policy.mult.P, policy.mult.E, policy.returning, policy.endgame)
    payload = dict(schema="deephaul.probe/0.2", seq="DDDD", questions=["fuel_to_surface", "p_hazard", "hold_value"])
    answer = policy.answer_probe(obs, payload)
    assert (policy.mult.P, policy.mult.E, policy.returning, policy.endgame) == before
    assert answer == expert.expert_forecast(obs, payload) == expert.expert_forecast(obs, payload, history=[obs])
    kv = _kv(expert, state)
    bel = H.make_beliefs(kv)
    assert answer["hold_value"] == H.sale_value(bel.price, kv.rig.cargo, kv.sold_surface)
    assert 0 <= answer["p_hazard"] <= 1 and answer["fuel_to_surface"] > 0
    at_base = enrich_observation(engine.observe(b2_cases.make()), None)
    assert policy.answer_probe(at_base, payload)["fuel_to_surface"] == 0


def test_oracle_rules_and_hazards_enter_beliefs_only(expert):
    H = expert_helpers()
    state = b2_cases.make(depth=40)
    rules = state.world.rules
    glyphs = ":=#%^&"
    oracle = {"rules": {"price": dict(zip(C.ORE_GLYPHS, rules.price)), "burn": dict(zip(glyphs, rules.burn)),
                        "gas_dmg": rules.gas_dmg, "cave_dmg": rules.cave_dmg, "gas_mult_pct": rules.gas_mult_pct,
                        "cave_mult_pct": rules.cave_mult_pct, "heat_rate": rules.heat_rate},
              "hazards": [[int(x), int(y), "gas" if state.hazard[y, x] == 1 else "unstable"]
                          for y, x in zip(*np.nonzero(state.hazard))]}
    kv = _kv(expert, state)
    bel = H.make_beliefs(kv, oracle)
    assert bel.price == rules.price and bel.burn == rules.burn and bel.heat == rules.heat_rate
    view = H.planning_view(kv, oracle)
    assert view.know.burn_lo == view.know.burn_hi == rules.burn
    geo = H.geometry(C.profile("default"))
    p = H.hazard_probability_map(view, geo, np.zeros((120, 32), dtype=np.int8), 100, bel)
    ys, xs = np.nonzero(state.hazard)
    assert all(p[y, x] == 1.0 for y, x in zip(ys, xs) if H.eligible_map(view, geo)[y, x])
    assert p.sum() == sum(1 for y, x in zip(ys, xs) if H.eligible_map(view, geo)[y, x])
    policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(config_by_name(expert, "acceptance")))
    policy.reset(dict(episode_info(state.config), oracle=oracle))
    assert policy.act(enrich_observation(engine.observe(state), None))["type"] in ("move_to", "moves", "scan")


def test_primitive_action_set_submits_single_primitives(expert):
    state = dev_state(2, "fog")
    config = engine.make_config(variant="fog", action_set="primitive")
    state = replace(state, config=config)
    final, actions, stats = run_inprocess(expert, state, config_by_name(expert, "acceptance"),
                                          info=episode_info(config, action_set="primitive"), limit=40)
    assert stats["bad"] == 0
    for a in actions:
        assert a["type"] not in ("move_to", "return_to_base") and (a["type"] != "moves" or len(a["seq"]) == 1)


def test_cpu_per_act_on_full_and_fog_maps(expert):
    """§4.6 limits: 2 CPU-seconds per act; the expert stays far below (B2-03)."""
    for seed, variant in ((0, "full"), (0, "fog")):
        final, actions, stats = run_inprocess(expert, dev_state(seed, variant), config_by_name(expert, "acceptance"),
                                              limit=60)
        assert stats["cpu_max"] < 1.0, stats


@pytest.mark.parametrize("seed,variant,calls", [(0, "full", 40), (2, "full", 90), (0, "fog", 70), (5, "fog", 50)])
def test_pruning_bound_is_sound_on_midgame_states(expert, seed, variant, calls):
    """B2-03: optimistic None implies no trip, and optimistic >= exact v without incidental pickups."""
    H = expert_helpers()
    from dh_api.obs import decode_obs
    state = dev_state(seed, variant)
    policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(config_by_name(expert, "acceptance")))
    policy.reset(episode_info(state.config))
    obs = enrich_observation(engine.observe(state), None)
    for _ in range(calls):
        action = policy.act(obs)
        state, full = engine.step(state, action)
        obs = enrich_observation(engine.observe(state), public_reply(full))
        if state.outcome != "running":
            break
    c = expert.Ctx(policy, obs, decode_obs(obs))
    tc = c.trip_context()
    checked = 0
    for cluster in c.clusters:
        bound = H.optimistic_value(tc, cluster)
        trip = H.trip_estimate(tc, cluster)
        if bound is None:
            assert trip is None, cluster.key
        elif trip is not None and trip.incidental == 0:
            assert bound >= trip.v - 1e-9, (cluster.key, bound, trip.v)
            checked += 1
    assert checked > 0


def test_corpus_and_recorded_observations_give_valid_repeatable_actions(tmp_path):
    """C0's conformance frames (testing.fixtures.corpus) and recorded observations, in both
    observation formats, through a dh_api built for each frame's profile."""
    import b2_traces
    from b2_support import expert_modules
    from deephaul.core.types import Config
    from deephaul.schemas.validate import validate, validate_action
    from deephaul.testing import fixtures
    frames = [case["input"] for case in fixtures.corpus("observation")] + fixtures.recorded_observations()
    by_profile = {}
    for obs in frames:
        validate("observation", obs)
        by_profile.setdefault(obs["profile"], []).append(obs)
    assert {"default", "tiny-stub"} <= set(by_profile)
    for name, group in sorted(by_profile.items()):
        with expert_modules(b2_traces.api_for(tmp_path, name)) as expert:
            for obs in group:
                status = obs["status"]
                config = Config(profile=name, variant=obs["variant"], mode=obs["mode"],
                                tick_budget=status["tick_budget"], call_cap=status["call_cap"],
                                obs_format="ascii_json" if "view" in obs else "json")
                actions = []
                for _ in range(2):
                    policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(config_by_name(expert, "acceptance")))
                    policy.reset(episode_info(config))
                    actions.append(policy.act(obs))
                assert actions[0] == actions[1]
                assert validate_action(actions[0], config) is None, (name, actions[0])
