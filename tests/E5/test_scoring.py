import json
from dataclasses import replace
from fractions import Fraction
from importlib.resources import files

import pytest

from deephaul.core.constants import profile
from deephaul.core.hashing import state_hash
from deephaul.core.scoring import haul, normalise, sprint_score
from deephaul.testing import stub_engine
from deephaul.testing.fixtures import corpus, materialize, tiny_world


@pytest.fixture(scope="module")
def opening():
    config = stub_engine.make_config(profile="tiny-stub", variant="full")
    return stub_engine.initial_state(tiny_world("stub"), config)


@pytest.fixture(scope="module")
def transitions():
    resource = files("deephaul.testing").joinpath("fixtures", "transition_vectors.json")
    vectors = json.loads(resource.read_text(encoding="utf-8"))["transitions"]
    return {vector["case"]["name"]: vector for vector in vectors}


# The corpus lists precedence winners. Call cap loses every pair.
TERMINAL_WINNERS = dict.fromkeys(case["expected"] for case in corpus("terminal"))


@pytest.mark.parametrize("outcome", ("running", "call_cap", *TERMINAL_WINNERS))
def test_haul_by_outcome(opening, outcome):
    geometry = profile(opening.config.profile)
    depth = geometry.depot_row if outcome in ("arrived", "destroyed") else 2
    rig = replace(opening.rig, y=depth, credits=425)
    state = replace(opening, rig=rig, max_depth=depth, outcome=outcome)
    expected_haul = 425 if outcome == "arrived" else 0
    score = haul(state)
    assert type(score) is int and score == expected_haul


def test_depot_settlement_scores_on_the_last_sprint_tick_and_call(transitions):
    vector = transitions["depot"]
    opening = materialize(vector["case"], backend=stub_engine)
    config = replace(opening.config, mode="sprint")
    geometry = profile(config.profile)
    opening = replace(opening, config=config, tick=config.tick_budget - 1, calls=config.call_cap - 1)
    final, reply = stub_engine.step(opening, vector["actions"][0])
    assert reply == vector["expected"][0]
    assert (final.outcome, final.tick, final.calls) == ("arrived", config.tick_budget, config.call_cap)
    assert final.rig.cargo == (0,) * 6
    assert final.ledger.ore_sold == opening.rig.cargo
    assert haul(final) == 425
    assert sprint_score(True, final.tick, final.max_depth, 10, config.tick_budget, geometry.height) == 0.25


def test_stranded_opening_forfeits_cargo_and_scores_zero_haul(transitions):
    vector = transitions["stranded-preview"]
    opening = materialize(vector["case"], backend=stub_engine)
    final, reply = stub_engine.step(opening, vector["actions"][0])
    assert reply == vector["expected"][0]
    digest = state_hash(final)
    assert (final.outcome, final.tick, final.calls) == ("stranded", 0, 1)
    assert digest == vector["state_hashes"][1]
    assert final.ledger.ore_lost == opening.rig.cargo == (2, 0, 0, 0, 0, 0)
    assert final.rig.cargo == (0,) * 6
    assert final.rig.credits == opening.rig.credits == 400
    assert haul(final) == 0
    assert state_hash(final) == digest


@pytest.mark.parametrize(("arrived", "tick", "depth", "a_ref", "expected"), [
    (True, 1000, 119, 1714, 1.3225),
    (True, 1400, 119, 1610, 1.3225),
    (True, 1401, 119, 1610, float(Fraction(1610, 1401)**2)),
    (True, 2400, 119, 1714, float(Fraction(857, 1200)**2)),
    (False, 2400, 119, 1714, float(Fraction(857, 2400)**2)),
    (False, 2400, 0, 1714, 0.0),
])
def test_default_sprint_vectors(arrived, tick, depth, a_ref, expected):
    config = stub_engine.make_config("sprint")
    geometry = profile(config.profile)
    score = sprint_score(arrived, tick, depth, a_ref, config.tick_budget, geometry.height)
    assert type(score) is float and score == expected


def test_failed_sprint_uses_peak_depth_and_active_profile(opening):
    config = replace(opening.config, mode="sprint", tick_budget=10)
    geometry = profile(config.profile)
    final = replace(opening, config=config, outcome="stranded", tick=4, max_depth=4,
                    rig=replace(opening.rig, y=2, fuel=0))
    score = sprint_score(False, final.tick, final.max_depth, 5, config.tick_budget, geometry.height)
    assert score == 0.04


@pytest.mark.parametrize("args", [
    (True, 0, 5, 5, 10, 6),
    (True, -1, 5, 5, 10, 6),
    (False, 0, 0, 5, 10, 1),
    (False, 0, 0, 5, 0, 6),
    (False, 0, 0, 0, 10, 6),
])
def test_sprint_guards(args):
    with pytest.raises(ValueError):
        sprint_score(*args)


def test_a3_uses_the_validated_arrival_beyond_sprint_caps():
    haul_config = stub_engine.make_config("haul")
    sprint_config = stub_engine.make_config("sprint")
    geometry = profile(haul_config.profile)
    opening = stub_engine.reset(0, haul_config)
    depot_rig = replace(opening.rig, y=geometry.depot_row)
    arrived = replace(opening, outcome="arrived", max_depth=geometry.depot_row)
    haul_final = replace(arrived, tick=2980, calls=164, rig=replace(depot_rig, credits=3431))
    sprint_final = replace(arrived, config=sprint_config, tick=1714, calls=92,
                           rig=replace(depot_rig, credits=31))
    assert haul_final.tick > sprint_config.tick_budget and haul_final.calls > sprint_config.call_cap
    sprint_cross_score = sprint_score(True, haul_final.tick, haul_final.max_depth, sprint_final.tick,
                                      sprint_config.tick_budget, geometry.height)
    assert sprint_cross_score == float(Fraction(857, 1490)**2)
    assert haul(sprint_final) / haul(haul_final) == float(Fraction(31, 3431))


@pytest.mark.parametrize(("agent", "rand", "ref", "expected"), [
    (2, 5, 15, -0.3),
    (20, 5, 15, 1.5),
    (5, 5, 15, 0.0),
    (15, 5, 15, 1.0),
    (2**53 + 1, 2**53, 2**53 + 2, 0.5),
    (2, Fraction(1, 8), 3, float(Fraction(15, 23))),
    (0.0, -1e308, 1e308, 0.5),
    (1e308, -1e308, 0.0, 2.0),
])
def test_normalise_vectors(agent, rand, ref, expected):
    score = normalise(agent, rand, ref)
    assert type(score) is float and score == expected


@pytest.mark.parametrize(("rand", "ref"), [(5, 5), (10, 5)])
def test_normalise_rejects_nonpositive_denominator(rand, ref):
    with pytest.raises(ValueError):
        normalise(2, rand, ref)


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_normalise_rejects_nonfinite_input(index, nonfinite):
    args = [2, 5, 15]
    args[index] = nonfinite
    with pytest.raises(ValueError):
        normalise(*args)


def test_normalise_raises_if_output_overflows_float():
    with pytest.raises(OverflowError):
        normalise(1e308, 0.0, 0.01)
