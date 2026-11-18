"""Wave 2. Compare the array model and the actual packed actions with engine.step."""
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from deephaul.core import constants as C, engine
from deephaul.planners.a import trip_kernel as K
from deephaul.planners.a.plan import _scenario
from deephaul.testing.fixtures import corpus, tiny_world, tiny_world_cases, tiny_world_spares


def model(state):
    return K._Walk(*_scenario(state), K._Work(10_000))


def replay_action(w, state, action):
    """Submit the original batch, including its last-call and interruption semantics."""
    end, receipt = engine.step(state, action)
    assert receipt["ok"], (action, receipt)
    index = len(w.actions)
    if action["type"] == "moves":
        assert receipt["executed"] == len(action["seq"]), (action, receipt)
        for direction in action["seq"]:
            assert w.move(direction) is None, action
        w.close()
    else:
        w.transaction(action)
    assert w.actions[index:] == (action,), (action, receipt)
    assert (w.rig, w.tick, w.calls, w.outcome) == (end.rig, end.tick, end.calls, end.outcome)
    assert (w.hi, w.sold) == (end.know.burn_hi, end.sold_surface)
    for field in ("terrain", "ore", "hazard"):
        np.testing.assert_array_equal(getattr(w, field), getattr(end, field), err_msg=field)
    return end


@pytest.fixture
def predictions(monkeypatch):
    # TripPlan omits fuel, hull and cargo. Save the actual generating branch's rig
    # before siblings expand. Checking only a fresh simulation could miss fork bugs.
    endpoints = {}
    make_trip = K._Walk.trip

    def capture(w):
        trip = make_trip(w)
        if trip is not None:
            endpoints[id(trip)] = w.rig
        return trip

    monkeypatch.setattr(K._Walk, "trip", capture)
    return endpoints


def replay_trip(w, state, trip, predictions):
    assert trip.actions
    for action in trip.actions:
        state = replay_action(w, state, action)
    assert state.rig == predictions[id(trip)]
    assert (state.tick, state.calls, state.rig.credits) == (trip.est_tick, trip.est_calls, trip.est_credits)
    if trip.ends == "base":
        lo, hi = C.profile(state.config.profile).base_x
        assert state.outcome == "running" and state.rig.y == 0 and lo <= state.rig.x <= hi
        assert trip.est_haul is None
    else:
        assert trip.ends == "arrival" and state.outcome == "arrived"
        assert trip.est_haul == engine.haul(state)
    return state


def check_panel(state, predictions, *, seed, units):
    args = _scenario(state)
    options = dict(objective=state.config.mode, work_units=units, seed=seed)
    proposals = K.propose(*args, route_alts=2, max_plans=64, **options)
    for trip in proposals:
        replay_trip(model(state), state, trip, predictions)
    episodes = K.complete(*args, beam=3, max_trips=3, max_plans=8, **options)
    for episode in episodes:
        w, current = model(state), state
        for trip in episode.trips:
            current = replay_trip(w, current, trip, predictions)
        assert current.outcome == "arrived"
        assert (current.tick, current.calls, engine.haul(current)) == (
            episode.arrival_tick, episode.calls, episode.haul)
    return proposals, episodes


def surface_return_start():
    world = tiny_world("stub")
    config = engine.make_config(profile="tiny-stub", variant="full", tick_budget=12, call_cap=4)
    x, _ = C.profile(config.profile).spawn
    terrain, ore = world.terrain0.copy(), world.ore0.copy()
    terrain[1, x] = C.TERRAIN_GLYPHS.index(":")
    ore[1, x] = C.ORE_GLYPHS.index("h") + 1
    return engine.initial_state(world, config, terrain=terrain, ore=ore)


@pytest.mark.parametrize(("name", "state"), [
    pytest.param("surface", surface_return_start(), id="surface"),
    *(pytest.param(name, state, id=name) for name, state in tiny_world_cases() + tiny_world_spares()
      if name != "surface"),
])
def test_fixture_proposals_and_completions(name, state, predictions):
    proposals, episodes = check_panel(state, predictions, seed=0, units=1024)
    if name in ("straight", "surface"):
        assert proposals and episodes
    # The one-call straight fixture covers direct arrival. Surface covers return trips.
    if name == "surface":
        assert any(
            trip.ends == "base" and any(action["type"] == "moves" for action in trip.actions)
            for episode in episodes for trip in episode.trips[:-1]
        )


@pytest.mark.parametrize("variant", ["fog", "full"])
@pytest.mark.parametrize("seed", range(32))
def test_generated_proposals_and_completions(seed, variant, predictions):
    opening = engine.reset(seed, engine.make_config(variant=variant))
    proposals, _ = check_panel(opening, predictions, seed=seed, units=2048)
    assert any(a["type"] == "moves" for trip in proposals for a in trip.actions)

    # A second physical opening on the same generated world exercises actual
    # arrivals even when the short search cannot finance shields from reset.
    y = 106 + seed % 10
    x = next(int(px) for px, py in opening.world.spine if py == y)
    terrain, ore, hazard = (a.copy() for a in (opening.terrain, opening.ore, opening.hazard))
    terrain[y, x], ore[y, x], hazard[y, x] = 1, 0, 0
    rig = replace(opening.rig, x=x, y=y, tiers=(0, 2, 1, 2, 0), hull=170,
                  bits_owned=15, bit_active=seed % 4, items=(1, 1, 1, 0), cargo=(0, 0, 0, 0, 1, 1))
    deep = engine.initial_state(opening.world, opening.config, rig=rig, terrain=terrain, ore=ore,
                                hazard=hazard, tick=600, sold_surface=(30, 0, 0, 0, 10, 20))
    proposals, episodes = check_panel(deep, predictions, seed=seed, units=128)
    assert any(t.ends == "arrival" for t in proposals) and episodes


def test_long_macro_corpus_replays_in_one_engine_call():
    case, = corpus("long_macro")
    src = case["input"]
    rig = K.Rig(**{k: tuple(v) if isinstance(v, list) else v for k, v in src["rig"].items()})
    state = engine.initial_state(tiny_world(src["world"]), engine.make_config(**src["config"]), rig=rig)
    end = replay_action(model(state), state, src["action"])
    assert engine.step(state, src["action"])[1] == case["expected"]["full"]
    assert end.calls == 1


@settings(max_examples=160, derandomize=True, deadline=None)
@given(data=st.data(), variant=st.sampled_from(("fog", "full")), bit=st.integers(0, 3),
       units=st.integers(0, 10), batch=st.integers(1, 6),
       finish=st.sampled_from(("walk", "recall", "depot")))
def test_random_legal_excursion(data, variant, bit, units, batch, finish):
    """Independently choose a waypoint, a load, field actions and a return or descent."""
    world = tiny_world("stub")
    config = engine.make_config(profile="tiny-stub", variant=variant,
                                action_set="primitive" if batch == 1 else "macro")
    start = engine.initial_state(world, config)
    terrain, ore, hazard = (a.copy() for a in (start.terrain, start.ore, start.hazard))
    for row in range(1, C.profile(config.profile).depot_row):
        x = data.draw(st.integers(0, 4))
        terrain[row, x] = data.draw(st.integers(2, 8))
        ore[row, x] = data.draw(st.integers(0, 6))
        if not ore[row, x]:
            hazard[row, x] = data.draw(st.integers(0, 2))
    rig = replace(start.rig, cargo=(0, 0, 0, 0, 0, units), bits_owned=15, bit_active=bit,
                  tiers=(0, 4, 4, 0, 0), items=(1, 1, 1, 1), hull=250)
    state = engine.initial_state(world, config, terrain=terrain, ore=ore, hazard=hazard, rig=rig,
                                 sold_surface=(0, 0, 0, 0, 0, data.draw(st.integers(0, 32))))
    w = model(state)

    def act(action):
        nonlocal state
        state = replay_action(w, state, action)

    def travel(x, y):
        while (state.rig.x, state.rig.y) != (x, y):
            dx, dy = x - state.rig.x, y - state.rig.y
            seq = ("R" if dx > 0 else "L") * abs(dx) + ("D" if dy > 0 else "U") * abs(dy)
            seq = seq[:batch]
            # Let the engine choose the legal prefix if a hazard interrupts.
            _, receipt = engine.step(state, {"type": "moves", "seq": seq})
            assert receipt["executed"] > 0
            act({"type": "moves", "seq": seq[:receipt["executed"]]})

    if units and data.draw(st.booleans()):
        act({"type": "sell", "items": {"n": data.draw(st.integers(1, units))}})
    act({"type": "moves", "seq": "D"})
    travel(data.draw(st.integers(0, 4)), data.draw(st.integers(1, 4)))
    if data.draw(st.booleans()):
        act({"type": "use", "item": "repair_kit"})
    if data.draw(st.booleans()):
        act({"type": "use", "item": "fuel_cell"})
    if data.draw(st.booleans()):
        direction = "R" if state.rig.x == 0 else "L"
        act({"type": "use", "item": "charge", "dir": direction})
    if finish == "recall":
        act({"type": "use", "item": "recall"})
    elif finish == "walk":
        travel(*C.profile(config.profile).spawn)
    else:
        travel(state.rig.x, C.profile(config.profile).depot_row)
    assert state.outcome == ("arrived" if finish == "depot" else "running")
    assert finish == "depot" or (state.rig.x, state.rig.y) == C.profile(config.profile).spawn
