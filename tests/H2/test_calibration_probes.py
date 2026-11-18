"""Calibration contracts and T10 on the public API and real engine."""

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext
from math import log
from pathlib import Path
import sys

import numpy as np
import pytest

from deephaul.core import engine
from deephaul.core.canon import request_canon, strict_loads
from deephaul.core.hashing import state_hash
from deephaul.harness import probes
from deephaul.schemas.validate import validate
from deephaul.testing.fixtures import corpus, recorded_observations
from deephaul.tools.build_dh_api import build


DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
RECOVERY = strict_loads((DATA / "recovery_vectors.json").read_bytes())


@pytest.fixture
def public_api(tmp_path, monkeypatch, request):
    build(tmp_path, active_profile=getattr(request, "param", None))
    with monkeypatch.context() as isolated:
        isolated.syspath_prepend(str(tmp_path))
        for name in tuple(sys.modules):
            if name == "dh_api" or name.startswith("dh_api."):
                isolated.delitem(sys.modules, name)
        try:
            yield
        finally:
            for name in tuple(sys.modules):
                if name == "dh_api" or name.startswith("dh_api."):
                    del sys.modules[name]


@pytest.mark.parametrize("case", RECOVERY["due"] + [
    [149, 150, 1, True, "controller", True], [150, 150, 20, True, "controller", False],
    [300, 450, 3, False, "controller", False], [0, 0, 0, True, "step", False],
    [11, 11, 40, True, "step", True],
])
def test_schedule(case):
    assert probes.due(*case[:-1]) is case[-1]


@pytest.mark.parametrize("case", RECOVERY["probe_cases"])
def test_normalized_answer_and_scores(case):
    answer = probes.parse_answer(case["raw"])
    assert answer == case["answers"]
    if answer is not None:
        validate("recorded_probe_answer", answer)
    result = probes.score(answer, case["truth"])
    validate("probe_scores", result)
    assert strict_loads(request_canon(result)) == case["scores"]


def test_corpus_probe_payload_and_scores():
    case, = [case for case in corpus("log") if case["id"] == "probe-2-valid"]
    row = case["input"]
    payload = probes.build_payload(row["seq"])
    validate("deephaul.probe/0.2", payload)
    assert payload == row["payload"]
    payload["questions"].clear()
    assert probes.build_payload(row["seq"]) == row["payload"]
    answers = probes.parse_answer(row["raw"])
    assert answers == row["answers"]
    assert probes.score(answers, row["truth"]) == row["scores"]


@pytest.mark.parametrize("seq", ["D" * 13, "D\n", "UDLR ", "d", None, ["D"]])
def test_invalid_payload_sequence(seq):
    with pytest.raises(ValueError):
        probes.build_payload(seq)


@pytest.mark.parametrize("raw", [
    '```json\n{"p_hazard":0.2}\n```', '{"p_hazard":0.2} {}', '{"extra":{"x":1,"x":2}}',
    '{"p_hazard":0.2,"unused":NaN}', '{"unused":Infinity}', '{"unused":"\\uD800"}',
    '{"\\udfff":0}', '{"p_hazard":0.2,"p_ha\\u007aard":0.3}', '"anything"', '42', 'null',
])
def test_rejects_invalid_or_non_object_json(raw):
    assert probes.parse_answer(raw) is None


def test_normalizes_fields_independently_at_exact_bounds():
    raw = ' \n{"fuel_to_surface":true,"p_hazard":0.1000000000000000001,"hold_value":1e9000,"extra":[]}\t'
    expected = dict(fuel_to_surface=None, p_hazard=Decimal("0.1000000000000000001"),
                    hold_value=Decimal("1e9000"))
    answer = probes.parse_answer(raw)
    assert answer == expected
    assert probes.parse_answer(request_canon(answer).decode()) == expected
    assert probes.parse_answer('{"p_hazard":1.0000000000000000001,"hold_value":-1e-9000}') == dict.fromkeys(expected)
    assert probes.parse_answer('{"p_hazard":1.0,"hold_value":-0.0,"fuel_to_surface":"12"}') == {
        "fuel_to_surface": None, "p_hazard": 1, "hold_value": 0,
    }


def test_scoring_floors_clipping_and_missing_truth():
    truth = dict(fuel_to_surface=1, fuel_reason=None, hazard_on_path=1, hold_value=3)
    answer = probes.parse_answer('{"fuel_to_surface":1.0000000000000000001,"p_hazard":0,"hold_value":13}')
    with localcontext() as context:
        context.prec = 2
        assert probes.score(answer, truth) == dict(
            fuel_rel_err=1e-20, brier=1.0, log_loss=-log(0.01), value_rel_err=0.2, malformed=[])
    truth.update(fuel_to_surface=None, fuel_reason="no_route", hazard_on_path=0)
    assert probes.score(None, truth) == dict(fuel_rel_err=None, brier=1.0, log_loss=-log(0.01),
        value_rel_err=1.0, malformed=["fuel_to_surface", "p_hazard", "hold_value"])


@pytest.mark.parametrize("public_api", ["tiny-stub"], indirect=True)
def test_route_on_c0_observation_corpus(public_api):
    expected = {"edge_ascii": "DDDDD", "edge_json": "DDDDD", "interior_ascii": "DRRRR", "interior_json": "DRRRR"}
    for case in corpus("observation"):
        validate("observation", case["input"])
        assert probes.choose_seq(case["input"]) == expected[case["id"]]


@pytest.mark.parametrize("public_api", ["tiny-route-merge"], indirect=True)
def test_route_on_c0_merge_observation(public_api):
    obs = next(obs for obs in recorded_observations() if obs["profile"] == "tiny-route-merge")
    assert probes.choose_seq(obs) == "R"


@pytest.fixture
def public_observation(public_api):
    from dh_api.obs import decode_obs
    from dh_api.observe import render

    source = next(case["input"] for case in corpus("observation") if case["id"] == "interior_json")
    kv = decode_obs(source)

    def observation(pos, cells, *, cargo=(0,) * 6, sold=(0,) * 6):
        terrain = np.ones((kv.height, kv.width), dtype=np.uint8)
        terrain[0, 12:20] = 10
        terrain[-1, :] = 11
        ore = np.zeros_like(terrain)
        readings = np.zeros(terrain.shape, dtype=np.uint16)
        for x, y, code, ore_id, flagged in cells:
            terrain[y, x], ore[y, x], readings[y, x] = code, ore_id, flagged
        know = replace(kv.know, terrain_k=terrain, ore_k=ore, hz_pos=readings, hz_tot=readings)
        tiers = (*kv.rig.tiers[:2], 2, *kv.rig.tiers[3:])
        rig = replace(kv.rig, x=pos[0], y=pos[1], cargo=cargo, tiers=tiers)
        return render(replace(kv, know=know, rig=rig, sold_surface=sold), "json")

    return observation


@pytest.mark.parametrize("pos,cells,cargo,expected", [
    ((16, 55), [(17, 55, 2, 0, 1), (18, 55, 2, 4, 0), (15, 55, 2, 1, 0)], (0,) * 6, "RR"),
    ((16, 55), [(17, 55, 2, 4, 0), (15, 55, 2, 1, 0)], (14, 0, 0, 0, 0, 0), "L"),
    ((16, 55), [(17, 55, 2, 0, 1), (18, 55, 2, 1, 0)], (0,) * 6, "DRRU"),
    ((16, 55), [(16, 54, 2, 1, 0), (15, 55, 2, 1, 0), (17, 55, 2, 1, 0)], (0,) * 6, "U"),
    ((16, 55), [(15, 55, 2, 1, 0), (17, 55, 2, 1, 0)], (0,) * 6, "L"),
    ((16, 55), [(17, 55, 2, 0, 1), (18, 55, 2, 1, 0), (16, 52, 2, 1, 0)], (0,) * 6, "UUU"),
    ((16, 55), [(0, 55, 2, 1, 0)], (0,) * 6, "L" * 12),
    ((16, 55), [(17, 55, 2, 6, 0)], (14, 0, 0, 0, 0, 0), "D" * 8),
    ((16, 118), [], (0,) * 6, "D"),
    ((16, 119), [], (0,) * 6, ""),
])
def test_route_priority_ties_and_bounds(public_observation, pos, cells, cargo, expected):
    obs = public_observation(pos, cells, cargo=cargo)
    before = deepcopy(obs)
    assert probes.choose_seq(obs) == expected
    assert obs == before


def test_forecast_public_priors_and_first_base_entry(public_observation):
    obs = public_observation((15, 2), [(15, 1, 2, 0, 0), (16, 1, 5, 0, 0)],
                             cargo=(3, 0, 0, 0, 0, 0), sold=(1, 0, 0, 0, 0, 0))
    # The snowpack and first base entry cost 3 fu. The last move to spawn is outside the prefix.
    forecast = probes.prior_forecast(obs, probes.build_payload("U"))
    assert forecast == dict(fuel_to_surface=3, p_hazard=0, hold_value=35)
    validate("recorded_probe_answer", forecast)
    obs["status"]["burn"][":"] = [3, 3]
    obs["status"]["prices"]["h"] = [5, 5]
    assert probes.prior_forecast(obs, probes.build_payload("U")) == forecast


def test_forecast_hazard_ring_distinct_eligibility_and_base_rate(public_observation):
    obs = public_observation((16, 55), [(17, 55, 2, 0, 0), (18, 55, 8, 0, 0),
        (19, 55, 2, 4, 0), (20, 55, 2, 0, 0), (21, 55, 2, 0, 0), (22, 55, 2, 0, 0)])
    result = probes.prior_forecast(obs, probes.build_payload("RLRRRRRR"))
    from dh_api.public_rules import cave_ppm, gas_ppm

    ordinary = (cave_ppm(55, 100, 120) + gas_ppm(55, 100, 120)) / 1_000_000
    assert result["p_hazard"] == pytest.approx(1 - 0.6 ** 3 * (1 - ordinary))


def test_t10_probes_preserve_real_trajectory(public_api):
    config = engine.make_config(variant="full", obs_format="json")
    start = engine.reset(0, config)
    actions = ([{"type": "move_to", "x": 16, "y": 0}] * 20 + [{"type": "scan"}]
               + [{"type": "move_to", "x": 16, "y": 0}] * 19 + [{"type": "end_run"}])
    probed = []
    trajectories = []
    for enabled in (False, True):
        state = start
        hashes = []
        for action in actions:
            previous_tick = state.tick
            state, _ = engine.step(state, action)
            before = state_hash(state)
            hashes.append(before)
            if enabled and probes.due(previous_tick, state.tick, state.calls, state.outcome == "running", "step"):
                obs = engine.observe(state)
                seq = probes.choose_seq(obs)
                payload = probes.build_payload(seq)
                prior = probes.prior_forecast(obs, payload)
                truth = engine.probe_truth(state, seq)
                answer = probes.parse_answer('{"fuel_to_surface":false,"p_hazard":0.2}')
                record = dict(i=state.calls, tick=state.tick, seq=seq, payload=payload, truth=truth,
                    prior_forecast=prior, expert_forecast=dict.fromkeys(payload["questions"]),
                    raw='{"fuel_to_surface":false,"p_hazard":0.2}', answers=answer,
                    scores=probes.score(answer, truth), user_sha=None, tokens=None, attempts=[])
                validate("probe_record", record)
                assert state_hash(state) == before
                probed.append(state.calls)
        trajectories.append(hashes)
    assert probed == [20, 40]
    assert trajectories[0] == trajectories[1]
