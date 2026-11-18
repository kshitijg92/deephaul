"""Check the E-011 preregistration bytes against the actual starts and X1 reports."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from deephaul.core import constants as C, engine
from deephaul.core.hashing import canon, state_hash
from deephaul.testing import stub_engine
from deephaul.testing.fixtures import materialize, tiny_world_cases

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "deephaul/testing/fixtures"
X1 = ROOT / "tests/X1"
SUITE_SHA = "2e3a7c35469e7daabb5ebc17cf9340e090e4cc06717b97956dd9a99903f5cf4c"


@pytest.fixture(scope="module")
def openings():
    return dict(tiny_world_cases())


def test_frozen_record_and_attainable_optima(openings):
    pairs = [[name, state_hash(s)] for name, s in openings.items()]
    record = (DATA / "frozen_tiny_suite.json").read_bytes()
    assert record == canon(pairs) and sha256(record).hexdigest() == SUITE_SHA
    assert tuple(openings) == C.MICRO_NAMES + C.FEATURE_NAMES + C.CHECKPOINT_NAMES
    with (X1 / "measurements.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["group"] == "proposed"]
    with ZipFile(X1 / "wave3-evidence.zip") as archive:
        assert json.loads(archive.read("proposed_tiny_cases.json")) == json.loads((DATA / "tiny_cases.json").read_bytes())
        for row, (name, h) in zip(rows, pairs, strict=True):
            digest = row["exact_sha"]
            raw = archive.read(f"runs/x1-proposed/evidence/x1/{digest}.json")
            assert sha256(raw).hexdigest() == digest
            report = json.loads(raw)
            state = openings[name]
            assert row["fixture"] == report["fixture"] == name
            assert row["initial_state_hash"] == report["initial_state_hash"] == h
            assert report["config_hash"] == sha256(canon(asdict(state.config))).hexdigest()
            assert report["status"] == "OPTIMAL" and report["cap_reason"] is None
            assert report["unique_labels"] <= 2_000_000 and report["cpu_s"] <= 120
            for action in report["witness_actions"]:
                state, reply = engine.step(state, action)
                assert reply["ok"]
            assert state.outcome == "arrived" and engine.haul(state) == report["optimum"]


def test_stub_replays_frozen_prefixes():
    for case in json.loads((DATA / "tiny_cases.json").read_bytes())["cases"]:
        if not case["prefix"]:
            continue
        for variant in ("fog", "full"):
            base = dict(case, prefix=[])
            real = materialize(base, backend=engine, variant=variant)
            stub = materialize(base, backend=stub_engine, variant=variant)
            for action in case["prefix"]:
                real, receipt = engine.step(real, action)
                stub, recorded = stub_engine.step(stub, action)
                assert recorded == receipt and state_hash(stub) == state_hash(real)


def test_checkpoint_geometry_and_history(openings):
    for name, s in openings.items():
        p = C.profile(s.config.profile)
        micro = name in C.MICRO_NAMES
        assert s.config.profile == "tiny-" + name
        assert p.width <= (4 if micro else 8) and p.height <= (6 if micro else 14)
        assert s.config.tick_budget <= (48 if micro else 96)
        diggable = (2 <= s.terrain) & (s.terrain <= 8)
        blastable = (s.terrain == 9) & bool(p.item_max[2])
        assert np.count_nonzero(diggable | blastable) <= (8 if micro else 12)
        assert np.count_nonzero(s.ore) <= (4 if micro else 6)
        if not micro:
            assert np.count_nonzero((s.terrain != 9) | blastable) <= 24
    gas = openings["consumed-gas"]
    assert gas.world.hazard0[4, 1] == 1 and gas.hazard[4, 1] == 0
    late = openings["late-upgrades"]
    assert (late.rig.tiers[2], late.ledger.credits_spent, late.calls, late.tick) == (4, 16, 2, 5)
    assert openings["excavated"].max_depth > openings["excavated"].rig.y


def test_thresholds_and_market_off_the_optimal_path(openings):
    light, heavy = openings["lift-80"], openings["lift-400"]
    assert C.cargo_mass(light.rig.cargo) == 80 and C.cargo_mass(heavy.rig.cargo) == 400
    assert heavy.sold_surface[-1] == 30
    for sale, up_cost in (({"c": 1}, 2), ({"c": 1, "h": 1}, 1)):
        sold, _ = engine.step(light, {"type": "sell", "items": sale})
        _, reply = engine.step(sold, {"type": "moves", "seq": "DU"})
        # The pickup restores the loads to exactly 80 and 65 kg respectively.
        up = next(e for e in reply["events"] if e["e"] == "move")
        assert up == {"e": "move", "pos": [1, 0], "fuel": up_cost, "ticks": 1}
    _, reply = engine.step(heavy, {"type": "moves", "seq": "U"})
    assert (reply["events"][0]["fuel"], reply["events"][0]["ticks"]) == (6, 3)
    s, receipt = engine.step(openings["saturation"], {"type": "sell"})
    assert receipt["ok"] and s.sold_surface[:3] == (31, 30, 32) and s.outcome == "call_cap"
    assert receipt["events"][0]["credits"] == 24


def test_refusal_assays_and_item_heat(openings):
    s = openings["fuel-upper"]
    assert s.know.burn_hi[0] > s.rig.fuel == s.world.rules.burn[0]
    _, reply = engine.step(s, {"type": "moves", "seq": "D"})
    assert reply["interrupted"] == "fuel_low" and reply["executed"] == 0
    scanned, reply = engine.step(openings["scanner-assay"], {"type": "scan"})
    assert reply["learned"]["assay"]["burn"] and reply["learned"]["assay"]["price"]
    end, _ = engine.step(scanned, {"type": "moves", "seq": "DDD"})
    assert end.outcome == "arrived"
    for name, item in (("hot-kit", "repair_kit"), ("hot-recall", "recall")):
        end, reply = engine.step(openings[name], {"type": "use", "item": item})
        assert end.outcome == "destroyed" and [e["e"] for e in reply["events"]] == ["heat", "end"]
