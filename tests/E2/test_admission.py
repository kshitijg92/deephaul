"""Admission predicates, RNG contracts, retries, and the wave-1 evidence."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deephaul.core import constants as C, worldgen as wg
from deephaul.core.rng import stream
from deephaul.core.types import Config, UnsolvableSeed
from tests.E2.generator_evidence import census, census_row

DATA = Path(__file__).parent
CONFIG = Config()


@pytest.fixture(scope="module")
def world():
    return wg.generate_world(0, CONFIG)


@pytest.fixture
def layers(world):
    return dict(terrain=world.terrain0.copy(), veins=world.vein_id0.copy(),
                ore=world.ore0.copy(), hazard=world.hazard0.copy(),
                spine=world.spine.copy(), prof=C.DEFAULT)


@pytest.mark.parametrize("gaps", [
    [1, 2], [0, 1, 22, 23], [1, 2, 8, 9], [1, 3, 22, 23],
])
def test_reject_malformed_gap_rows(layers, gaps):
    layers["terrain"][30:32] = 9
    layers["terrain"][30:32, gaps] = 4
    with pytest.raises(wg._Rejected, match="keel gaps"):
        wg._validate(**layers)


@pytest.mark.parametrize("mutation,reason", [
    ("misaligned", "keel gaps"), ("missing_blob", "vein IDs"),
    ("spawn_open", "unsafe spawn"), ("spawn_hazard", "unsafe spawn"),
])
def test_reject_structure(layers, mutation, reason):
    if mutation == "misaligned":
        layers["terrain"][31] = np.roll(layers["terrain"][31], 1)
    if mutation == "missing_blob":
        layers["veins"][layers["veins"] == 12] = 11
    if mutation == "spawn_open":
        layers["terrain"][3, 16] = 1
    if mutation == "spawn_hazard":
        layers["hazard"][1, 16] = 2
    with pytest.raises(wg._Rejected, match=reason):
        wg._validate(**layers)


@pytest.mark.parametrize("total,lode,valid", [
    (149, 60, False), (150, 60, True), (300, 60, True), (301, 60, False), (150, 59, False),
])
def test_inclusive_ore_count_thresholds(layers, total, lode, valid):
    ore, terrain = layers["ore"], layers["terrain"]
    ore.fill(0)
    ore.flat[np.flatnonzero(layers["veins"] >= 7)[:lode]] = 4
    shallow = (terrain[:18] >= 2) & (terrain[:18] <= 7)
    ore.flat[np.flatnonzero(shallow)[:total - lode]] = 1
    if valid:
        wg._validate(**layers)
    else:
        with pytest.raises(wg._Rejected, match="ore count"):
            wg._validate(**layers)


def test_value_density_equality_uses_every_band_coordinate(layers):
    # 111 / 1184 = 72 / 768 exactly, though the band totals differ.
    ore = layers["ore"]
    ore.fill(0)
    ore.flat[np.flatnonzero(layers["veins"] >= 7)[:72]] = 1
    core = ore[82:119]
    solid = layers["terrain"][82:119] == 7
    indices = np.flatnonzero(solid)[:111]
    core.flat[indices] = 1
    wg._validate(**layers)
    core.flat[indices[0]] = 2
    with pytest.raises(wg._Rejected, match="core value density"):
        wg._validate(**layers)


def test_complete_fuel_certificate_at_capacity_and_one_above(layers):
    terrain = layers["terrain"]
    # A D/L/R route with 8 lateral surface steps and a 21-step dogleg on row 82.
    for rows in C.DEFAULT.keel_rows:
        for y in rows:
            terrain[y] = 9
            terrain[y, 8:10] = terrain[y, 29:31] = 4
    path = ([(x, 0) for x in range(16, 8, -1)] + [(8, y) for y in range(82)]
            + [(x, 82) for x in range(8, 30)] + [(29, y) for y in range(83, 120)])
    layers["spine"] = np.array(path, dtype=np.int16)
    # 77 prefix + 12 vent × 14 + 56 core × 14 + 2 gaps × 6 + 1 depot = 1042.
    # Four slabs save 20 fu and fourteen open tiles save 182 fu.
    solids = [(x, y) for x, y in path if 82 <= y < 119 and y not in (98, 99)]
    for x, y in solids:
        terrain[y, x] = 7
    for x, y in solids[:14]:
        terrain[y, x] = 1
    for x, y in solids[14:18]:
        terrain[y, x] = 5
    assert wg._fuel_certificate(terrain, layers["spine"], 70) == 840
    wg._validate(**layers)
    # Two open tiles become slab (+16) and three core tiles become slab (−15).
    for x, y in solids[:2] + solids[18:21]:
        terrain[y, x] = 5
    assert wg._fuel_certificate(terrain, layers["spine"], 70) == 841
    with pytest.raises(wg._Rejected, match="spine fuel"):
        wg._validate(**layers)


@pytest.mark.parametrize("component", ["terrain", "keel", "air", "vein", "ore", "hazard"])
def test_t18_one_changed_map_stream(world, component, monkeypatch):
    def changed(seed, comp, attempt=0):
        return stream(seed + int(comp == component), comp, attempt)
    monkeypatch.setattr(wg, "stream", changed)
    other = wg.generate_world(0, CONFIG)
    assert world.rules == other.rules and world.noise_key == other.noise_key
    assert any(not np.array_equal(getattr(world, k), getattr(other, k))
               for k in ("terrain0", "ore0", "hazard0", "vein_id0"))


@pytest.mark.parametrize("last_passes", [True, False])
def test_t41_all_eight_attempts_and_t18_attempt_zero_rules(world, monkeypatch, last_passes):
    streams = []
    validate = wg._validate

    def record(seed, comp, attempt=0):
        streams.append((comp, attempt))
        return stream(seed, comp, attempt)

    def reject(*args):
        if streams[-1][1] < 7 or not last_passes:
            raise wg._Rejected("forced structural rejection")
        validate(*args)

    monkeypatch.setattr(wg, "stream", record)
    monkeypatch.setattr(wg, "_validate", reject)
    if last_passes:
        result = wg.generate_world(0, CONFIG)
        assert result.attempt == 7
        assert result.rules == world.rules and result.noise_key == world.noise_key
        assert not np.array_equal(result.terrain0, world.terrain0)
    else:
        with pytest.raises(UnsolvableSeed):
            wg.generate_world(0, CONFIG)
    assert streams == ([("rules", 0), ("scan_noise", 0)] +
                       [(comp, attempt) for attempt in range(8)
                        for comp in ("terrain", "keel", "air", "vein", "ore", "hazard")])


def test_uint64_seed_and_profile_contract(world):
    for value in (-1, 2**64, True, 1.5):
        with pytest.raises(ValueError):
            wg.generate_world(value, CONFIG)
    for profile in ("default-a4", "tiny-stub", "unregistered"):
        with pytest.raises(ValueError):
            wg.generate_world(0, Config(profile=profile))
    same = wg.generate_world(0, Config(variant="full", mode="sprint", obs_format="json",
                                      tick_budget=17, call_cap=1, action_set="primitive"))
    assert same.rules == world.rules and same.noise_key == world.noise_key
    for k in ("terrain0", "ore0", "hazard0", "vein_id0", "spine"):
        np.testing.assert_array_equal(getattr(same, k), getattr(world, k))
    upper_word = wg.generate_world(2**32, CONFIG)
    assert upper_word.rules != world.rules and not np.array_equal(upper_word.terrain0, world.terrain0)


def test_generation_draws_use_explicit_int64_and_only_terrain_array_draws(monkeypatch):
    arrays = []
    scalar_components = set()

    class DrawAudit:
        def __init__(self, seed, comp, attempt):
            self.comp = comp
            self.rng = stream(seed, comp, attempt)

        def integers(self, low, high, *, endpoint, dtype, size=None):
            assert endpoint is True and dtype is np.int64
            if size is None:
                scalar_components.add(self.comp)
            else:
                assert self.comp == "terrain"
                arrays.append((low, high, size))
            return self.rng.integers(low, high, size=size, endpoint=endpoint, dtype=dtype)

    monkeypatch.setattr(wg, "stream", lambda seed, comp, attempt=0: DrawAudit(seed, comp, attempt))
    wg.generate_world(0, CONFIG)
    assert scalar_components == {"rules", "scan_noise", "keel", "air", "vein", "ore", "hazard"}
    assert arrays == [call for rows in (17, 28, 24, 37)
                      for call in ((0, 65535, ((rows+3)//4 + 1, 9)), (0, 157286, (rows, 32)))]


def test_known_answer_vectors_in_independent_processes():
    expected = json.loads((DATA / "kat_worlds.json").read_bytes())
    for hash_seed in ("1", "17432"):
        raw = subprocess.check_output(
            [sys.executable, "-m", "tests.E2.generator_evidence", "kat"],
            env={**os.environ, "PYTHONHASHSEED": hash_seed}, cwd=DATA.parents[1])
        measured = json.loads(raw)
        assert measured["worlds"] == expected["worlds"] and measured["checks"] == expected["checks"]
    assert expected["numpy"] == "2.5.5"
    assert [r["seed"] for r in expected["worlds"]] == [0, 1, 2, 3]
    for record in expected["worlds"]:
        assert set(record) == {"seed", "attempt", "rules", "noise_key", "hashes", "scans"}
        actual = wg.generate_world(record["seed"], CONFIG)
        for attr, dtype in (("terrain0", "u1"), ("ore0", "u1"), ("hazard0", "u1"),
                            ("vein_id0", "u1"), ("spine", "<i2")):
            raw = np.ascontiguousarray(getattr(actual, attr), dtype=dtype).tobytes()
            assert sha256(raw).hexdigest() == record["hashes"][attr]
        assert json.loads(json.dumps(asdict(actual.rules))) == record["rules"]
        coords = [[x, y] for y, x in np.ndindex(actual.terrain0.shape)
                  if (x-16)**2 + y**2 <= 25 and 2 <= actual.terrain0[y, x] <= 8]
        assert len(record["scans"]) == 3
        for scan in record["scans"]:
            assert [tile[:2] for tile in scan] == coords
            assert all(tile[2] in (0, 1) for tile in scan)


def test_recorded_census_and_exhaustion_denominator():
    data = json.loads((DATA / "census_1000.json").read_bytes())
    rows = data["worlds"]
    assert [r["seed"] for r in rows] == list(range(1000))
    assert census(rows) == data["summary"] and data["summary"]["structural_gate_passed"]
    for r in rows:
        if r["attempt"] is not None:
            assert r["chunks"] == r["scatter"] + r["lode_vein"] + r["other_vein"]
            assert 150 <= r["chunks"] <= 300 and r["lode_vein"] >= 60 and r["spine_fuel"] <= 840
            assert r["core_value_x2"] * 768 <= r["lode_value_x2"] * 1184
    for seed in (0, 127, 128, 999):
        assert census_row(seed) == rows[seed]
    control = census([dict(seed=5, attempt=None), dict(seed=200, attempt=7)])
    assert (control["F"], control["A"]) == (15, 16)
    assert control["exhausted_seeds"] == [5] and not control["structural_gate_passed"]
