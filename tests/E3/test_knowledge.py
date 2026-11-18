from dataclasses import replace
from importlib.util import find_spec
import json
from math import ceil, sqrt

import numpy as np
import pytest

from deephaul.core import constants as C
from deephaul.core import knowledge as K
from deephaul.core.types import Config, Rig
from deephaul.testing import stub_engine
from deephaul.testing.fixtures import tiny_world


def rig_at(x, y, tier=0):
    return Rig(x, y, 300, 100, 400, (0,) * 6, (0, 0, 0, 0, tier), 1, 0, (0,) * 4)


def maps(know):
    return know.terrain_k, know.ore_k, know.hz_pos, know.hz_tot


@pytest.mark.parametrize("tier", range(5))
@pytest.mark.parametrize("variant", ["fog", "full"])
def test_reset_and_passive_light(tier, variant):
    terrain = np.full((120, 32), 4, dtype=np.uint8)
    ore = np.ones_like(terrain)
    terrain[0], ore[0] = 1, 0
    know = K.initial_knowledge(terrain, ore, rig_at(1, 0, tier), Config(variant=variant))
    yy, xx = np.ogrid[:120, :32]
    visible = (np.maximum(abs(xx - 1), yy) <= C.PASSIVE_R[tier]) | (variant == "full")
    np.testing.assert_array_equal(know.terrain_k, np.where(visible, terrain, 0))
    np.testing.assert_array_equal(know.ore_k, np.where(visible, ore, 0))
    assert know.price_lo == tuple(a for a, _ in C.PRICE_RANGE)
    assert know.price_hi == tuple(b for _, b in C.PRICE_RANGE)
    assert know.burn_lo == tuple(a for a, _ in C.BURN_RANGE)
    assert know.burn_hi == tuple(b for _, b in C.BURN_RANGE)
    assert know.dmg_seen == (-1, -1) and know.heat_rate_seen == -1
    assert not know.hz_tot.any() and not know.hz_pos.any()
    assert all(not a.flags.writeable for a in maps(know))
    assert terrain.flags.writeable and ore.flags.writeable

    lit, count = K.reveal_passive(know, terrain, ore, 3, 2, C.PASSIVE_R[tier])
    added = np.maximum(abs(xx - 3), abs(yy - 2)) <= C.PASSIVE_R[tier]
    assert type(count) is int and count == np.count_nonzero(added & ~visible)
    np.testing.assert_array_equal(lit.ore_k, np.where(visible | added, ore, 0))
    assert K.reveal_passive(lit, terrain, ore, 3, 2, C.PASSIVE_R[tier])[1] == 0
    np.testing.assert_array_equal(know.terrain_k, np.where(visible, terrain, 0))


def test_three_indexed_scans_on_literal_world():
    world = tiny_world("scanner-assay")
    hazard = world.hazard0.copy()
    hazard[3, 1], hazard[6, 1] = 1, 2
    terrain, ore = world.terrain0, world.ore0
    know = K.initial_knowledge(terrain, ore, rig_at(1, 2), Config(profile="tiny-scanner-assay"))
    cells = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (1, 6)]
    # Indexed draws for C0 noise key 5030. Scan 1 also gives a clean ore tile a false positive.
    positive_cells = [[], [(2, 2), (1, 3), (1, 6)], [(1, 6)]]
    for i, positives in enumerate(positive_cells):
        args = (know, terrain, ore, hazard, 1, 2, 0, i, world.noise_key, world.rules.price, world.rules.burn)
        before = [a.copy() for a in maps(know)]
        updated, result = K.apply_scan(*args)
        duplicate, repeated = K.apply_scan(*args)
        assert repeated == result
        for a, b in zip(maps(updated), maps(duplicate)):
            np.testing.assert_array_equal(a, b)
        assert result == dict(tiles_read=6, positive=len(positives), revealed=9 if i == 0 else 0,
                              assay={"price": {}, "burn": {}})
        json.dumps(result)  # All scalars in the result are JSON-native.
        expected_pos, expected_tot = np.zeros_like(terrain), np.zeros_like(terrain)
        for x, y in cells:
            expected_tot[y, x] = 1
        for x, y in positives:
            expected_pos[y, x] = 1
        np.testing.assert_array_equal(updated.hz_pos - know.hz_pos, expected_pos)
        np.testing.assert_array_equal(updated.hz_tot - know.hz_tot, expected_tot)
        for old, snapshot in zip(maps(know), before):
            np.testing.assert_array_equal(old, snapshot)
        assert all(not a.flags.writeable for a in maps(updated))
        know = updated


@pytest.mark.parametrize("tier,keys", list(enumerate([
    (730, 414, 810, 570), (247, 75, 64, 1950), (2179, 153, 2543, 367),
    (1299, 298, 386, 1033), (177, 2130, 29, 953),
])))
def test_exact_noise_thresholds(tier, keys):
    # At index zero and (0,0) these keys draw FN-1, FN, FP-1, FP respectively.
    terrain = np.array([[4]], dtype=np.uint8)
    ore = np.zeros_like(terrain)
    rules = tiny_world("scanner-assay").rules
    know = K.initial_knowledge(terrain, ore, rig_at(0, 0), Config())
    for key, hazard, expected in zip(keys, [1, 2, 0, 0], [0, 1, 1, 0]):
        read, result = K.apply_scan(know, terrain, ore, np.full_like(terrain, hazard), 0, 0, tier,
                                    0, key, rules.price, rules.burn)
        assert result["positive"] == read.hz_pos[0, 0] == expected


def test_empty_scan_reveals_without_readings_or_assays():
    world = tiny_world("stub")
    know = K.initial_knowledge(world.terrain0, world.ore0, rig_at(2, 0), Config(profile="tiny-stub"))
    read, result = K.apply_scan(know, world.terrain0, world.ore0, world.hazard0, 2, 0, 0,
                                0, world.noise_key, world.rules.price, world.rules.burn)
    assert result == {"revealed": 11, "tiles_read": 0, "positive": 0, "assay": {"price": {}, "burn": {}}}
    assert read.terrain_k[-1, 2] == 11 and read.terrain_k[-1, 0] == 0
    assert not read.hz_tot.any() and not read.hz_pos.any()


@pytest.mark.parametrize("tier", range(5))
def test_t19_noise_rates(tier):
    # Each tier gets at least a million readings of *each* class from actual scans.
    shape = 120, 32
    y, x = 50, 16
    terrain = np.full(shape, 4, dtype=np.uint8)
    ore = np.zeros_like(terrain)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    hazard = ((xx + yy) % 2).astype(np.uint8)
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= C.SCAN_R[tier] ** 2
    flagged = (hazard != 0) & disk
    clean = (hazard == 0) & disk
    scans = ceil(1_000_000 / min(int(flagged.sum()), int(clean.sum())))
    know = K.initial_knowledge(terrain, ore, rig_at(x, y, tier), Config(variant="full"))
    world = tiny_world("scanner-assay")
    for i in range(scans):
        know, _ = K.apply_scan(know, terrain, ore, hazard, x, y, tier, i, world.noise_key,
                               world.rules.price, world.rules.burn)
    np.testing.assert_array_equal(know.hz_tot, scans * disk)
    fp = int(know.hz_pos[clean].sum())
    fn = int((know.hz_tot[flagged] - know.hz_pos[flagged]).sum())
    for errors, subset, permille in [(fp, clean, C.FP_PERMILLE[tier]), (fn, flagged, C.FN_PERMILLE[tier])]:
        n = scans * int(subset.sum())
        p = permille / 1000
        assert n >= 1_000_000 and abs(errors / n - p) <= max(0.0002, 5 * sqrt(p * (1 - p) / n))


def bucket_table(bounds, buckets):
    # Enumerate supports independently of the closed-form endpoint arithmetic.
    lo, hi = bounds
    span = hi - lo + 1
    groups = {}
    for v in range(lo, hi + 1):
        groups.setdefault((v - lo) * min(buckets, span) // span, []).append(v)
    return {v: [group[0], group[-1]] for group in groups.values() for v in group}


def test_t19_every_price_and_burn_assay_endpoint():
    terrain = np.array([[2, 3, 4, 5, 6, 7, 8]], dtype=np.uint8)
    ore = np.array([[1, 2, 3, 4, 5, 6, 0]], dtype=np.uint8)
    hazard = np.zeros_like(terrain)
    initial = K.initial_knowledge(terrain, ore, rig_at(3, 0), Config())
    tables = [[bucket_table(bounds, n) for bounds in (*C.PRICE_RANGE, *C.BURN_RANGE)]
              for n in C.ASSAY_BUCKETS]
    for offset in range(max(b - a + 1 for a, b in C.PRICE_RANGE)):
        values = tuple(a + offset % (b - a + 1) for a, b in (*C.PRICE_RANGE, *C.BURN_RANGE))
        know = initial
        for i, tier in enumerate((0, 2, 1, 3, 4, 4)):
            updated, result = K.apply_scan(know, terrain, ore, hazard, 3, 0, tier, i, 1,
                                           values[:6], values[6:])
            assay = {"price": {}, "burn": {}}
            for j, (value, glyph) in enumerate(zip(values, C.ORE_GLYPHS + C.TERRAIN_GLYPHS[2:8])):
                kind = "price" if j < 6 else "burn"
                slot = j % 6
                lo, hi = tables[tier][j][value]
                before = (getattr(know, kind + "_lo")[slot], getattr(know, kind + "_hi")[slot])
                after = (getattr(updated, kind + "_lo")[slot], getattr(updated, kind + "_hi")[slot])
                assert after == (max(before[0], lo), min(before[1], hi))
                assert after[0] <= value <= after[1]
                if before != after:
                    assay[kind][glyph] = list(after)
            assert result["assay"] == assay
            know = updated
        assert know.price_lo == know.price_hi == values[:6]
        assert know.burn_lo == know.burn_hi == values[6:]


def test_assays_only_for_tiles_in_disk_and_rubble_uses_snowpack():
    t = np.full((10, 10), 9, dtype=np.uint8)
    o = np.zeros_like(t)
    t[1, 0], t[1, 7], t[0, 8] = 8, 4, 3
    o[1, 7], o[0, 8] = 4, 6
    rig = rig_at(0, 1, 1)
    know = K.initial_knowledge(t, o, rig, Config())
    rules = tiny_world("scanner-assay").rules
    read, result = K.apply_scan(know, t, o, np.zeros_like(t), 0, 1, 1, 0, 5, rules.price, rules.burn)
    assert result["tiles_read"] == 2
    assert result["assay"] == {"price": {"a": [106, 180]}, "burn": {":": [1, 2], "#": [5, 6]}}
    assert read.ore_k[0, 8] == read.terrain_k[0, 8] == read.hz_tot[0, 8] == 0


def test_t53_sync_and_event_learning():
    w = tiny_world("scanner-assay")
    t, o = w.terrain0.copy(), w.ore0.copy()
    know = K.initial_knowledge(t, o, rig_at(1, 0), Config(profile="tiny-scanner-assay"))
    hazard = w.hazard0.copy()
    hazard[1, 1] = 1
    know, _ = K.apply_scan(know, t, o, hazard, 1, 0, 0, 0, w.noise_key, w.rules.price, w.rules.burn)
    assert know.hz_tot[1, 1] == know.hz_pos[1, 1] == 1
    # A dug tile, cave-in rubble, a blasted known ore and a distant unknown mutation.
    cells = [(1, 1), (2, 4), (2, 3), (1, 8)]
    for x, y in cells:
        t[y, x], o[y, x] = 1, 0
    t[4, 2] = 8
    for clear in (False, True):
        result = K.sync_tiles(know, t, o, cells + cells, clear)
        assert [result.terrain_k[y, x] for x, y in cells] == [1, 8, 1, 0]
        assert all(result.ore_k[y, x] == 0 for x, y in cells)
        assert result.hz_tot[1, 1] == result.hz_pos[1, 1] == int(not clear)
        assert result.hz_tot[2, 1] == 1
        assert all(not a.flags.writeable for a in maps(result))
    assert know.ore_k[1, 1] == 1 and know.hz_pos[1, 1] == 1
    lit, count = K.reveal_passive(result, t, o, 1, 8, 0)
    assert count == 1 and lit.terrain_k[8, 1] == 1

    for i, value in enumerate(w.rules.price, 1):
        lit = K.learn_price(lit, i, value)
    for t in range(3, 9):  # includes rubble in place of snowpack
        lit = K.learn_burn(lit, t, w.rules.burn[C.burn_slot(t)])
    for kind, value in [("gas", 27), ("cave", 17)]:
        lit = K.learn_damage(lit, kind, value)
    lit = K.learn_heat_rate(lit, 9)
    assert lit.burn_lo == lit.burn_hi == w.rules.burn
    assert lit.price_lo == lit.price_hi == w.rules.price
    assert lit.dmg_seen == (27, 17) and lit.heat_rate_seen == 9
    assert know.dmg_seen == (-1, -1) and know.heat_rate_seen == -1


def test_readings_span_uint16():
    w = tiny_world("scanner-assay")
    know = K.initial_knowledge(w.terrain0, w.ore0, rig_at(1, 2), Config(profile="tiny-scanner-assay"))
    totals = know.hz_tot.copy()
    totals[2, 1] = 65534
    args = (w.terrain0, w.ore0, w.hazard0, 1, 2, 0, 65534, w.noise_key, w.rules.price, w.rules.burn)
    updated, _ = K.apply_scan(replace(know, hz_tot=totals), *args)
    assert updated.hz_tot.dtype == updated.hz_pos.dtype == np.uint16
    assert updated.hz_tot[2, 1] == 65535
    assert K.sync_tiles(updated, w.terrain0, w.ore0, [(1, 2)], True).hz_tot[2, 1] == 0


@pytest.mark.parametrize("case", ["fuel", "ticks", "lethal_heat"])
def test_t19_uncompleted_scan_keeps_index_and_readings(case):
    backend = stub_engine
    if find_spec("deephaul.core.engine") is not None:
        from deephaul.core import engine as backend
    w = tiny_world("hot-recall")
    rig = replace(rig_at(1, 2), hull=1, fuel=3 if case == "fuel" else 30)
    config = backend.make_config(profile="tiny-hot-recall", tick_budget=5 if case == "ticks" else 48)
    before = replace(backend.initial_state(w, config, rig=rig), calls=3, scan_index=2)
    after, reply = backend.step(before, {"type": "scan"})
    assert after.scan_index == before.scan_index
    assert not any(e["e"] == "scan" for e in reply["events"])
    for a, b in zip(maps(before.know), maps(after.know)):
        np.testing.assert_array_equal(a, b)
    if case == "lethal_heat":
        assert after.outcome == "destroyed" and after.tick == C.SCAN_TICKS
        assert after.rig.fuel == before.rig.fuel - C.SCAN_FUEL
    else:
        assert reply["error"] == {"fuel": "insufficient_fuel", "ticks": "budget"}[case]
