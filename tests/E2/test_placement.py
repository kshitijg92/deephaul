"""T15 and T41 placement laws, including C0's unchanged regression cases."""

from collections import deque
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from deephaul.core import constants as C, worldgen as wg
from deephaul.core.rng import draw, draw_array, stream
from deephaul.core.types import Config, TERRAIN_GLYPHS
from deephaul.testing.fixtures import corpus


def scripted_draws(monkeypatch, values):
    """Fail on an extra draw, an invalid bound, or an unused scripted value."""
    remaining = deque(values)

    def next_draw(rng, lo, hi):
        actual = remaining.popleft()
        assert lo <= actual <= hi
        return actual

    monkeypatch.setattr(wg, "draw", next_draw)
    return remaining


def test_strata_matches_scalar_ranking_and_integer_counts():
    prof = C.DEFAULT
    terrain = wg._strata(stream(11, "terrain"), prof)
    rng = stream(11, "terrain")
    for (_, lo, hi), mix in zip(prof.bands, C.BAND_MIX):
        band = terrain[lo:hi + 1]
        if len(mix) == 1:
            assert np.all(band == 6)
            continue
        rows, width = band.shape
        lattice = draw_array(rng, 0, 65535, ((rows + 3) // 4 + 1, 9))
        jitter = draw_array(rng, 0, 157286, band.shape)
        ranking = []
        for y, x in np.ndindex(band.shape):
            gy, fy = divmod(y, 4)
            gx, fx = divmod(x, 4)
            field = sum(wy * wx * lattice[gy + dy, gx + dx]
                        for dy, wy in enumerate((4 - fy, fy))
                        for dx, wx in enumerate((4 - fx, fx)))
            ranking.append((field + jitter[y, x], y, x))
        ranking.sort()
        start = cum = 0
        for code, weight in mix:
            cum += weight
            stop = (cum * band.size + 999) // 1000
            assert np.count_nonzero(band == code) == stop - start
            assert all(band[y, x] == code for _, y, x in ranking[start:stop])
            start = stop


def test_strata_equal_values_rank_by_y_then_x(monkeypatch):
    monkeypatch.setattr(wg, "draw_array", lambda rng, lo, hi, shape: np.zeros(shape, np.int64))
    terrain = wg._strata(None, C.DEFAULT)
    assert terrain[1:18].ravel().tolist() == [2] * 381 + [3] * 163


def test_keel_only_redraws_second_gap(monkeypatch):
    # Columns 1 then 8 (too close), then 9 (distance exactly eight).
    remaining = scripted_draws(monkeypatch, [0, 7, 8] * 3)
    terrain = np.zeros((120, 32), np.uint8)
    assert wg._keels(None, terrain, C.DEFAULT) == [(1, 9)] * 3
    assert not remaining
    assert np.flatnonzero(terrain[57] == 4).tolist() == [1, 2, 9, 10]


@pytest.mark.parametrize("band,bad", [
    (0, (12, 3, 1, 1)),   # top exclusion
    (0, (14, 6, 1, 1)),   # crosses into the protected spawn columns
    (1, (5, 28, 1, 1)),   # touches a keel neighbour row
    (2, (9, 69, 1, 1)),   # lode into vent
    (4, (9, 82, 1, 1)),   # core into vent
    (4, (9, 113, 1, 3)),  # touches row 116
    (0, (1, 10, 2, 1)),   # outside the map, centre in bounds
])
def test_pocket_rejects_entire_footprint_and_skips_after_20(monkeypatch, band, bad):
    monkeypatch.setattr(C, "POCKET_COUNT", tuple(2 * (idx == band) for idx in range(5)))
    y = (10, 20, 50, 0, 90)[band]
    good = (20, y, 2, 1)
    remaining = scripted_draws(monkeypatch, [*bad] * 20 + [*good])
    terrain = np.full((120, 32), 2, np.uint8)
    terrain[70:82] = 6
    wg._pockets(None, terrain, C.DEFAULT, [(1, 22)] * 3)
    assert not remaining
    assert np.all(terrain[70:82] == 6)
    assert np.argwhere(terrain == 1).tolist() == [
        [y - 1, 20], *([y, x] for x in range(18, 23)), [y + 1, 20]]


def regression(name):
    return [case for case in corpus("regressions") if case["id"].startswith(name)]


@pytest.mark.parametrize("case", regression("spine-tie"), ids=lambda case: case["id"])
def test_corpus_spine(case):
    rows = [[TERRAIN_GLYPHS.index(ch) for ch in row] for row in case["input"]["terrain"]]
    path = wg._spine(np.array(rows), tuple(case["input"]["start"]), len(rows) - 1)
    assert path.tolist() == case["expected"]["expected"]


def test_spine_ties_across_gaps_and_at_predecessors():
    rows = ["..$..", ".....", ".XXX.", ".....", "_____"]
    terrain = np.array([[TERRAIN_GLYPHS.index(t) for t in row] for row in rows])
    assert wg._spine(terrain, (2, 0), 4).tolist() == [
        [2, 0], [1, 0], [0, 0], [0, 1], [0, 2], [0, 3], [0, 4]]
    terrain[2] = 9
    with pytest.raises(wg._Rejected, match="no spine"):
        wg._spine(terrain, (2, 0), 4)


def test_frontier_sorted_unique_and_candidate_rollback(monkeypatch):
    # First two choices grow up and right, enclosing a shared frontier tile.
    eligible = np.ones((3, 3), dtype=bool)
    remaining = scripted_draws(monkeypatch, [0, 3, 1])
    assert wg._grow(None, eligible, (1, 1), 4) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert not remaining

    # The first 49 centres stall at size one; the last stalls at the minimum.
    eligible = np.array([[1, 0, 1, 1, 1]], dtype=bool)
    remaining = scripted_draws(monkeypatch, [4] + [0] * 49 + [1, 0, 0])
    centre, blob = wg._choose_blob(None, eligible, eligible, (3, 4))
    assert not remaining
    assert centre == (0, 2) and blob == [(0, 2), (0, 3), (0, 4)]
    assert eligible.tolist() == [[True, False, True, True, True]]


def test_blob_centre_exhaustion_and_empty_list(monkeypatch):
    eligible = np.ones((1, 1), dtype=bool)
    remaining = scripted_draws(monkeypatch, [3] + [0] * 50)
    with pytest.raises(wg._Rejected, match="centre attempts exhausted"):
        wg._choose_blob(None, eligible, eligible, (3, 4))
    assert not remaining
    remaining = scripted_draws(monkeypatch, [3])
    with pytest.raises(wg._Rejected, match="no eligible centre"):
        wg._choose_blob(None, eligible, ~eligible, (3, 4))
    assert not remaining


@pytest.mark.parametrize("case", regression("lode-type"), ids=lambda case: case["id"])
def test_corpus_lode_redraws_all_types_only(monkeypatch, case):
    weights = C.VEIN_SPEC[-1][4]
    # Input names sampled ore IDs. Supply the lower endpoint of each category.
    cumulative = 0
    lower = {}
    for ore_id, weight in weights:
        lower[ore_id] = cumulative
        cumulative += weight
    remaining = scripted_draws(monkeypatch, [lower[t] for trial in case["input"]["draws"] for t in trial])
    occupied = [[(0, 0)]] * 6
    assert wg._blob_types(None, weights, occupied, True) == case["expected"]["accepted"]
    assert not remaining and not case["expected"]["occupancy_redrawn"]


@pytest.mark.parametrize("succeed", [False, True])
def test_twentieth_lode_tuple_and_empty_blob(monkeypatch, succeed):
    weights = C.VEIN_SPEC[-1][4]
    # Third type initially occurs only on the empty blob. All six draws still occur.
    bad = [349, 649, 649, 349, 349, 899]
    last = [349, 649, 899, 349, 349, 999] if succeed else bad
    remaining = scripted_draws(monkeypatch, bad * 19 + last)
    occupied = [[(0, 0)]] * 5 + [[]]
    if succeed:
        assert wg._blob_types(None, weights, occupied, True) == [4, 5, 3, 4, 4, 6]
    else:
        with pytest.raises(wg._Rejected, match="lode type attempts exhausted"):
            wg._blob_types(None, weights, occupied, True)
    assert not remaining


@pytest.mark.parametrize("case", regression("ring-overlap"), ids=lambda case: case["id"])
def test_corpus_overlapping_rings(monkeypatch, case):
    data = case["input"]
    rules = replace(wg._rules(stream(0, "rules")), gas_mult_pct=data["mult"][0],
                    cave_mult_pct=data["mult"][1])
    terrain = np.ones((8, 7), np.uint8)
    terrain[5, 1:6:2] = 4
    veins = np.zeros_like(terrain)
    veins[5, 1] = 4 if data["shelf"] else 0
    veins[5, 5] = 7 if data["lode"] else 0
    ore = np.zeros_like(terrain)
    # Unfilled shelf/lode tiles get base draws. Only their shared neighbour gets replaced.
    base = {1: 0, 2: C.gas_ppm(5, rules.gas_mult_pct, 8)}[data["base"]]
    remaining = scripted_draws(monkeypatch, [0, base, 0, *data["draws"]])
    result = wg._hazards(None, terrain, veins, ore, rules)
    assert not remaining
    assert result[5, 1:6:2].tolist() == [1, case["expected"]["expected"], 1]


def test_generated_hazards_match_independent_two_pass_stream():
    world = wg.generate_world(3, Config())
    rng = stream(3, "hazard", world.attempt)
    base = np.zeros_like(world.terrain0)
    rings = []
    for y, x in np.ndindex(base.shape):
        if (y < 4 or 70 <= y <= 81 or not 2 <= world.terrain0[y, x] <= 7 or world.ore0[y, x]):
            continue
        gas = C.gas_ppm(y, world.rules.gas_mult_pct, 120)
        cave = C.cave_ppm(y, world.rules.cave_mult_pct, 120)
        sample = draw(rng, 0, 999999)
        base[y, x] = int(sample < gas + cave) + int(gas <= sample < gas + cave)
        if world.vein_id0[y, x] == 0:
            nearest = world.vein_id0[y-2:y+3, max(0, x-2):x+3]
            rate = C.ring_permille(world.rules.gas_mult_pct, world.rules.cave_mult_pct)
            if nearest.max() >= 4:
                rings.append((y, x, rate if nearest.max() >= 7 else rate // 2))
    for y, x, rate in rings:
        v, w = draw(rng, 0, 999), draw(rng, 0, 9)
        base[y, x] = (1 + (w >= 6)) * (v < rate)
    np.testing.assert_array_equal(base, world.hazard0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 127, 999, 2**64 - 1])
def test_t15_world_invariants_and_actual_centres(seed, monkeypatch):
    centres = []
    choose = wg._choose_blob

    def capture(*args):
        centre, blob = choose(*args)
        centres.append(centre)
        return centre, blob

    monkeypatch.setattr(wg, "_choose_blob", capture)
    world = wg.generate_world(seed, Config())
    t, v, o, h, path = world.terrain0, world.vein_id0, world.ore0, world.hazard0, world.spine
    for layer in (t, v, o, h):
        assert layer.shape == (120, 32) and layer.dtype == np.uint8
        assert not layer.flags.writeable
    assert path.dtype == np.int16 and not path.flags.writeable
    assert t[0].tolist() == [1]*12 + [10]*8 + [1]*12
    assert np.all(t[-1] == 11) and np.all(t[70:82] == 6)
    assert np.all((t[1:4, 16] >= 2) & (t[1:4, 16] <= 7)) and not h[1:4, 16].any()
    for rows in C.DEFAULT.keel_rows:
        gaps = np.flatnonzero(t[rows[0]] != 9).tolist()
        a, b = gaps[0], gaps[2]
        assert a in C.KEEL_GAP_LEFT and b in C.KEEL_GAP_LEFT and b - a >= 8
        assert gaps == [a, a + 1, b, b + 1]
        for y in rows:
            assert np.array_equal(t[y], t[rows[0]]) and np.all(t[y, gaps] == 4)

    assert path[0].tolist() == [16, 0] and path[-1, 1] == 119
    assert set(map(tuple, np.diff(path, axis=0))) <= {(1, 0), (-1, 0), (0, 1)}
    assert not np.any(t[path[:, 1], path[:, 0]] == 9)
    fuel = 0
    for x, y in path[1:].tolist():
        code = int(t[y, x])
        fuel += C.BURN_RANGE[code - 2][1] if y >= 70 and 2 <= code <= 7 else 1
    assert fuel <= 840
    assert np.unique(v).tolist() == list(range(13))
    assert 150 <= np.count_nonzero(o) <= 300 and np.count_nonzero(o[v >= 7]) >= 60
    assert np.unique(o[(v >= 7) & (o > 0)]).size >= 3
    assert not np.any(o[:3]) and not np.any(h[:4]) and not np.any(h[o > 0])
    solid = (t >= 2) & (t <= 7) & (t != 6)
    assert not np.any((o | h | v)[~solid])
    assert set(np.unique(h)) <= {0, 1, 2}
    gross_x2 = np.array([0] + [lo + hi for lo, hi in C.PRICE_RANGE])[o]
    assert gross_x2[82:119].sum() * 768 <= gross_x2[46:70].sum() * 1184

    centres = iter(centres[-12:])
    blob_id = 0
    for name, (lo, hi), count, (size_lo, size_hi), weights, clearance, offset in C.VEIN_SPEC:
        actual_centres = []
        for _ in range(count):
            blob_id += 1
            by, cx = next(centres)
            cy = by + lo
            actual_centres.append((cy, cx))
            assert v[cy, cx] == blob_id and abs(cx - 16) >= offset
            cells = np.argwhere(v == blob_id)
            assert size_lo <= len(cells) <= size_hi
            assert cells[:, 0].min() >= lo and cells[:, 0].max() <= hi
            delta = np.abs(cells[:, None, ::-1] - path[None, :, :])
            assert delta.max(axis=2).min() >= clearance
            types = set(np.unique(o[v == blob_id])) - {0}
            assert len(types) <= 1 and types <= dict(weights).keys()
            for y, x in cells:
                assert set(np.unique(v[y-1:y+2, max(0, x-1):x+2])) <= {0, blob_id}
        if name == "lode":
            for (ya, xa), (yb, xb) in combinations(actual_centres, 2):
                assert max(abs(ya - yb), abs(xa - xb)) >= 6
