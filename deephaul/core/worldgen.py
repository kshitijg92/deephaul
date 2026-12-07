"""Procedural default worlds, in the draw order of dh-0.2.1 §2."""

from collections import namedtuple
from heapq import heappop, heappush
from operator import attrgetter

import numpy as np

from . import constants as C
from .rng import draw, draw_array, stream
from .state import HiddenRules, World
from .types import Config, RulesProfile, UnsolvableSeed


class _Rejected(Exception):
    """A structural failure of one map attempt."""


_SpineNode = namedtuple("_SpineNode", C.SPINE_POP_KEY)
_relax_key = attrgetter(*C.SPINE_RELAX_KEY)


def _rules(rng) -> HiddenRules:
    return HiddenRules(
        tuple(draw(rng, lo, hi) for lo, hi in C.PRICE_RANGE),
        tuple(draw(rng, lo, hi) for lo, hi in C.BURN_RANGE),
        draw(rng, *C.GAS_DMG_RANGE), draw(rng, *C.CAVE_DMG_RANGE),
        draw(rng, *C.MULT_RANGE), draw(rng, *C.MULT_RANGE), draw(rng, *C.HEAT_RATE_RANGE),
    )


def _strata(rng, prof: RulesProfile) -> np.ndarray:
    width = prof.width
    terrain = np.empty((prof.height, width), dtype=np.uint8)
    terrain[0] = 1
    terrain[0, prof.base_x[0]:prof.base_x[1] + 1] = 10
    terrain[prof.depot_row] = 11
    gx, fx = np.divmod(np.arange(width), 4)
    for (_, lo, hi), mix in zip(prof.bands, C.BAND_MIX):
        band = terrain[lo:hi + 1]
        if len(mix) == 1:
            band[:] = mix[0][0]
            continue
        rows = hi - lo + 1
        lattice = draw_array(rng, 0, 65535, ((rows + 3) // 4 + 1, (width + 3) // 4 + 1))
        gy, fy = np.divmod(np.arange(rows)[:, None], 4)
        top = (4 - fx) * lattice[gy, gx] + fx * lattice[gy, gx + 1]
        bottom = (4 - fx) * lattice[gy + 1, gx] + fx * lattice[gy + 1, gx + 1]
        values = (4 - fy) * top + fy * bottom + draw_array(rng, 0, 157286, band.shape)
        # Stable rank of a C-order flatten breaks equal-value ties by (y, x).
        order = np.argsort(values, axis=None, kind="stable")
        cumulative = start = 0
        for code, weight in mix:
            cumulative += weight
            stop = (cumulative * band.size + 999) // 1000
            band.flat[order[start:stop]] = code
            start = stop
    return terrain


def _keels(rng, terrain, prof):
    gaps = []
    support = C.KEEL_GAP_LEFT
    for rows in prof.keel_rows:
        first = support[draw(rng, 0, len(support) - 1)]
        while True:
            second = support[draw(rng, 0, len(support) - 1)]
            if abs(first - second) >= C.KEEL_GAP_MIN_SEP:
                break
        gaps.append((first, second))
        for y in rows:
            terrain[y] = 9
            for x in (first, second):
                terrain[y, x:x + C.KEEL_GAP_WIDTH] = 4
    return gaps


def _pockets(rng, terrain, prof, gaps):
    top, keel_margin, gap_margin, bottom, (xlo, xhi), spawn_end = C.POCKET_EXCLUSIONS
    forbidden = np.zeros(terrain.shape, dtype=bool)
    forbidden[:top + 1] = forbidden[bottom:] = True
    forbidden[:spawn_end + 1, xlo:xhi + 1] = True
    for rows, lefts in zip(prof.keel_rows, gaps):
        for y in rows:
            forbidden[y - keel_margin:y + keel_margin + 1] = True
            for x in lefts:
                forbidden[y - gap_margin:y + gap_margin + 1, x:x + C.KEEL_GAP_WIDTH] = True

    for (_, lo, hi), count in zip(prof.bands, C.POCKET_COUNT):
        for _ in range(count):
            for _ in range(C.POCKET_ATTEMPTS):
                x = draw(rng, *C.POCKET_CENTRE_X)
                y = draw(rng, lo, hi)
                a = draw(rng, *C.POCKET_HALF_W)
                b = draw(rng, *C.POCKET_HALF_H)
                # All four axis endpoints belong to the ellipse. Never clip it.
                if x - a < 0 or x + a >= prof.width or y - b < lo or y + b > hi:
                    continue
                box = np.s_[y - b:y + b + 1, x - a:x + a + 1]
                dy, dx = np.ogrid[-b:b + 1, -a:a + 1]
                ellipse = (dx * b) ** 2 + (dy * a) ** 2 <= (a * b) ** 2
                if not np.any(forbidden[box] & ellipse):
                    terrain[box][ellipse] = 1
                    break


def _spine(terrain, spawn, depot_row) -> np.ndarray:
    height, width = terrain.shape
    stock_cost = [0, C.OPEN_MOVE_TICKS, *C.BIT_TICKS[0], C.dig_ticks(8, 0),
                  0, C.OPEN_MOVE_TICKS, C.OPEN_MOVE_TICKS]
    costs = np.take(stock_cost, terrain).tolist()
    best = [[None] * width for _ in range(height)]
    parent = [[None] * width for _ in range(height)]
    sx, sy = spawn
    source = _SpineNode(cost=0, steps=0, x=sx, y=sy)
    best[sy][sx] = _relax_key(source)
    queue = [source]
    offsets = tuple(C.DIRECTION_OFFSETS[d] for d in C.SPINE_DIRECTIONS)
    while queue:
        node = heappop(queue)
        x, y = node.x, node.y
        if best[y][x] != _relax_key(node):
            continue
        if y == depot_row:
            path = [(x, y)]
            while (x, y) != spawn:
                x, y = parent[y][x]
                path.append((x, y))
            return np.array(path[::-1], dtype=np.int16)
        for dx, dy in offsets:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height) or costs[ny][nx] == 0:
                continue
            successor = _SpineNode(cost=node.cost + costs[ny][nx], steps=node.steps + 1, x=nx, y=ny)
            key = _relax_key(successor)
            if best[ny][nx] is None or key < best[ny][nx]:
                best[ny][nx] = key
                parent[ny][nx] = (x, y)
                heappush(queue, successor)
    raise _Rejected("no spine")


def _near(mask, radius):
    """Union of clipped Chebyshev balls around all true coordinates."""
    height, width = mask.shape
    padded = np.pad(mask, ((0, 0), (radius, radius)))
    horizontal = np.logical_or.reduce([padded[:, i:i + width] for i in range(2 * radius + 1)])
    padded = np.pad(horizontal, ((radius, radius), (0, 0)))
    return np.logical_or.reduce([padded[i:i + height] for i in range(2 * radius + 1)])


def _category(rng, weights):
    u = draw(rng, 0, 999)
    for ore_id, weight in weights:
        if u < weight:
            return ore_id
        u -= weight
    raise ValueError("category weights must sum to 1000")


def _grow(rng, eligible, centre, size):
    """Coordinates within this function are (y, x), the frontier sort key."""
    height, width = eligible.shape
    tile = centre
    blob = {tile}
    frontier = set()
    while len(blob) < size:
        y, x = tile
        for neighbour in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            ny, nx = neighbour
            if (0 <= ny < height and 0 <= nx < width and eligible[ny, nx]
                    and neighbour not in blob):
                frontier.add(neighbour)
        if not frontier:
            break
        tile = sorted(frontier)[draw(rng, 0, len(frontier) - 1)]
        frontier.remove(tile)
        blob.add(tile)
    return sorted(blob)


def _choose_blob(rng, eligible, centres, size_range):
    size = draw(rng, *size_range)
    choices = np.flatnonzero(eligible & centres).tolist()
    if not choices:
        raise _Rejected("no eligible centre")
    for _ in range(C.VEIN_CENTRE_ATTEMPTS):
        centre = divmod(choices[draw(rng, 0, len(choices) - 1)], eligible.shape[1])
        blob = _grow(rng, eligible, centre, size)
        if len(blob) >= size_range[0]:
            return centre, blob
    raise _Rejected("centre attempts exhausted")


def _blob_types(rng, weights, occupied, lode):
    for _ in range(C.LODE_TYPE_ATTEMPTS if lode else 1):
        types = [_category(rng, weights) for _ in occupied]
        if not lode or len({t for t, present in zip(types, occupied) if present}) >= C.LODE_MIN_TYPES:
            return types
    raise _Rejected("lode type attempts exhausted")


def _veins(rng, terrain, spine, spawn_x, spec=C.VEIN_SPEC):
    veins = np.zeros_like(terrain)
    ore = np.zeros_like(terrain)
    on_spine = np.zeros(terrain.shape, dtype=bool)
    on_spine[spine[:, 1], spine[:, 0]] = True
    available = (terrain >= 2) & (terrain <= 7)
    blob_id = 0
    for name, (lo, hi), count, sizes, weights, distance, offset in spec:
        band = slice(lo, hi + 1)
        clear = ~_near(on_spine, distance - 1)[band]
        centres = np.broadcast_to(abs(np.arange(terrain.shape[1]) - spawn_x) >= offset,
                                  clear.shape).copy()
        occupied = []
        for _ in range(count):
            blob_id += 1
            (cy, cx), blob = _choose_blob(rng, available[band] & clear, centres, sizes)
            if name == "lode":
                r = C.LODE_CENTRE_SEP - 1
                centres[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = False
            filled = []
            for by, x in blob:
                y = lo + by
                veins[y, x] = blob_id
                available[y - 1:y + 2, max(0, x - 1):x + 2] = False
                if draw(rng, 0, 999) < C.VEIN_FILL_PERMILLE:
                    filled.append((y, x))
            occupied.append(filled)
        for ore_id, filled in zip(_blob_types(rng, weights, occupied, name == "lode"), occupied):
            for tile in filled:
                ore[tile] = ore_id
    return veins, ore


def _scatter(rng, terrain, veins, ore, prof, rates=C.SCATTER_PERMILLE):
    eligible = (terrain >= 2) & (terrain <= 7) & (veins == 0)
    eligible[:C.SCATTER_FIRST_ROW] = False
    for (_, lo, hi), rate, weights in zip(prof.bands, rates, C.SCATTER_MIX):
        if rate:
            band = ore[lo:hi + 1].reshape(-1)
            for index in np.flatnonzero(eligible[lo:hi + 1]).tolist():
                if draw(rng, 0, 999) < rate:
                    band[index] = _category(rng, weights)


def _hazards(rng, terrain, veins, ore, rules):
    # Code 6 is unique to the vent band. Unfilled blob tiles take the base draw.
    eligible = (terrain >= 2) & (terrain <= 7) & (terrain != 6) & (ore == 0)
    eligible[:C.HAZARD_MIN_ROW] = False
    height, width = terrain.shape
    hazard = np.zeros_like(terrain)
    for y in range(C.HAZARD_MIN_ROW, height):
        gas = C.gas_ppm(y, rules.gas_mult_pct, height)
        both = gas + C.cave_ppm(y, rules.cave_mult_pct, height)
        for x in np.flatnonzero(eligible[y]).tolist():
            u = draw(rng, 0, 999999)
            if u < both:
                hazard[y, x] = 1 if u < gas else 2

    rate = C.ring_permille(rules.gas_mult_pct, rules.cave_mult_pct)
    _, radius = C.RING_DIST  # Distance zero is excluded by veins == 0 below.
    shelf = _near((veins >= 4) & (veins <= 6), radius)
    lode = _near(veins >= 7, radius)
    for index in np.flatnonzero(eligible & (veins == 0) & (shelf | lode)).tolist():
        y, x = divmod(index, width)
        threshold = rate if lode[y, x] else rate // C.SHELF_RING_DIVISOR
        v = draw(rng, 0, 999)
        w = draw(rng, 0, 9)
        hazard[y, x] = 0
        if v < threshold:
            hazard[y, x] = 1 if w * 100 < C.RING_GAS_PERMILLE else 2
    return hazard


def _fuel_certificate(terrain, spine, vent_start):
    x, y = spine[1:].T
    tiles = terrain[y, x]
    deep_solid = (y >= vent_start) & (tiles >= 2) & (tiles <= 7)
    maxima = np.array([hi for _, hi in C.BURN_RANGE])
    return int(np.count_nonzero(~deep_solid) + maxima[tiles[deep_solid] - 2].sum())


def _validate(terrain, veins, ore, hazard, spine, prof, vent=False, spec=C.VEIN_SPEC):
    for rows in prof.keel_rows:
        first_row = terrain[rows[0]]
        xs = np.flatnonzero(first_row == 4).tolist()
        w = C.KEEL_GAP_WIDTH
        lefts = xs[::w]
        if (len(xs) != C.KEEL_GAP_COUNT * w or any(x not in C.KEEL_GAP_LEFT for x in lefts)
                or lefts[1] - lefts[0] < C.KEEL_GAP_MIN_SEP
                or xs != [x + i for x in lefts for i in range(w)]
                or not np.all((first_row == 9) | (first_row == 4))
                or not np.all(terrain[list(rows)] == first_row)):
            raise _Rejected("keel gaps")
    if np.unique(veins).tolist() != list(range(1 + sum(row[2] for row in spec))):
        raise _Rejected("vein IDs")
    lode_blobs = (veins >= 7) & (veins <= 12)
    lode_min = C.LODE_ORE_MIN_VENT if vent else C.LODE_ORE_MIN
    count_lo, count_hi = C.ORE_COUNT_RANGE_VENT if vent else C.ORE_COUNT_RANGE
    if np.count_nonzero(ore[lode_blobs]) < lode_min or not count_lo <= np.count_nonzero(ore) <= count_hi:
        raise _Rejected("ore count")
    bands = {name: slice(lo, hi + 1) for name, lo, hi in prof.bands}
    capacity = prof.tier_value[0][1] + prof.item_max[0] * C.CELL_FU
    if _fuel_certificate(terrain, spine, bands["vent"].start) > capacity:
        raise _Rejected("spine fuel")
    under_spawn = np.s_[1:4, prof.spawn[0]]
    if not np.all((terrain[under_spawn] >= 2) & (terrain[under_spawn] <= 7)) or hazard[under_spawn].any():
        raise _Rejected("unsafe spawn")


def generate_world(seed: int, config: Config) -> World:
    """Return the first structurally admitted default map for a uint64 seed."""
    if config.profile != "default":
        raise ValueError("generate_world requires the default profile")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an unsigned 64-bit integer")
    seed = int(seed)  # C0 stream checks the uint64 range.
    prof = C.profile(config.profile)
    rules = _rules(stream(seed, "rules"))
    noise_key = draw(stream(seed, "scan_noise"), 0, 2**63 - 1)
    vent = draw(stream(seed, "province"), 0, 999) < C.PROVINCE_VENT_PERMILLE
    spec = C.VEIN_SPEC_VENT if vent else C.VEIN_SPEC
    for attempt in range(8):
        try:
            terrain = _strata(stream(seed, "terrain", attempt), prof)
            gaps = _keels(stream(seed, "keel", attempt), terrain, prof)
            _pockets(stream(seed, "air", attempt), terrain, prof, gaps)
            spine = _spine(terrain, prof.spawn, prof.depot_row)
            veins, ore = _veins(stream(seed, "vein", attempt), terrain, spine, prof.spawn[0], spec)
            _scatter(stream(seed, "ore", attempt), terrain, veins, ore, prof,
                     C.SCATTER_PERMILLE_VENT if vent else C.SCATTER_PERMILLE)
            hazard = _hazards(stream(seed, "hazard", attempt), terrain, veins, ore, rules)
            _validate(terrain, veins, ore, hazard, spine, prof, vent, spec)
        except _Rejected:
            continue
        return World(terrain, ore, hazard, veins, rules, spine, noise_key, attempt)
    raise UnsolvableSeed(f"all eight map attempts failed for seed {seed}")
