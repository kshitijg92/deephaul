"""Immutable updates to the rig's map, sensor history and learned rules."""
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Literal

import numpy as np

from deephaul.core import constants as C
from deephaul.core.rng import splitmix64
from deephaul.core.types import Config, Knowledge, Rig, ScanResult


def initial_knowledge(terrain: np.ndarray, ore: np.ndarray, rig: Rig, config: Config) -> Knowledge:
    if config.variant == "full":
        terrain_k, ore_k = terrain.copy(), ore.copy()
    else:
        terrain_k, ore_k = np.zeros_like(terrain), np.zeros_like(ore)
        radius = C.PASSIVE_R[rig.tiers[4]]
        area = _square(rig.x, rig.y, radius)
        terrain_k[area], ore_k[area] = terrain[area], ore[area]
    hz_pos = np.zeros(terrain.shape, dtype=np.uint16)
    return Knowledge(terrain_k, ore_k, hz_pos, np.zeros_like(hz_pos),
                     *zip(*C.PRICE_RANGE), *zip(*C.BURN_RANGE), (-1, -1), -1)


def _square(x: int, y: int, radius: int) -> tuple[slice, slice]:
    return slice(max(0, y - radius), y + radius + 1), slice(max(0, x - radius), x + radius + 1)


def reveal_passive(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
                   x: int, y: int, radius: int) -> tuple[Knowledge, int]:
    area = _square(x, y, radius)
    old = know.terrain_k[area]
    if np.array_equal(old, terrain[area]) and np.array_equal(know.ore_k[area], ore[area]):
        return know, 0
    revealed = old.size - int(np.count_nonzero(old))
    terrain_k, ore_k = know.terrain_k.copy(), know.ore_k.copy()
    terrain_k[area], ore_k[area] = terrain[area], ore[area]
    return replace(know, terrain_k=terrain_k, ore_k=ore_k), revealed


def _assays(slots: Iterable[int], values: tuple[int, ...], ranges: tuple[tuple[int, int], ...],
            buckets: int, glyphs: str, lows: tuple[int, ...], highs: tuple[int, ...]):
    new_lows, new_highs = list(lows), list(highs)
    narrowed = {}
    for i in sorted(set(slots)):
        lo, hi = C.assay_interval(values[i], *ranges[i], buckets)
        lo, hi = max(lows[i], lo), min(highs[i], hi)
        if (lo, hi) != (lows[i], highs[i]):
            new_lows[i], new_highs[i] = lo, hi
            narrowed[glyphs[i]] = [lo, hi]
    return tuple(new_lows), tuple(new_highs), narrowed


def apply_scan(know: Knowledge, terrain: np.ndarray, ore: np.ndarray, hazard: np.ndarray,
               x: int, y: int, scanner_tier: int, scan_index: int, noise_key: int,
               price: tuple[int, ...], burn: tuple[int, ...]) -> tuple[Knowledge, ScanResult]:
    """Sample one completed scan using the caller's current (zero-based) index."""
    radius = C.SCAN_R[scanner_tier]
    height, width = terrain.shape
    y0, x0 = max(0, y - radius), max(0, x - radius)
    yy, xx = np.ogrid[y0:min(height, y + radius + 1), x0:min(width, x + radius + 1)]
    dy, dx = np.nonzero((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2)
    disk = dy + y0, dx + x0
    hosts, ores = terrain[disk], ore[disk]
    terrain_k, ore_k = know.terrain_k.copy(), know.ore_k.copy()
    revealed = hosts.size - int(np.count_nonzero(terrain_k[disk]))
    terrain_k[disk], ore_k[disk] = hosts, ores

    solid = (hosts >= 2) & (hosts <= 8)
    ys, xs = disk[0][solid], disk[1][solid]
    prefix = noise_key ^ (scan_index << 40)
    coords = ((ys << 20) ^ xs).tolist()
    noise = np.fromiter((splitmix64(prefix ^ tile) % 1000 for tile in coords),
                        dtype=np.uint16, count=len(coords))
    positive = np.where(hazard[ys, xs] != 0, noise >= C.FN_PERMILLE[scanner_tier],
                        noise < C.FP_PERMILLE[scanner_tier])
    hz_pos, hz_tot = know.hz_pos.copy(), know.hz_tot.copy()
    if np.any(hz_tot[ys, xs] == 65535):
        raise ValueError("scan would exceed the uint16 reading limit")
    hz_pos[ys, xs] += positive
    hz_tot[ys, xs] += 1

    buckets = C.ASSAY_BUCKETS[scanner_tier]
    price_slots = (o - 1 for o in np.unique(ores).tolist() if o)
    burn_slots = (C.burn_slot(t) for t in np.unique(hosts[solid]).tolist())
    price_lo, price_hi, price_changes = _assays(
        price_slots, price, C.PRICE_RANGE, buckets, C.ORE_GLYPHS, know.price_lo, know.price_hi)
    burn_lo, burn_hi, burn_changes = _assays(
        burn_slots, burn, C.BURN_RANGE, buckets, C.TERRAIN_GLYPHS[2:8], know.burn_lo, know.burn_hi)
    updated = Knowledge(terrain_k, ore_k, hz_pos, hz_tot, price_lo, price_hi,
                        burn_lo, burn_hi, know.dmg_seen, know.heat_rate_seen)
    return updated, ScanResult(tiles_read=len(coords), positive=int(np.count_nonzero(positive)),
                               revealed=revealed, assay={"price": price_changes, "burn": burn_changes})


def sync_tiles(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
               tiles: Sequence[tuple[int, int]], clear_readings: bool) -> Knowledge:
    """Update known cells after a mutation, including readings invalidated by a dig or blast."""
    terrain_k, ore_k = know.terrain_k, know.ore_k
    hz_pos, hz_tot = know.hz_pos, know.hz_tot
    for x, y in tiles:
        cell = y, x
        if terrain_k[cell] and (terrain_k[cell] != terrain[cell] or ore_k[cell] != ore[cell]):
            if terrain_k is know.terrain_k:
                terrain_k, ore_k = terrain_k.copy(), ore_k.copy()
            terrain_k[cell], ore_k[cell] = terrain[cell], ore[cell]
        if clear_readings and hz_tot[cell]:
            if hz_tot is know.hz_tot:
                hz_pos, hz_tot = hz_pos.copy(), hz_tot.copy()
            hz_pos[cell] = hz_tot[cell] = 0
    if terrain_k is know.terrain_k and hz_tot is know.hz_tot:
        return know
    return replace(know, terrain_k=terrain_k, ore_k=ore_k, hz_pos=hz_pos, hz_tot=hz_tot)


def _with_value(values: tuple[int, ...], slot: int, value: int) -> tuple[int, ...]:
    return values[:slot] + (value,) + values[slot + 1:]


def learn_price(know: Knowledge, ore_id: int, value: int) -> Knowledge:
    if not 1 <= ore_id <= len(C.ORE_GLYPHS):
        raise ValueError("invalid ore id")
    slot = ore_id - 1
    if know.price_lo[slot] == know.price_hi[slot] == value:
        return know
    return replace(know, price_lo=_with_value(know.price_lo, slot, value),
                   price_hi=_with_value(know.price_hi, slot, value))


def learn_burn(know: Knowledge, terrain_code: int, value: int) -> Knowledge:
    slot = C.burn_slot(terrain_code)
    if know.burn_lo[slot] == know.burn_hi[slot] == value:
        return know
    return replace(know, burn_lo=_with_value(know.burn_lo, slot, value),
                   burn_hi=_with_value(know.burn_hi, slot, value))


def learn_damage(know: Knowledge, kind: Literal["gas", "cave"], raw_value: int) -> Knowledge:
    slot = ("gas", "cave").index(kind)
    if know.dmg_seen[slot] == raw_value:
        return know
    return replace(know, dmg_seen=_with_value(know.dmg_seen, slot, raw_value))


def learn_heat_rate(know: Knowledge, raw_value: int) -> Knowledge:
    if know.heat_rate_seen == raw_value:
        return know
    return replace(know, heat_rate_seen=raw_value)
