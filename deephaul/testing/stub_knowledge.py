"""Small array-only knowledge provider for injected kernel tests."""
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import numpy as np

from deephaul.core import constants as C
from deephaul.core.types import Config, Knowledge, Rig, ScanResult


def initial_knowledge(terrain: np.ndarray, ore: np.ndarray, rig: Rig, config: Config) -> Knowledge:
    seen = (terrain.copy(), ore.copy()) if config.variant == "full" else (np.zeros_like(terrain), np.zeros_like(ore))
    hz = np.zeros(terrain.shape, dtype=np.uint16)
    know = Knowledge(*seen, hz, hz.copy(), *zip(*C.PRICE_RANGE), *zip(*C.BURN_RANGE), (-1, -1), -1)
    return reveal_passive(know, terrain, ore, rig.x, rig.y, C.PASSIVE_R[rig.tiers[4]])[0]


def reveal_passive(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
                   x: int, y: int, radius: int) -> tuple[Knowledge, int]:
    area = np.s_[max(0,y-radius):y+radius+1, max(0,x-radius):x+radius+1]
    t, o = know.terrain_k.copy(), know.ore_k.copy()
    count = np.count_nonzero(t[area] == 0)
    t[area], o[area] = terrain[area], ore[area]
    return replace(know, terrain_k=t, ore_k=o), int(count)


def apply_scan(know: Knowledge, terrain: np.ndarray, ore: np.ndarray, hazard: np.ndarray, x: int, y: int,
               scanner_tier: int, scan_index: int, noise_key: int,
               price: tuple[int, ...], burn: tuple[int, ...]) -> tuple[Knowledge, ScanResult]:
    # Perfect fixture sensor. Noise KATs belong to the real sensor handoff.
    yy, xx = np.ogrid[:terrain.shape[0], :terrain.shape[1]]
    disk = (yy-y)**2 + (xx-x)**2 <= C.SCAN_R[scanner_tier]**2
    solid = disk & (terrain >= 2) & (terrain <= 8)
    positive = solid & (hazard != 0)
    t, o, pos, tot = (a.copy() for a in (know.terrain_k, know.ore_k, know.hz_pos, know.hz_tot))
    t[disk], o[disk] = terrain[disk], ore[disk]
    pos[positive] += 1
    tot[solid] += 1
    result = ScanResult(tiles_read=int(solid.sum()), positive=int(positive.sum()),
                        revealed=int((disk & (know.terrain_k == 0)).sum()), assay={"price": {}, "burn": {}})
    updated = replace(know, terrain_k=t, ore_k=o, hz_pos=pos, hz_tot=tot)
    buckets = C.ASSAY_BUCKETS[scanner_tier]
    # Intersect each observed type with the published tier bucket.
    for field, codes, values, ranges, glyphs in (
        ("price", {int(code)-1 for code in ore[disk] if code}, price, C.PRICE_RANGE, C.ORE_GLYPHS),
        ("burn", {C.burn_slot(int(code)) for code in terrain[solid]}, burn, C.BURN_RANGE, C.TERRAIN_GLYPHS[2:8]),
    ):
        lows = list(getattr(know, field+"_lo"))
        highs = list(getattr(know, field+"_hi"))
        for i in sorted(codes):
            lo, hi = C.assay_interval(values[i], *ranges[i], buckets)
            bounds = [max(lows[i], lo), min(highs[i], hi)]
            if bounds != [lows[i], highs[i]]:
                lows[i], highs[i] = bounds
                result["assay"][field][glyphs[i]] = bounds
        updated = replace(updated, **{field+"_lo": tuple(lows), field+"_hi": tuple(highs)})
    return updated, result


def sync_tiles(know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
               tiles: Sequence[tuple[int, int]], clear_readings: bool) -> Knowledge:
    t, o, pos, tot = (a.copy() for a in (know.terrain_k, know.ore_k, know.hz_pos, know.hz_tot))
    for x, y in tiles:
        if t[y, x]:
            t[y, x], o[y, x] = terrain[y, x], ore[y, x]
        if clear_readings:
            pos[y, x] = tot[y, x] = 0
    return replace(know, terrain_k=t, ore_k=o, hz_pos=pos, hz_tot=tot)


def _at(values, index, value):
    return values[:index] + (value,) + values[index+1:]


def learn_price(know: Knowledge, ore_id: int, value: int) -> Knowledge:
    return replace(know, price_lo=_at(know.price_lo, ore_id-1, value), price_hi=_at(know.price_hi, ore_id-1, value))


def learn_burn(know: Knowledge, terrain_code: int, value: int) -> Knowledge:
    slot = C.burn_slot(terrain_code)
    return replace(know, burn_lo=_at(know.burn_lo, slot, value), burn_hi=_at(know.burn_hi, slot, value))


def learn_damage(know: Knowledge, kind: Literal["gas", "cave"], raw_value: int) -> Knowledge:
    return replace(know, dmg_seen=_at(know.dmg_seen, ("gas", "cave").index(kind), raw_value))


def learn_heat_rate(know: Knowledge, raw_value: int) -> Knowledge:
    return replace(know, heat_rate_seen=raw_value)
