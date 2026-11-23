"""Encode and decode the public KnowledgeView in both observation formats."""
import json
import re
from typing import get_args

import numpy as np

from deephaul.core import constants as C
from deephaul.core.types import Knowledge, KnowledgeView, Obs, ObsFormat, Outcome, Rig, Status


_BURNS = C.TERRAIN_GLYPHS[2:8]
_TERRAIN_BYTES = C.TERRAIN_GLYPHS.encode("ascii")
_LEGEND = (
    "LEGEND terrain ~unknown .open :snowpack =ice #rock %slab ^vent &core ;rubble Xkeel $base _depot @rig",
    "       ore h c t a q n | hazard reading - none, 0 clean so far, ? minority positive, ! majority positive",
)


def _status(kv: KnowledgeView) -> Status:
    rig, know = kv.rig, kv.know
    prof = C.profile(kv.profile)
    tank, hull, hold = (prof.tier_value[i][rig.tiers[i]] for i in range(3))
    status = Status(
        tick=kv.tick, tick_budget=kv.tick_budget, calls_used=kv.calls, call_cap=kv.call_cap,
        pos=[rig.x, rig.y], depth=rig.y, at_base=rig.y == 0 and prof.base_x[0] <= rig.x <= prof.base_x[1],
        outcome=kv.outcome, fuel=rig.fuel, fuel_cap=tank, hull=rig.hull, hull_cap=hull,
        armour_pct=C.ARMOUR_PCT[rig.tiers[1]], cargo=dict(zip(C.ORE_GLYPHS, rig.cargo)),
        cargo_mass=C.cargo_mass(rig.cargo), cargo_cap=hold, credits=rig.credits,
        tiers=dict(zip(C.LINES, rig.tiers)), items=dict(zip(C.ITEMS, rig.items)),
        bits={"owned": [b for i, b in enumerate(C.BITS) if rig.bits_owned & (1 << i)],
              "active": C.BITS[rig.bit_active]},
        prices={g: [lo, hi] for g, lo, hi in zip(C.ORE_GLYPHS, know.price_lo, know.price_hi)},
        burn={g: [lo, hi] for g, lo, hi in zip(_BURNS, know.burn_lo, know.burn_hi)},
        sold_surface=dict(zip(C.ORE_GLYPHS, kv.sold_surface)),
        surface_market_pct={g: C.unit_price(100, sold) for g, sold in zip(C.ORE_GLYPHS, kv.sold_surface)},
        damage_seen={g: None if v == -1 else v for g, v in zip(("gas", "cave"), know.dmg_seen)},
        heat_rate_seen=None if know.heat_rate_seen == -1 else know.heat_rate_seen,
    )
    if kv.recalls_used is not None:      # dh-0.3: the one recall use per game is visible once spent
        status["recalls_used"] = kv.recalls_used
    return status


def _reading(pos: int, total: int) -> str:
    if not total:
        return "-"
    if not pos:
        return "0"
    return "?" if 2 * pos < total else "!"


def _viewport(kv: KnowledgeView, fmt: ObsFormat, radius: int, rows: list[str]):
    rig, know = kv.rig, kv.know
    xs = range(max(0, rig.x - radius), min(kv.width, rig.x + radius + 1))
    ys = range(max(0, rig.y - radius), min(kv.height, rig.y + radius + 1))
    tiles = []
    lines = []
    if fmt == "ascii_json":
        lines = [f"VIEW center=({rig.x},{rig.y}) r={radius} tick={kv.tick}/{kv.tick_budget} "
                 f"calls={kv.calls}/{kv.call_cap}",
                 ("     " + "".join(f" {x:02d} " for x in xs)).rstrip()]
    for y in ys:
        cells = []
        for x in xs:
            terrain = rows[y][x]
            ore_id = int(know.ore_k[y, x])
            ore = C.ORE_GLYPHS[ore_id - 1] if ore_id and terrain != "~" else None
            pos, total = int(know.hz_pos[y, x]), int(know.hz_tot[y, x])
            if fmt == "json":
                tiles.append([x, y, terrain, ore, pos, total])
            else:
                glyph = "@" if (x, y) == (rig.x, rig.y) else terrain
                cells.append(glyph + (ore or "-") + _reading(pos, total))
        if fmt == "ascii_json":
            lines.append(f"{y:03d}  " + " ".join(cells))
    return tiles if fmt == "json" else "\n".join([*lines, *_LEGEND])


def render(kv: KnowledgeView, fmt: ObsFormat, view_radius: int = 5) -> Obs:
    if fmt not in ("ascii_json", "json") or type(view_radius) is not int or view_radius < 0:
        raise ValueError("invalid viewport format or radius")
    know = kv.know
    terrain_bytes = np.frombuffer(_TERRAIN_BYTES, dtype=np.uint8)[know.terrain_k]
    rows = [row.tobytes().decode("ascii") for row in terrain_bytes]
    ys, xs = np.nonzero((know.terrain_k != 0) & (know.ore_k != 0))
    ores = [[x, y, C.ORE_GLYPHS[i - 1]] for x, y, i in
            zip(xs.tolist(), ys.tolist(), know.ore_k[ys, xs].tolist())]
    ys, xs = np.nonzero(know.hz_pos)
    hz = np.column_stack((xs, ys, know.hz_pos[ys, xs], know.hz_tot[ys, xs])).tolist()
    scan_tot = {str(y): know.hz_tot[y].tolist() for y in np.flatnonzero(know.hz_tot.any(axis=1))}
    obs = dict(schema="deephaul.obs/0.2", profile=kv.profile, mode=kv.mode, variant=kv.variant,
               status=_status(kv), last_receipt=None, known_terrain=rows, scan_tot=scan_tot, ores=ores, hz=hz)
    obs["view_tiles" if fmt == "json" else "view"] = _viewport(kv, fmt, view_radius, rows)
    return obs


def _integer(value: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError("expected a nonnegative integer in range")
    return value


def _coordinates(entries, width, height):
    """Validate bounds, row-major order and uniqueness before indexing any arrays."""
    if not isinstance(entries, list):
        raise ValueError("expected an array of observation coordinates")
    previous = -1
    for x, y, *values in entries:
        index = _integer(y, height - 1) * width + _integer(x, width - 1)
        if index <= previous:
            raise ValueError("repeated or unordered observation coordinates")
        previous = index
        yield x, y, values


def _decode_maps(obs, width, height, calls):
    rows = obs["known_terrain"]
    if not isinstance(rows, list) or len(rows) != height or any(type(s) is not str or len(s) != width for s in rows):
        raise ValueError("known terrain dimensions disagree with profile")
    shape = height, width
    terrain = np.fromiter(map(C.TERRAIN_GLYPHS.index, "".join(rows)), np.uint8).reshape(shape)
    ore = np.zeros(shape, dtype=np.uint8)
    pos = np.zeros(shape, dtype=np.uint16)
    total = np.zeros_like(pos)
    for x, y, values in _coordinates(obs["ores"], width, height):
        glyph, = values
        if len(glyph) != 1:
            raise ValueError("expected one ore glyph")
        ore[y, x] = C.ORE_GLYPHS.index(glyph) + 1
    max_count = min(calls, 65535)
    for key, counts in obs["scan_tot"].items():
        y = int(key)
        if str(y) != key or not 0 <= y < height or len(counts) != width:
            raise ValueError("invalid scan_tot row")
        if not any(counts) or any(type(n) is not int or not 0 <= n <= max_count for n in counts):
            raise ValueError("invalid scan_tot counts")
        total[y] = counts
    for x, y, values in _coordinates(obs["hz"], width, height):
        p, n = values
        if _integer(p) == 0 or p > _integer(n) or n != int(total[y, x]):
            raise ValueError("positive readings disagree with scan totals")
        pos[y, x] = p
    if np.any((terrain == 0) & ((ore != 0) | (total != 0))):
        raise ValueError("unknown terrain contains ore or readings")
    if obs["variant"] == "full" and np.any(terrain == 0):
        raise ValueError("full observation contains unknown terrain")
    return terrain, ore, pos, total


def _intervals(mapping, glyphs, ranges):
    bounds = []
    for glyph, (low, high) in zip(glyphs, ranges):
        lo, hi = mapping[glyph]
        if not low <= _integer(lo) <= _integer(hi) <= high:
            raise ValueError("invalid learned interval")
        bounds.append((lo, hi))
    return tuple(zip(*bounds))


def _decode(obs: Obs) -> KnowledgeView:
    fmt = "ascii_json" if "view" in obs else "json"
    view_key = "view" if fmt == "ascii_json" else "view_tiles"
    if set(obs) != {"schema", "profile", "variant", "mode", "status", "last_receipt",
                    "known_terrain", "ores", "hz", "scan_tot", view_key}:
        raise ValueError("invalid observation fields")
    if (obs["schema"] != "deephaul.obs/0.2" or obs["mode"] not in ("haul", "sprint")
            or obs["variant"] not in ("fog", "full")):
        raise ValueError("invalid observation header")
    prof = C.profile(obs["profile"])
    status = obs["status"]
    calls = _integer(status["calls_used"])
    maps = _decode_maps(obs, prof.width, prof.height, calls)
    prices = _intervals(status["prices"], C.ORE_GLYPHS, C.PRICE_RANGE)
    burns = _intervals(status["burn"], _BURNS, C.BURN_RANGE)
    damage = tuple(-1 if v is None else _integer(v)
                   for v in (status["damage_seen"]["gas"], status["damage_seen"]["cave"]))
    heat = status["heat_rate_seen"]
    know = Knowledge(*maps, *prices, *burns, damage, -1 if heat is None else _integer(heat))

    x, y = status["pos"]
    tiers = tuple(_integer(status["tiers"][line], len(values) - 1)
                  for line, values in zip(C.LINES, prof.tier_value))
    bits = status["bits"]
    owned = sum(1 << C.BITS.index(b) for b in bits["owned"])
    if "stock" not in bits["owned"] or bits["active"] not in bits["owned"]:
        raise ValueError("invalid bit ownership")
    rig = Rig(_integer(x, prof.width - 1), _integer(y, prof.height - 1),
              _integer(status["fuel"]), _integer(status["hull"]), _integer(status["credits"]),
              tuple(_integer(status["cargo"][g]) for g in C.ORE_GLYPHS), tiers, owned,
              C.BITS.index(bits["active"]), tuple(_integer(status["items"][i]) for i in C.ITEMS))
    if status["outcome"] not in get_args(Outcome):
        raise ValueError("invalid outcome")
    recalls = status.get("recalls_used")
    kv = KnowledgeView(prof.name, prof.width, prof.height, obs["variant"], obs["mode"], know, rig,
                       _integer(status["tick"]), _integer(status["tick_budget"]), calls,
                       _integer(status["call_cap"], 65535),
                       tuple(_integer(status["sold_surface"][g]) for g in C.ORE_GLYPHS), status["outcome"],
                       None if recalls is None else _integer(recalls))
    # JSON equality keeps booleans distinct from integers in redundant fields.
    if json.dumps(_status(kv), sort_keys=True) != json.dumps(status, sort_keys=True):
        raise ValueError("inconsistent observation status")

    if fmt == "ascii_json":
        match = re.match(r"VIEW center=\([0-9]+,[0-9]+\) r=([0-9]+) ", obs["view"])
        if not match:
            raise ValueError("invalid ASCII viewport header")
        radius = int(match[1])
    else:
        # A fully clipped viewport can represent several radii. Its furthest
        # visible cell gives the smallest one that reproduces the rectangle.
        radius = max(max(abs(vx - x), abs(vy - y)) for vx, vy, *_ in obs["view_tiles"])
    expected = _viewport(kv, fmt, radius, obs["known_terrain"])
    if json.dumps(expected) != json.dumps(obs[view_key]):
        raise ValueError("viewport disagrees with observation")
    return kv


def decode_obs(obs: Obs) -> KnowledgeView:
    """Recover the public view and check the redundant wire fields, ignoring last_receipt."""
    try:
        return _decode(obs)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid observation") from exc
