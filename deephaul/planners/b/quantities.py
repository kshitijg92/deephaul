"""Exhaustive SKU and quantity choices at a checkpoint (§6.4 obligation 6, E-011 representatives).

A buy chooses one SKU. Every affordable legal consumable quantity and every
distinct clipped service quantity is one action. Sell and jettison choices are
every nonempty feasible ore-count submap. Representatives follow E-011: a full
sale omits `items`, a full service fill omits `qty`, a unit consumable omits
`qty`. The search ranks these choices; nothing here is a priority list.
"""
from __future__ import annotations

from itertools import product

from deephaul.core import constants as C

from .model import BIT, HULL, ITEM, LINE, TANK, Sim


def line_buys(sim: Sim) -> list[dict]:
    out = []
    for name, i in LINE.items():
        top = len(sim.prof.tier_value[i]) - 1
        if 0 < top and sim.tiers[i] < top and sim.prof.tier_price[i][sim.tiers[i] + 1] <= sim.credits:
            out.append({"type": "buy", "item": name})
    return out


def bit_buys(sim: Sim) -> list[dict]:
    return [{"type": "buy", "item": name} for name, b in BIT.items()
            if b and sim.prof.bit_price[b] >= 0 and not sim.owned >> b & 1 and sim.prof.bit_price[b] <= sim.credits]


def consumable_buys(sim: Sim) -> list[dict]:
    out = []
    for name, i in ITEM.items():
        room, price = sim.prof.item_max[i] - sim.items[i], sim.prof.item_price[i]
        for n in range(1, room + 1):
            if n * price > sim.credits:
                break
            out.append({"type": "buy", "item": name} | ({"qty": n} if n > 1 else {}))
    return out


def service_buys(sim: Sim, kind: str) -> list[dict]:
    """Every distinct clipped quantity of refuel or repair the rig can pay for in full."""
    line = TANK if kind == "refuel" else HULL
    room = sim.value(line) - (sim.fuel if kind == "refuel" else sim.hull)
    out = []
    for q in range(1, room + 1):
        cost = (q + C.REFUEL_FU_PER_CREDIT - 1) // C.REFUEL_FU_PER_CREDIT if kind == "refuel" \
            else C.REPAIR_CREDITS_PER_HP * q
        if cost > sim.credits:
            break
        out.append({"type": "buy", "item": kind} | ({} if q == room else {"qty": q}))
    return out


def switches(sim: Sim) -> list[dict]:
    return [{"type": "switch_bit", "bit": name} for name, b in BIT.items() if sim.owned >> b & 1 and b != sim.bit]


def submaps(cargo) -> list[dict[str, int]]:
    """Every nonempty sub-multiset of the hold, ore-id order, as glyph -> count."""
    out = []
    for counts in product(*(range(n + 1) for n in cargo)):
        if any(counts):
            out.append({g: n for g, n in zip(C.ORE_GLYPHS, counts) if n})
    return out


def sells(sim: Sim) -> list[dict]:
    if not any(sim.cargo):
        return []
    whole = {g: n for g, n in zip(C.ORE_GLYPHS, sim.cargo) if n}
    return [{"type": "sell"} if items == whole else {"type": "sell", "items": items} for items in submaps(sim.cargo)]


def jettisons(sim: Sim) -> list[dict]:
    return [{"type": "jettison", "items": items} for items in submaps(sim.cargo)]


def base_choices(sim: Sim) -> list[dict]:
    """All legal single base transactions, in a fixed order (sell, lines, bits, items, services, switches)."""
    if not sim.at_base():
        return []
    return (sells(sim) + line_buys(sim) + bit_buys(sim) + consumable_buys(sim)
            + service_buys(sim, "refuel") + service_buys(sim, "repair") + switches(sim))
