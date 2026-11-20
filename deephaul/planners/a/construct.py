"""Financing, hauling and loaded-departure route columns for the trip-boundary DP."""
from heapq import heappop, heappush

import numpy as np

from deephaul.core.constants import (
    BITS, ITEMS, ORE_GLYPHS, ORE_MASS, armour, burn_slot, cargo_mass, dig_fuel,
    dig_ticks, lift_fuel, lift_ticks, mandatory_shield_tier, unit_price,
)
from . import trip_kernel as k


def route(w, goal, preference):
    """Cost a geometric leg on the current excavation. _navigate verifies each step."""
    r, p = w.rig, w.prof
    if k._distance(w, r.x, r.y, goal) == 0:
        return ""
    w.work.check()
    width = p.width
    # A padded impassable border permits constant-offset neighbours.
    stride = width + 2
    infinity = 10**9
    terrain_cost = [infinity] + [3] * 11
    for t in range(2, 9):
        terrain_cost[t] = (dig_ticks(t, r.bit_active) * (1 + preference % 2)
                           + dig_fuel(w.scn.burn[burn_slot(t)], t, r.bit_active))
    terrain_cost[9] = 35 if r.items[2] else infinity
    costs = np.asarray(terrain_cost)[w.terrain]
    costs += np.take([0, w.scn.gas_dmg, w.scn.cave_dmg + 8], w.hazard) * 2
    mass = cargo_mass(r.cargo)
    room = w.cap(2) - mass
    # Going around an ore may save an otherwise necessary jettison.
    costs += np.take([0] + [48 if m > room else 8 for m in ORE_MASS], w.ore)
    for lo, hi, level in p.heat_bands:
        diff = level - r.tiers[3]
        if diff == 1:
            costs[lo:hi+1] += w.scn.heat_rate
            costs[lo:hi+1][w.ore[lo:hi+1] > 0] = infinity
        elif diff > 1:
            if goal == "depot" and hi > r.y:
                return None
            costs[lo:hi+1] = infinity
    if goal != "depot":
        costs[p.depot_row] = infinity
    costs = np.pad(costs, 1, constant_values=infinity).ravel().tolist()
    start = (r.y + 1) * stride + r.x + 1
    if goal == "depot":
        targets = range((p.depot_row + 1) * stride + 1, (p.depot_row + 1) * stride + 1 + width)
    elif goal == "base":
        targets = range(stride + 1 + p.base_x[0], stride + 2 + p.base_x[1])
    else:
        targets = ((goal[1] + 1) * stride + goal[0] + 1,)
    parents = [0] * len(costs)
    best = [infinity] * len(costs)
    best[start] = 0
    heap = [(0, start)]
    lift = lift_ticks(mass) + lift_fuel(mass)
    while heap:
        cost, cell = heappop(heap)
        if cost != best[cell]:
            continue
        if cell in targets:
            directions = {stride: "D", -1: "L", 1: "R", -stride: "U"}
            path = []
            while cell != start:
                delta = parents[cell]
                path.append(directions[delta])
                cell -= delta
            return "".join(reversed(path))
        for d in (stride, -1, 1, -stride):
            n = cell + d
            total = cost + costs[n] + (lift if d == -stride else 0)
            if total < best[n]:
                best[n], parents[n] = total, d
                heappush(heap, (total, n))
    return None


def go(w, goal, alt):
    return k._navigate(w, goal, alt, route=route)


def buy(w, item, qty=None):
    action = {"type": "buy", "item": item}
    if qty is not None:
        action["qty"] = qty
    return w.transaction(action)


def service(w):
    for line, field, sku in ((0, "fuel", "refuel"), (1, "hull", "repair")):
        missing = w.cap(line) - getattr(w.rig, field)
        if missing:
            affordable = w.rig.credits * 5 if line == 0 else w.rig.credits // 2
            if affordable and not buy(w, sku, min(affordable, missing)):
                return False
    return w.outcome == "running"


def order(w, alt, *, final=False):
    """Rank individual entries by marginal value, adjacent chunks and travel."""
    ys, xs = np.nonzero(w.ore)
    if not len(xs):
        return []
    r = w.rig
    stage = np.array([unit_price(p, 0 if final else n) for p, n in zip(w.scn.price, w.sold)])
    masses = np.take(ORE_MASS, w.ore[ys, xs] - 1)
    room = w.cap(2) - cargo_mass(r.cargo)
    if final:
        cutoff = w.prof.depot_row
    else:
        cutoff = min((lo - 1 for lo, hi, level in w.prof.heat_bands
                      if level > r.tiers[3] + 1 and hi >= r.y), default=w.prof.depot_row)
    value = stage[w.ore[ys, xs] - 1]
    # Surface access is inexpensive on already excavated columns.
    travel = abs(xs-r.x) + abs(ys-r.y)
    dig = ((w.terrain >= 2) & (w.terrain <= 9)).cumsum(axis=0)
    if r.y == 0:
        travel += dig[ys, xs] // 2
    gains = value * np.minimum(5, room // masses)
    ranks = (1024 * gains // (12 + travel * (1 + (alt % 3 == 0))))
    ranked = np.lexsort((xs, ys, -ranks))
    sealed = k.heat_rows(w.prof) > r.tiers[3]  # ore in a heat row above the shield tier is refused
    return [(int(xs[i]), int(ys[i])) for i in ranked
            if ys[i] <= cutoff and masses[i] <= room and not sealed[ys[i]]]


def load(w, first, alt):
    """Visit a promising chunk, then extend the partial load near that endpoint."""
    if not go(w, first, alt):
        return False
    while True:
        r = w.rig
        room = w.cap(2) - cargo_mass(r.cargo)
        ys, xs = np.nonzero(w.ore)
        if not len(xs) or room < min(ORE_MASS):
            break
        ids = w.ore[ys, xs] - 1
        dist = abs(xs-r.x) + abs(ys-r.y)
        values = np.take([unit_price(p, n) for p, n in zip(w.scn.price, w.sold)], ids)
        sealed = k.heat_rows(w.prof) > r.tiers[3]
        eligible = (dist > 0) & (dist <= 4 + alt % 3) & (np.take(ORE_MASS, ids) <= room) & ~sealed[ys]
        if not eligible.any():
            break
        best = np.argmax(np.where(eligible, values * 128 // (1 + dist), -1))
        candidate = w.fork()
        if not go(candidate, (int(xs[best]), int(ys[best])), alt):
            break
        w = candidate
    return w


def entries(w, alt, limit, *, final=False):
    picked = []
    for cell in order(w, alt, final=final):
        if any(abs(cell[0]-x) + abs(cell[1]-y) <= 3 for x, y in picked):
            continue
        picked.append(cell)
        if len(picked) >= limit:
            break
    return picked


def income(w, alt):
    best = None
    for first in entries(w, alt, 5):
        branch = load(w.fork(), first, alt)
        if not branch:
            continue
        on_foot = branch.fork()
        returns = []
        if go(on_foot, "base", alt):
            returns.append(on_foot)
        if branch.rig.items[3] and branch.transaction({"type": "use", "item": "recall"}):
            returns.append(branch)
        for back in returns:
            items_cost = sum((a-b)*p for a,b,p in zip(w.rig.items, back.rig.items, w.prof.item_price))
            gain = (k._sale(w.scn.price, back.rig.cargo, back.sold)
                    - (w.rig.fuel-back.rig.fuel)//5 - (w.rig.hull-back.rig.hull)*2 - items_cost)
            key = (gain * 1024 // (back.tick - w.tick + 2), gain, -back.tick)
            if gain > 0 and (best is None or key > best[0]):
                best = key, back
    return best and best[1]


def finish(w, alt, loaded):
    """Try a complete descent first, then price a detour for a fresh depot load."""
    direct = w.fork()
    if go(direct, "depot", alt):
        yield direct
    if loaded:
        for first in entries(w, alt, 2, final=True):
            via = load(w.fork(), first, alt)
            if via and go(via, "depot", alt):
                yield via


def _sales(w, budget):
    yield None
    cargo = w.rig.cargo
    if not any(cargo):
        return
    if w.rig.credits < budget:
        cash = w.rig.credits
        counts = [0] * len(cargo)
        while cash < budget:
            choices = []
            for i, (amount, held) in enumerate(zip(counts, cargo)):
                if amount < held:
                    price = w.scn.price[i]
                    surface = unit_price(price, w.sold[i] + amount)
                    depot = unit_price(price, held - amount - 1)
                    choices.append((depot - surface, -surface, i))
            if not choices:
                break
            _, neg_price, i = min(choices)
            cash -= neg_price
            counts[i] += 1
        if cash >= budget and tuple(counts) != cargo:
            yield {"type": "sell", "items": {g:n for g,n in zip(ORE_GLYPHS, counts) if n}}
    yield {"type": "sell"}


def departures(w, alt):
    # Choose retained chunks by the loss of fresh depot marginal revenue.
    needed = mandatory_shield_tier(w.prof)
    cost = sum(w.prof.tier_price[3][w.rig.tiers[3]+1:needed+1])
    cost += (w.cap(0)-w.rig.fuel+4)//5 + 2*(w.cap(1)-w.rig.hull)
    for sell in _sales(w, cost):
        ready = w.fork()
        if sell and not ready.transaction(sell):
            continue
        while ready.rig.tiers[3] < needed and buy(ready, "shield"):
            pass
        if ready.rig.tiers[3] < needed:
            continue
        if not service(ready):
            continue
        for extra_shield in range(2):
            armed = ready.fork()
            if extra_shield and not buy(armed, "shield"):
                continue
            # Add field supplies only after attempting the cheaper loadout.
            if (not extra_shield and needed and armed.rig.tiers[3] == needed
                    and armed.prof.item_max[1] and armed.rig.hull <=
                    max((hi-lo+1 for lo, hi, level in armed.prof.heat_bands if level > needed), default=0)
                    * 6 * armour(armed.scn.heat_rate, armed.rig.tiers[1])):
                n = min(2, armed.prof.item_max[1]-armed.rig.items[1], armed.rig.credits // max(1, armed.prof.item_price[1]))
                if n:
                    buy(armed, "repair_kit", n)
            for cells in range(armed.rig.items[0], armed.prof.item_max[0]+1):
                stocked = armed.fork()
                more = cells-stocked.rig.items[0]
                if more and not buy(stocked, "fuel_cell", more):
                    break
                arrived = list(finish(stocked, alt, bool(alt & 2)))
                if arrived:
                    yield from arrived
                    break


def constructor(scn, rs, variant, work):
    """Yield complete episodes, improving the departure after each financing trip."""
    w = k._Walk(scn, rs, work)
    if not w.at_base():
        yield from finish(w, variant, False)
        if not go(w, "base", variant):
            return
    if not mandatory_shield_tier(w.prof):
        yield from finish(w, variant, False)
    hot = any(level and w.ore[lo:hi+1].any() for lo, hi, level in w.prof.heat_bands)
    for trip in range(rs.call_cap - rs.calls):
        w.work.check()
        if w.outcome != "running":
            return
        for end in departures(w, variant):
            yield end
        if any(w.rig.cargo) and not w.transaction({"type": "sell"}):
            return
        # These policies seed independent constructors. Unrestricted purchases
        # (including partial services) remain separate DP expansions.
        if trip == 0 and w.prof.bit_price[3] >= 0 and variant % 4 != 3:
            buy(w, BITS[3])
        target_tank = 1 + int(variant % 4 == 1)
        if w.rig.tiers[0] < min(target_tank, len(w.prof.tier_price[0])-1):
            buy(w, "tank")
        if variant & 4 and w.rig.credits > 2 * sum(w.prof.tier_price[3][:3]) and w.rig.tiers[2] < 2:
            buy(w, "hold")
        if hot:
            # Ore inside a heat band (vent province): the gate shields are a working tool, not
            # only the price of the last descent. Buy them, and one tier above the gate where
            # sold, as soon as cash allows; variants with bit 4 try the hold before the shields.
            if variant & 4 and w.rig.tiers[2] < min(2, len(w.prof.tier_price[2])-1):
                buy(w, "hold")
            top = min(mandatory_shield_tier(w.prof) + 1, len(w.prof.tier_price[3])-1)
            while w.rig.tiers[3] < top and buy(w, "shield"):
                pass
        if not service(w):
            return
        if variant & 8 and not w.rig.items[3] and w.rig.credits > 2 * w.prof.item_price[3]:
            buy(w, ITEMS[3])
        back = income(w, variant)
        if back is None:
            return
        w = back
