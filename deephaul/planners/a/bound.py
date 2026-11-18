"""Independent partial-state market relaxation for pruning Haul labels."""
import numpy as np

from deephaul.core.constants import ORE_MASS, heat_level, profile, unit_price
from deephaul.core.types import BoundStart


def bound_start(state) -> BoundStart:
    rig = state.rig
    return dict(y=rig.y, credits=rig.credits, cargo=list(rig.cargo),
                sold_surface=list(state.sold_surface), hold_tier=rig.tiers[2], shield_tier=rig.tiers[3])


def remaining_gate_cost(prof, y, shield_tier):
    required = max((heat_level(row, prof) - 1 for row in range(y + 1, prof.depot_row + 1)), default=0)
    prices = prof.tier_price[3]
    return sum(prices[shield_tier+1:required+1]) if required < len(prices) else 0


def market_bound(state):
    prof = profile(state.config.profile)
    start = bound_start(state)
    held, offsets = start["cargo"], start["sold_surface"]
    counts = np.bincount(state.ore.ravel(), minlength=7)[1:].tolist()
    capacities, costs = prof.tier_value[2], prof.tier_price[2]
    capacity = capacities[-1]
    # dp[c] is maximum relaxed revenue at *at most* c kg of depot cargo.
    dp = [0] * (capacity + 1)
    for i, (mass, price) in enumerate(zip(ORE_MASS, state.world.rules.price)):
        n = held[i] + counts[i]
        if not n:
            continue
        revenue = sum(unit_price(price, offsets[i]+k) for k in range(n))
        updated = [v + revenue for v in dp]
        for d in range(1, min(n, capacity // mass) + 1):
            revenue += unit_price(price, d-1) - unit_price(price, offsets[i]+n-d)
            for c in range(d*mass, capacity+1):
                updated[c] = max(updated[c], dp[c-d*mass] + revenue)
        dp = updated
    base = start["credits"] - remaining_gate_cost(prof, start["y"], start["shield_tier"])
    h = start["hold_tier"]
    return max(0, max(base + dp[capacities[k]] - sum(costs[h+1:k+1]) for k in range(h, len(costs))))
