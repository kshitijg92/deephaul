"""P_B's own partial-state bounds for safe pruning (§6.4, E-016).

Haul: the checkpoint-relative market relaxation. Start from the label's actual
credits, its surface counters and held plus remaining ore; deduct only the
incremental hold price of each reachable final hold tier and the provably
unavoidable unpaid shield tiers below the label; maximise surface plus depot
revenue under the final hold's mass limit; clamp at zero.

Sprint: the safe arrival-time bound tick + (depot_row - y).
"""
from __future__ import annotations

import numpy as np

from deephaul.core import constants as C

from .model import HOLD, SHIELD


def unpaid_shield(prof, y: int, shield_tier: int) -> int:
    """E-016: price of the shield tiers still required to reach the depot from row y."""
    required = max([0] + [C.heat_level(r, prof) - 1 for r in range(y + 1, prof.depot_row + 1)])
    prices = prof.tier_price[SHIELD]
    if required >= len(prices):
        return 0          # the profile admits no such crossing by purchase: deduct nothing
    return sum(prices[k] for k in range(shield_tier + 1, required + 1))


def _revenue(prices, counts, sold, cap: int) -> int:
    """max over integer depot loads d of sum_o F(k+N-d) - F(k) + F(d), sum m*d <= cap."""
    base = 0
    dp = np.zeros(cap + 1, dtype=np.int64)
    for o, (p, n, k) in enumerate(zip(prices, counts, sold)):
        surface = [C.unit_price(p, k + j) for j in range(n)]
        base += sum(surface)
        m = C.ORE_MASS[o]
        top = min(n, cap // m)
        if top == 0:
            continue
        new = dp.copy()
        gain = 0
        for d in range(1, top + 1):
            # moving the last surface unit (the cheapest) to the depot's d-th fresh slot
            gain += C.unit_price(p, d - 1) - surface[n - d]
            shift = m * d
            np.maximum(new[shift:], dp[:cap + 1 - shift] + gain, out=new[shift:])
        dp = new
    return base + int(dp[cap])


def market_bound(state) -> int:
    prof = C.profile(state.config.profile)
    rig = state.rig
    remaining = np.bincount(state.ore.ravel(), minlength=7)[1:7]
    counts = [int(a) + b for a, b in zip(remaining, rig.cargo)]
    return market_bound_numbers(prof, rig.y, rig.credits, counts, state.sold_surface,
                                rig.tiers[HOLD], rig.tiers[SHIELD], state.world.rules.price)


def market_bound_numbers(prof, y, credits, counts, sold, hold_tier, shield_tier, prices) -> int:
    gate = unpaid_shield(prof, y, shield_tier)
    best = 0
    paid = 0
    for h in range(hold_tier, len(prof.tier_value[HOLD])):
        if h > hold_tier:
            paid += prof.tier_price[HOLD][h]
        best = max(best, credits - gate - paid + _revenue(prices, counts, sold, prof.tier_value[HOLD][h]))
    return max(0, best)


def sprint_bound(state) -> int:
    """No arrival from this label can come earlier than this tick."""
    return state.tick + C.profile(state.config.profile).depot_row - state.rig.y


class Bounds:
    """Per-invocation memo of the Haul bound (keyed by its exact numeric inputs)."""

    def __init__(self):
        self.memo: dict[tuple, int] = {}

    def haul(self, state) -> int:
        rig = state.rig
        remaining = tuple(int(v) for v in np.bincount(state.ore.ravel(), minlength=7)[1:7])
        key = (state.config.profile, rig.y, rig.credits, rig.cargo, remaining, state.sold_surface,
               rig.tiers[HOLD], rig.tiers[SHIELD], state.world.rules.price)
        found = self.memo.get(key)
        if found is None:
            prof = C.profile(state.config.profile)
            counts = [a + b for a, b in zip(remaining, rig.cargo)]
            found = self.memo[key] = market_bound_numbers(prof, rig.y, rig.credits, counts, state.sold_surface,
                                                          rig.tiers[HOLD], rig.tiers[SHIELD],
                                                          state.world.rules.price)
        return found
