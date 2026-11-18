"""Exact integer relaxation of the surface market, depot market and final hold.

Every arriving trajectory ends at some hold tier h. Its depot load fits h, and
all other opening ore (including cargo) can be sold at the surface in the
relaxation. Nonnegative unit prices make those extra sales harmless. Every
arrival pays the unpaid hold increments and crosses each remaining heat row.
Dropping all other costs and constraints can only increase its final credits.
The outer zero covers every failed run.
"""
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from numbers import Integral

import numpy as np

from deephaul.core import constants as C
from deephaul.core.hashing import canon, state_hash
from deephaul.core.state import GameState
from deephaul.core.types import BoundStart, LINES, RulesProfile

_HOLD = LINES.index("hold")
_SHIELD = LINES.index("shield")
_ZERO = (0,) * len(C.ORE_MASS)


def _natural(value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("bound inputs must be nonnegative integers")
    return int(value)


def _ore_vector(values) -> tuple[int, ...]:
    if len(values) != len(C.ORE_MASS):
        raise ValueError("expected six values in ore-id order")
    return tuple(map(_natural, values))


def _resources(profile, ore_counts, prices, start):
    counts, prices = _ore_vector(ore_counts), _ore_vector(prices)
    if start is None:
        y, credits = profile.spawn[1], profile.start_credits
        cargo = sold = _ZERO
        hold = shield = 0
    else:
        if start.keys() != BoundStart.__required_keys__:
            raise ValueError("expected the complete BoundStart")
        y, credits = _natural(start["y"]), _natural(start["credits"])
        cargo, sold = _ore_vector(start["cargo"]), _ore_vector(start["sold_surface"])
        hold, shield = _natural(start["hold_tier"]), _natural(start["shield_tier"])
    if y > profile.depot_row or hold >= len(profile.tier_value[_HOLD]) or shield >= len(profile.tier_value[_SHIELD]):
        raise ValueError("opening row or tier outside the active profile")

    required = max((C.heat_level(row, profile) - 1 for row in range(y + 1, profile.depot_row + 1)), default=0)
    shield_prices = profile.tier_price[_SHIELD]
    gate = sum(shield_prices[shield + 1:required + 1]) if 0 <= required < len(shield_prices) else 0
    return tuple(n + c for n, c in zip(counts, cargo)), prices, sold, credits - gate, hold


def _surface_revenue(price, sold, count):
    # At the floor, an arbitrarily large prior counter or inventory costs O(1).
    first_floor = (100 - C.MARKET_FLOOR + C.MARKET_STEP - 1) // C.MARKET_STEP
    sliding = min(count, max(0, first_floor - sold))
    return (sum(C.unit_price(price, sold + i) for i in range(sliding))
            + (count - sliding) * C.unit_price(price, first_floor))


def market_bound(profile: RulesProfile, ore_counts: Sequence[int], prices: Sequence[int],
                 *, start: BoundStart | None = None) -> int:
    """Maximise over every market split and reachable final hold tier (§6.4)."""
    counts, prices, sold, balance, hold = _resources(profile, ore_counts, prices, start)
    caps = profile.tier_value[_HOLD]
    limit = min(max(caps[hold:]), C.cargo_mass(counts))
    # dp[w] is the maximum improvement over an all-surface sale with at most w kg.
    dp = [0] * (limit + 1)
    for n, price, k, mass in zip(counts, prices, sold, C.ORE_MASS):
        balance += _surface_revenue(price, k, n)
        previous = dp
        dp = previous.copy()
        gain = 0
        for d in range(1, min(n, limit // mass) + 1):
            marginal = C.unit_price(price, d - 1) - C.unit_price(price, k + n - d)
            # Fresh marginal prices decrease, displaced surface prices increase.
            if marginal <= 0:
                break
            gain += marginal
            weight = d * mass
            for w in range(weight, limit + 1):
                candidate = previous[w - weight] + gain
                if candidate > dp[w]:
                    dp[w] = candidate

    best = 0
    for h in range(hold, len(caps)):
        if h > hold:
            balance -= profile.tier_price[_HOLD][h]
        best = max(best, balance + dp[min(limit, caps[h])])
    return best


def list_bound(profile: RulesProfile, ore_counts: Sequence[int], prices: Sequence[int],
               *, start: BoundStart | None = None) -> int:
    """Coarse UB_list with the same opening balance and mandatory shield cost."""
    counts, prices, _, balance, _ = _resources(profile, ore_counts, prices, start)
    return max(0, balance + sum(n * p for n, p in zip(counts, prices)))


def bound_constants(profile: RulesProfile) -> dict:
    """Tables whose canonical bytes V1 archives under constants_hash."""
    return dict(profile=asdict(profile), bit_ticks=C.BIT_TICKS, bit_fuel_pct=C.BIT_FUEL_PCT,
                ore_mass=C.ORE_MASS, market_floor=C.MARKET_FLOOR, market_step=C.MARKET_STEP)


def bound_inputs(opening: GameState, *, fresh_reset: bool = False) -> dict:
    """Build E-016's numeric record from the verified opening.

    The caller knows the registered start type. Pass fresh_reset=True for a
    fresh ordinary reset. A fixture can have exactly the same opening balances.
    """
    profile = C.profile(opening.config.profile)
    r = opening.rig
    start = BoundStart(y=r.y, credits=r.credits, cargo=list(r.cargo), sold_surface=list(opening.sold_surface),
                       hold_tier=r.tiers[_HOLD], shield_tier=r.tiers[_SHIELD])
    if fresh_reset:
        if (profile.name != "default" or (r.x, r.y) != profile.spawn or opening.calls or opening.tick
                or r.credits != profile.start_credits or any(r.cargo) or any(r.tiers) or any(opening.sold_surface)):
            raise ValueError("fresh_reset requires a fresh ordinary opening")
        start = None
    histogram = np.bincount(opening.ore.ravel(), minlength=len(C.ORE_MASS) + 1)
    counts = histogram[1:].tolist()
    prices = list(opening.world.rules.price)
    _resources(profile, counts, prices, start)
    numeric = dict(ore_counts=counts, prices=prices, start=start, lp=None)
    return dict(**numeric, inputs_sha=sha256(canon(numeric)).hexdigest(),
                reset_hash=state_hash(opening), constants_hash=sha256(canon(bound_constants(profile))).hexdigest(),
                certificate_sha=None)
