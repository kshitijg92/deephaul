from collections import deque
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import pytest

from deephaul.core import constants as C
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import tiny_world_cases, tiny_world_spares
from deephaul.tools.upper_bound import bound_inputs, list_bound, market_bound

DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
VECTORS = json.loads((DATA / "reference_vectors.json").read_bytes())
ZERO = [0] * 6


def receipts(price, k, n):
    return sum((price * max(40, 100 - 2 * i)) // 100 for i in range(k, k + n))


def exhaustive(prof, counts, prices, start, gate, *, allow_discard=False):
    """Enumerate final tier, depot composition and optional unharvested ore."""
    totals = [n + c for n, c in zip(counts, start["cargo"])]
    best = 0
    for depot in product(*(range(n + 1) for n in totals)):
        mass = sum(m * d for m, d in zip(C.ORE_MASS, depot))
        left = [n - d for n, d in zip(totals, depot)]
        surface_sales = product(*(range(n + 1) for n in left)) if allow_discard else [left]
        for surface in surface_sales:
            revenue = sum(receipts(p, k, s) + receipts(p, 0, d)
                          for p, k, s, d in zip(prices, start["sold_surface"], surface, depot))
            for h in range(start["hold_tier"], len(prof.tier_value[2])):
                if mass <= prof.tier_value[2][h]:
                    cost = sum(prof.tier_price[2][start["hold_tier"] + 1:h + 1])
                    best = max(best, start["credits"] - gate - cost + revenue)
    return best


@pytest.mark.parametrize("i", range(64))
def test_t38_two_ore_economies(i):
    prof = C.profile("tiny-shield-two")
    a, b = divmod(i, 8)
    counts = [a, 0, 0, 0, 0, b]
    prices = [5 + b, 0, 0, 0, 0, 41 + 3 * a]
    start = dict(y=0, credits=prof.start_credits, cargo=ZERO, sold_surface=ZERO, hold_tier=0, shield_tier=0)
    expected = exhaustive(prof, counts, prices, start, 18, allow_discard=True)
    assert market_bound(prof, counts, prices) == expected


@pytest.mark.parametrize("vector", VECTORS["bounds"], ids=lambda v: f"row-{v['y']}")
def test_t38_matched_carry_in_openings(vector):
    inp = vector["inputs"]
    config = E.make_config()
    initial = E.reset(vector["world_seed"], config)
    start = inp["start"]
    rig = replace(initial.rig, y=start["y"], credits=start["credits"], cargo=tuple(start["cargo"]),
                  tiers=(0, 0, start["hold_tier"], start["shield_tier"], 0))
    terrain, ore = initial.terrain.copy(), initial.ore.copy()
    for x, y, host, ore_id in vector["map_ore"]:
        terrain[y, x], ore[y, x] = host, ore_id
    opening = E.initial_state(initial.world, config, rig=rig, ore=ore, terrain=terrain,
                              sold_surface=tuple(start["sold_surface"]))
    assert bound_inputs(opening) == inp
    validate("ub_inputs", inp)
    assert market_bound(C.DEFAULT, inp["ore_counts"], inp["prices"], start=start) == vector["ub_market"]
    assert list_bound(C.DEFAULT, inp["ore_counts"], inp["prices"], start=start) == vector["ub_list"]
    assert vector["ub_list"] - vector["ub_market"] > 0


def stub_optimum(s, profile):
    # The open-space double has no market purchases, mining or surface sales.
    # If connected, attaining the all-cargo depot price proves this maximum.
    queue = deque([(s.rig.x, s.rig.y, "")])
    seen = set()
    while queue:
        x, y, seq = queue.popleft()
        if (x, y) in seen:
            continue
        seen.add((x, y))
        if y == profile.depot_row:
            after, reply = E.step(s, {"type": "moves", "seq": seq})
            assert reply["ok"] and after.outcome == "arrived"
            value = s.rig.credits + sum(receipts(p, 0, n) for p, n in zip(s.world.rules.price, s.rig.cargo))
            assert E.haul(after) == value
            return value
        for d, (dx, dy) in C.DIRECTION_OFFSETS.items():
            xx, yy = x + dx, y + dy
            if 0 <= xx < profile.width and 0 <= yy < profile.height and s.terrain[yy, xx] in (1, 10, 11):
                queue.append((xx, yy, seq + d))
    return 0


@pytest.mark.parametrize("name,s", tiny_world_cases(backend=E) + tiny_world_spares(backend=E),
                         ids=lambda s: s if isinstance(s, str) else "")
def test_t38_bound_on_each_candidate(name, s):
    inp = bound_inputs(s)
    assert inp["reset_hash"] == VECTORS["stub_openings"][name][s.config.variant]
    prof, start = C.profile(s.config.profile), inp["start"]
    # Direct enumeration on the literal map, including all carry-in endowments.
    gate_level = max((level for lo, hi, level in prof.heat_bands if hi > s.rig.y), default=0)
    gate = sum(prof.tier_price[3][s.rig.tiers[3] + 1:gate_level])
    bound = market_bound(prof, inp["ore_counts"], inp["prices"], start=start)
    assert bound == exhaustive(prof, inp["ore_counts"], inp["prices"], start, gate)
    assert bound >= stub_optimum(s, prof)


def test_unpurchasable_gate_and_large_surface_counters():
    profile = replace(C.DEFAULT, tier_value=C.DEFAULT.tier_value[:3] + ((0, 1), (0,)),
                      tier_price=C.DEFAULT.tier_price[:3] + ((0, 350), (0,)))
    price = 2**70 + 19
    start = dict(y=0, credits=1, cargo=ZERO, sold_surface=[10**35] * 6, hold_tier=4, shield_tier=0)
    assert market_bound(profile, [10**26, *ZERO[1:]], [price, *ZERO[1:]], start=start) == (
        1 + receipts(price, 0, 37) + (10**26 - 37) * (40 * price // 100)
    )


def test_fresh_reset_and_bound_start_domains():
    s = E.reset(123, E.make_config())
    inp = bound_inputs(s, fresh_reset=True)
    validate("ub_inputs", inp)
    assert inp["start"] is inp["lp"] is inp["certificate_sha"] is None
    assert market_bound(C.DEFAULT, ZERO, ZERO) == 0
    assert list_bound(C.DEFAULT, ZERO, ZERO) == 0
    checkpoint = bound_inputs(s)["start"]
    for patch in ({"y": 120}, {"y": -1}, {"hold_tier": 5}, {"shield_tier": 5}, {"cargo": [1]}):
        with pytest.raises(ValueError):
            market_bound(C.DEFAULT, ZERO, ZERO, start=checkpoint | patch)
    for bad in ([0] * 5, [0.5] * 6, [-1] * 6):
        with pytest.raises(ValueError):
            market_bound(C.DEFAULT, bad, ZERO)
