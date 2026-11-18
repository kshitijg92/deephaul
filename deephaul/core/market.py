"""Integer settlement and base purchase terms for the active rules profile."""

from dataclasses import replace

from . import constants as C
from .constants import unit_price
from .state import GameState
from .types import BuyEvent, Error, RulesProfile, SaleLine


def sell(prices: tuple[int, ...], counts: tuple[int, ...],
         sold: tuple[int, ...]) -> tuple[int, tuple[int, ...], list[SaleLine]]:
    credits = 0
    counters = []
    lines: list[SaleLine] = []
    for ore, price, count, prior in zip(C.ORE_GLYPHS, prices, counts, sold, strict=True):
        counters.append(prior + count)
        if count:
            units = [unit_price(price, k) for k in range(prior, prior + count)]
            proceeds = sum(units)
            lines.append(dict(ore=ore, units=count, unit_prices=units, credits=proceeds))
            credits += proceeds
    return credits, tuple(counters), lines


def at_base(state: GameState, prof: RulesProfile) -> bool:
    return state.rig.y == 0 and prof.base_x[0] <= state.rig.x <= prof.base_x[1]


def quote_purchase(state: GameState, item: str, qty: int | None,
                   prof: RulesProfile) -> tuple[BuyEvent | None, int, Error | None]:
    """Validate a schema-valid purchase, including availability before location."""
    rig = state.rig
    if item in C.LINES and len(prof.tier_value[C.LINES.index(item)]) == 1:
        return None, 0, "not_available"
    if item in C.BITS and prof.bit_price[C.BITS.index(item)] < 0:
        return None, 0, "not_available"
    if item in C.ITEMS and prof.item_max[C.ITEMS.index(item)] == 0:
        return None, 0, "not_available"
    if not at_base(state, prof):
        return None, 0, "not_at_base"

    tier = None
    units = 1
    ticks = C.BUY_TICKS
    if item in C.LINES:
        i = C.LINES.index(item)
        tier = rig.tiers[i] + 1
        if tier >= len(prof.tier_value[i]):
            return None, 0, "tier_max"
        cost = prof.tier_price[i][tier]
    elif item in C.BITS:
        i = C.BITS.index(item)
        if rig.bits_owned & (1 << i):
            return None, 0, "already_owned"
        cost = prof.bit_price[i]
    elif item in C.ITEMS:
        i = C.ITEMS.index(item)
        requested = 1 if qty is None else qty
        if requested > prof.item_max[i] - rig.items[i]:
            return None, 0, "item_max"
        units = int(requested)
        cost = units * prof.item_price[i]
        ticks = units * C.BUY_TICKS
    else:
        refuel = item == "refuel"
        line = 0 if refuel else 1
        missing = prof.tier_value[line][rig.tiers[line]] - (rig.fuel if refuel else rig.hull)
        units = missing if qty is None else int(min(qty, missing))
        if not units:
            return None, 0, "already_full"
        cost = ((units + C.REFUEL_FU_PER_CREDIT - 1) // C.REFUEL_FU_PER_CREDIT
                if refuel else units * C.REPAIR_CREDITS_PER_HP)
        ticks = C.SERVICE_TICKS
    if cost > rig.credits:
        return None, 0, "insufficient_credits"
    return dict(e="buy", item=item, qty=units, cost=cost, tier=tier), ticks, None


def deliver_purchase(state: GameState, purchase: BuyEvent) -> GameState:
    """Fulfil already-paid units after their reserved ticks."""
    item, units = purchase["item"], purchase["qty"]
    rig, ledger = state.rig, state.ledger
    if item in C.LINES:
        tiers = list(rig.tiers)
        tiers[C.LINES.index(item)] = purchase["tier"]
        rig = replace(rig, tiers=tuple(tiers))
    elif item in C.BITS:
        bit = C.BITS.index(item)
        rig = replace(rig, bits_owned=rig.bits_owned | (1 << bit), bit_active=bit)
    elif item in C.ITEMS:
        items = list(rig.items)
        items[C.ITEMS.index(item)] += units
        rig = replace(rig, items=tuple(items))
    elif item == "refuel":
        rig = replace(rig, fuel=rig.fuel + units)
        ledger = replace(ledger, fuel_added=ledger.fuel_added + units)
    else:
        rig = replace(rig, hull=rig.hull + units)
        ledger = replace(ledger, hull_restored=ledger.hull_restored + units)
    return replace(state, rig=rig, ledger=ledger)
