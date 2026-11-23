"""Immutable physical transitions and accounting for DeepHaul."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np

from . import constants as C
from . import knowledge as real_knowledge
from . import market
from .state import GameState, KnowledgeOps, PrimitiveFn, SellFn
from .types import (Action, ActionDelta, ActionType, Direction, Error, Event, Interrupt, Knowledge, Learned,
                    Preview, PrimitiveRefusal, ReplyFull, RulesProfile)


_EMPTY_HOLD = (0,) * len(C.ORE_GLYPHS)


def _plus(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _add_at(values: tuple[int, ...], index: int, delta: int) -> tuple[int, ...]:
    return values[:index] + (values[index] + delta,) + values[index + 1:]


def _sparse(counts: tuple[int, ...]) -> dict:
    return {g: n for g, n in zip(C.ORE_GLYPHS, counts) if n}


def _known_fuel(state: GameState, tile: int) -> int:
    if 2 <= tile <= 8:
        return C.dig_fuel(state.know.burn_hi[C.burn_slot(tile)], tile, state.rig.bit_active)
    return C.OPEN_MOVE_FUEL


def _locked(y: int, state: GameState, prof: RulesProfile) -> bool:
    return C.heat_level(y, prof) - state.rig.tiers[3] >= 2


def recall_spent(state: GameState) -> bool:
    """dh-0.3: the game's recall uses are spent, so recall use and purchase are refused."""
    cap = C.recall_cap(state.config.rules_version)
    return cap is not None and state.recalls_used >= cap


def stranded(state: GameState) -> bool:
    rig = state.rig
    prof = C.profile(state.config.profile)
    if market.at_base(state, prof) or rig.items[0] or (rig.items[3] and not recall_spent(state)):
        return False
    candidate = False
    for dx, dy in C.DIRECTION_OFFSETS.values():
        x, y = rig.x + dx, rig.y + dy
        if 0 <= x < prof.width and 0 <= y < prof.height:
            tile = int(state.know.terrain_k[y, x])
            if (tile != 9 and not _locked(y, state, prof)
                    and not (state.know.ore_k[y, x] and C.ore_sealed(y, rig.tiers[3], prof))):
                candidate = True
                if rig.fuel >= _known_fuel(state, tile):
                    return False
    return candidate


def _reveal(state: GameState, knowledge: KnowledgeOps) -> GameState:
    rig = state.rig
    know, _ = knowledge.reveal_passive(state.know, state.terrain, state.ore,
                                       rig.x, rig.y, C.PASSIVE_R[rig.tiers[4]])
    return replace(state, know=know) if know is not state.know else state


def _settle(state: GameState, counts: tuple[int, ...], where: Literal["surface", "depot"],
            knowledge: KnowledgeOps, settle: SellFn, events: list[Event]) -> GameState:
    prices = state.world.rules.price
    prior = state.sold_surface if where == "surface" else _EMPTY_HOLD
    credits, counters, lines = settle(prices, counts, prior)
    know = state.know
    for i, count in enumerate(counts):
        if count:
            know = knowledge.learn_price(know, i + 1, prices[i])
    events.append(dict(e="sell", market=where, lines=lines, credits=credits))
    rig = state.rig
    ledger = state.ledger
    return replace(state, rig=replace(rig, credits=rig.credits + credits,
                                      cargo=tuple(a - b for a, b in zip(rig.cargo, counts))),
                   know=know, sold_surface=counters if where == "surface" else state.sold_surface,
                   ledger=replace(ledger, credits_earned=ledger.credits_earned + credits,
                                  ore_sold=_plus(ledger.ore_sold, counts)))


def _lose_hull(state: GameState, damage: int, know: Knowledge) -> tuple[GameState, int]:
    lost = min(state.rig.hull, damage)
    hull = state.rig.hull - lost
    return replace(state, rig=replace(state.rig, hull=hull), know=know,
                   ledger=replace(state.ledger, hull_lost=state.ledger.hull_lost + lost),
                   outcome="running" if hull else "destroyed"), lost


def _heat(state: GameState, y: int, ticks: int, prof: RulesProfile,
          knowledge: KnowledgeOps, events: list[Event]) -> GameState:
    if C.heat_level(y, prof) - state.rig.tiers[3] != 1:
        return state
    raw = state.world.rules.heat_rate
    per_tick = C.armour(raw, state.rig.tiers[1])
    applied = min(ticks, (state.rig.hull + per_tick - 1) // per_tick)
    know = knowledge.learn_heat_rate(state.know, raw)
    state, lost = _lose_hull(state, per_tick * applied, know)
    events.append(dict(e="heat", y=y, ticks=applied, raw_rate=raw, dmg=lost))
    return state


def _cave(state: GameState, prof: RulesProfile, knowledge: KnowledgeOps,
          events: list[Event]) -> GameState:
    rig = state.rig
    raw = state.world.rules.cave_dmg
    know = knowledge.learn_damage(state.know, "cave", raw)
    state, lost = _lose_hull(state, C.armour(raw, rig.tiers[1]), know)
    rubble = []
    if state.outcome == "running":
        for y in range(rig.y - 1, max(0, rig.y - C.RUBBLE_MAX - 1), -1):
            if state.terrain[y, rig.x] != 1:
                break
            rubble.append((rig.x, y))
    events.append(dict(e="cave", pos=[rig.x, rig.y], raw_dmg=raw, dmg=lost,
                       rubble=[list(pos) for pos in rubble]))
    if rubble:
        terrain = state.terrain.copy()
        for x, y in rubble:
            terrain[y, x] = 8
        terrain.flags.writeable = False
        know = knowledge.sync_tiles(state.know, terrain, state.ore, rubble, True)
        state = replace(state, terrain=terrain, know=know)

    fall_damage = C.armour(C.FALL_DMG, rig.tiers[1])
    for y in range(rig.y + 1, min(prof.depot_row, rig.y + 1 + C.FALL_MAX)):
        if (state.outcome != "running" or state.tick == state.config.tick_budget or
                state.terrain[y, rig.x] != 1 or _locked(y, state, prof)):
            break
        state = replace(state, rig=replace(state.rig, y=y), tick=state.tick + 1,
                        max_depth=max(state.max_depth, y))
        state, lost = _lose_hull(state, fall_damage, state.know)
        events.append(dict(e="fall", pos=[rig.x, y], dmg=lost))
    return state


def _enter_tile(state: GameState, x: int, y: int, tile: int, ore_id: int, ticks: int,
                fuel: int, burn: int, knowledge: KnowledgeOps, events: list[Event]) -> GameState:
    rig, ledger, know = state.rig, state.ledger, state.know
    terrain, ore, hazard = state.terrain, state.ore, state.hazard
    cargo, mined = rig.cargo, ledger.ore_mined
    if 2 <= tile <= 8:
        terrain = terrain.copy()
        terrain[y, x] = 1
        events.append(dict(e="dig", pos=[x, y], terrain=C.TERRAIN_GLYPHS[tile],
                           ticks=ticks, fuel=fuel, burn=burn))
        if ore_id:
            i = ore_id - 1
            ore = ore.copy()
            ore[y, x] = 0
            cargo, mined = _add_at(cargo, i, 1), _add_at(mined, i, 1)
            events.append(dict(e="pickup", pos=[x, y], ore=C.ORE_GLYPHS[i], mass=C.ORE_MASS[i]))
        if hazard[y, x]:
            hazard = hazard.copy()
            hazard[y, x] = 0
        terrain.flags.writeable = ore.flags.writeable = False
        know = knowledge.learn_burn(know, tile, burn)
        know = knowledge.sync_tiles(know, terrain, ore, [(x, y)], True)
    else:
        events.append(dict(e="move", pos=[x, y], ticks=ticks, fuel=fuel))
    return replace(state, rig=replace(rig, x=x, y=y, fuel=rig.fuel - fuel, cargo=cargo),
                   ledger=replace(ledger, fuel_burned=ledger.fuel_burned + fuel, ore_mined=mined),
                   terrain=terrain, ore=ore, hazard=hazard, know=know,
                   tick=state.tick + ticks, max_depth=max(state.max_depth, y))


def _primitive_step(state: GameState, direction: Direction, knowledge: KnowledgeOps, settle: SellFn
                    ) -> tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]:
    if state.outcome != "running":
        raise ValueError("primitive_step requires a running state")

    rig = state.rig
    prof = C.profile(state.config.profile)
    dx, dy = C.DIRECTION_OFFSETS[direction]
    x, y = rig.x + dx, rig.y + dy
    if not (0 <= x < prof.width and 0 <= y < prof.height):
        return state, (), "out_of_bounds"
    tile = int(state.know.terrain_k[y, x])
    if tile == 9:
        return state, (), "keel"
    if _locked(y, state, prof):
        return state, (), "heat_lock"
    ore_id = int(state.know.ore_k[y, x])
    if ore_id and C.ore_sealed(y, rig.tiers[3], prof):
        return state, (), "heat_lock"
    mass = C.cargo_mass(rig.cargo) if dy == -1 or ore_id else 0
    if ore_id and mass + C.ORE_MASS[ore_id - 1] > prof.tier_value[2][rig.tiers[2]]:
        return state, (), "hold_full"
    lift = C.lift_fuel(mass) if dy == -1 else 0
    if rig.fuel < _known_fuel(state, tile) + lift:
        return state, (), "insufficient_fuel"
    digging = 2 <= tile <= 8
    ticks = C.dig_ticks(tile, rig.bit_active) if digging else C.OPEN_MOVE_TICKS
    if dy == -1:
        ticks += C.lift_ticks(mass)
    if state.tick + ticks > state.config.tick_budget:
        return state, (), "budget"

    burn = state.world.rules.burn[C.burn_slot(tile)] if digging else 0
    fuel = lift + (C.dig_fuel(burn, tile, rig.bit_active) if digging else C.OPEN_MOVE_FUEL)
    hazard = int(state.hazard[y, x]) if digging else 0
    events: list[Event] = []
    state = _enter_tile(state, x, y, tile, ore_id, ticks, fuel, burn, knowledge, events)
    if hazard == 1:
        raw = state.world.rules.gas_dmg
        damage = C.armour(C.gas_after_shield(raw, rig.tiers[3]), rig.tiers[1])
        know = knowledge.learn_damage(state.know, "gas", raw)
        state, lost = _lose_hull(state, damage, know)
        events.append(dict(e="gas", pos=[x, y], raw_dmg=raw, dmg=lost))
    elif hazard == 2:
        state = _cave(state, prof, knowledge, events)

    # Impacts and all affordable fall relocations precede even the first heat tick.
    for row in range(y, state.rig.y + 1):
        if state.outcome == "destroyed":
            break
        state = _heat(state, row, ticks if row == y else 1, prof, knowledge, events)
    if state.outcome == "running":
        if state.rig.y == prof.depot_row:
            events.append(dict(e="arrive", pos=[x, prof.depot_row]))
            state = _settle(state, state.rig.cargo, "depot", knowledge, settle, events)
            state = replace(state, outcome="arrived")
        state = _reveal(state, knowledge)
    return state, tuple(events), None


def make_primitive(knowledge: KnowledgeOps, settle: SellFn) -> PrimitiveFn:
    def primitive_step(state: GameState, direction: Direction
                       ) -> tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]:
        return _primitive_step(state, direction, knowledge, settle)
    return primitive_step


def primitive_step(state: GameState, direction: Direction
                   ) -> tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]:
    return _primitive_step(state, direction, real_knowledge, market.sell)


def _charge_centre(state: GameState, direction: Direction) -> tuple[int, int]:
    dx, dy = C.DIRECTION_OFFSETS[direction]
    return state.rig.x + dx, state.rig.y + dy


def _blast(state: GameState, centre: tuple[int, int], prof: RulesProfile, knowledge: KnowledgeOps
           ) -> tuple[GameState, int, dict]:
    cx, cy = centre
    radius = C.CHARGE_RADIUS
    xs = range(max(0, cx - radius), min(prof.width, cx + radius + 1))
    ys = range(max(1, cy - radius), min(prof.depot_row, cy + radius + 1))
    tiles = [(x, y) for y in ys for x in xs if state.terrain[y, x] != 1]
    if not tiles:
        return state, 0, {}
    terrain, ore, hazard = (a.copy() for a in (state.terrain, state.ore, state.hazard))
    blasted = list(state.ledger.ore_blasted)
    known = list(_EMPTY_HOLD)
    for x, y in tiles:
        ore_id = int(ore[y, x])
        if ore_id:
            blasted[ore_id - 1] += 1
            if state.know.ore_k[y, x] == ore_id:
                known[ore_id - 1] += 1
        terrain[y, x], ore[y, x], hazard[y, x] = 1, 0, 0
    state = replace(state, terrain=terrain, ore=ore, hazard=hazard,
                    ledger=replace(state.ledger, ore_blasted=tuple(blasted)))
    know = knowledge.sync_tiles(state.know, terrain, ore, tiles, True)
    return replace(state, know=know), len(tiles), _sparse(tuple(known))


def _use_effect(state: GameState, item: str, direction: Direction | None, prof: RulesProfile,
                knowledge: KnowledgeOps, events: list[Event]) -> GameState:
    gained = wasted = cleared = 0
    destroyed = {}
    rig, ledger = state.rig, state.ledger
    if item == "fuel_cell":
        gained = min(C.CELL_FU, prof.tier_value[0][rig.tiers[0]] - rig.fuel)
        wasted = C.CELL_FU - gained
        state = replace(state, rig=replace(rig, fuel=rig.fuel + gained),
                        ledger=replace(ledger, fuel_added=ledger.fuel_added + C.CELL_FU,
                                       fuel_wasted=ledger.fuel_wasted + wasted))
    elif item == "repair_kit":
        gained = min(C.KIT_HP, prof.tier_value[1][rig.tiers[1]] - rig.hull)
        wasted = C.KIT_HP - gained
        state = replace(state, rig=replace(rig, hull=rig.hull + gained),
                        ledger=replace(ledger, hull_restored=ledger.hull_restored + gained))
    elif item == "charge":
        state, cleared, destroyed = _blast(state, _charge_centre(state, direction), prof, knowledge)
    else:
        x, y = prof.spawn
        state = _reveal(replace(state, rig=replace(rig, x=x, y=y),
                                max_depth=max(state.max_depth, y)), knowledge)
        if C.recall_cap(state.config.rules_version) is not None:
            state = replace(state, recalls_used=state.recalls_used + 1)
    events.append(dict(e="use", item=item, dir=direction, gained=gained, wasted=wasted,
                       cleared=cleared, ore_destroyed=destroyed))
    return state


def nonmovement(state: GameState, action: Action, knowledge: KnowledgeOps, settle: SellFn = market.sell
                ) -> tuple[GameState, tuple[Event, ...], Error | None]:
    """Resolve one schema-valid field/base action, before action-level end processing."""
    kind = action["type"]
    rig, ledger = state.rig, state.ledger
    prof = C.profile(state.config.profile)
    fuel = cost = 0
    purchase = None
    items = rig.items
    if action.get("item") == "recall" and kind in ("buy", "use") and recall_spent(state):
        # dh-0.3: checked first, so that the reason is named whether or not a recall is aboard or at base.
        return state, (), "recall_limit"
    if kind == "buy":
        purchase, ticks, error = market.quote_purchase(state, action["item"], action.get("qty"), prof)
        if error:
            return state, (), error
        cost = purchase["cost"]
    elif kind == "use":
        i = C.ITEMS.index(action["item"])
        if items[i] == 0:
            return state, (), "no_item"
        if ((i == 0 and rig.fuel == prof.tier_value[0][rig.tiers[0]]) or
                (i == 1 and rig.hull == prof.tier_value[1][rig.tiers[1]])):
            return state, (), "already_full"
        if action["item"] == "charge":
            x, y = _charge_centre(state, action["dir"])
            if not (0 <= x < prof.width and 0 < y < prof.depot_row):
                return state, (), "blocked"
        items = _add_at(items, i, -1)
        ticks = C.USE_TICKS[i]
    elif kind == "scan":
        if rig.fuel < C.SCAN_FUEL:
            return state, (), "insufficient_fuel"
        fuel, ticks = C.SCAN_FUEL, C.SCAN_TICKS
    elif kind in ("sell", "jettison"):
        if kind == "sell" and not market.at_base(state, prof):
            return state, (), "not_at_base"
        if "items" in action:
            counts = tuple(action["items"].get(g, 0) for g in C.ORE_GLYPHS)
            if any(n > held for n, held in zip(counts, rig.cargo)):
                return state, (), "insufficient_cargo"
            counts = tuple(map(int, counts))
        else:
            counts = rig.cargo
            if not any(counts):
                return state, (), "nothing_to_sell"
        ticks = C.SELL_TICKS if kind == "sell" else C.JETTISON_TICKS
    elif kind == "switch_bit":
        if not market.at_base(state, prof):
            return state, (), "not_at_base"
        bit = C.BITS.index(action["bit"])
        if not rig.bits_owned & (1 << bit):
            return state, (), "not_owned"
        if rig.bit_active == bit:
            return state, (), "already_active"
        ticks = C.SWITCH_TICKS
    elif kind == "end_run":
        return replace(state, outcome="abandoned"), (), None
    else:
        raise ValueError("expected a non-movement action")

    if state.tick + ticks > state.config.tick_budget:
        return state, (), "budget"
    state = replace(state, tick=state.tick + ticks,
                    rig=replace(rig, fuel=rig.fuel - fuel, credits=rig.credits - cost, items=items),
                    ledger=replace(ledger, fuel_burned=ledger.fuel_burned + fuel,
                                   credits_spent=ledger.credits_spent + cost))
    events: list[Event] = []
    state = _heat(state, rig.y, ticks, prof, knowledge, events)
    if state.outcome == "destroyed":
        return state, tuple(events), None

    if kind == "buy":
        state = market.deliver_purchase(state, purchase)
        events.append(purchase)
        if purchase["item"] == "scanner":
            state = _reveal(state, knowledge)
    elif kind == "use":
        state = _use_effect(state, action["item"], action.get("dir"), prof, knowledge, events)
    elif kind == "scan":
        rules = state.world.rules
        know, scan = knowledge.apply_scan(state.know, state.terrain, state.ore, state.hazard,
                                          rig.x, rig.y, rig.tiers[4], state.scan_index,
                                          state.world.noise_key, rules.price, rules.burn)
        state = replace(state, know=know, scan_index=state.scan_index + 1)
        events.append(dict(e="scan", tiles_read=scan["tiles_read"], positive=scan["positive"],
                           revealed=scan["revealed"]))
    elif kind == "sell":
        state = _settle(state, counts, "surface", knowledge, settle, events)
    elif kind == "jettison":
        state = replace(state, rig=replace(state.rig, cargo=tuple(a - b for a, b in zip(rig.cargo, counts))),
                        ledger=replace(state.ledger, ore_jettisoned=_plus(ledger.ore_jettisoned, counts)))
        events.append(dict(e="jettison", items=_sparse(counts)))
    else:
        state = replace(state, rig=replace(state.rig, bit_active=bit))
        events.append(dict(e="switch_bit", bit=action["bit"]))
    return state, tuple(events), None


def _knowledge_delta(before: Knowledge, after: Knowledge, scan: bool, fog: bool) -> tuple[Learned, int, bool]:
    if before is after:
        return {}, 0, False
    learned: Learned = {}
    assay = {"price": {}, "burn": {}}
    for field, glyphs in (("price", C.ORE_GLYPHS), ("burn", C.TERRAIN_GLYPHS[2:8])):
        old_lo, old_hi = getattr(before, field + "_lo"), getattr(before, field + "_hi")
        lo, hi = getattr(after, field + "_lo"), getattr(after, field + "_hi")
        if old_lo == lo and old_hi == hi:
            continue
        for i, glyph in enumerate(glyphs):
            if lo[i] != old_lo[i] or hi[i] != old_hi[i]:
                if scan:
                    assay[field][glyph] = [lo[i], hi[i]]
                else:
                    learned.setdefault(field, {})[glyph] = lo[i]
    if assay["price"] or assay["burn"]:
        learned["assay"] = assay
    for i, kind in enumerate(("gas", "cave")):
        if before.dmg_seen[i] != after.dmg_seen[i]:
            learned.setdefault("dmg", {})[kind] = after.dmg_seen[i]
    if before.heat_rate_seen != after.heat_rate_seen:
        learned["heat_rate"] = after.heat_rate_seen
    revealed = 0
    if fog and before.terrain_k is not after.terrain_k:
        # Known cells never revert to unknown, even during a multi-step macro.
        revealed = int(np.count_nonzero(after.terrain_k)) - int(np.count_nonzero(before.terrain_k))
    changed = bool(learned or revealed) or any(
        a is not b and not np.array_equal(a, b) for a, b in
        ((before.terrain_k, after.terrain_k), (before.ore_k, after.ore_k),
         (before.hz_pos, after.hz_pos), (before.hz_tot, after.hz_tot)))
    return learned, revealed, changed


def finish_action(before: GameState, state: GameState, action: ActionType | None, *,
                  state_delta: Callable[[GameState, GameState], ActionDelta],
                  events: tuple[Event, ...] = (), interrupted: Interrupt | None = None,
                  executed: int = 0, error: Error | None = None, preview: Preview | None = None
                  ) -> tuple[GameState, ReplyFull]:
    """Settle the counted action once, including failure cargo and terminal previews.

    The caller has incremented calls and updated the schema-validity streak.
    For an already terminal opening this returns its uncounted episode_over receipt.
    """
    if before.outcome != "running":
        return before, dict(ok=False, kind="result", action=None, error="episode_over",
                            d=state_delta(before, before), executed=0, interrupted=None,
                            events=[], learned={}, revealed_tiles=0)
    outcome = state.outcome
    if outcome == "running":
        if state.invalid_streak >= C.INVALID_STREAK_MAX:
            outcome = "invalid_streak"
        elif stranded(state):
            outcome = "stranded"
        elif state.tick >= state.config.tick_budget or "budget" in (error, interrupted):
            outcome = "timeout"
        elif state.calls == state.config.call_cap:
            outcome = "call_cap"

    learned, revealed, changed = _knowledge_delta(before.know, state.know, action == "scan",
                                                  state.config.variant == "fog")
    if changed:
        state = replace(state, know_rev=before.know_rev + 1)
    if outcome != "running":
        cargo_lost = {}
        if outcome != "arrived" and any(state.rig.cargo):
            cargo = state.rig.cargo
            cargo_lost = _sparse(cargo)
            state = replace(state, rig=replace(state.rig, cargo=_EMPTY_HOLD),
                            ledger=replace(state.ledger, ore_lost=_plus(state.ledger.ore_lost, cargo)))
        state = replace(state, outcome=outcome, plan=None)
        end = dict(e="end", outcome=outcome)
        if preview is not None:
            return state, dict(preview, end=end, cargo_lost=cargo_lost)
        events = (*events, end)
    elif preview is not None:
        return state, preview
    elif state.plan is not None and (state.tick != before.tick or changed):
        # Every non-terminal resource, position or map mutation consumes ticks.
        state = replace(state, plan=None)
    return state, dict(ok=error is None, kind="result", action=action, error=error,
                       d=state_delta(before, state), executed=executed, interrupted=interrupted,
                       events=list(events), learned=learned, revealed_tiles=revealed)
