"""Wave-0 engine double for consumers of the frozen Python and JSON interfaces."""
from collections import deque
from dataclasses import asdict, replace
from typing import Literal, Unpack, get_args

import numpy as np

from deephaul.core import constants as C
from deephaul.core.rng import draw, stream
from deephaul.core.state import GameState, HiddenRules, Ledger, Plan, World
from deephaul.core.types import (
    Direction, Event, PrimitiveRefusal, Action, Config, ConfigOverrides, Knowledge, KnowledgeView, Mode, Obs, ObsFormat, PlanEstimate, ProbeTruth, ReplyFull,
    Rig, SchemaError, Variant,
)
from deephaul.core.wire import state_delta
from deephaul.schemas.validate import validate, validate_action

from . import stub_knowledge, stub_market

ZEROS = (0,) * len(C.ORE_GLYPHS)


def make_config(mode: Mode = "haul", variant: Variant = "fog", **overrides: Unpack[ConfigOverrides]) -> Config:
    unknown = overrides.keys() - ConfigOverrides.__annotations__.keys()
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    for key in ("tick_budget", "view_radius", "call_cap"):
        value = overrides.get(key)
        if isinstance(value, float) and value.is_integer():
            overrides[key] = int(value)
    prof = C.profile(overrides.get("profile", "default"))
    if mode not in get_args(Mode):
        raise ValueError(f"unknown mode {mode!r}")
    tick_budget, call_cap = prof.budgets[mode == "sprint"]
    config = Config(**({"mode": mode, "variant": variant, "tick_budget": tick_budget,
                        "call_cap": call_cap} | overrides))
    try:
        validate("config", asdict(config))
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    if any(type(getattr(config, key)) is not int for key in ("tick_budget", "call_cap", "view_radius")):
        raise ValueError("config budgets and radius must be Python integers")
    return config


def _open_world(seed: int, prof: C.RulesProfile) -> World:
    terrain = np.ones((prof.height, prof.width), dtype=np.uint8)
    terrain[0, prof.base_x[0]:prof.base_x[1] + 1] = 10
    terrain[prof.depot_row] = 11
    empty = np.zeros_like(terrain)
    rule_rng = stream(seed, "rules")
    price = tuple(draw(rule_rng, *bounds) for bounds in C.PRICE_RANGE)
    burn = tuple(draw(rule_rng, *bounds) for bounds in C.BURN_RANGE)
    ranges = (C.GAS_DMG_RANGE, C.CAVE_DMG_RANGE, C.MULT_RANGE, C.MULT_RANGE, C.HEAT_RATE_RANGE)
    rules = HiddenRules(price, burn, *(draw(rule_rng, *bounds) for bounds in ranges))
    spine = np.array([(prof.spawn[0], y) for y in range(prof.depot_row + 1)], dtype=np.int16)
    return World(terrain, empty, empty, empty, rules, spine,
                 draw(stream(seed, "scan_noise"), 0, (1 << 63) - 1), 0)


def initial_state(world: World, config: Config, *, rig: Rig | None = None,
                  terrain: np.ndarray | None = None, ore: np.ndarray | None = None,
                  hazard: np.ndarray | None = None, tick: int = 0,
                  sold_surface: tuple[int, ...] | None = None) -> GameState:
    prof = C.profile(config.profile)
    if rig is None:
        rig = Rig(*prof.spawn, prof.start_fuel, prof.start_hull, prof.start_credits,
                  ZEROS, (0,) * 5, 1, 0, (0,) * 4)
    terrain = world.terrain0 if terrain is None else terrain
    ore = world.ore0 if ore is None else ore
    hazard = world.hazard0 if hazard is None else hazard
    know = stub_knowledge.initial_knowledge(terrain, ore, rig, config)
    return GameState(config, world, terrain, ore, hazard, rig, know, 0,
                     ZEROS if sold_surface is None else sold_surface, tick, 0, 0, 0,
                     rig.y, "running", None, Ledger(*([0] * 7), *([ZEROS] * 5)))


def generate_world(seed: int, config: Config) -> World:
    if config.profile != "default":
        raise ValueError("generate_world requires default geometry")
    return _open_world(seed, C.DEFAULT)


def reset(seed: int, config: Config) -> GameState:
    if config.profile != "default":
        raise ValueError("reset requires default geometry; use initial_state with a fixture world")
    return initial_state(generate_world(seed, config), config)


def knowledge_view(state: GameState) -> KnowledgeView:
    config = state.config
    prof = C.profile(config.profile)
    return KnowledgeView(config.profile, prof.width, prof.height, config.variant, config.mode,
                         state.know, state.rig, state.tick, config.tick_budget,
                         state.calls, config.call_cap, state.sold_surface, state.outcome)


def _base(kv: KnowledgeView) -> bool:
    a, b = C.profile(kv.profile).base_x
    return kv.rig.y == 0 and a <= kv.rig.x <= b


def render(kv: KnowledgeView, fmt: ObsFormat, view_radius: int = 5) -> Obs:
    radius = view_radius
    prof, r, k = C.profile(kv.profile), kv.rig, kv.know
    tank, hull, hold, _, _ = (row[t] for row, t in zip(prof.tier_value, r.tiers))
    ore_map = lambda values: dict(zip(C.ORE_GLYPHS, values))
    status = dict(tick=kv.tick, tick_budget=kv.tick_budget, calls_used=kv.calls, call_cap=kv.call_cap,
                  pos=[r.x, r.y], depth=r.y, at_base=_base(kv), outcome=kv.outcome, fuel=r.fuel,
                  fuel_cap=tank, hull=r.hull, hull_cap=hull, armour_pct=C.ARMOUR_PCT[r.tiers[1]],
                  cargo=ore_map(r.cargo), cargo_mass=C.cargo_mass(r.cargo), cargo_cap=hold,
                  credits=r.credits, tiers=dict(zip(C.LINES, r.tiers)),
                  bits={"owned": [bit for i, bit in enumerate(C.BITS) if r.bits_owned & (1 << i)],
                        "active": C.BITS[r.bit_active]}, items=dict(zip(C.ITEMS, r.items)),
                  prices=ore_map([list(bounds) for bounds in zip(k.price_lo, k.price_hi)]),
                  sold_surface=ore_map(kv.sold_surface),
                  surface_market_pct=ore_map(max(C.MARKET_FLOOR, 100 - C.MARKET_STEP * sold) for sold in kv.sold_surface),
                  burn=dict(zip(C.TERRAIN_GLYPHS[2:8], map(list, zip(k.burn_lo, k.burn_hi)))),
                  damage_seen={key: val if val >= 0 else None for key, val in zip(("gas", "cave"), k.dmg_seen)},
                  heat_rate_seen=k.heat_rate_seen if k.heat_rate_seen >= 0 else None)
    rows = ["".join(C.TERRAIN_GLYPHS[t] for t in row) for row in k.terrain_k]
    obs = dict(schema="deephaul.obs/0.2", profile=kv.profile, mode=kv.mode, variant=kv.variant,
               status=status, last_receipt=None, known_terrain=rows,
               scan_tot={str(y): k.hz_tot[y].tolist() for y in range(kv.height) if k.hz_tot[y].any()},
               ores=[[int(x), int(y), C.ORE_GLYPHS[k.ore_k[y, x] - 1]]
                     for y, x in np.argwhere((k.ore_k != 0) & (k.terrain_k != 0))],
               hz=[[int(x), int(y), int(k.hz_pos[y, x]), int(k.hz_tot[y, x])]
                   for y, x in np.argwhere(k.hz_pos)])
    xs = range(max(0, r.x - radius), min(kv.width, r.x + radius + 1))
    ys = range(max(0, r.y - radius), min(kv.height, r.y + radius + 1))
    view_tiles = [
        [x, y, rows[y][x], C.ORE_GLYPHS[k.ore_k[y, x] - 1] if k.ore_k[y, x] and k.terrain_k[y, x] else None,
         int(k.hz_pos[y, x]), int(k.hz_tot[y, x])]
        for y in ys for x in xs
    ]
    if fmt == "json":
        obs["view_tiles"] = view_tiles
        return obs
    lines = [f"VIEW center=({r.x},{r.y}) r={radius} tick={kv.tick}/{kv.tick_budget} calls={kv.calls}/{kv.call_cap}",
             ("     " + "".join(f" {x:02d} " for x in xs)).rstrip()]
    for row_index, y in enumerate(ys):
        text = f"{y:03d}  "
        for x, _, terrain, ore, pos, total in view_tiles[row_index * len(xs):(row_index + 1) * len(xs)]:
            read = "-" if total == 0 else "0" if pos == 0 else "?" if 2 * pos < total else "!"
            text += f"{'@' if (x, y) == (r.x, r.y) else terrain}{ore or '-'}{read} "
        lines.append(text.rstrip())
    lines += ["LEGEND terrain ~unknown .open :snowpack =ice #rock %slab ^vent &core ;rubble Xkeel $base _depot @rig",
              "       ore h c t a q n | hazard reading - none, 0 clean so far, ? minority positive, ! majority positive"]
    obs["view"] = "\n".join(lines)
    return obs


def observe(state: GameState, fmt: ObsFormat | None = None) -> Obs:
    return render(knowledge_view(state), fmt or state.config.obs_format, state.config.view_radius)


def _moves(state, seq, events):
    prof = C.profile(state.config.profile)
    executed = 0
    for direction in seq:
        rig = state.rig
        dx, dy = C.DIRECTION_OFFSETS[direction]
        x, y = rig.x + dx, rig.y + dy
        if not (0 <= x < prof.width and 0 <= y < prof.height):
            return state, executed, "blocked"
        tile = int(state.terrain[y, x])
        # The paid-hold prefix uses a comb in quiet snowpack. The rest of
        # this wave-0 double's movement surface remains open-space only.
        digging = (tile == 2 and rig.bit_active == C.BITS.index("comb")
                   and not state.hazard[y, x] and C.heat_level(y, prof) == 0)
        if tile not in (1, 10, 11) and not digging:
            return state, executed, "unexpected_terrain"
        mass = C.cargo_mass(rig.cargo)
        lift = C.lift_fuel(mass) if direction == "U" else 0
        ore_id = int(state.ore[y, x]) if digging else 0
        if ore_id and mass + C.ORE_MASS[ore_id - 1] > prof.tier_value[2][rig.tiers[2]]:
            return state, executed, "hold_full"
        upper = C.dig_fuel(state.know.burn_hi[0], tile, rig.bit_active) if digging else 1
        if rig.fuel < upper + lift:
            return state, executed, "fuel_low"
        ticks = C.dig_ticks(tile, rig.bit_active) if digging else C.OPEN_MOVE_TICKS
        if direction == "U":
            ticks += C.lift_ticks(mass)
        if state.tick + ticks > state.config.tick_budget:
            return state, executed, "budget"
        know, ledger = state.know, state.ledger
        fuel = 1 + lift
        if digging:
            burn = state.world.rules.burn[0]
            fuel = C.dig_fuel(burn, tile, rig.bit_active) + lift
            terrain, ore = state.terrain.copy(), state.ore.copy()
            terrain[y, x], ore[y, x] = 1, 0
            know = stub_knowledge.sync_tiles(know, terrain, ore, [(x, y)], True)
            know = stub_knowledge.learn_burn(know, tile, burn)
            state = replace(state, terrain=terrain, ore=ore)
            events.append(dict(e="dig", pos=[x, y], terrain=":", ticks=ticks, fuel=fuel, burn=burn))
            if ore_id:
                pickup = tuple(int(i == ore_id) for i in range(1, len(C.ORE_GLYPHS) + 1))
                rig = replace(rig, cargo=tuple(a + b for a, b in zip(rig.cargo, pickup)))
                ledger = replace(ledger, ore_mined=tuple(a + b for a, b in zip(ledger.ore_mined, pickup)))
                events.append(dict(e="pickup", pos=[x, y], ore=C.ORE_GLYPHS[ore_id - 1], mass=C.ORE_MASS[ore_id - 1]))
        else:
            events.append(dict(e="move", pos=[x, y], ticks=ticks, fuel=fuel))
        rig = replace(rig, x=x, y=y, fuel=rig.fuel - fuel)
        ledger = replace(ledger, fuel_burned=ledger.fuel_burned + fuel)
        state = replace(state, rig=rig, tick=state.tick + ticks, know=know, ledger=ledger,
                        max_depth=max(state.max_depth, y))
        executed += 1
        if y == prof.depot_row:
            credits, _, lines = stub_market.sell(state.world.rules.price, rig.cargo, ZEROS)
            for line in lines:
                ore_id = C.ORE_GLYPHS.index(line["ore"]) + 1
                know = stub_knowledge.learn_price(know, ore_id, state.world.rules.price[ore_id-1])
            events.extend((dict(e="arrive", pos=[x, y]), dict(e="sell", market="depot", lines=lines, credits=credits)))
            state = replace(state, rig=replace(rig, credits=rig.credits + credits, cargo=ZEROS),
                            know=know,
                            ledger=replace(ledger, credits_earned=ledger.credits_earned + credits,
                                           ore_sold=tuple(a+b for a,b in zip(ledger.ore_sold, rig.cargo))))
            state = replace(state, outcome="arrived")
        if state.config.variant == "fog":
            know, _ = stub_knowledge.reveal_passive(state.know, state.terrain, state.ore, x, y, C.PASSIVE_R[rig.tiers[4]])
            state = replace(state, know=know)
        if state.outcome == "arrived":
            return state, executed, None
        if state.tick == state.config.tick_budget:
            return state, executed, None
    return state, executed, None


def primitive_step(state: GameState, direction: Direction) -> tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]:
    if state.outcome != "running":
        raise ValueError("primitive requires a running state")
    events = []
    next_state, _, stop = _moves(state, direction, events)
    refusals = {"blocked": "out_of_bounds", "unexpected_terrain": "keel", "fuel_low": "insufficient_fuel",
                "budget": "budget", "hold_full": "hold_full", None: None}
    return next_state, tuple(events), refusals[stop]


def _stranded(state: GameState) -> bool:
    rig = state.rig
    prof = C.profile(state.config.profile)
    if (rig.y == 0 and prof.base_x[0] <= rig.x <= prof.base_x[1]) or rig.items[0] or rig.items[3]:
        return False
    candidate = False
    for dx, dy in C.DIRECTION_OFFSETS.values():
        x, y = rig.x + dx, rig.y + dy
        if not (0 <= x < prof.width and 0 <= y < prof.height):
            continue
        tile = int(state.terrain[y, x])
        if tile == 9 or C.heat_level(y, prof) - rig.tiers[3] >= 2:
            continue
        candidate = True
        need = (C.OPEN_MOVE_FUEL if tile in (1, 10, 11) else
                C.dig_fuel(state.know.burn_hi[C.burn_slot(tile)], tile, rig.bit_active))
        if rig.fuel >= need:
            return False
    return candidate


def step(state: GameState, action: Action | None) -> tuple[GameState, ReplyFull]:
    before = state
    events = []
    preview = None
    learned = {}
    act = interruption = error = None
    executed = 0
    if state.outcome != "running":
        error = "episode_over"
    else:
        state = replace(state, calls=state.calls + 1)
        if validate_action(action, state.config) is not None:
            state = replace(state, invalid_streak=state.invalid_streak + 1)
            error = "bad_action"
        else:
            state = replace(state, invalid_streak=0)
            act = action["type"]
            if act == "moves" and (state.config.action_set == "macro" or len(action["seq"]) == 1):
                state, executed, interruption = _moves(state, action["seq"], events)
            elif act in ("move_to", "return_to_base") and state.config.action_set == "macro":
                if "plan_id" in action:
                    plan = state.plan
                    if (plan is None or plan.plan_id != action["plan_id"] or
                            plan.tick != state.tick or plan.know_rev != state.know_rev):
                        error = "stale_plan"
                    else:
                        state, executed, interruption = _moves(replace(state, plan=None), plan.seq, events)
                else:
                    target = ((int(action["x"]), int(action["y"])) if act == "move_to"
                              else C.profile(state.config.profile).spawn)
                    estimate = plan_path(knowledge_view(state), target, action.get("objective", "fuel"),
                                         action.get("avoid_flagged", True))
                    if estimate is None:
                        error = "unreachable"
                    elif action.get("confirm", False):
                        state, executed, interruption = _moves(state, estimate["seq"], events)
                    else:
                        plan = Plan(f"p-{state.calls:04d}", estimate["seq"], state.tick, state.know_rev)
                        state = replace(state, plan=plan)
                        preview = dict(ok=True, kind="preview", plan_id=plan.plan_id, **estimate)
            elif act == "buy" and action["item"] == "hold":
                prof, rig = C.profile(state.config.profile), state.rig
                tier = rig.tiers[2] + 1
                prices = prof.tier_price[2]
                if len(prices) == 1:
                    error = "not_available"
                elif not _base(knowledge_view(state)):
                    error = "not_at_base"
                elif tier >= len(prices):
                    error = "tier_max"
                elif rig.credits < prices[tier]:
                    error = "insufficient_credits"
                elif state.tick + C.BUY_TICKS > state.config.tick_budget:
                    error = "budget"
                else:
                    cost = prices[tier]
                    tiers = (*rig.tiers[:2], tier, *rig.tiers[3:])
                    state = replace(state, tick=state.tick + C.BUY_TICKS,
                                    rig=replace(rig, tiers=tiers, credits=rig.credits - cost),
                                    ledger=replace(state.ledger, credits_spent=state.ledger.credits_spent + cost))
                    events.append(dict(e="buy", item="hold", qty=1, cost=cost, tier=tier))
            elif act == "scan":
                if state.rig.fuel < C.SCAN_FUEL:
                    error = "insufficient_fuel"
                elif state.tick + C.SCAN_TICKS > state.config.tick_budget:
                    error = "budget"
                else:
                    state = replace(state, tick=state.tick + C.SCAN_TICKS,
                                    rig=replace(state.rig, fuel=state.rig.fuel - C.SCAN_FUEL),
                                    ledger=replace(state.ledger, fuel_burned=state.ledger.fuel_burned + C.SCAN_FUEL))
                    if C.heat_level(state.rig.y, C.profile(state.config.profile)) > state.rig.tiers[3]:
                        raw = state.world.rules.heat_rate
                        damage = C.armour(raw, state.rig.tiers[1])
                        applied = min(C.SCAN_TICKS, (state.rig.hull + damage - 1) // damage)
                        lost = min(state.rig.hull, applied * damage)
                        hp = state.rig.hull - lost
                        if state.know.heat_rate_seen != raw:
                            learned["heat_rate"] = raw
                        events.append(dict(e="heat", y=state.rig.y, ticks=applied, raw_rate=raw, dmg=lost))
                        state = replace(state, rig=replace(state.rig, hull=hp),
                                        know=replace(state.know, heat_rate_seen=raw),
                                        ledger=replace(state.ledger, hull_lost=state.ledger.hull_lost + lost),
                                        outcome="running" if hp else "destroyed")
                    if state.outcome == "running":
                        state = replace(state, scan_index=state.scan_index + 1)
                        events.append(dict(e="scan", tiles_read=0, positive=0, revealed=0))
            elif act == "jettison":
                amounts = tuple(action["items"].get(g, 0) for g in C.ORE_GLYPHS)
                cargo = tuple(a-b for a,b in zip(state.rig.cargo, amounts))
                if min(cargo) < 0:
                    error = "insufficient_cargo"
                elif state.tick + C.JETTISON_TICKS > state.config.tick_budget:
                    error = "budget"
                else:
                    lost = tuple(a+b for a,b in zip(state.ledger.ore_jettisoned, amounts))
                    state = replace(state, tick=state.tick+C.JETTISON_TICKS,
                                    rig=replace(state.rig, cargo=cargo), ledger=replace(state.ledger, ore_jettisoned=lost))
                    events.append(dict(e="jettison",items=dict(action["items"])))
            elif act == "end_run":
                state = replace(state, outcome="abandoned")
            else:
                error = "not_available"
        if state.outcome == "running":
            if state.invalid_streak >= C.INVALID_STREAK_MAX:
                state = replace(state, outcome="invalid_streak")
            elif _stranded(state):
                state = replace(state, outcome="stranded")
            elif state.tick >= state.config.tick_budget or error == "budget" or interruption == "budget":
                state = replace(state, outcome="timeout")
            elif state.calls >= state.config.call_cap:
                state = replace(state, outcome="call_cap")
        if state.outcome not in {"running", "arrived"} and any(state.rig.cargo):
            lost = tuple(a + b for a, b in zip(state.ledger.ore_lost, state.rig.cargo))
            state = replace(state, rig=replace(state.rig, cargo=ZEROS),
                            ledger=replace(state.ledger, ore_lost=lost))
        if state.outcome != "running":
            state = replace(state, plan=None)
            if preview is not None:
                preview.update(end=dict(e="end", outcome=state.outcome),
                               cargo_lost={g:n for g,n in zip(C.ORE_GLYPHS, before.rig.cargo) if n})
            events.append(dict(e="end", outcome=state.outcome))
        elif state.tick != before.tick:
            state = replace(state, plan=None)
        if before.know.burn_hi != state.know.burn_hi or before.know.burn_lo != state.know.burn_lo:
            learned["burn"] = {":": state.know.burn_lo[0]}
        if any(before.know.price_lo[i] != state.know.price_lo[i] or before.know.price_hi[i] != state.know.price_hi[i]
               for i in range(6)):
            learned["price"] = {line["ore"]: state.world.rules.price[C.ORE_GLYPHS.index(line["ore"])]
                                for e in events if e["e"] == "sell" for line in e["lines"]
                                if before.know.price_lo[C.ORE_GLYPHS.index(line["ore"])] !=
                                   before.know.price_hi[C.ORE_GLYPHS.index(line["ore"])]}
        if learned or (state.know is not before.know and not np.array_equal(before.know.terrain_k, state.know.terrain_k)):
            state = replace(state, know_rev=state.know_rev + 1)
    if preview is not None:
        return state, preview
    revealed = 0
    if before.know is not state.know:
        revealed = int(np.count_nonzero((before.know.terrain_k == 0) & (state.know.terrain_k != 0)))
    return state, dict(ok=error is None, kind="result", action=act, executed=executed,
                       interrupted=interruption, d=state_delta(before, state), events=events,
                       learned=learned, revealed_tiles=revealed, error=error)


def haul(state: GameState) -> int:
    return state.rig.credits if state.outcome == "arrived" else 0


def decode_obs(obs: Obs) -> KnowledgeView:
    """SHIM(E3): decode public fixture frames without a dependency on the engine."""
    prof = C.profile(obs["profile"])
    status = obs["status"]
    terrain = np.array([[C.TERRAIN_GLYPHS.index(g) for g in row] for row in obs["known_terrain"]],
                       dtype=np.uint8)
    shape = prof.height, prof.width
    if terrain.shape != shape:
        raise ValueError("observation geometry disagrees with profile")
    ore = np.zeros(shape, dtype=np.uint8)
    positive = np.zeros(shape, dtype=np.uint16)
    total = np.zeros(shape, dtype=np.uint16)
    for x, y, glyph in obs["ores"]:
        ore[y, x] = C.ORE_GLYPHS.index(glyph) + 1
    for y, row in obs["scan_tot"].items():
        total[int(y)] = row
    for x, y, pos, num in obs["hz"]:
        if not 0 < pos <= num or num != total[y, x]:
            raise ValueError("inconsistent positive reading")
        positive[y, x] = pos
    if np.any((terrain == 0) & ((ore != 0) | (total != 0))):
        raise ValueError("unknown terrain contains observations")
    prices = [status["prices"][g] for g in C.ORE_GLYPHS]
    burns = [status["burn"][g] for g in C.TERRAIN_GLYPHS[2:8]]
    damage = tuple(-1 if status["damage_seen"][k] is None else status["damage_seen"][k]
                   for k in ("gas", "cave"))
    heat = status["heat_rate_seen"]
    know = Knowledge(terrain, ore, positive, total, *zip(*prices), *zip(*burns),
                     damage, -1 if heat is None else heat)
    rig = Rig(*status["pos"], status["fuel"], status["hull"], status["credits"],
              tuple(status["cargo"][g] for g in C.ORE_GLYPHS), tuple(status["tiers"][k] for k in C.LINES),
              sum(1 << C.BITS.index(bit) for bit in status["bits"]["owned"]), C.BITS.index(status["bits"]["active"]),
              tuple(status["items"][k] for k in C.ITEMS))
    kv = KnowledgeView(prof.name, prof.width, prof.height, obs["variant"], obs["mode"], know, rig,
                       status["tick"], status["tick_budget"], status["calls_used"], status["call_cap"],
                       tuple(status["sold_surface"][g] for g in C.ORE_GLYPHS), status["outcome"])
    if "view" in obs:
        radius = int(obs["view"].split(" r=", 1)[1].split(" ", 1)[0])
        fmt = "ascii_json"
    else:
        radius = max(max(abs(x - rig.x), abs(y - rig.y)) for x, y, *_ in obs["view_tiles"])
        fmt = "json"
    if render(kv, fmt, radius) != {**obs, "last_receipt": None}:
        raise ValueError("inconsistent observation")
    return kv


def plan_path(kv: KnowledgeView, target: tuple[int, int], objective: Literal["fuel", "ticks"] = "fuel",
              avoid_flagged: bool = True) -> PlanEstimate | None:
    """SHIM(E4): route over known open space in the wave-0 fixture backend."""
    origin = (kv.rig.x, kv.rig.y)
    frontier = deque([origin])
    parents = {origin: None}
    while frontier:
        pos = frontier.popleft()
        if pos == target:
            break
        for direction in "DLRU":
            dx, dy = C.DIRECTION_OFFSETS[direction]
            x, y = pos[0] + dx, pos[1] + dy
            if (x, y) in parents or not (0 <= x < kv.width and 0 <= y < kv.height):
                continue
            if kv.know.terrain_k[y, x] not in (1, 10, 11):
                continue
            parents[x, y] = pos, direction
            frontier.append((x, y))
    else:
        return None
    reverse = []
    pos = target
    while pos != origin:
        pos, direction = parents[pos]
        reverse.append(direction)
    seq = "".join(reversed(reverse))
    mass = C.cargo_mass(kv.rig.cargo)
    ticks = len(seq) + seq.count("U") * C.lift_ticks(mass)
    fuel = len(seq) + seq.count("U") * C.lift_fuel(mass)
    warnings = []
    if fuel > kv.rig.fuel:
        warnings.append("fuel_upper_exceeds_current")
    if kv.tick + ticks > kv.tick_budget:
        warnings.append("budget")
    return dict(target=list(target), steps=len(seq), seq=seq, est_ticks={"lo":ticks, "hi":ticks},
                est_fuel={"lo":fuel, "mid":fuel, "hi":fuel}, est_heat_dmg={"lo":0, "hi":0},
                unknown_tiles=0, flagged_tiles=0, ore_on_path={}, mass_after=mass, warnings=warnings)


def probe_truth(state: GameState, seq: str) -> ProbeTruth:
    """Use exact open-space return fuel and the actual cargo/flags on fixture maps."""
    kv = knowledge_view(state)
    prices = state.world.rules.price
    value = sum(C.unit_price(price, k) for price, held, sold in zip(prices, kv.rig.cargo, kv.sold_surface)
                for k in range(sold, sold + held))
    x, y = kv.rig.x, kv.rig.y
    hit = 0
    for direction in seq:
        dx, dy = C.DIRECTION_OFFSETS[direction]
        x, y = x + dx, y + dy
        if not (0 <= x < kv.width and 0 <= y < kv.height):
            break
        hit |= int(bool(state.hazard[y, x]))
    prof = C.profile(kv.profile)
    # Open fixture worlds have no obstructions. Stop at the first base tile.
    truth_view = replace(kv, know=replace(kv.know, terrain_k=state.terrain))
    options = [plan_path(truth_view, (x, 0)) for x in range(prof.base_x[0], prof.base_x[1] + 1)]
    fuel = min((p["est_fuel"]["mid"] for p in options if p is not None), default=None)
    return dict(fuel_to_surface=fuel, fuel_reason="no_route" if fuel is None else None,
                hazard_on_path=hit, hold_value=value)
