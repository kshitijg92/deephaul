"""Immutable DeepHaul episode transitions and public views."""

from dataclasses import asdict, replace
from typing import Literal, Unpack, cast

import numpy as np

from deephaul.schemas.validate import validate, validate_action

from . import constants as C
from . import knowledge, macros, market, physics
from .observe import decode_obs, render
from .physics import primitive_step
from .scoring import haul
from .state import GameState, GameState03, Ledger, World
from .types import (
    Action, Config, ConfigOverrides, Direction, KnowledgeView, Mode, Obs, ObsFormat,
    PlanEstimate, ProbeTruth, ReplyFull, Rig, SchemaError, Variant, KnowledgeView03,
)
from .wire import state_delta
from .worldgen import generate_world


__all__ = (
    "make_config", "generate_world", "initial_state", "reset", "step", "primitive_step",
    "observe", "knowledge_view", "haul", "probe_truth", "render", "decode_obs", "plan_path",
)

_EMPTY_CARGO = (0,) * len(C.ORE_GLYPHS)


def make_config(mode: Mode = "haul", variant: Variant = "fog", **overrides: Unpack[ConfigOverrides]) -> Config:
    prof = C.profile(overrides.get("profile", "default"))
    ticks, calls = prof.budgets[mode == "sprint"]
    fields = asdict(Config(mode=mode, variant=variant, tick_budget=ticks, call_cap=calls))
    fields.update(overrides)
    try:
        validate("config", fields)
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    for key in ("tick_budget", "call_cap", "view_radius"):
        fields[key] = int(fields[key])
    return Config(**fields)


def initial_state(world: World, config: Config, *, rig: Rig | None = None,
                  terrain: np.ndarray | None = None, ore: np.ndarray | None = None,
                  hazard: np.ndarray | None = None, tick: int = 0,
                  sold_surface: tuple[int, ...] | None = None) -> GameState:
    prof = C.profile(config.profile)
    if rig is None:
        rig = Rig(*prof.spawn, prof.start_fuel, prof.start_hull, prof.start_credits,
                  _EMPTY_CARGO, (0,) * len(C.LINES), 1, 0, (0,) * len(C.ITEMS))
    terrain = world.terrain0 if terrain is None else terrain
    ore = world.ore0 if ore is None else ore
    hazard = world.hazard0 if hazard is None else hazard
    know = knowledge.initial_knowledge(terrain, ore, rig, config)
    ledger = Ledger(0, 0, 0, 0, 0, 0, 0, _EMPTY_CARGO, _EMPTY_CARGO,
                    _EMPTY_CARGO, _EMPTY_CARGO, _EMPTY_CARGO)
    # dh-0.3 counts recall uses in a GameState subclass; dh-0.2.1 states are unchanged.
    cls = GameState if C.recall_cap(config.rules_version) is None else GameState03
    return cls(config, world, terrain, ore, hazard, rig, know, 0,
               _EMPTY_CARGO if sold_surface is None else sold_surface,
               tick, 0, 0, 0, rig.y, "running", None, ledger)


def reset(seed: int, config: Config) -> GameState:
    return initial_state(generate_world(seed, config), config)


def knowledge_view(state: GameState) -> KnowledgeView:
    cfg = state.config
    prof = C.profile(cfg.profile)
    view = (cfg.profile, prof.width, prof.height, cfg.variant, cfg.mode, state.know, state.rig,
            state.tick, cfg.tick_budget, state.calls, cfg.call_cap, state.sold_surface, state.outcome)
    if isinstance(state, GameState03):
        return KnowledgeView03(*view, state.recalls_used)
    return KnowledgeView(*view)


def observe(state: GameState, fmt: ObsFormat | None = None) -> Obs:
    return render(knowledge_view(state), fmt or state.config.obs_format, state.config.view_radius)


def plan_path(kv: KnowledgeView, target: tuple[int, int], objective: Literal["fuel", "ticks"] = "fuel",
              avoid_flagged: bool = True) -> PlanEstimate | None:
    # Coordinate-free replay and stored-ID commits never load the router.
    from .pathing import plan_path as route
    return route(kv, target, objective, avoid_flagged)


def step(state: GameState, action: Action | None) -> tuple[GameState, ReplyFull]:
    if state.outcome != "running":
        return physics.finish_action(state, state, None, state_delta=state_delta)
    valid = action is not None and validate_action(action, state.config) is None
    counted = replace(state, calls=state.calls + 1,
                      invalid_streak=0 if valid else state.invalid_streak + 1)
    if not valid:
        return physics.finish_action(state, counted, None, state_delta=state_delta, error="bad_action")

    kind = action["type"]
    if kind in ("moves", "move_to", "return_to_base"):
        ready, seq, preview, error = macros.prepare_macro(counted, action, knowledge_view, plan_path)
        if seq is None:
            return physics.finish_action(state, ready, kind, state_delta=state_delta, preview=preview, error=error)
        after, events, stop, executed = macros.execute(ready, seq, primitive_step)
        return physics.finish_action(state, after, kind, state_delta=state_delta,
                                     events=events, interrupted=stop, executed=executed)
    after, events, error = physics.nonmovement(counted, action, knowledge)
    return physics.finish_action(state, after, kind, state_delta=state_delta, events=events, error=error)


def _fuel_to_surface(state: GameState) -> tuple[int | None, Literal["bound", "no_route"] | None]:
    prof = C.profile(state.config.profile)
    if market.at_base(state, prof):
        return 0, None
    limit = 16 * prof.width * prof.height
    # Give the copy enough resources for the entire bounded simulation, including
    # lift at maximum hold mass, cave impacts, falls, and heat on every tick.
    hold = prof.tier_value[2][state.rig.tiers[2]]
    bit = state.rig.bit_active
    fuel = max(C.dig_fuel(hi, tile, bit) for tile, (_, hi) in enumerate(C.BURN_RANGE, 2))
    fuel += C.lift_fuel(hold)
    ticks = max(C.BIT_TICKS[bit]) + C.lift_ticks(hold) + C.FALL_MAX
    damage = max(C.GAS_DMG_RANGE[1], C.CAVE_DMG_RANGE[1] + C.FALL_MAX * C.FALL_DMG)
    damage += ticks * C.HEAT_RATE_RANGE[1]
    copy = replace(state, outcome="running", plan=None,
                   config=replace(state.config, tick_budget=state.tick + limit * ticks),
                   rig=replace(state.rig, fuel=limit * fuel, hull=1 + limit * damage))
    if state.outcome == "destroyed":
        # A fatal primitive skips passive light. Restore it on the revived copy.
        rig = copy.rig
        know, _ = knowledge.reveal_passive(copy.know, copy.terrain, copy.ore,
                                           rig.x, rig.y, C.PASSIVE_R[rig.tiers[4]])
        copy = replace(copy, know=know)
    remaining = limit
    for _ in range(128):
        route = plan_path(knowledge_view(copy), prof.spawn)
        if route is None:
            return None, "no_route"
        for direction in route["seq"]:
            copy, events, refusal = primitive_step(copy, cast(Direction, direction))
            if refusal is not None:
                break
            remaining -= 1
            if market.at_base(copy, prof):
                return copy.ledger.fuel_burned - state.ledger.fuel_burned, None
            if remaining == 0:
                return None, "bound"
            if copy.outcome == "arrived":
                copy = replace(copy, outcome="running")
                break
            if any(event["e"] in ("gas", "cave") for event in events):
                break
    return None, "bound"


def probe_truth(state: GameState, seq: str) -> ProbeTruth:
    if not isinstance(seq, str) or len(seq) > 12 or any(d not in C.DIRECTION_OFFSETS for d in seq):
        raise ValueError("probe seq must be 0 to 12 UDLR directions")
    x, y = state.rig.x, state.rig.y
    height, width = state.hazard.shape
    hit: Literal[0, 1] = 0
    for direction in seq:
        dx, dy = C.DIRECTION_OFFSETS[direction]
        x, y = x + dx, y + dy
        if not (0 <= x < width and 0 <= y < height):
            break
        if state.hazard[y, x]:
            hit = 1
            break
    value, _, _ = market.sell(state.world.rules.price, state.rig.cargo, state.sold_surface)
    fuel, reason = _fuel_to_surface(state)
    return dict(fuel_to_surface=fuel, fuel_reason=reason, hazard_on_path=hit, hold_value=value)
