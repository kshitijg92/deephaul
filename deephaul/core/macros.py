"""Route preparation and execution. The caller owns the single action call."""

from collections.abc import Callable
from dataclasses import replace
from typing import cast

from .constants import profile
from .state import GameState, Plan, PrimitiveFn
from .types import (Commit, Direction, Error, Event, Interrupt, KnowledgeView, Moves,
                    MoveTo, Objective, PlanEstimate, Preview, PrimitiveRefusal, ReturnToBase)


_INTERRUPTS: dict[PrimitiveRefusal, Interrupt] = {
    "out_of_bounds": "blocked", "keel": "unexpected_terrain", "heat_lock": "heat_lock",
    "hold_full": "hold_full", "insufficient_fuel": "fuel_low", "budget": "budget",
}


def execute(state: GameState, seq: str, primitive_fn: PrimitiveFn
            ) -> tuple[GameState, tuple[Event, ...], Interrupt | None, int]:
    events: list[Event] = []
    executed = 0
    for direction in seq:
        state, step_events, refusal = primitive_fn(state, cast(Direction, direction))
        if refusal is not None:
            return state, tuple(events), _INTERRUPTS[refusal], executed
        executed += 1
        events.extend(step_events)
        if any(event["e"] in ("gas", "cave") for event in step_events):
            return state, tuple(events), "hazard_damage", executed
        if state.outcome != "running" or state.tick == state.config.tick_budget:
            break
    return state, tuple(events), None, executed


def prepare_macro(state: GameState, action: Moves | MoveTo | ReturnToBase | Commit,
                  view: Callable[[GameState], KnowledgeView],
                  plan_path: Callable[[KnowledgeView, tuple[int, int], Objective, bool], PlanEstimate | None]
                  ) -> tuple[GameState, str | None, Preview | None, Error | None]:
    """Resolve a validated submission after its call increment. Empty seq is executable."""
    if action["type"] == "moves":
        if state.config.action_set == "primitive" and len(action["seq"]) > 1:
            return state, None, None, "not_available"
        return state, action["seq"], None, None
    if state.config.action_set == "primitive":
        return state, None, None, "not_available"
    if "plan_id" in action:
        plan = state.plan
        if (plan is None or plan.plan_id != action["plan_id"] or
                plan.tick != state.tick or plan.know_rev != state.know_rev):
            return state, None, None, "stale_plan"
        return replace(state, plan=None), plan.seq, None, None

    target = ((int(action["x"]), int(action["y"])) if action["type"] == "move_to"
              else profile(state.config.profile).spawn)
    estimate = plan_path(view(state), target, action.get("objective", "fuel"),
                         action.get("avoid_flagged", True))
    if estimate is None:
        return state, None, None, "unreachable"
    if action.get("confirm", False):
        return state, estimate["seq"], None, None
    plan = Plan(f"p-{state.calls:04d}", estimate["seq"], state.tick, state.know_rev)
    preview: Preview = dict(ok=True, kind="preview", plan_id=plan.plan_id, **estimate)
    return replace(state, plan=plan), None, preview, None
