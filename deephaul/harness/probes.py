"""Calibration probes for the trusted step and controller parents."""

from __future__ import annotations

from dataclasses import replace
from decimal import Context, Decimal, localcontext
from math import log
from typing import TYPE_CHECKING, Literal, TypedDict

# SHIM(V1): use the schema module's C0 codec binding until T20 includes E-018.
from deephaul.schemas.validate import strict_loads

if TYPE_CHECKING:
    from dh_api.obs import KnowledgeView
    from dh_api.types import Obs, PlanEstimate, Question, RulesProfile


Track = Literal["step", "controller"]
_AnswerNumber = int | float | Decimal
_QUESTIONS: tuple[Question, ...] = ("fuel_to_surface", "p_hazard", "hold_value")
_RING_ORES = "aqn"


class ProbePayload(TypedDict):
    schema: Literal["deephaul.probe/0.2"]
    seq: str
    questions: list[Question]


class RecordedProbeAnswer(TypedDict):
    fuel_to_surface: _AnswerNumber | None
    p_hazard: _AnswerNumber | None
    hold_value: _AnswerNumber | None


class ProbeTruth(TypedDict):
    fuel_to_surface: int | None
    fuel_reason: Literal["no_route", "bound"] | None
    hazard_on_path: Literal[0, 1]
    hold_value: int


class ProbeScores(TypedDict):
    fuel_rel_err: float | None
    brier: float
    log_loss: float
    value_rel_err: float
    malformed: list[Question]


def due(previous_tick: int, new_tick: int, calls: int, running: bool, track: Track) -> bool:
    if track not in ("step", "controller"):
        raise ValueError("unknown track")
    if not running or calls <= 0:
        return False
    if track == "step":
        return calls % 20 == 0
    return new_tick // 150 > previous_tick // 150


def _nearest_plan(kv: KnowledgeView, candidates: list[tuple[int, int, int, str]],
                  *, avoid_flagged: bool) -> PlanEstimate | None:
    from dh_api.local_preview import plan_path

    best = best_key = None
    for distance, y, x, _ in candidates:
        # Manhattan distance bounds the length of any preview to this tile.
        if best_key is not None and (distance, y, x) >= best_key:
            break
        plan = plan_path(kv, (x, y), objective="fuel", avoid_flagged=avoid_flagged)
        if plan is not None:
            key = (plan["steps"], y, x)
            if best_key is None or key < best_key:
                best, best_key = plan, key
    return best


def choose_seq(obs: Obs) -> str:
    from dh_api.obs import decode_obs

    kv = decode_obs(obs)
    x, y = kv.rig.x, kv.rig.y
    ores = sorted((abs(ox - x) + abs(oy - y), oy, ox, ore) for ox, oy, ore in obs["ores"])
    nearby = [(distance, oy, ox, ore) for distance, oy, ox, ore in ores
              if ore in _RING_ORES and max(abs(ox - x), abs(oy - y)) <= 2]
    plan = _nearest_plan(kv, nearby, avoid_flagged=False)
    if plan is None:
        plan = _nearest_plan(kv, ores, avoid_flagged=True)
    if plan is not None:
        return plan["seq"][:12]
    return "D" * min(8, kv.height - 1 - y)


def build_payload(seq: str) -> ProbePayload:
    if not isinstance(seq, str) or len(seq) > 12 or any(direction not in "UDLR" for direction in seq):
        raise ValueError("probe seq must be 0 to 12 UDLR directions")
    return {"schema": "deephaul.probe/0.2", "seq": seq, "questions": list(_QUESTIONS)}


def _answer_number(value: object, maximum: int | None = None) -> int | Decimal | None:
    if type(value) is int or isinstance(value, Decimal) and value.is_finite():
        if value >= 0 and (maximum is None or value <= maximum):
            return value
    return None


def parse_answer(raw: str | None) -> RecordedProbeAnswer | None:
    if raw is None:
        return None
    try:
        data = strict_loads(raw)
    except (ValueError, RecursionError, ArithmeticError):
        return None
    if not isinstance(data, dict):
        return None
    return {
        "fuel_to_surface": _answer_number(data.get("fuel_to_surface")),
        "p_hazard": _answer_number(data.get("p_hazard"), 1),
        "hold_value": _answer_number(data.get("hold_value")),
    }


def _relative_error(estimate: _AnswerNumber | None, actual: int, floor: int) -> float:
    scale = max(actual, floor)
    if estimate is None or estimate >= actual + scale:
        return 1.0
    if isinstance(estimate, Decimal):
        # Preserve small differences from integer truth before rounding to binary64.
        with localcontext(Context(prec=34)):
            return float(abs(estimate - actual) / scale)
    return abs(estimate - actual) / scale


def score(answers: RecordedProbeAnswer | None, truth: ProbeTruth) -> ProbeScores:
    if answers is None:
        answers = {"fuel_to_surface": None, "p_hazard": None, "hold_value": None}
    p = answers["p_hazard"]
    if p is None:
        brier, likelihood = 1.0, 0.01
    else:
        p = float(p)
        actual = truth["hazard_on_path"]
        brier = (p - actual) ** 2
        clipped = min(0.99, max(0.01, p))
        likelihood = clipped if actual else 1 - clipped
    fuel = truth["fuel_to_surface"]
    return {
        "fuel_rel_err": None if fuel is None else _relative_error(answers["fuel_to_surface"], fuel, 10),
        "brier": brier,
        "log_loss": -log(likelihood),
        "value_rel_err": _relative_error(answers["hold_value"], truth["hold_value"], 50),
        "malformed": [key for key in _QUESTIONS if answers[key] is None],
    }


def _positions(x: int, y: int, seq: str):
    from dh_api.constants import DIRECTION_OFFSETS

    for direction in seq:
        dx, dy = DIRECTION_OFFSETS[direction]
        x, y = x + dx, y + dy
        yield x, y


def _prior_fuel(kv: KnowledgeView, prof: RulesProfile) -> int | None:
    from dh_api.constants import OPEN_MOVE_FUEL
    from dh_api.local_preview import plan_path
    from dh_api.public_rules import BURN_RANGE

    base_lo, base_hi = prof.base_x
    if kv.rig.y == 0 and base_lo <= kv.rig.x <= base_hi:
        return 0
    burn_lo, burn_hi = zip(*BURN_RANGE)
    prior = replace(kv, know=replace(kv.know, burn_lo=burn_lo, burn_hi=burn_hi))
    route = plan_path(prior, prof.spawn, objective="fuel", avoid_flagged=True)
    if route is None:
        return None
    for steps, (x, y) in enumerate(_positions(kv.rig.x, kv.rig.y, route["seq"]), 1):
        if y == 0 and base_lo <= x <= base_hi:
            # From the first base tile the preview finishes across the base row.
            return route["est_fuel"]["mid"] - (route["steps"] - steps) * OPEN_MOVE_FUEL
    return route["est_fuel"]["mid"]


def _prior_hazard(kv: KnowledgeView, prof: RulesProfile, obs: Obs, seq: str) -> float:
    from dh_api.public_rules import HAZARD_MIN_ROW, RING_DIST, cave_ppm, gas_ppm, ring_permille

    ring_ores = [(x, y) for x, y, ore in obs["ores"] if ore in _RING_ORES]
    vent = next(((lo, hi) for name, lo, hi in prof.bands if name == "vent"), (0, 0))
    ring_radius = RING_DIST[-1]
    no_hazard = 1.0
    visited = set()
    for x, y in _positions(kv.rig.x, kv.rig.y, seq):
        if not (0 <= x < kv.width and 0 <= y < kv.height):
            break
        if (x, y) in visited:
            continue
        visited.add((x, y))
        if (not HAZARD_MIN_ROW <= y < prof.depot_row or vent[0] <= y <= vent[1]
                or not 2 <= kv.know.terrain_k[y, x] <= 7 or kv.know.ore_k[y, x]):
            continue
        if any(max(abs(x - ox), abs(y - oy)) <= ring_radius for ox, oy in ring_ores):
            p = ring_permille(100, 100) / 1000
        else:
            p = (gas_ppm(y, 100, kv.height) + cave_ppm(y, 100, kv.height)) / 1_000_000
        no_hazard *= 1 - p
    return 1 - no_hazard


def prior_forecast(obs: Obs, payload: ProbePayload) -> RecordedProbeAnswer:
    """Produce the public prior half of the parents' paired forecast provider."""
    from dh_api.obs import decode_obs
    from dh_api.public_rules import PRICE_RANGE, profile, unit_price

    kv = decode_obs(obs)
    prof = profile(kv.profile)
    # Doubling the mean price preserves half-credit means until per-unit rounding.
    hold_value = sum(unit_price(lo + hi, sold + i) // 2
                     for (lo, hi), count, sold in zip(PRICE_RANGE, kv.rig.cargo, kv.sold_surface, strict=True)
                     for i in range(count))
    return {
        "fuel_to_surface": _prior_fuel(kv, prof),
        "p_hazard": _prior_hazard(kv, prof, obs, payload["seq"]),
        "hold_value": hold_value,
    }
