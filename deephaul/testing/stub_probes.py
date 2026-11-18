"""Trusted-parent probe fixtures. The isolated runner receives only its public frame."""
from decimal import Decimal
from math import log
from typing import get_args

from deephaul.core.canon import strict_loads
from deephaul.core.types import Obs, ProbePayload, ProbeScores, ProbeTruth, Question, RecordedProbeAnswer, Track

QUESTIONS = get_args(Question)


def due(previous_tick: int, new_tick: int, calls: int, running: bool, track: Track) -> bool:
    if track not in ("step", "controller"):
        raise ValueError("unknown track")
    return running and calls > 0 and (calls % 20 == 0 if track == "step" else new_tick//150 > previous_tick//150)


def choose_seq(obs: Obs) -> str:
    # The two ore-bearing recorded positions have explicit public routing answers.
    if obs["profile"] == "tiny-route-merge" and obs["status"]["pos"] == [1,2]:
        return "R"
    if obs["profile"] == "default" and obs["status"]["pos"] == [24,55]:
        return "RRU"
    return "D" * min(8, len(obs["known_terrain"]) - 1 - obs["status"]["pos"][1])


def build_payload(seq: str) -> ProbePayload:
    if len(seq) > 12 or any(d not in "UDLR" for d in seq):
        raise ValueError("invalid probe route")
    return dict(schema="deephaul.probe/0.2", seq=seq, questions=list(QUESTIONS))


def parse_answer(raw: str | None) -> RecordedProbeAnswer | None:
    if raw is None:
        return None
    try:
        data = strict_loads(raw)
    except (ValueError, RecursionError, ArithmeticError):
        return None
    if not isinstance(data, dict):
        return None
    result = {}
    for key in QUESTIONS:
        value = data.get(key)
        valid = type(value) in (Decimal, int) and value >= 0 and (key != "p_hazard" or value <= 1)
        result[key] = value if valid else None
    return result


def score(answers: RecordedProbeAnswer | None, truth: ProbeTruth) -> ProbeScores:
    answers = answers or dict.fromkeys(QUESTIONS)
    p, actual = answers["p_hazard"], truth["hazard_on_path"]
    def relative(key, floor):
        actual, estimate = truth[key], answers[key]
        if actual is None:
            return None
        if estimate is None or estimate >= actual + max(actual, floor):
            return 1
        return min(1, float(abs(estimate-actual) / max(actual, floor)))
    p = None if p is None else float(p)
    clipped = 0.01 if p is None else min(0.99, max(0.01, p))
    likelihood = clipped if actual or p is None else 1-clipped
    return dict(fuel_rel_err=relative("fuel_to_surface", 10), brier=1 if p is None else (p-actual)**2,
                log_loss=-log(likelihood), value_rel_err=relative("hold_value", 50),
                malformed=[k for k in QUESTIONS if answers[k] is None])


def forecasts(obs: Obs, payload: ProbePayload) -> tuple[RecordedProbeAnswer, RecordedProbeAnswer]:
    if payload != build_payload(choose_seq(obs)):
        raise ValueError("payload differs from recorded route")
    # The fixture estimates use the observed depth and public price intervals.
    status = obs["status"]
    mid = sum((lo+hi)*status["cargo"][g]/2 for g,(lo,hi) in status["prices"].items())
    prior = dict(fuel_to_surface=status["depth"], p_hazard=0.2, hold_value=mid)
    return prior, dict(prior, p_hazard=0.125)
