"""Informational §4.1/T22 measurements. Run with the repository on PYTHONPATH."""
import os
import platform
from statistics import median
from time import process_time_ns

import numpy as np

from deephaul.core import engine
from deephaul.core.hashing import obs_hash, state_hash
from deephaul.core.wire import enrich_observation, public_reply


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    print(platform.python_version(), np.__version__, f"one core {min(os.sched_getaffinity(0))}")
    cfg = engine.make_config()
    fog = engine.reset(0, cfg)
    full = engine.reset(0, engine.make_config(variant="full"))
    action = {"type":"moves", "seq":"D"}
    for name, opening in (("full", full), ("fog", fog)):
        after, reply = engine.step(opening, action)
        assert reply["executed"] == 1 and after.outcome == "running"
        for _ in range(1000):
            engine.step(opening, action)
        start = process_time_ns()
        for _ in range(100_000):
            engine.step(opening, action)
        print(f"{name} step {1e14 / (process_time_ns() - start):,.0f}/s")

    state, reply = engine.step(fog, {"type":"scan"})
    view = engine.knowledge_view(state)
    obs = enrich_observation(engine.observe(state), public_reply(reply))
    for name, operation in (
        ("reset", lambda: engine.reset(0, cfg)),
        ("observe", lambda: engine.observe(state)),
        ("plan_path (17,1)", lambda: engine.plan_path(view, (17,1))),
        ("state_hash", lambda: state_hash(state)),
        ("obs_hash", lambda: obs_hash(obs)),
    ):
        for _ in range(1000):
            operation()
        samples = []
        for _ in range(100):
            start = process_time_ns()
            operation()
            samples.append(process_time_ns() - start)
        print(f"{name} {median(samples)/1e6:.3f} ms")


if __name__ == "__main__":
    main()
