"""Informational one-core benchmark. Run with the repository on PYTHONPATH."""
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
from time import process_time
from timeit import Timer

from deephaul.core.hashing import obs_hash, state_hash
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.testing import stub_engine as engine


def main():
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(__file__).resolve().parents[2]
    obs = json.loads((root / "deephaul/testing/fixtures/obs_example.json").read_bytes())
    cfg = engine.make_config()
    # Reconstruct the golden mid-mine transcript, on the 32 × 120 map.
    base = engine.reset(0, cfg)
    state = base
    for submission in ({"type": "moves", "seq": "R"*8 + "D"*55}, {"type":"scan"}, {"type":"scan"}):
        state, reply = engine.step(state, submission)
    frame = enrich_observation(engine.observe(state), public_reply(reply))
    golden = json.loads((root / "deephaul/testing/fixtures/golden_hashes.json").read_bytes())
    assert frame == golden["observation"]["value"] and state.rig.y == 55
    action = {"type":"moves", "seq":"D"}
    full = engine.reset(0,engine.make_config(variant="full"))
    operations = {
        "state_hash": (lambda: state_hash(state), 200),
        "obs_hash": (lambda: obs_hash(frame), 2000),
        "illustrated_obs_hash": (lambda: obs_hash(obs), 2000),
        "state_replace": (lambda: replace(state,tick=state.tick+1), 10000),
        "stub_step_full": (lambda: engine.step(full,action), 2000),
        "stub_step_fog": (lambda: engine.step(base,action), 2000),
        "stub_reset": (lambda: engine.reset(0,cfg), 1000),
        "stub_observe": (lambda: engine.observe(state), 200),
        "stub_plan_path": (lambda: engine.plan_path(engine.knowledge_view(base),(17,1)), 2000),
    }
    for name,(op,count) in operations.items():
        elapsed = median(Timer(op, timer=process_time).repeat(repeat=7, number=count)) / count
        print(f"{name:<18s} {1e6*elapsed:9.2f} us    {1/elapsed:10,.0f}/s")


if __name__ == "__main__":
    main()
