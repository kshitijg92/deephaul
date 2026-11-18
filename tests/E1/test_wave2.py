"""Handoff assertions for the normal engine entry points and V1's T24 transport case."""

from dataclasses import replace
import os
import subprocess
import sys

import pytest

from deephaul.core.hashing import state_hash
from deephaul.core.wire import state_delta
from deephaul.testing import fixtures
from e1_cases import vectors


pytestmark = pytest.mark.skip(reason="wave 2: engine integration")


@pytest.mark.parametrize("row", vectors()["transitions"], ids=lambda r: r["case"]["name"])
def test_real_engine_full_replies_hashes_and_haul(row):
    from deephaul.core import engine, scoring

    s = fixtures.materialize(row["case"], backend=engine)
    for i, action in enumerate(row["actions"]):
        s, r = engine.step(s, action)
        assert r == row["expected"][i] and state_hash(s) == row["state_hashes"][i+1]
        assert scoring.haul(s) == (s.rig.credits if s.outcome == "arrived" else 0)


def test_t1_real_seed_and_action_hashes():
    code = """
from deephaul.core import engine
from deephaul.core.hashing import state_hash
s = engine.reset(29, engine.make_config())
for a in [dict(type="scan"),dict(type="moves",seq="DD"),dict(type="return_to_base",confirm=True)]:
    s, r = engine.step(s, a)
    print(state_hash(s))
"""
    result = [subprocess.check_output([sys.executable, "-B", "-c", code], env={**os.environ, "PYTHONHASHSEED": seed})
              for seed in ["1", "341253"]]
    assert result[0] == result[1]


def test_t7_t32_confirm_longer_than_one_moves_batch():
    from deephaul.core import engine

    world = fixtures.tiny_world("long-macro")
    config = engine.make_config(profile="tiny-long-macro", variant="full")
    terrain = world.terrain0.copy()
    terrain[1:66, 1] = 1
    s = engine.initial_state(world, config, terrain=terrain, ore=world.ore0*0)
    plan, r = engine.step(s, dict(type="move_to", x=1, y=65))
    assert r["seq"] == "D"*65
    end, receipt = engine.step(plan, dict(type="return_to_base", plan_id=r["plan_id"], confirm=True))
    first, _ = engine.step(s, dict(type="moves", seq="D"*64))
    chunks, _ = engine.step(first, dict(type="moves", seq="D"))
    immediate, _ = engine.step(s, dict(type="move_to", x=1, y=65, confirm=True))
    assert receipt["executed"] == 65 and (end.calls, chunks.calls, immediate.calls) == (2, 2, 1)
    assert state_hash(end) == state_hash(chunks) == state_hash(replace(immediate, calls=2))


def test_t24_final_preview_accounting_for_rpc_log_and_replay():
    from deephaul.core import engine

    case = vectors()["transitions"][2]["case"]
    s = fixtures.materialize(case, backend=engine)
    s = replace(s, rig=replace(s.rig, fuel=5), calls=s.config.call_cap-1)
    end, reply = engine.step(s, {"type": "move_to", "x": s.rig.x, "y": s.rig.y})
    assert reply["end"] == dict(e="end", outcome="call_cap") and end.plan is None
    assert reply["cargo_lost"] == {"h": 2} and state_delta(s, end)["cargo"] == {"h": -2}
    # V1 repeats the same transition through RPC, log, resume and replay at the wave gate.


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_t22_real_step_reset_render_and_path(variant):
    from statistics import median
    from timeit import Timer
    from deephaul.core import engine, pathing

    cfg = engine.make_config(variant=variant)
    reset = lambda: engine.reset(0, cfg)
    s = reset()
    action = {"type": "moves", "seq": "D"}
    run = lambda: engine.step(s, action)
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        assert run()[1]["executed"] == 1
        Timer(run).timeit(1000)
        throughput = 100_000 / Timer(run).timeit(100_000)
        kv = engine.knowledge_view(s)
        print(variant, throughput, "accepted steps/s")
        for op in [reset, lambda: engine.observe(s), lambda: pathing.plan_path(kv, (s.rig.x, 3))]:
            print(median(Timer(op).repeat(repeat=100, number=1))*1000, "ms")
    finally:
        os.sched_setaffinity(0, cpus)
