"""Planner B: trajectory large-neighbourhood search with independent macro repair (§6.4).

`plan_state` and `plan` keep the frozen common signatures. They bind the production
engine lazily (E-004: core.engine and core.scoring, available from wave 2), so this
module imports while the engine is absent. Tests and fixture runs use
`plan_state_with_backend`, the same injection seam E-004 gives X1's solver.

P_B never imports core.pathing or planners.a and never submits move_to or
return_to_base: its alphabet is moves, scan, buy, sell, switch_bit, use and
jettison, plus end_run solely to close a failed search.
"""
from __future__ import annotations

import math
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from deephaul.core import constants as C
from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash

from . import checkpoint as ckpt
from .bound import Bounds
from .construct import make_traj, rng_for
from .evidence import code_hash, config_hash, cpu_model
from .exact import ALPHABET, Deadline, Exact, Label, replay, world_digest
from .lns import AUDIT_SEEDS, Search
from .macros import Ctx
from .routes import Router

SCHEDULES = ("standard", "audit")


def production_backend():
    """The engine surface over core.engine and core.scoring (E-004 adapter), imported on demand."""
    import deephaul.core.engine as engine
    import deephaul.core.scoring as scoring
    return SimpleNamespace(step=engine.step, initial_state=engine.initial_state, reset=engine.reset,
                           haul=scoring.haul)


# §6.4 line 1762: budget_s covers all work after entering plan_state. Discretionary search stops at
# budget_s - tail; the tail pays for the rollback of an interrupted iteration, result assembly and the
# checkpoint encode/write (P2-29).
TAIL_BASE_S = 0.25
TAIL_FRACTION = 0.005


def search_tail(budget_s: float) -> float:
    return TAIL_BASE_S + TAIL_FRACTION * budget_s


def plan_state(initial, budget_s: float, *, incumbent=None, search_seed: int = 0, schedule="standard",
               stop_after_units: int | None = None, checkpoint_in: Path | None = None,
               checkpoint_out: Path | None = None) -> dict:
    started = time.process_time()             # the clock starts on entry, before the engine is bound
    return plan_state_with_backend(initial, budget_s, backend=production_backend(), incumbent=incumbent,
                                   search_seed=search_seed, schedule=schedule, stop_after_units=stop_after_units,
                                   checkpoint_in=checkpoint_in, checkpoint_out=checkpoint_out, started=started)


def plan(seed: int, config, budget_s: float, **kw) -> dict:
    started = time.process_time()             # conservative: the reset is charged to the budget too
    backend = production_backend()
    return plan_state_with_backend(backend.reset(seed, config), budget_s, backend=backend, started=started, **kw)


def _at_base(state) -> bool:
    lo, hi = C.profile(state.config.profile).base_x
    return state.rig.y == 0 and lo <= state.rig.x <= hi


def load_incumbent(ctx: Ctx, root: Label, incumbent: dict, hashes: dict):
    """Validate and exactly replay a converted incumbent, segmented at base visits into raw intents."""
    for key in ("world_hash", "config_hash", "initial_state_hash"):
        if incumbent.get(key) != hashes[key]:
            raise ValueError(f"incumbent {key} does not match this start")
    actions = [dict(a) for a in incumbent["actions"]]
    if any(a.get("type") not in ALPHABET - {"end_run"} for a in actions):
        raise ValueError("incumbent contains an action outside the portable alphabet")
    lab, mark, group = root, root, []
    intents, marks = [], []
    for action in actions:
        if lab.state.outcome != "running":
            raise ValueError("incumbent continues after a terminal outcome")
        if group and _at_base(lab.state) and group[-1]["type"] == "moves":
            intents.append(["raw", group])
            marks.append(mark)
            mark, group = lab, []
        state, reply = ctx.ex.step(lab.state, action, counted=False)
        if not reply["ok"]:
            raise ValueError("incumbent action refused on exact replay")
        group.append(action)
        lab = Label(state, lab.actions + (action,), None)
    if group:
        intents.append(["raw", group])
        marks.append(mark)
    if lab.state.outcome != "arrived":
        raise ValueError("incumbent replay does not arrive")
    return make_traj(ctx.objective, intents, marks, lab)


def _snapshot(search, curve):
    return (deepcopy(search.rng.bit_generator.state), list(search.pop), search.best,
            {k: list(v) for k, v in search.stats.items()},
            (search.iteration, search.restart_start, search.next_seed, search.pending, search.dry),
            dict(vars(search.beam)), search.ctx.ex.units, len(curve))


def _rollback(search, curve, snap) -> None:
    rng, pop, best, stats, cursor, beam, units, n = snap
    search.rng.bit_generator.state = rng
    search.pop, search.best, search.stats = pop, best, stats
    search.iteration, search.restart_start, search.next_seed, search.pending, search.dry = cursor
    search.beam.__dict__.update(beam)
    search.ctx.ex.units = units
    del curve[n:]


def plan_state_with_backend(initial, budget_s: float, *, backend, incumbent=None, search_seed: int = 0,
                            schedule="standard", stop_after_units: int | None = None,
                            checkpoint_in: Path | None = None, checkpoint_out: Path | None = None,
                            started: float | None = None) -> dict:
    t0 = time.process_time() if started is None else started
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}")
    if isinstance(budget_s, bool) or not isinstance(budget_s, (int, float)) or not math.isfinite(budget_s) \
            or budget_s < 0:
        raise ValueError("budget_s must be a finite nonnegative number")
    if isinstance(search_seed, bool) or not isinstance(search_seed, int) or not 0 <= search_seed < 2 ** 64:
        raise ValueError("search_seed must be a uint64")
    objective = initial.config.mode
    wd = world_digest(initial.world)
    hashes = {"world_hash": wd.hex(), "config_hash": config_hash(initial.config),
              "initial_state_hash": state_hash(initial)}
    code = code_hash()
    meta = {"planner": "P_B", "code_hash": code, "objective": objective, "search_seed": search_seed, **hashes}
    ex = Exact(backend, initial.world, wd, sha256(canon(["P_B", code, hashes["config_hash"],
                                                          hashes["world_hash"]])).digest())
    ctx = Ctx(ex, Router(), Bounds(), initial)
    root = Label(initial, (), None)
    curve: list[dict] = []
    clock = {"before": 0.0}

    def on_best(traj) -> None:
        curve.append({"cpu_s": clock["before"] + time.process_time() - t0, "work_units": ex.units,
                      "haul": traj.haul(), "arrival_tick": traj.end.state.tick})

    search = Search(ctx, root, schedule, rng_for(search_seed, 0), on_best)
    parent = None
    if checkpoint_in is not None:
        body, parent = ckpt.read(checkpoint_in)
        for key, value in meta.items():
            if body.get(key) != value:
                raise ValueError(f"checkpoint {key} does not match this search")
        ckpt.restore(search, body)
        clock["before"] = float(body["cpu_s_total"])
        curve.extend(body["curve"])
        if schedule == "audit" and body.get("schedule") != "audit":
            search.pending += AUDIT_SEEDS          # the audit adds at least two new restart seeds
    if incumbent is not None:
        search.offer(load_incumbent(ctx, root, incumbent, hashes))
    ex.deadline = ctx.router.deadline = t0 + max(0.0, budget_s - search_tail(budget_s))
    if initial.outcome == "running":
        while not search.exhausted():
            if stop_after_units is not None and ex.units >= stop_after_units:
                break
            if time.process_time() >= ex.deadline:
                break
            snap = _snapshot(search, curve)
            try:
                search.step()
            except Deadline:
                _rollback(search, curve, snap)
                break
    ex.deadline = ctx.router.deadline = None
    best = search.best
    if best is not None:
        # The best label's state IS the exact engine state after its action list from `initial`: every
        # label is built by exact engine steps (an open batch is re-executed from its start), so a replay
        # would recompute the same state. S1 and V1 still execute and validate the actions.
        actions, final = best.actions, best.end.state
    else:
        actions = [{"type": "end_run"}] if initial.outcome == "running" else []
        final = replay(ex, initial, actions)[-1]
    arrived = final.outcome == "arrived"
    checkpoint_id = None
    if checkpoint_out is not None:
        # cpu_s_total in the checkpoint is the cumulative CPU through its own encode (used only to
        # offset the anytime curve of a continuation); cpu_s below is sampled after the write.
        data = ckpt.encode(search, meta | {"schedule": schedule}, clock["before"] + time.process_time() - t0, curve)
        checkpoint_id = ckpt.write(checkpoint_out, data)
    result = {
        "objective": objective, "arrived": arrived, "outcome": final.outcome,
        "haul": backend.haul(final) if arrived else 0, "arrival_tick": final.tick if arrived else None,
        "calls": final.calls, "actions": [dict(a) for a in actions],
        "initial_state_hash": hashes["initial_state_hash"], "config_hash": hashes["config_hash"],
        "code_hash": code, "world_hash": hashes["world_hash"], "cpu_model": cpu_model(), "schedule": schedule,
        "checkpoint_parent_sha": parent, "cpu_s": 0.0, "work_units": ex.units, "search_seed": search_seed,
        "checkpoint_id": checkpoint_id, "curve": [dict(p) for p in curve],
    }
    result["cpu_s"] = time.process_time() - t0       # the last step: all work after entering plan_state
    return result
