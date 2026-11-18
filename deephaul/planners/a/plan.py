"""Planner A. Only the ordinary engine step can promote a candidate to an incumbent."""
from collections import deque
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from time import process_time
from typing import Literal
import zlib

import numpy as np

from deephaul.core.constants import ASSAY_BUCKETS, BURN_RANGE, SCAN_R, assay_interval, burn_slot, profile
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.core.state import GameState, Ledger, Plan
from deephaul.core.types import Config, Incumbent, Knowledge, PlanResult, Rig

from . import trip_kernel as kernel
from .bound import market_bound
from .evidence import rank
from .sites import decompose


def _engine():
    from deephaul.core import engine
    return engine


def _digest(data):
    return sha256(data).hexdigest()


def _identity(initial):
    record = state_record(initial)
    files = sorted(Path(__file__).parent.glob("*.py"))
    return dict(initial_state_hash="sha256:" + _digest(canon(record)),
                world_hash=_digest(canon(record["world"])), config_hash=_digest(canon(record["config"])),
                code_hash=_digest(canon([[p.name, _digest(p.read_bytes())] for p in files])))


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _scenario(state):
    r, c = state.world.rules, state.config
    scn = kernel.Scenario(c.profile, state.terrain, state.ore, state.hazard, r.price, r.burn,
                          r.gas_dmg, r.cave_dmg, r.heat_rate)
    rs = kernel.RigState(state.rig, state.tick, state.calls, c.tick_budget, c.call_cap,
                         c.action_set, state.sold_surface, state.know.burn_hi)
    return scn, rs


def _useful_assay(state):
    tier = state.rig.tiers[4]
    if not tier:
        return False
    y, x = np.nonzero((state.terrain >= 2) & (state.terrain <= 8))
    in_disk = (x - state.rig.x)**2 + (y - state.rig.y)**2 <= SCAN_R[tier]**2
    for t in np.unique(state.terrain[y[in_disk], x[in_disk]]):
        i = burn_slot(int(t))
        _, hi = assay_interval(state.world.rules.burn[i], *BURN_RANGE[i], ASSAY_BUCKETS[tier])
        if hi < state.know.burn_hi[i]:
            return True
    return False


class _Pause(Exception):
    """Budget expired while rebuilding/growing an uncommitted route column."""


class _PlannerWork(kernel._Work):
    def __init__(self, units, deadline):
        super().__init__(units)
        self.deadline = deadline

    def check(self):
        if self.deadline is not None and process_time() >= self.deadline:
            raise _Pause
        super().check()


def _blocks(state, seed, schedule, deadline=None):
    scn, rs = _scenario(state)
    prof = profile(scn.profile)
    sites = decompose(state.world, prof, terrain=state.terrain, ore=state.ore)
    entries = sites.entries(rs.rig.x, rs.rig.y, state.ore, scn.price, seed)
    w = kernel._Walk(scn, rs, _PlannerWork(16384 if schedule == "audit" else 8192, deadline))
    # Physical proposals and exact-step replays have separate work counters.
    alts = 16 if schedule == "audit" else 8
    seen = set()
    if _useful_assay(state):
        yield [{"type": "scan"}]
    try:
        for end in kernel._columns(w, alts, seed, entries):
            trip = end.trip()
            if trip:
                key = canon(trip.actions)
                if key not in seen:
                    seen.add(key)
                    yield list(trip.actions)
    except kernel._Exhausted:
        pass


def _witness(state, actions):
    arrived = state.outcome == "arrived"
    return dict(actions=actions, objective=state.config.mode, outcome=state.outcome, arrived=arrived,
                calls=state.calls, haul=state.rig.credits if arrived else 0,
                arrival_tick=state.tick if arrived else None)


def _accept(action, reply):
    if not reply["ok"]:
        return False
    if action["type"] == "moves":
        return reply["executed"] == len(action["seq"]) and reply["interrupted"] in (None, "hazard_damage")
    return True


def _read_state(initial, data):
    def fields(obj):
        return {k: (tuple(v) if isinstance(v, list) else v) for k, v in obj.items()}

    def array(a):
        return np.array(a["values"], dtype=a["dtype"]).reshape(a["shape"])

    d = fields(data)
    for key in ("terrain", "ore", "hazard"):
        d[key] = array(d[key])
    know = fields(d["know"])
    for key in ("terrain_k", "ore_k", "hz_pos", "hz_tot"):
        know[key] = array(know[key])
    d.update(know=Knowledge(**know), rig=Rig(**fields(d["rig"])), ledger=Ledger(**fields(d["ledger"])),
             plan=Plan(**d["plan"]) if d["plan"] is not None else None)
    return GameState(config=initial.config, world=initial.world, **d)


def _label(node, prefix, depth):
    return dict(node=node, prefix=prefix, depth=depth, cursor=0)


class _Search:
    def __init__(self, initial, identity, seed):
        root = identity["initial_state_hash"]
        self.states = {root: initial}
        self.queue = deque([_label(root, [], 0)] if initial.outcome == "running" else [])
        self.overflow = []
        self.standard_expanded = []
        self.fallback_checked = initial.outcome != "running"
        self.pending = None
        self.streams = {}
        self.cache = {}
        self.seen = {root: "[]"}
        self.work = 0
        self.seed = seed
        self.previous_cpu = 0.
        self.curve = []
        self.best = _witness(initial, [])
        if initial.outcome == "running":
            # This unconditional closing action is available even at zero search units.
            self.best.update(outcome="abandoned", calls=initial.calls + 1, actions=[{"type": "end_run"}])

    def consider(self, state, actions, elapsed):
        result = _witness(state, actions)
        if result["arrived"] and rank(result) < rank(self.best):
            self.best = result
            self.curve.append(dict(work_units=self.work, cpu_s=self.previous_cpu + elapsed(),
                                   haul=result["haul"], arrival_tick=result["arrival_tick"]))

    def enqueue(self, state, node, actions, depth, schedule):
        key = canon(actions).decode()
        if node in self.seen and self.seen[node] <= key:
            return
        if self.best["arrived"]:
            if state.config.mode == "haul" and market_bound(state) < self.best["haul"]:
                return
            if state.config.mode == "sprint" and state.tick + profile(state.config.profile).depot_row - state.rig.y > self.best["arrival_tick"]:
                return
        self.seen[node] = key
        label = _label(node, actions, depth)
        width = 4096 if schedule == "audit" else 2048
        if len(self.queue) >= width:
            self.overflow.append(label)
        else:
            self.queue.append(label)

    def next_block(self, schedule, deadline):
        label = self.queue.popleft()
        node = label["node"]
        if self.seen[node] != canon(label["prefix"]).decode():
            return
        # Cursors index unique columns of a deterministic iterator. Its exact
        # schedule is retained while a partially expanded label is in flight.
        schedule = label.setdefault("schedule", schedule)
        stream_key = (node, self.seen[node], schedule)
        stream = self.streams.pop(stream_key, None)
        if stream is None:
            stream = _blocks(self.states[node], self.seed + label["depth"], schedule, deadline)
            stream = islice(stream, label["cursor"], None)
        try:
            actions = next(stream, None)
        except _Pause:
            self.queue.appendleft(label)
            raise
        if actions is None:
            if schedule == "standard":
                self.standard_expanded.append(label)
            return
        self.streams[stream_key] = stream
        label["cursor"] += 1
        self.queue.append(label)
        self.pending = dict(node=node, prefix=label["prefix"], depth=label["depth"],
                            block=actions, index=0)

    def advance(self, step, schedule, elapsed):
        p = self.pending
        state = self.states[p["node"]]
        action = p["block"][p["index"]]
        key = p["node"], canon(action).decode()
        if key not in self.cache:
            nxt, reply = step(state, action)
            self.work += 1
            digest = None
            if _accept(action, reply) and nxt.outcome in ("arrived", "running"):
                digest = state_hash(nxt)
                self.states[digest] = nxt
            self.cache[key] = digest
        digest = self.cache[key]
        if digest is None:
            self.pending = None
            return
        nxt = self.states[digest]
        p["index"] += 1
        p["node"] = digest
        if nxt.outcome == "arrived" or p["index"] == len(p["block"]):
            prefix = p["prefix"] + p["block"][:p["index"]]
            if nxt.outcome == "arrived":
                self.consider(nxt, prefix, elapsed)
            else:
                self.enqueue(nxt, digest, prefix, p["depth"] + 1, schedule)
            self.pending = None

    def incumbent(self, initial, inc, identity, step, elapsed):
        if any(inc[k] != identity[k] for k in ("initial_state_hash", "world_hash", "config_hash")):
            raise ValueError("incumbent opening mismatch")
        state = initial
        for action in inc["actions"]:
            if state.outcome != "running" or action.get("type") not in {
                "moves", "scan", "sell", "buy", "switch_bit", "use", "jettison",
            }:
                raise ValueError("infeasible incumbent action")
            state, reply = step(state, action)
            self.work += 1
            if not reply["ok"] or (action["type"] == "moves" and not reply["executed"]):
                raise ValueError("infeasible incumbent action")
        if state.outcome != "arrived":
            raise ValueError("incumbent did not arrive")
        self.consider(state, inc["actions"], elapsed)

    def checkpoint(self, path, identity, elapsed, parent_sha, prior_work, schedule):
        states = {}
        for node, state in self.states.items():
            if node != identity["initial_state_hash"]:
                states[node] = {k: v for k, v in state_record(state).items() if k not in ("world", "config")}
        data = dict(identity=identity, planner="P_A", seed=self.seed, cache_scope=self.cache_scope, states=states,
                    queue=list(self.queue), overflow=self.overflow, pending=self.pending,
                    cache=[[k, a, v] for (k, a), v in self.cache.items()], seen=self.seen,
                    standard_expanded=self.standard_expanded, fallback_checked=self.fallback_checked,
                    work=self.work, best=self.best, curve=self.curve)
        # Compress the potentially large search image before sampling the CPU total.
        body = zlib.compress(canon(data), level=1)
        file_hash = sha256(body)
        body_sha = file_hash.hexdigest()
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            try:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
                cpu_s = elapsed()
                trailer = b"\n" + canon(dict(body_sha=body_sha, schedule=schedule,
                                            checkpoint_parent_sha=parent_sha, cpu_s=cpu_s,
                                            cpu_s_total=self.previous_cpu + cpu_s,
                                            work_units_total=self.work, work_units_this_run=self.work-prior_work))
                f.write(trailer)
                f.flush()
                os.fsync(f.fileno())
                file_hash.update(trailer)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return file_hash.hexdigest(), cpu_s

    def restore(self, path, initial, identity, schedule):
        image = Path(path).read_bytes()
        try:
            body, header = image.rsplit(b"\n", 1)
            header = json.loads(header)
            if _digest(body) != header["body_sha"]:
                raise ValueError("checkpoint digest mismatch")
            d = json.loads(zlib.decompress(body))
        except (KeyError, json.JSONDecodeError, zlib.error, UnicodeError) as exc:
            raise ValueError("invalid checkpoint") from exc
        if (d["planner"] != "P_A" or d["identity"] != identity or d["seed"] != self.seed
                or d["cache_scope"] != self.cache_scope):
            raise ValueError("checkpoint opening, code or search seed mismatch")
        self.states.update({h: _read_state(initial, s) for h, s in d["states"].items()})
        self.queue, self.overflow = deque(d["queue"]), d["overflow"]
        self.standard_expanded = d["standard_expanded"]
        self.fallback_checked = d["fallback_checked"]
        if schedule == "audit":
            # Widen each standard iterator once. Exact steps already in cache
            # cost no additional work when the wider iterator rediscovers them.
            self.queue.extend(self.standard_expanded)
            self.standard_expanded = []
            for label in self.queue:
                if label.get("schedule") == "standard":
                    label.update(cursor=0, schedule="audit")
            self.queue.extend(self.overflow)
            self.overflow = list(self.queue)[4096:]
            self.queue = deque(islice(self.queue, 4096))
        self.cache = {(h, a): v for h, a, v in d["cache"]}
        self.seen, self.pending = d["seen"], d["pending"]
        self.best, self.curve, self.work = d["best"], d["curve"], d["work"]
        self.previous_cpu = header["cpu_s_total"]
        return _digest(image)


def plan_state(initial: GameState, budget_s: float, *, incumbent: Incumbent | None = None, search_seed: int = 0,
               schedule: Literal["standard", "audit"] = "standard",
               stop_after_units: int | None = None, checkpoint_in: Path | None = None,
               checkpoint_out: Path | None = None) -> PlanResult:
    start = process_time()
    def elapsed():
        return process_time() - start

    if not math.isfinite(budget_s) or budget_s < 0 or schedule not in ("standard", "audit"):
        raise ValueError("invalid planner budget or schedule")
    if not 0 <= search_seed < 2**64 or (stop_after_units is not None and stop_after_units < 0):
        raise ValueError("invalid search seed or cumulative work target")
    identity = _identity(initial)
    search = _Search(initial, identity, search_seed)
    step = _engine().step
    if checkpoint_in is not None or checkpoint_out is not None:
        core = Path(__file__).parents[2] / "core"
        search.cache_scope = _digest(canon([
            state_record(profile(initial.config.profile)), step.__module__,
            [[f.name, _digest(f.read_bytes())] for f in sorted(core.glob("*.py"))],
        ]))
    parent_sha = None
    if checkpoint_in is not None:
        parent_sha = search.restore(checkpoint_in, initial, identity, schedule)
    if stop_after_units is not None and search.work > stop_after_units:
        raise ValueError("work target precedes checkpoint")
    prior_work = search.work
    if incumbent is not None:
        if stop_after_units is not None and search.work + len(incumbent["actions"]) > stop_after_units:
            raise ValueError("work target cannot validate incumbent")
        search.incumbent(initial, incumbent, identity, step, elapsed)
    cpu_model = _cpu_model()
    while ((search.queue or search.pending) and elapsed() < budget_s
           and (stop_after_units is None or search.work < stop_after_units)):
        if not search.fallback_checked and not search.best["arrived"]:
            terminal, _ = step(initial, {"type": "end_run"})
            search.work += 1
            search.best = _witness(terminal, [{"type": "end_run"}])
            search.fallback_checked = True
        elif search.pending is None:
            try:
                search.next_block(schedule, start + budget_s)
            except _Pause:
                break
        else:
            search.advance(step, schedule, elapsed)
    checkpoint_id, cpu_s = (search.checkpoint(checkpoint_out, identity, elapsed, parent_sha, prior_work, schedule)
                            if checkpoint_out is not None else (None, elapsed()))
    result = dict(**search.best, **identity, cpu_model=cpu_model, schedule=schedule, checkpoint_parent_sha=parent_sha,
                  work_units=search.work, search_seed=search_seed, checkpoint_id=checkpoint_id, curve=search.curve)
    result["cpu_s"] = cpu_s
    return result


def plan(seed: int, config: Config, budget_s: float, **kw) -> PlanResult:
    return plan_state(_engine().reset(seed, config), budget_s, **kw)
