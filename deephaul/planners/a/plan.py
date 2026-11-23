"""Planner A. Only the ordinary engine step can promote a candidate to an incumbent."""
from collections import OrderedDict, deque
from dataclasses import replace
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

from deephaul.core import engine
from deephaul.core.constants import (ASSAY_BUCKETS, BURN_RANGE, SCAN_R, assay_interval, burn_slot, profile,
                                     recall_cap)
from deephaul.core.hashing import canon, state_record
from deephaul.core.state import GameState
from deephaul.core.types import Config, Incumbent, PlanResult

from . import trip_kernel as kernel
from . import columns, construct
from .bound import market_bound
from .storage import StateStore
from .evidence import rank
from .sites import decompose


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
    cap = recall_cap(c.rules_version)
    if cap is not None:      # dh-0.3: the walk model respects the one recall use per game
        rs = replace(rs, recalls_used=state.recalls_used, recall_cap=cap)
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
        if self.deadline is not None and process_time() >= self.deadline():
            raise _Pause
        super().check()


def _blocks(state, seed, schedule, deadline=None):
    scn, rs = _scenario(state)
    prof = profile(scn.profile)
    sites = decompose(state.world, prof, terrain=state.terrain, ore=state.ore, entries_only=True)
    entries = sites.entries(rs.rig.x, rs.rig.y, state.ore, scn.price, seed)
    w = kernel._Walk(scn, rs, _PlannerWork(16384 if schedule == "audit" else 8192, deadline))
    # Physical proposals and exact-step replays have separate work counters.
    alts = 16 if schedule == "audit" else 8
    seen = set()
    if _useful_assay(state):
        yield [{"type": "scan"}]
    # Shop enumeration has a separate iterator, so a depleted route allowance
    # cannot suppress legal service quantities or partial sales.
    def branch(units):
        return kernel._Walk(scn, rs, _PlannerWork(units, deadline))

    goals = ["depot"] + ([] if w.at_base() else ["base"]) + list(entries)
    streams = deque([
        iter(kernel._excursions(w, alts, seed, entries)),
        iter(kernel._transactions(branch(2**31))),
        iter(columns.scheduled(branch(alts*96), goals, seed % alts, alts)),
        iter(columns.subsets(branch(alts*192), entries, seed % alts)),
        iter(columns.infrastructure(branch(alts*(512 if schedule == "audit" else 128)), entries, seed % alts)),
    ])
    if w.at_base():
        streams.append(iter(construct.departures(branch(4096), seed % alts)))
    services = streams[1]
    routes = 0
    while streams:
        stream = streams.popleft()
        if stream is not services and routes >= 64:
            continue
        try:
            end = next(stream)
        except (kernel._Exhausted, StopIteration):
            continue
        streams.append(stream)
        trip = end.trip()
        if trip:
            key = canon(trip.actions)
            if key not in seen:
                seen.add(key)
                routes += stream is not services
                yield list(trip.actions)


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


def _label(node, prefix, depth):
    return dict(node=node, prefix=prefix, depth=depth, cursor=0)


class _Search:
    def __init__(self, initial, identity, seed):
        root = identity["initial_state_hash"]
        self.states = StateStore(root, initial)
        self.constructor_index = 0
        self.constructor_cursor = 0
        self.constructor_cpu = 0.
        self.constructor_stream = None
        self.constructor_active = initial.outcome == "running"
        self.insertions = 0
        self.pruned = dict(duplicate=0, bound=0, beam=0, restricted=0)
        self.queue = deque([_label(root, [], 0)] if initial.outcome == "running" else [])
        self.overflow = []
        self.standard_expanded = []
        self.fallback_checked = initial.outcome != "running"
        self.pending = None
        self.streams = OrderedDict()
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
            self.pruned["duplicate"] += 1
            return
        if self.cutoff(state):
            self.pruned["bound"] += 1
            return
        self.seen[node] = key
        label = _label(node, actions, depth)
        r = state.rig
        value = r.credits + kernel._sale(state.world.rules.price, r.cargo, state.sold_surface)
        prof = profile(state.config.profile)
        installed = sum(sum(prices[1:t+1]) for prices, t in zip(prof.tier_price, r.tiers))
        label["merit"] = value + installed + r.fuel//5 - state.tick//2
        gate = sum(prof.tier_price[3][r.tiers[3]+1:1+min(2, len(prof.tier_price[3])-1)])
        label["bucket"] = (depth, r.tiers, r.bits_owned, (state.config.tick_budget-state.tick)//100,
                           r.credits >= gate)
        self.queue.append(label)
        self.insertions += 1
        width = 4096 if schedule == "audit" else 2048
        if len(self.queue) > width:
            self.balance(width, schedule)

    def cutoff(self, state):
        if not self.best["arrived"]:
            return False
        if state.config.mode == "haul":
            return market_bound(state) < self.best["haul"]
        return state.tick + profile(state.config.profile).depot_row - state.rig.y > self.best["arrival_tick"]

    def balance(self, width, schedule):
        # Keep one quarter for representatives of distinct trip/equipment/time strata.
        labels = sorted(self.queue, key=lambda q: (q["cursor"], -q.get("merit", 0)))
        primary = labels[:3*width//4]
        reserve, extra, buckets = [], [], set()
        for label in labels[len(primary):]:
            bucket = canon(label.get("bucket"))
            if bucket not in buckets and len(reserve) < width-len(primary):
                reserve.append(label)
                buckets.add(bucket)
            else:
                extra.append(label)
        keep = width - len(primary) - len(reserve)
        self.queue = deque(primary + reserve + extra[:keep])
        discarded = extra[keep:]
        self.pruned["beam"] += len(discarded)
        if schedule == "standard":
            self.overflow.extend(discarded)

    def next_constructor(self, initial, deadline):
        while self.constructor_index < 16:
            if self.constructor_stream is None:
                policies = construct.constructor(*_scenario(initial), (self.seed+self.constructor_index) % 16,
                                                 _PlannerWork(2**31, deadline))
                self.constructor_stream = islice(policies, self.constructor_cursor, None)
            end = next(self.constructor_stream, None)
            if end is None:
                self.constructor_stream = None
                self.constructor_index += 1
                self.constructor_cursor = 0
                continue
            self.constructor_cursor += 1
            candidate = _witness(initial, list(end.actions))
            candidate.update(arrived=True, haul=end.rig.credits, calls=end.calls, arrival_tick=end.tick)
            if rank(candidate) < rank(self.best):
                self.pending = dict(node=self.states.root, prefix=[], block=list(end.actions),
                                    depth=0, index=0, constructor=True)
                return
        self.constructor_active = False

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
            state = self.states.get(node)
            if self.cutoff(state):
                self.pruned["bound"] += 1
                return
            stream = _blocks(state, self.seed + label["depth"], schedule, deadline)
            stream = islice(stream, label["cursor"], None)
        try:
            actions = next(stream, None)
        except _Pause:
            self.queue.appendleft(label)
            raise
        if actions is None:
            self.pruned["restricted"] += 1
            if schedule == "standard":
                self.standard_expanded.append(label)
            return
        self.streams[stream_key] = stream
        if len(self.streams) > 128:
            self.streams.popitem(last=False)
        label["cursor"] += 1
        self.queue.append(label)
        self.pending = dict(node=node, prefix=label["prefix"], depth=label["depth"],
                            block=actions, index=0)

    def advance(self, step, schedule, elapsed):
        p = self.pending
        state = self.states.get(p["node"])
        action = p["block"][p["index"]]
        key = p["node"], canon(action).decode()
        if key not in self.cache:
            nxt, reply = step(state, action)
            self.work += 1
            digest = None
            if _accept(action, reply) and nxt.outcome in ("arrived", "running"):
                digest = self.states.insert(nxt)
            self.cache[key] = digest
        digest = self.cache[key]
        if digest is None:
            self.pending = None
            return
        nxt = self.states.get(digest)
        p["index"] += 1
        p["node"] = digest
        prof = profile(nxt.config.profile)
        if (p.get("constructor") and nxt.outcome == "running" and nxt.rig.y == 0
                and prof.base_x[0] <= nxt.rig.x <= prof.base_x[1]):
            self.enqueue(nxt, digest, p["block"][:p["index"]], p["depth"]+1, schedule)
            if action["type"] == "moves":
                p["depth"] += 1
        if nxt.outcome == "arrived" or p["index"] == len(p["block"]):
            prefix = p["prefix"] + p["block"][:p["index"]]
            if nxt.outcome == "arrived":
                self.consider(nxt, prefix, elapsed)
            else:
                self.enqueue(nxt, digest, prefix, p["depth"] + 1, schedule)
            self.pending = None

    def incumbent(self, initial, inc, identity, step, elapsed, schedule):
        if any(inc[k] != identity[k] for k in ("initial_state_hash", "world_hash", "config_hash")):
            raise ValueError("incumbent opening mismatch")
        state = initial
        for i, action in enumerate(inc["actions"], 1):
            if state.outcome != "running" or action.get("type") not in {
                "moves", "scan", "sell", "buy", "switch_bit", "use", "jettison",
            }:
                raise ValueError("infeasible incumbent action")
            state, reply = step(state, action)
            self.work += 1
            if not reply["ok"] or (action["type"] == "moves" and not reply["executed"]):
                raise ValueError("infeasible incumbent action")
            prof = profile(initial.config.profile)
            if state.outcome == "running" and state.rig.y == 0 and prof.base_x[0] <= state.rig.x <= prof.base_x[1]:
                self.enqueue(state, self.states.insert(state), inc["actions"][:i], i, schedule)
        if state.outcome != "arrived":
            raise ValueError("incumbent did not arrive")
        self.consider(state, inc["actions"], elapsed)

    def stage_checkpoint(self, path, identity, parent_sha, prior_work, schedule):
        data = dict(identity=identity, planner="P_A", seed=self.seed, cache_scope=self.cache_scope,
                    states=self.states.records, arrays=self.states.arrays, pruned=self.pruned,
                    constructor_index=self.constructor_index, constructor_cursor=self.constructor_cursor,
                    constructor_active=self.constructor_active, insertions=self.insertions,
                    queue=list(self.queue), overflow=self.overflow, pending=self.pending,
                    cache=[[k, a, v] for (k, a), v in self.cache.items()], seen=self.seen,
                    standard_expanded=self.standard_expanded, fallback_checked=self.fallback_checked,
                    work=self.work, best=self.best, curve=self.curve)
        body = zlib.compress(canon(data), level=1)
        file_hash = sha256(body)
        footer = dict(body_sha=file_hash.hexdigest(), schedule=schedule, constructor_cpu=self.constructor_cpu,
                      checkpoint_parent_sha=parent_sha, work_units_total=self.work,
                      work_units_this_run=self.work-prior_work)
        with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
            try:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                os.unlink(f.name)
                raise
        return Path(f.name), file_hash, len(body), footer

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
        self.states.records, self.states.arrays = d["states"], d["arrays"]
        self.constructor_index, self.constructor_cursor = d["constructor_index"], d["constructor_cursor"]
        self.constructor_active = d["constructor_active"]
        self.constructor_cpu = header["constructor_cpu"]
        self.insertions, self.pruned = d["insertions"], d["pruned"]
        self.queue, self.overflow = deque(d["queue"]), d["overflow"]
        self.standard_expanded = d["standard_expanded"]
        self.fallback_checked = d["fallback_checked"]
        if schedule == "audit" and header["schedule"] == "standard":
            # Widen each standard iterator once. Exact steps already in cache
            # cost no additional work when the wider iterator rediscovers them.
            self.queue.extend(self.standard_expanded)
            self.standard_expanded = []
            self.queue.extend(self.overflow)
            self.overflow = []
            for label in self.queue:
                if label.get("schedule") == "standard":
                    label.update(cursor=0, schedule="audit")
            if len(self.queue) > 4096:
                self.balance(4096, schedule)
        self.cache = {(h, a): v for h, a, v in d["cache"]}
        self.seen, self.pending = d["seen"], d["pending"]
        self.best, self.curve, self.work = d["best"], d["curve"], d["work"]
        self.previous_cpu = header["cpu_s_total"]
        return _digest(image)


def _publish(path, staged, previous_cpu, result, elapsed):
    temp, prefix_hash, size, footer = staged
    # The durable footer and the final clock reading must name the same instant
    # at reporting precision. Round upward so a completed write is fully charged.
    # On a bin crossing, restage the immutable prefix and retry the small footer.
    quantum_ms = 1
    while True:
        before = math.ceil(elapsed() * 1000 / quantum_ms) * quantum_ms / 1000
        footer.update(cpu_s=before, cpu_s_total=previous_cpu + before)
        trailer = b"\n" + canon(footer)
        digest = prefix_hash.copy()
        digest.update(trailer)
        try:
            with temp.open("ab") as f:
                f.write(trailer)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        result["checkpoint_id"] = digest.hexdigest()
        after = math.ceil(elapsed() * 1000 / quantum_ms) * quantum_ms / 1000
        if after == before:
            result["cpu_s"] = after
            return result

        # Use a fresh inode so readers always see a whole, checksummed image.
        # Check the prefix too in case another publisher replaced the pathname.
        with Path(path).open("rb") as source, tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as f:
            temp = Path(f.name)
            try:
                copied = sha256()
                remaining = size
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    copied.update(chunk)
                    f.write(chunk)
                    remaining -= len(chunk)
                if copied.digest() != prefix_hash.digest():
                    raise ValueError("checkpoint replaced during publication")
                del chunk
                f.flush()
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        quantum_ms *= 2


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
    step = engine.step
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
        search.incumbent(initial, incumbent, identity, step, elapsed, schedule)
        search.constructor_active = False
    cpu_model = _cpu_model()
    construction_start = process_time()
    constructor_deadline = construction_start + max(0., 30. - search.constructor_cpu)
    deadline = start + budget_s
    # Cached iterators share the current cutoff as the retained image grows.
    def search_deadline():
        return cutoff

    def construction_deadline():
        return min(cutoff, constructor_deadline)

    while ((search.queue or search.pending or search.constructor_active)
           and (stop_after_units is None or search.work < stop_after_units)):
        nstates = len(search.states.records)
        tail = 0.10 + 0.00002 * nstates
        if checkpoint_out is not None:
            labels = len(search.queue) + len(search.overflow) + len(search.standard_expanded)
            tail = 0.10 + 0.0005 * nstates + 0.0002 * labels
        cutoff = deadline - tail
        if process_time() >= cutoff:
            break
        if not search.fallback_checked and not search.best["arrived"]:
            terminal, _ = step(initial, {"type": "end_run"})
            search.work += 1
            search.best = _witness(terminal, [{"type": "end_run"}])
            search.fallback_checked = True
        elif search.pending is None:
            try:
                if search.constructor_active and process_time() < constructor_deadline:
                    search.next_constructor(initial, construction_deadline)
                else:
                    search.constructor_active = False
                    if not search.queue:
                        break
                    search.next_block(schedule, search_deadline)
            except _Pause:
                if search.constructor_active and process_time() >= constructor_deadline:
                    search.constructor_active = False
                    continue
                break
        else:
            search.advance(step, schedule, elapsed)
    if search.constructor_active:
        search.constructor_cpu += process_time() - construction_start
    result = dict(**search.best, **identity, cpu_model=cpu_model, schedule=schedule, checkpoint_parent_sha=parent_sha,
                  work_units=search.work, search_seed=search_seed, checkpoint_id=None, curve=search.curve)
    previous_cpu = search.previous_cpu
    if checkpoint_out is not None:
        staged = search.stage_checkpoint(checkpoint_out, identity, parent_sha, prior_work, schedule)
    # Break both bound-method LRU cycles and release the frontier before timing
    # the return. Otherwise a later invocation can pay to dismantle this one.
    del search.states.get, search.states.array
    del search
    if checkpoint_out is not None:
        return _publish(checkpoint_out, staged, previous_cpu, result, elapsed)
    result["cpu_s"] = elapsed()
    return result


def plan(seed: int, config: Config, budget_s: float, **kw) -> PlanResult:
    return plan_state(engine.reset(seed, config), budget_s, **kw)
