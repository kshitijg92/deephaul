"""Exact transitions, call packing and open batches (§6.4 obligations 1-4).

Every candidate P_B keeps is the engine's own result. The evaluator caches an
exact transition under the complete starting checkpoint, the canonical action
bytes and the code/rules/config scope. A cache hit returns the stored engine
result, so caching never changes a decision.

Work units count *logical* exact transitions: every engine step the search
requests, whether or not the per-invocation cache serves it. The count is thus
independent of cache state, and a run resumed from a checkpoint reproduces an
uninterrupted run (ISSUES P2-03).
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256

from deephaul.core.canon import canon
from deephaul.core.constants import MOVES_MAX
from deephaul.core.hashing import state_record

ALPHABET = frozenset(("moves", "scan", "buy", "sell", "switch_bit", "use", "jettison", "end_run"))
LIVE = ("running", "call_cap")


def _array(h, arr) -> None:
    h.update(arr.dtype.str.encode())
    h.update(repr(arr.shape).encode())
    h.update(arr.tobytes())


def state_key(state, world_digest: bytes) -> bytes:
    """Digest of every GameState field (the complete checkpoint of obligation 1)."""
    h = sha256(world_digest)
    for arr in (state.terrain, state.ore, state.hazard):
        _array(h, arr)
    k, r, c, g = state.know, state.rig, state.config, state.ledger
    for arr in (k.terrain_k, k.ore_k, k.hz_pos, k.hz_tot):
        _array(h, arr)
    plan = None if state.plan is None else [state.plan.plan_id, state.plan.seq, state.plan.tick, state.plan.know_rev]
    if hasattr(state, "recalls_used"):       # dh-0.3 GameState03 only, so dh-0.2.1 keys are unchanged
        h.update(canon(["recalls_used", state.recalls_used]))
    h.update(canon([
        [c.rules_version, c.profile, c.variant, c.mode, c.tick_budget, c.call_cap, c.obs_format,
         c.view_radius, c.action_set],
        [r.x, r.y, r.fuel, r.hull, r.credits, r.cargo, r.tiers, r.bits_owned, r.bit_active, r.items],
        [k.price_lo, k.price_hi, k.burn_lo, k.burn_hi, k.dmg_seen, k.heat_rate_seen],
        state.know_rev, state.sold_surface, state.tick, state.calls, state.scan_index,
        state.invalid_streak, state.max_depth, state.outcome, plan,
        [g.fuel_burned, g.fuel_added, g.fuel_wasted, g.hull_lost, g.hull_restored, g.credits_earned,
         g.credits_spent, g.ore_mined, g.ore_sold, g.ore_jettisoned, g.ore_blasted, g.ore_lost],
    ]))
    return h.digest()


class Deadline(Exception):
    """The CPU budget expired inside uncommitted work; the caller rolls that work back."""


class Exact:
    """The single gate to the engine, with a per-invocation exact cache."""

    def __init__(self, backend, world, world_digest: bytes, scope: bytes, *, limit: int = 4096):
        self.backend, self.world, self.world_digest = backend, world, world_digest
        self.scope = scope
        self.deadline: float | None = None   # time.process_time() limit for counted search work
        self.cache: OrderedDict[bytes, tuple] = OrderedDict()
        self.limit = limit
        self.units = 0          # logical exact transitions requested by the search (deterministic)
        self.executed = 0       # transitions the engine actually ran (diagnostic only)
        self.hits = 0

    def key(self, state) -> bytes:
        digest = self.world_digest if state.world is self.world else world_digest(state.world)
        return state_key(state, digest)

    def step(self, state, action: dict, *, counted: bool = True):
        if action["type"] not in ALPHABET:
            raise AssertionError(f"P_B never submits {action['type']!r}")
        if counted:
            if self.deadline is not None and time.process_time() > self.deadline:
                raise Deadline
            self.units += 1
        key = sha256(self.scope + self.key(state) + canon(action)).digest()
        found = self.cache.get(key)
        if found is not None:
            self.hits += 1
            self.cache.move_to_end(key)
            return found
        self.executed += 1
        result = self.backend.step(state, action)
        self.cache[key] = result
        if len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return result


def world_digest(world) -> bytes:
    """Binary digest of the canonical world record (hex form is PlanResult.world_hash)."""
    return sha256(canon(state_record(world))).digest()


def batch_cap(state) -> int:
    return 1 if state.config.action_set == "primitive" else MOVES_MAX


def chunks(seq: str, cap: int) -> list[str]:
    """Pack a direction string into `moves` batches of at most `cap` primitives."""
    return [seq[i:i + cap] for i in range(0, len(seq), cap)]


@dataclass(frozen=True, slots=True)
class Open:
    """An open `moves` batch: E-011 Batch mode "open" (start, prefix, remaining)."""
    start: object          # the idle state before the batch's single call
    prefix: str            # directions submitted so far, all executed without interruption

    def remaining(self, cap: int) -> int:
        return cap - len(self.prefix)


@dataclass(frozen=True, slots=True)
class Label:
    """An exact search label: the engine state after `actions`, plus packing state."""
    state: object
    actions: tuple
    open: Open | None = None

    def live(self) -> bool:
        s = self.state
        return s.outcome == "running" or (s.outcome == "call_cap" and self.open is not None)

    def batch_key(self) -> tuple:
        """Packing part of the future-relevant identity (mode, prefix length)."""
        return ("idle", 0) if self.open is None else ("open", len(self.open.prefix))


def push(ex: Exact, lab: Label, action: dict) -> tuple[Label, dict]:
    """Submit one non-movement action. A refused action is not committed."""
    if lab.state.outcome != "running":
        return lab, {"ok": False, "error": "episode_over"}
    state, reply = ex.step(lab.state, action)
    if not reply["ok"]:
        return lab, reply
    return Label(state, lab.actions + (action,), None), reply


def push_moves(ex: Exact, lab: Label, seq: str) -> tuple[Label, int, str | None]:
    """Submit directions, extending an open batch first. Returns (label, executed, interrupted).

    Batches close on interruption, on a terminal primitive, on exact tick exhaustion
    and at the length limit. An extension re-executes the whole batch from its idle
    start, so the cached key covers start state, pending prefix and capacity.
    """
    cap = batch_cap(lab.state)
    done = 0
    while seq:
        o = lab.open
        if o is not None and len(o.prefix) < cap and lab.state.outcome in LIVE:
            chunk, seq = seq[:o.remaining(cap)], seq[o.remaining(cap):]
            start, full = o.start, o.prefix + chunk
            base = len(o.prefix)
            actions = lab.actions[:-1]
        elif lab.state.outcome == "running":
            chunk, seq = seq[:cap], seq[cap:]
            start, full, base, actions = lab.state, chunk, 0, lab.actions
        else:
            return lab, done, None
        action = {"type": "moves", "seq": full}
        state, reply = ex.step(start, action)
        if not reply["ok"]:
            return lab, done, reply["error"]
        new = reply["executed"] - base
        if new < 0:
            raise AssertionError("an extended batch diverged from its executed prefix")
        clean = new == len(chunk) and reply["interrupted"] is None
        keep = clean and state.outcome in LIVE and len(full) < cap
        lab = Label(state, actions + (action,), Open(start, full) if keep else None)
        done += new
        if not clean:
            return lab, done, reply["interrupted"]
        if state.outcome not in LIVE:
            return lab, done, None
    return lab, done, None


def replay(ex: Exact, initial, actions, *, counted: bool = False) -> list:
    """Exact states after each action from `initial` (restoration is not search work)."""
    states, state = [initial], initial
    for action in actions:
        state, _ = ex.step(state, action, counted=counted)
        states.append(state)
    return states
