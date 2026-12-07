"""Feasibility-first constructors and the macro completion beam (§6.4 P_B).

A constructor finances the gate with surface trips, buys a survivable loadout and
reaches the floor. From every base checkpoint at which the gate can be financed it
tries exact final excursions, so it holds the best arrival reachable so far. The
same expansion machinery, at width 128 (256 on the audit schedule), is the repair
beam of the large-neighbourhood search. Every label is an exact engine state.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from deephaul.core import constants as C
from deephaul.core.canon import canon

from .bound import sprint_bound, unpaid_shield
from .exact import Label
from .macros import (Ctx, _blast_tree, compile_intent, final_estimate, final_sites, to_xy,
                     trip_proposals)
from .model import BIT, CELL, CHARGE, HOLD, HULL, KEEL, KIT, LINE, OFF, RECALL, SCANNER, SHIELD, TANK, Sim
from .routes import PREFS, depot_tiles, nearest


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    pref: int = 0                      # route preference for trips (routes.PREFS)
    final_pref: int = 0
    max_sites: int = 8                 # per trip; 4+ site trips are ordinary
    fill: int = 100                    # percent of the hold a trip aims to fill (underfill below 100)
    upgrades: tuple = ()               # ((sku, tier), ...) bought in order once affordable
    recall: bool = False               # haul by recall
    w_time: int = 10                   # weight on ticks in target scores
    kits: int = 0                      # extra repair kits in the final loadout
    jitter: int = 0                    # permille noise on target scores (seeded)
    lams: tuple = (0, 8000, 10 ** 9)   # final pickup detour prices (milli-credits per tick)
    retains: tuple = ("all", "none")


# Frozen construction policies; seed index k >= len uses POLICIES[k % len] with jitter.
POLICIES = (                       # the first COLD_SEEDS entries are the cold-run constructors
    Policy("cheap-gate"),
    Policy("time-bit", pref=1, upgrades=(("punch", 1),)),
    Policy("hold-first", max_sites=12, upgrades=(("hold", 1), ("hold", 2))),
    Policy("big-trips", max_sites=16, upgrades=(("hold", 1), ("tank", 1), ("hold", 2), ("punch", 1))),
    Policy("fuel-comb", pref=2, upgrades=(("comb", 1), ("tank", 1))),
    Policy("safe-auger", pref=3, upgrades=(("auger", 1),), kits=1),
    Policy("underfill", fill=70, max_sites=4),
    Policy("recall-haul", recall=True, upgrades=(("tank", 1),)),
)


def policy_for(index: int) -> Policy:
    base = POLICIES[index % len(POLICIES)]
    return base if index < len(POLICIES) else replace(base, name=f"{base.name}+{index}", jitter=150)


# ---- trajectories --------------------------------------------------------------

CUT_STRIDE = 32          # §6.4: exact checkpoints at most every 32 movement primitives


@dataclass(frozen=True, slots=True)
class Traj:
    intents: tuple          # JSON-able intents
    marks: tuple            # exact label at the start of each intent
    end: Label
    key: tuple              # §6.4 rank (lower is better)

    @property
    def actions(self) -> list:
        return list(self.end.actions)

    def starts(self) -> list[list[int]]:
        return [[len(m.actions), 0 if m.open is None else len(m.open.prefix)] for m in self.marks]

    def cuts(self, stride: int = CUT_STRIDE) -> list[tuple[int, int, int]]:
        """Exact cut points inside intents (§6.4: at most every 32 movement primitives).

        (i, n, k): inside intent i, after the first n actions, the n-th action being a `moves` batch
        cut to its first k primitives (k == its length: the whole action). Intent boundaries are the
        marks themselves; every action boundary inside an intent and every `stride` submitted
        primitives of each batch are cut points."""
        ends = [len(m.actions) for m in self.marks[1:]] + [len(self.end.actions)]
        acts = self.end.actions
        out = []
        for i, mark in enumerate(self.marks):
            for j in range(len(mark.actions), ends[i]):
                seq = acts[j].get("seq") if acts[j]["type"] == "moves" else None
                stops = list(range(stride, len(seq), stride)) + [len(seq)] if seq else [0]
                for k in stops:
                    if (i, j + 1, k) != (i, ends[i], len(seq) if seq else 0):    # the next mark is not a cut
                        out.append((i, j + 1, k))
        return out

    def arrived(self) -> bool:
        return self.end.state.outcome == "arrived"

    def haul(self) -> int:
        return self.end.state.rig.credits if self.arrived() else 0


def annotations(traj: Traj) -> list[dict]:
    """Per-intent annotations from the exact marks: identities [x, y, ore id] of ore tiles taken
    (picked up or blasted), tiles whose terrain changed, service events (sell/buy/switch_bit) and
    item uses (use/jettison)."""
    labels = list(traj.marks) + [traj.end]
    out = []
    for k in range(len(traj.marks)):
        a, b = labels[k].state, labels[k + 1].state
        gone = (a.ore != 0) & (b.ore == 0)
        acts = traj.end.actions[len(labels[k].actions) - (labels[k].open is not None):len(labels[k + 1].actions)]
        out.append({"ore_taken": [[int(x), int(y), int(a.ore[y, x])] for y, x in np.argwhere(gone)],
                    "map_changes": int(np.count_nonzero(a.terrain != b.terrain)),
                    "services": [x for x in acts if x["type"] in ("sell", "buy", "switch_bit")],
                    "items": [x for x in acts if x["type"] in ("use", "jettison")]})
    return out


def rank_key(objective: str, lab: Label) -> tuple:
    s = lab.state
    arrived = s.outcome == "arrived"
    haul = s.rig.credits if arrived else 0
    acts = canon(list(lab.actions))
    if objective == "sprint":
        return (0 if arrived else 1, s.tick if arrived else 0, -haul, s.calls, acts)
    return (0 if arrived else 1, -haul, s.tick, s.calls, acts)


def make_traj(objective: str, intents, marks, end: Label) -> Traj:
    return Traj(tuple(intents), tuple(marks), end, rank_key(objective, end))


# ---- base transaction plans (model-checked; the engine decides) -------------------

def _doer(s: Sim, ops: list):
    def do(action) -> bool:
        err = s.act(action)[0]
        if err is None:
            ops.append(action)
        return err is None
    return do


def _afford_service(s: Sim, kind: str) -> dict | None:
    line = TANK if kind == "refuel" else HULL
    room = s.value(line) - (s.fuel if kind == "refuel" else s.hull)
    if room <= 0:
        return None
    if kind == "refuel":
        q = min(room, s.credits * C.REFUEL_FU_PER_CREDIT)
    else:
        q = min(room, s.credits // C.REPAIR_CREDITS_PER_HP)
    if q <= 0:
        return None
    return {"type": "buy", "item": kind} | ({} if q == room else {"qty": q})


def trip_ops(s: Sim, policy: Policy) -> list[dict]:
    """Sell the hold, buy the next policy upgrades, a recall if hauling by recall, and top up."""
    ops: list = []
    do = _doer(s, ops)
    if any(s.cargo):
        do({"type": "sell"})
    if (s.budget - s.tick) * 100 >= 35 * s.budget:
        for sku, tier in policy.upgrades:
            if sku in LINE and s.tiers[LINE[sku]] < min(tier, len(s.prof.tier_value[LINE[sku]]) - 1):
                if not do({"type": "buy", "item": sku}):
                    break
            elif sku in BIT and not s.owned >> BIT[sku] & 1 and s.prof.bit_price[BIT[sku]] >= 0:
                if not do({"type": "buy", "item": sku}):
                    break
    if (s.budget - s.tick) * 100 >= 35 * s.budget and any(
            lvl and any(s.o[y * s.w:(y + 1) * s.w]) for y, lvl in enumerate(s.lvl)):
        # Ore inside a heat band (vent province): after the policy's own upgrades, buy the shield up to
        # the hottest row's level, so the sealed ore is workable on ordinary trips.
        top = min(max(s.lvl), len(s.prof.tier_value[SHIELD]) - 1)
        while s.tiers[SHIELD] < top and do({"type": "buy", "item": "shield"}):
            pass
    if policy.recall and not s.items[RECALL] and s.prof.item_max[RECALL]:
        do({"type": "buy", "item": "recall"})
    if s.fuel * 10 < s.value(TANK) * 7:
        a = _afford_service(s, "refuel")
        if a:
            do(a)
    if s.hull * 10 < s.value(HULL) * 6:
        a = _afford_service(s, "repair")
        if a:
            do(a)
    return ops


def required_shield(prof, y: int) -> int:
    return max([0] + [C.heat_level(r, prof) - 1 for r in range(y + 1, prof.depot_row + 1)])


def _route_probe(ctx: Ctx, s: Sim, pref: int):
    """Model route to the depot ignoring hull and fuel limits: (tree, goal, keel tiles crossed)."""
    probe = s.clone()
    probe.hull, probe.fuel = 10 ** 9, 10 ** 9
    depot = depot_tiles(probe)
    for blast, p in ((False, PREFS[pref]), (False, PREFS[pref]._replace(cave=True)), (True, PREFS[pref])):
        tr = _blast_tree(ctx, probe, p, depot) if blast else ctx.router.tree(probe, p, depot)
        goal = nearest(tr, depot)
        if goal is not None:
            break
    else:
        return None, None, 0
    x, y, keel = s.x, s.y, 0
    for d in tr.seq(goal):
        dx, dy = OFF[d]
        x, y = x + dx, y + dy
        keel += s.t[y * s.w + x] == KEEL
    return tr, goal, keel


def _route_damage(s: Sim, seq: str) -> tuple[int, int]:
    """(largest single-primitive hull loss, total loss) of `seq` in the model, hull unlimited."""
    probe = s.clone()
    probe.hull, probe.fuel = 10 ** 9, 10 ** 9
    peak = 0
    for d in seq:
        before = probe.hull
        if probe.prim(d) is not None or probe.outcome not in ("running", "arrived"):
            break
        peak = max(peak, before - probe.hull)
        if probe.outcome != "running":
            break
    return peak, 10 ** 9 - probe.hull


def _fuel_plan(s: Sim, need: int) -> tuple[int, int]:
    """Cheapest (tank tiers, fuel cells) whose capacity covers `need`, refuel price included."""
    prof = s.prof
    top = len(prof.tier_value[TANK]) - 1
    best = None
    price = 0
    for t in range(0, top - s.tiers[TANK] + 1):
        if t:
            price += prof.tier_price[TANK][s.tiers[TANK] + t]
        cap = prof.tier_value[TANK][s.tiers[TANK] + t]
        refill = (max(0, cap - s.fuel) + C.REFUEL_FU_PER_CREDIT - 1) // C.REFUEL_FU_PER_CREDIT
        for c in range(0, prof.item_max[CELL] - s.items[CELL] + 1):
            if cap + (s.items[CELL] + c) * C.CELL_FU >= need:
                cand = (price + c * prof.item_price[CELL] + refill, t + c, t, c)
                if best is None or cand < best:
                    best = cand
                break
    return (0, 0) if best is None else (best[2], best[3])


def _ceiling_binds(s: Sim, seq: str) -> bool:
    """The route's true fuel fits, but a knowledge-based admission (burn_hi) refuses a dig."""
    probe = s.clone()
    for d in seq:
        r = probe.prim(d)
        if r == "insufficient_fuel":
            true = s.clone()
            true.bhi = list(true.burn)
            for e in seq:
                if true.prim(e) is not None or not true.running():
                    break
            return true.outcome == "arrived"
        if r is not None or not probe.running():
            return False
    return False


def _choose_bit(ctx: Ctx, s: Sim, policy: Policy, mode: str):
    """The owned or affordable bit with the least route fuel ("fuel") or ticks ("time")."""
    best = None
    for name, b in BIT.items():
        owned = s.owned >> b & 1
        if not owned and (b == 0 or s.prof.bit_price[b] < 0 or s.prof.bit_price[b] > s.credits):
            continue
        probe = s.clone()
        probe.bit = b
        tr, goal, _ = _route_probe(ctx, probe, policy.final_pref)
        if tr is None:
            continue
        metric = (tr.fuel[goal], tr.ticks[goal]) if mode == "fuel" else (tr.ticks[goal], tr.fuel[goal])
        cand = (metric, b != s.bit, b, name, owned)
        if best is None or cand < best:
            best = cand
    return None if best is None or best[2] == s.bit else best


def _route_ok(s: Sim, seq: str) -> bool:
    """The model completes the descent `seq` from `s` with its current resources (arrival)."""
    probe = s.clone()
    for d in seq:
        if probe.prim(d) is not None or probe.outcome != "running":
            break
    return probe.outcome == "arrived"


def final_ops(ctx: Ctx, s: Sim, retain, policy: Policy, bit_mode: str | None = None,
              hold_up: bool = False) -> list[dict] | None:
    """Loadout for a final departure from base: sales, shields, hold, bit, charges, tank, fuel, repair,
    kits. Mandatory purchases make the route feasible; optional services are skipped when they would
    break the tick or call horizon and the model shows the descent succeeding without them."""
    prof = s.prof
    ops: list = []
    do = _doer(s, ops)
    if any(s.cargo):
        if isinstance(retain, dict):          # an exact retained depot load: sell the complement
            sell = {g: n - retain.get(g, 0) for g, n in zip(C.ORE_GLYPHS, s.cargo) if n - retain.get(g, 0) > 0}
            if sell and not do({"type": "sell", "items": sell}):
                return None
        elif retain == "none":
            do({"type": "sell"})
        elif retain == "dense":
            sell = {g: n for g, n in zip(C.ORE_GLYPHS[:2], s.cargo[:2]) if n}
            if sell:
                do({"type": "sell", "items": sell})
    need = required_shield(prof, s.y)
    if need > len(prof.tier_value[SHIELD]) - 1:
        return None
    while s.tiers[SHIELD] < need:
        if not do({"type": "buy", "item": "shield"}):
            return None
    top_hold = len(prof.tier_value[HOLD]) - 1
    if hold_up and s.tiers[HOLD] < top_hold:
        do({"type": "buy", "item": "hold"})       # more depot cargo on the way down
    tr, goal, keel = _route_probe(ctx, s, policy.final_pref)
    if tr is None and s.tiers[HOLD] < top_hold:
        roomy = s.clone()
        roomy.tiers[HOLD] = top_hold
        if _route_probe(ctx, roomy, policy.final_pref)[0] is not None:
            # ore in the shaft does not fit the hold: buy hold tiers until the descent opens
            while tr is None and s.tiers[HOLD] < top_hold and do({"type": "buy", "item": "hold"}):
                tr, goal, keel = _route_probe(ctx, s, policy.final_pref)
    if tr is None and bit_mode is None:
        bit_mode = "time"                                            # the active bit is too slow for the horizon
    if bit_mode is None and tr.fuel[goal] * 11 // 10 + 4 > s.value(TANK) and not s.items[CELL]:
        bit_mode = "fuel"
    if bit_mode is not None:
        pick = _choose_bit(ctx, s, policy, bit_mode)
        if pick is not None:
            name, owned = pick[3], pick[4]
            if do({"type": "switch_bit", "bit": name} if owned else {"type": "buy", "item": name}):
                tr, goal, keel = _route_probe(ctx, s, policy.final_pref)
    if tr is None:
        return None
    if keel > s.items[CHARGE]:
        n = min(keel - s.items[CHARGE], prof.item_max[CHARGE] - s.items[CHARGE])
        if n <= 0 or not do({"type": "buy", "item": "charge"} | ({"qty": n} if n > 1 else {})):
            return None
    seq = tr.seq(goal)
    route_ticks, route_calls = tr.ticks[goal], (len(seq) + C.MOVES_MAX - 1) // C.MOVES_MAX + keel

    def room(ticks: int) -> bool:
        """An optional base action of `ticks` still leaves the descent inside both horizons."""
        return s.tick + ticks + route_ticks <= s.budget and s.calls + 1 + route_calls <= s.cap

    def optional(action, ticks: int) -> None:
        if room(ticks) or not _route_ok(s, seq):
            do(action)

    fuel_need = tr.fuel[goal] * 11 // 10 + 4
    tanks, cells = _fuel_plan(s, fuel_need)
    for _ in range(tanks):
        if not room(C.BUY_TICKS) and _route_ok(s, seq):
            break
        if not do({"type": "buy", "item": "tank"}):
            break
    a = _afford_service(s, "repair")
    if a:
        optional(a, C.SERVICE_TICKS)
    if s.fuel < min(fuel_need, s.value(TANK)):
        a = _afford_service(s, "refuel")
        if a:
            optional(a, C.SERVICE_TICKS)
    if _ceiling_binds(s, seq) and s.tiers[SCANNER] < len(prof.tier_value[SCANNER]) - 1:
        do({"type": "buy", "item": "scanner"})    # paid assays can relax the known burn ceilings
    n = cells
    if n and not room(n * C.BUY_TICKS) and _route_ok(s, seq):
        n = 0
    while n > 0 and not do({"type": "buy", "item": "fuel_cell"} | ({"qty": n} if n > 1 else {})):
        n -= 1
    peak, total = _route_damage(s, seq)
    while peak >= s.value(HULL) and s.tiers[HULL] < len(prof.tier_value[HULL]) - 1:
        if not do({"type": "buy", "item": "hull"}):    # one primitive's damage is lethal: kits cannot help
            break
        peak, total = _route_damage(s, seq)
    a = _afford_service(s, "repair")
    if a:
        optional(a, C.SERVICE_TICKS)
    kit_hp = max(1, min(C.KIT_HP, s.value(HULL)))
    needed = max(0, total - (s.hull - 1) + kit_hp - 1) // kit_hp
    kits = needed + (policy.kits if room(policy.kits * C.BUY_TICKS) else 0)
    kits = min(kits, prof.item_max[KIT] - s.items[KIT])
    while kits > 0 and not do({"type": "buy", "item": "repair_kit"} | ({"qty": kits} if kits > 1 else {})):
        kits -= 1
    return ops


# ---- the completion beam -------------------------------------------------------------

def _cargo_value_sim(sim: Sim) -> int:
    return sum(C.unit_price(sim.price[o], sim.sold[o] + j) for o, n in enumerate(sim.cargo) for j in range(n))


def _cargo_value(state) -> int:
    p, k = state.world.rules.price, state.sold_surface
    return sum(C.unit_price(p[o], k[o] + j) for o, n in enumerate(state.rig.cargo) for j in range(n))


def future_key(lab: Label) -> bytes:
    """Everything future-relevant except the dominance resources (ticks, calls, fuel, hull, credits)."""
    s, k, r = lab.state, lab.state.know, lab.state.rig
    h = sha256()
    for arr in (s.terrain, s.ore, s.hazard, k.terrain_k, k.ore_k, k.hz_pos, k.hz_tot):
        h.update(arr.tobytes())
    h.update(canon([r.x, r.y, r.cargo, r.tiers, r.bits_owned, r.bit_active, r.items, k.price_lo, k.price_hi,
                    k.burn_lo, k.burn_hi, k.dmg_seen, k.heat_rate_seen, s.sold_surface, s.scan_index,
                    s.invalid_streak, s.outcome, list(lab.batch_key())]))
    return h.digest()


def _dominates(a, b) -> bool:
    sa, sb = a.state, b.state
    return (sa.tick <= sb.tick and sa.calls <= sb.calls and sa.rig.fuel >= sb.rig.fuel
            and sa.rig.hull >= sb.rig.hull and sa.rig.credits >= sb.rig.credits)


def select(ctx: Ctx, nodes: list, width: int, rate: int) -> tuple[list, int]:
    """Safe dominance inside identical future keys, then heuristic truncation (counted apart)."""
    groups: dict[bytes, list] = {}
    for node in nodes:
        groups.setdefault(future_key(node[0]), []).append(node)
    kept, proved = [], 0
    for members in groups.values():
        prefixes = [canon(list(m[0].actions)) for m in members]
        for i, node in enumerate(members):
            # on an exact resource tie the canonically smaller action prefix is the one preserved
            if any(_dominates(other[0], node[0]) and (not _dominates(node[0], other[0]) or prefixes[j] < prefixes[i])
                   for j, other in enumerate(members) if j != i):
                proved += 1
            else:
                kept.append(node)

    def score(node):
        s = node[0].state
        value = s.rig.credits + _cargo_value(s)
        if ctx.objective == "sprint":
            need = unpaid_shield(ctx.prof, 0, s.rig.tiers[SHIELD]) + 200
            h = 4 * min(value, need) - s.tick
        else:
            h = value * 1000 - rate * s.tick
        return (-h, s.tick, s.calls, canon(list(node[0].actions)))

    kept.sort(key=score)
    return kept[:width], proved


def _pruned(ctx: Ctx, lab: Label, floor) -> bool:
    if floor is None or not floor.arrived():
        return False
    if ctx.objective == "sprint":
        return sprint_bound(lab.state) > floor.end.state.tick
    return ctx.bounds.haul(lab.state) < floor.haul()


def expansions(ctx: Ctx, lab: Label, policy: Policy, rng, k: int, retains=None) -> tuple[list, list]:
    """(final chains, continuation chains) from one label, as intent lists."""
    sim = Sim.of(lab.state)
    finals, trips = [], []
    seen = set()

    def add(bucket, chain):
        key = canon(chain)
        if key not in seen:
            seen.add(key)
            bucket.append(chain)

    est = final_estimate(ctx, sim, policy.final_pref)
    reserve = est[0] if est else 0
    if sim.at_base():
        alternatives = any((sim.owned >> b & 1 and b != sim.bit) or (not sim.owned >> b & 1 and b and
                           0 <= sim.prof.bit_price[b] <= sim.credits) for b in BIT.values())
        bigger = (sim.tiers[HOLD] < len(sim.prof.tier_value[HOLD]) - 1
                  and sim.prof.tier_price[HOLD][sim.tiers[HOLD] + 1] <= sim.credits + _cargo_value_sim(sim))
        variants = [(retain, bit_mode, False) for retain in (retains if retains is not None else policy.retains)
                    for bit_mode in ((None, "fuel", "time") if alternatives else (None,))]
        if bigger:
            variants.append(("all", None, True))     # buy the next hold tier for more depot cargo
        for retain, bit_mode, hold_up in variants:
            s = sim.clone()
            ops = final_ops(ctx, s, retain, policy, bit_mode, hold_up)
            if ops is None:
                continue
            for lam in policy.lams:
                sites = final_sites(ctx, s, lam, policy.final_pref)
                add(finals, ([["base", ops]] if ops else []) + [["final", to_xy(ctx, sites), policy.final_pref]])
        if est is not None:
            s = sim.clone()
            ops = trip_ops(s, policy)
            calls_left = s.cap - s.calls - est[1]
            if s.running() and calls_left > 2:
                for sites in trip_proposals(ctx, s, policy, reserve + 4, k, rng):
                    ret = "recall" if s.items[RECALL] and not s.recall_spent() else "foot"
                    add(trips, ([["base", ops]] if ops else []) + [["trip", to_xy(ctx, sites), ret, policy.pref]])
    else:
        for lam in policy.lams:
            add(finals, [["final", to_xy(ctx, final_sites(ctx, sim, lam, policy.final_pref)), policy.final_pref]])
        ret = "recall" if sim.items[RECALL] and not sim.recall_spent() else "foot"
        add(trips, [["trip", [], ret, policy.pref]])
        for sites in trip_proposals(ctx, sim, policy, reserve + 4, k, rng):
            add(trips, [["trip", to_xy(ctx, sites), ret, policy.pref]])
    return finals, trips


def run_chain(ctx: Ctx, node, chain):
    lab, intents, marks = node
    intents, marks = list(intents), list(marks)
    for intent in chain:
        if not lab.live():
            return None
        nxt = compile_intent(ctx, lab, intent)
        if nxt is None:
            return None
        if intent[0] == "base" and nxt.actions == lab.actions:
            continue                      # every transaction was refused: nothing to record
        marks.append(lab)
        intents.append(intent)
        lab = nxt
    return lab, intents, marks


class Beam:
    """Counters of the completion beam, kept per invocation."""

    def __init__(self):
        self.expanded = self.children = self.proved = self.truncated = self.pruned = 0


def complete(ctx: Ctx, node, policy: Policy, *, width: int, rng, work_cap: int, floor=None,
             retains=None, stats: Beam | None = None, depth_cap: int = 64) -> Traj | None:
    """Best arrival reachable from `node` = (label, intents, marks) by the macro beam."""
    stats = stats or Beam()
    start_units = ctx.ex.units
    k = 2                                    # a second proposal backs up a trip the engine rejects
    rate = 1000 * floor.haul() // max(1, ctx.initial.config.tick_budget) if floor and floor.arrived() else 1000
    frontier = [node]
    best = None
    for _ in range(depth_cap):
        children = []
        for lab_node in frontier:
            if ctx.ex.units - start_units >= work_cap:
                break
            lab = lab_node[0]
            if not lab.live():
                continue
            stats.expanded += 1
            finals, trips = expansions(ctx, lab, policy, rng, k, retains)
            arrived_here = False
            for chain in finals:
                result = run_chain(ctx, lab_node, chain)
                if result is None or result[0].state.outcome != "arrived":
                    continue
                arrived_here = True
                cand = make_traj(ctx.objective, result[1], result[2], result[0])
                if best is None or cand.key < best.key:
                    best = cand
            if ctx.objective == "sprint" and arrived_here:
                continue
            made = 0
            for chain in trips:
                if ctx.ex.units - start_units >= work_cap or (width == 1 and made):
                    break
                result = run_chain(ctx, lab_node, chain)
                if result is None or not result[0].live():
                    continue
                arrivals = [t for t in (best, floor) if t is not None and t.arrived()]
                if arrivals and _pruned(ctx, result[0], min(arrivals, key=lambda t: t.key)):
                    stats.pruned += 1
                    continue
                children.append(result)
                made += 1
        stats.children += len(children)
        frontier, proved = select(ctx, children, width, rate)
        stats.proved += proved
        stats.truncated += max(0, len(children) - proved - len(frontier))
        if not frontier or ctx.ex.units - start_units >= work_cap:
            break
    return best


def construct(ctx: Ctx, root: Label, index: int, rng, *, work_cap: int, floor=None) -> Traj | None:
    """Constructor seed `index`: a width-1 beam under its own frozen policy."""
    return complete(ctx, (root, (), ()), policy_for(index), width=1, rng=rng, work_cap=work_cap, floor=floor)


def node_at_cut(ctx: Ctx, traj: Traj, cut: tuple[int, int, int]):
    """The exact search node at a cut inside intent i, or None.

    The executed part of intent i becomes a raw intent; a cleanly executed partial batch stays open,
    so a repair can extend it without paying another call."""
    from .exact import LIVE, Open, batch_cap
    i, n, k = cut
    mark = traj.marks[i]
    acts = traj.end.actions
    first = len(mark.actions)
    if mark.open is not None and len(acts[first - 1]["seq"]) > len(mark.open.prefix):
        first -= 1                                   # intent i began by extending the mark's open batch
    raw = [dict(a) for a in acts[first:n]]
    if not raw:
        return None
    if raw[-1]["type"] == "moves" and 0 < k < len(raw[-1]["seq"]):
        raw[-1] = {"type": "moves", "seq": raw[-1]["seq"][:k]}
    before = compile_intent(ctx, mark, ["raw", raw[:-1]])
    if before is None:
        return None
    last = raw[-1]
    o = before.open
    extends = (o is not None and last["type"] == "moves" and len(last["seq"]) > len(o.prefix)
               and last["seq"].startswith(o.prefix))
    start = o.start if extends else before.state
    lab = compile_intent(ctx, before, ["raw", [last]])
    if lab is None:
        return None
    if last["type"] == "moves" and len(last["seq"]) < batch_cap(start) and lab.state.outcome in LIVE:
        _, reply = ctx.ex.step(start, last)          # the exact cache holds this very transition
        if reply["interrupted"] is None and reply["executed"] == len(last["seq"]):
            lab = Label(lab.state, lab.actions, Open(start, last["seq"]))
    return lab, tuple(traj.intents[:i]) + (["raw", raw],), tuple(traj.marks[:i]) + (mark,)


def node_at(traj: Traj, i: int):
    """The exact search node at the start of intent i (i == len: the end label)."""
    if i >= len(traj.intents):
        return traj.end, traj.intents, traj.marks
    return traj.marks[i], traj.intents[:i], traj.marks[:i]


def rng_for(search_seed: int, tag: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([search_seed & (2 ** 64 - 1), 0x5042, tag])))
