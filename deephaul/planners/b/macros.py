"""Macro compilation: (exact label, intent) -> next exact label, or None.

Intents are JSON-able lists, so trajectories and checkpoints can store them:

    ["base", [action, ...]]                  base transactions; refused ones are dropped
    ["trip", [[x, y], ...], ret, pref]       visit ore tiles in order; ret "foot", "recall" or "none"
    ["final", [[x, y], ...], pref]           visit tiles, then reach the depot row (arrival)
    ["raw", [action, ...]]                   replay an incumbent's actions exactly
    ["dump", {glyph: n}]                     jettison (clipped to the hold)
    ["end"]                                  end_run (closes a failed search only)

Movement is routed by P_B's own grid labels on the label's exact maps, compiled
into `moves` batches (extending an open batch first), and executed exactly. After
a hazard interruption the route continues from the actual position; after a
displacement (a cave-in fall) it is re-routed. Kits, fuel cells and charges are
inserted where the model predicts a lethal step, a fuel refusal or a keel tile.
"""
from __future__ import annotations

from deephaul.core import constants as C

from .exact import Label, push, push_moves
from .model import CELL, CHARGE, FREE, HOLD, HULL, KEEL, KIT, OFF, RECALL, SCANNER, SHIELD, TANK, Sim
from .routes import PREFS, Pref, base_tiles, depot_tiles, falls, nearest


class Ctx:
    """Per-invocation search context: engine gate, router, bounds and objective."""

    def __init__(self, ex, router, bounds, initial):
        self.ex, self.router, self.bounds = ex, router, bounds
        self.initial = initial
        self.objective = initial.config.mode
        self.prof = C.profile(initial.config.profile)
        self.w = self.prof.width


def _relief(sim: Sim) -> tuple[int, int]:
    return sim.items[CELL] * C.CELL_FU, sim.items[KIT] * min(C.KIT_HP, sim.value(HULL))


def _position_after(x: int, y: int, seq: str) -> tuple[int, int]:
    for d in seq:
        dx, dy = OFF[d]
        x, y = x + dx, y + dy
    return x, y


def travel(ctx: Ctx, lab: Label, seq: str) -> tuple[Label, str]:
    """Execute a planned direction string. Status: done, displaced or fail."""
    ex = ctx.ex
    for _ in range(4 * len(seq) + 8):
        if not seq:
            return lab, "done"
        if not lab.live():
            return lab, "done" if lab.state.outcome == "arrived" else "fail"
        sim = Sim.of(lab.state)
        probe = sim.clone()
        safe, verdict, where, pre = 0, None, [], []
        for d in seq:
            dx, dy = OFF[d]
            nx, ny = probe.x + dx, probe.y + dy
            if 0 <= nx < probe.w and 0 <= ny < probe.h and probe.t[ny * probe.w + nx] == KEEL:
                verdict = "keel"
                break
            pre.append((probe.hull, probe.fuel, probe.y))
            r = probe.prim(d)
            if r is not None:
                verdict = r
                break
            if probe.outcome == "destroyed":
                verdict = "dead"
                break
            safe += 1
            where.append((probe.x, probe.y))
            if probe.hit or probe.outcome != "running":
                break
        item, at = None, safe
        if verdict == "insufficient_fuel" and _scan_relaxes(probe, seq[safe]):
            item = {"type": "scan"}            # an assay lowers the binding known burn ceiling
        elif verdict == "dead" and sim.items[KIT]:
            at = _item_point(pre, sim.value(HULL), C.KIT_HP, 0, lambda y: C.USE_TICKS[KIT] * sim.heat_tick(y))
            item = None if at is None else {"type": "use", "item": "repair_kit"}
        elif verdict == "insufficient_fuel" and sim.items[CELL]:
            at = _item_point(pre, sim.value(TANK), C.CELL_FU, 1, lambda y: C.USE_TICKS[CELL] * sim.heat_tick(y))
            item = None if at is None else {"type": "use", "item": "fuel_cell"}
        elif verdict == "keel" and sim.items[CHARGE]:
            item = {"type": "use", "item": "charge", "dir": seq[safe]}
        if item is not None:
            if at:
                lab, done, intr = push_moves(ex, lab, seq[:at])
                if done < at:
                    # stopped early: only a hazard interruption is recoverable, by re-routing
                    return lab, "displaced" if intr == "hazard_damage" and lab.live() else "fail"
                seq = seq[at:]
            lab2, reply = push(ex, lab, item)
            if not reply["ok"] or lab2.state.outcome != "running":
                return lab, "fail"
            lab = lab2
            continue
        start = (lab.state.rig.x, lab.state.rig.y)
        lab, done, intr = push_moves(ex, lab, seq)
        if done == len(seq):
            return lab, "done"
        if intr != "hazard_damage" or not lab.live():
            return lab, "fail"
        # the model predicts cave-in falls, so a fall it foresaw needs no re-route
        planned = where[done - 1] if 0 < done <= len(where) else _position_after(*start, seq[:done])
        seq = seq[done:]
        if (lab.state.rig.x, lab.state.rig.y) != planned:
            return lab, "displaced"
    return lab, "fail"


def _item_point(pre, cap: int, gain: int, k: int, heat) -> int | None:
    """Steps to take before using a kit (k=0, hull) or cell (k=1, fuel), or None.

    Among the points where the item is accepted and its own heat ticks are survivable, take the
    earliest whose waste (overflow above the cap) is within a tenth of the item's gain of the least
    possible waste: an early use that wastes no more never splits a movement batch (one call less)."""
    ok = [j for j, r in enumerate(pre) if r[k] < cap and r[0] > heat(r[2])]
    if not ok:
        return None
    waste = {j: max(0, pre[j][k] + gain - cap) for j in ok}
    least = min(waste.values())
    return next(j for j in ok if waste[j] <= least + gain // 10)


def _scan_relaxes(probe: Sim, d: str) -> bool:
    """True if a scan here would make the refused dig affordable (scanner tier >= 1 assays)."""
    if probe.tiers[SCANNER] < 1 or probe.fuel < C.SCAN_FUEL:
        return False
    after = probe.clone()
    if after.act({"type": "scan"})[0] is not None or not after.running():
        return False
    dx, dy = OFF[d]
    c = after.costs(after.x + dx, after.y + dy, d, after.mass)
    return not isinstance(c, str) and after.fuel >= c[2]


def _blast_tree(ctx: Ctx, sim: Sim, pref: Pref, targets):
    """Route that may cross keel tiles: each costs a charge use (4 ticks) plus the move into it."""
    return ctx.router.tree(sim, pref, targets, relief=_relief(sim), blast=True)


def _through_cave(ctx: Ctx, sim: Sim, pref: Pref, targets):
    """Fallback past unstable ground: the target itself, else the cave-in tile whose landing
    (after its deterministic fall) is nearest the targets. The caller re-routes after the fall."""
    tr = ctx.router.tree(sim, pref, None, relief=_relief(sim))
    goal = nearest(tr, targets)
    if goal is not None:
        return tr, goal
    w = sim.w
    best = None
    for i, z in enumerate(sim.z):
        if z != 2 or not tr.reached(i):
            continue
        land = i + falls(sim, i) * w
        lx, ly = land % w, land // w
        dist = min(abs(lx - t % w) + abs(ly - t // w) for t in targets)
        cand = (dist, tr.cost[i], i)
        if best is None or cand < best:
            best = cand
    return tr, (None if best is None else best[2])


def go(ctx: Ctx, lab: Label, targets: frozenset[int], pref: int, *, final: bool = False,
       blast: bool = False) -> Label | None:
    for _ in range(8):
        st = lab.state
        if st.outcome == "arrived":
            return lab if final else None
        if not lab.live():
            return None
        sim = Sim.of(st)
        if sim.y * sim.w + sim.x in targets:
            return lab
        tr = goal = None
        if PREFS[pref].blast and sim.items[CHARGE]:
            tr = _blast_tree(ctx, sim, PREFS[pref], targets)
            goal = nearest(tr, targets)
        if goal is None:
            tr = ctx.router.tree(sim, PREFS[pref], targets, relief=_relief(sim))
            goal = nearest(tr, targets)
        if goal is None and blast and sim.items[CHARGE]:
            tr = _blast_tree(ctx, sim, PREFS[pref], targets)
            goal = nearest(tr, targets)
        if goal is None and not PREFS[pref].cave:
            tr, goal = _through_cave(ctx, sim, PREFS[pref]._replace(cave=True), targets)
        if goal is None:
            return None
        lab, status = travel(ctx, lab, tr.seq(goal))
        if status == "fail":
            return None
        if lab.state.outcome == "arrived":
            return lab if final else None
        rig = lab.state.rig
        if status == "done" and rig.y * sim.w + rig.x in targets:
            return lab
    return None


def _site_done(state, x: int, y: int) -> bool:
    return not state.ore[y, x] and int(state.terrain[y, x]) in FREE


def compile_intent(ctx: Ctx, lab: Label, intent) -> Label | None:
    kind = intent[0]
    ex = ctx.ex
    if kind == "base":
        for action in intent[1]:
            nxt, reply = push(ex, lab, action)
            if reply["ok"]:
                lab = nxt
        return lab
    if kind == "raw":
        for action in intent[1]:
            o = lab.open
            if (o is not None and action["type"] == "moves" and len(action["seq"]) > len(o.prefix)
                    and action["seq"].startswith(o.prefix) and lab.state.outcome in ("running", "call_cap")):
                # the recorded batch extends the open batch it starts with: re-execute it from that start
                state, reply = ex.step(o.start, action)
                if not reply["ok"] or reply["executed"] < len(o.prefix):
                    return None
                lab = Label(state, lab.actions[:-1] + (action,), None)
                continue
            if lab.state.outcome != "running":
                return None
            state, reply = ex.step(lab.state, action)
            if not reply["ok"]:
                return None
            lab = Label(state, lab.actions + (action,), None)
        return lab
    if kind == "end":
        nxt, reply = push(ex, lab, {"type": "end_run"})
        return nxt if reply["ok"] else None
    if kind == "dump":                     # jettison, clipped to what is held at that point
        held = dict(zip(C.ORE_GLYPHS, lab.state.rig.cargo))
        items = {g: min(n, held[g]) for g, n in intent[1].items() if min(n, held[g]) > 0}
        if not items:
            return lab
        nxt, reply = push(ex, lab, {"type": "jettison", "items": items})
        return nxt if reply["ok"] else None
    sites, pref = intent[1], intent[-1]
    blast = lab.state.rig.items[CHARGE] > 0
    for x, y in sites:
        if _site_done(lab.state, x, y):
            continue
        lab = go(ctx, lab, frozenset((y * ctx.w + x,)), pref, blast=blast)
        if lab is None:
            return None
    if kind == "final":
        sim = Sim.of(lab.state)
        return go(ctx, lab, depot_tiles(sim), pref, final=True, blast=lab.state.rig.items[CHARGE] > 0)
    if intent[2] == "none":                # stays underground (a later intent continues)
        return lab
    if intent[2] == "recall":
        nxt, reply = push(ex, lab, {"type": "use", "item": "recall"})
        return nxt if reply["ok"] and nxt.state.outcome == "running" else None
    return go(ctx, lab, base_tiles(Sim.of(lab.state)), pref, blast=blast)


def compile_all(ctx: Ctx, lab: Label, intents) -> tuple[Label, list]:
    """Compile intents in order, dropping any that fail. Returns (label, kept intents)."""
    kept = []
    for intent in intents:
        if not lab.live():
            break
        nxt = compile_intent(ctx, lab, intent)
        if nxt is not None:
            lab = nxt
            kept.append(intent)
    return lab, kept


# ---- site proposals ---------------------------------------------------------------

def ore_tiles(sim: Sim) -> list[int]:
    return [i for i, o in enumerate(sim.o) if o]


def home_estimate(sim: Sim, x: int, y: int, mass: int) -> tuple[int, int]:
    """Ticks and fuel to walk home up an open shaft from (x, y) at `mass`."""
    lo, hi = sim.prof.base_x
    steps = y + max(0, lo - x, x - hi)
    return steps + y * C.lift_ticks(mass), steps + y * C.lift_fuel(mass)


def final_estimate(ctx: Ctx, sim: Sim, pref: int = 0) -> tuple[int, int] | None:
    """Ticks and calls of a direct final descent from `sim`, with the gate already financed."""
    probe = sim.clone()
    required = max([0] + [C.heat_level(r, probe.prof) - 1 for r in range(probe.y + 1, probe.prof.depot_row + 1)])
    probe.tiers[SHIELD] = max(probe.tiers[SHIELD], min(required, len(probe.prof.tier_value[SHIELD]) - 1))
    probe.hull = probe.fuel = 10 ** 6         # fuel, repairs, kits and cells are bought before departure
    probe.items[KIT] = probe.prof.item_max[KIT]
    if required > len(probe.prof.tier_value[SHIELD]) - 1:
        return None                          # no purchasable shield crosses: no final from here
    depot = depot_tiles(probe)
    # optimistic reserve: the fastest bit through vent glass and core rock that is owned or for sale
    # (finals are tried exactly at every financed base visit, so optimism only widens exploration)
    bits = sorted((C.dig_ticks(6, b) + C.dig_ticks(7, b), b) for b in range(len(C.BITS))
                  if probe.owned >> b & 1 or (b and probe.prof.bit_price[b] >= 0))
    for _, bit in bits[:2]:
        probe.bit = bit
        for tree in (lambda: ctx.router.tree(probe, PREFS[pref], depot, relief=_relief(probe)),
                     lambda: _blast_tree(ctx, probe, PREFS[pref], depot),
                     lambda: ctx.router.tree(probe, PREFS[pref]._replace(cave=True), depot,
                                             relief=_relief(probe))):
            tr = tree()
            goal = nearest(tr, depot)
            if goal is not None:
                steps = tr.steps[goal]
                return tr.ticks[goal] + 12, (steps + C.MOVES_MAX - 1) // C.MOVES_MAX + 8
    rows = probe.prof.depot_row - probe.y      # unresolved (e.g. a fall on the way): coarse estimate
    return 8 * rows + 12, rows // C.MOVES_MAX + 10


def score_site(value: int, ticks: int, fuel: int, dmg: int, w_time: int) -> int:
    """P_B's own target score: net credits per weighted tick, in milli-credits."""
    net = 1000 * value - 200 * fuel - 2000 * dmg
    return net * 10 // max(1, w_time * max(1, ticks))


GROW_RADIUS = 60     # ticks-equivalent radius of the next-site search while growing a trip


def grow_trip(ctx: Ctx, sim: Sim, first: int, policy, reserve: int, rng=None) -> list[int]:
    """Greedy cluster from `first`: add the best marginal ore tile while it pays and fits."""
    pref = PREFS[policy.pref]
    s = sim.clone()
    cap = s.value(HOLD) * policy.fill // 100
    sites = []
    target = first
    for _ in range(policy.max_sites):
        # later sites are searched within a neighbourhood of the current one (GROW_RADIUS ticks)
        tr = ctx.router.tree(s, pref, None if sites else frozenset((target,)), relief=_relief(s),
                             limit=(pref.wt + pref.wf) * GROW_RADIUS if sites else None)
        if not sites:
            if not tr.reached(target):
                return []
            pick = target
        else:
            pick, best = None, 0
            hx, hy = s.x, s.y
            base_t, _ = home_estimate(s, hx, hy, s.mass)
            for i in ore_tiles(s):
                if not tr.reached(i):
                    continue
                o = s.o[i] - 1
                m = s.mass + C.ORE_MASS[o]
                if m > cap:
                    continue
                bt, bf = home_estimate(s, i % s.w, i // s.w, m)
                extra = tr.ticks[i] + bt - base_t
                if s.tick + tr.ticks[i] + bt + reserve > s.budget or tr.fuel[i] + bf > s.fuel + _relief(s)[0]:
                    continue
                value = C.unit_price(s.price[o], s.sold[o] + s.cargo[o])
                sc = score_site(value, max(1, extra), tr.fuel[i], tr.dmg[i], policy.w_time)
                if rng is not None and policy.jitter:
                    sc = sc * (1000 + int(rng.integers(-policy.jitter, policy.jitter + 1))) // 1000
                if sc > best:
                    pick, best = i, sc
            if pick is None:
                break
        seq = tr.seq(pick)
        nxt = s.clone()
        nxt.moves(seq)
        if not nxt.running() or nxt.y * nxt.w + nxt.x != pick or not home_reachable(ctx, nxt, pref, reserve):
            break                   # the model cannot bring this load home in time and fuel: stop growing
        s = nxt
        sites.append(pick)
        if s.mass >= cap:
            break
    return sites


def home_reachable(ctx: Ctx, s: Sim, pref, reserve: int) -> bool:
    """The model can return to base from `s` (on foot through its current map, or by a carried recall)
    and still leave `reserve` ticks for the final excursion."""
    if s.items[RECALL] and not s.recall_spent():
        return s.tick + C.USE_TICKS[RECALL] + reserve <= s.budget
    base = base_tiles(s)
    tr = ctx.router.tree(s, pref, base, relief=_relief(s))
    goal = nearest(tr, base)
    return goal is not None and s.tick + tr.ticks[goal] + reserve <= s.budget


def trip_proposals(ctx: Ctx, sim: Sim, policy, reserve: int, k: int, rng=None) -> list[list[int]]:
    """Up to k seeds by score (from the model state after base transactions), each grown into sites."""
    tr = ctx.router.tree(sim, PREFS[policy.pref], None, relief=_relief(sim))
    scored = []
    for i in ore_tiles(sim):
        if not tr.reached(i):
            continue
        o = sim.o[i] - 1
        bt, bf = home_estimate(sim, i % sim.w, i // sim.w, sim.mass + C.ORE_MASS[o])
        ticks = tr.ticks[i] + bt
        if sim.tick + ticks + reserve > sim.budget or tr.fuel[i] + bf > sim.fuel + _relief(sim)[0]:
            continue
        value = C.unit_price(sim.price[o], sim.sold[o] + sim.cargo[o])
        sc = score_site(value, ticks, tr.fuel[i] + bf, tr.dmg[i], policy.w_time)
        if rng is not None and policy.jitter:
            sc = sc * (1000 + int(rng.integers(-policy.jitter, policy.jitter + 1))) // 1000
        if sc > 0:
            scored.append((-sc, i))
    scored.sort()
    out, seen = [], set()
    for _, i in scored:
        if len(out) >= k:
            break
        if i in seen:
            continue
        sites = grow_trip(ctx, sim, i, policy, reserve, rng)
        if sites:
            seen.update(sites)
            out.append(sites)
    return out


def final_sites(ctx: Ctx, sim: Sim, lam: int, pref: int, max_sites: int = 12) -> list[int]:
    """Deep pickups for the final excursion: greedy by depot value minus lam per detour tick."""
    s = sim.clone()
    out = []
    for _ in range(max_sites):
        tr = ctx.router.tree(s, PREFS[pref], None, relief=_relief(s))
        goal = nearest(tr, depot_tiles(s))
        if goal is None:
            break
        direct = tr.ticks[goal]
        rows = max(1, s.prof.depot_row - s.y)
        pick, best = None, 0
        for i in ore_tiles(s):
            if not tr.reached(i):
                continue
            yi = i // s.w
            if yi < s.y:
                continue
            o = s.o[i] - 1
            if s.mass + C.ORE_MASS[o] > s.value(HOLD):
                continue
            after = direct * (s.prof.depot_row - yi) // rows
            detour = tr.ticks[i] + after - direct
            if s.tick + tr.ticks[i] + after > s.budget:
                continue
            gain = 1000 * C.unit_price(s.price[o], s.cargo[o]) - lam * max(0, detour)
            if gain > best:
                pick, best = i, gain
        if pick is None:
            break
        s.moves(tr.seq(pick))
        if not s.running() or s.y * s.w + s.x != pick:
            break
        out.append(pick)
    return out


def to_xy(ctx: Ctx, sites) -> list[list[int]]:
    return [[i % ctx.w, i // ctx.w] for i in sites]
