"""Trajectory large-neighbourhood search with independent macro repair (§6.4 P_B).

A population of up to 16 complete, exact, arriving trajectories. Each iteration
selects a parent, applies one destroy operator from the frozen portfolio, re-
simulates the modified suffix exactly from the earliest affected checkpoint and
completes it with the macro beam (128 labels; 256 on the audit schedule). The
global incumbent never decreases; population acceptance anneals from 2% to 0.2%
of the incumbent's objective over a restart (minimum 1). Every RESTART
iterations a new own constructor seed rebuilds a trajectory from the root.
"""
from __future__ import annotations

import math

from deephaul.core import constants as C
from deephaul.core.canon import canon

from .construct import (POLICIES, Beam, Traj, complete, construct, make_traj, node_at, node_at_cut,
                        policy_for, run_chain)
from .exact import Label
from .macros import Ctx
from .routes import BLAST_PREF, PREFS


def _recall_spent(state) -> bool:
    cap = C.recall_cap(state.config.rules_version)
    return cap is not None and state.recalls_used >= cap


OPS = ("trip", "purchase", "final", "local", "suffix")
WEIGHTS = {"standard": (30, 20, 20, 20, 10), "audit": (30, 20, 20, 20, 20)}
BEAM = {"standard": 128, "audit": 256}
REPAIR_WORK = {"standard": 1500, "audit": 3000}      # exact transitions per repair (deterministic cap)
CONSTRUCT_WORK = 8000
POPULATION = 16
RESTART = 48
COLD_SEEDS = 4                                        # constructor seeds per cold run (spec: at least 4)
AUDIT_SEEDS = 2                                       # new restart seeds on an audit continuation


class Search:
    def __init__(self, ctx: Ctx, root: Label, schedule: str, rng, on_best=None):
        self.ctx, self.root, self.schedule, self.rng = ctx, root, schedule, rng
        self.on_best = on_best or (lambda traj: None)
        self.pop: list[Traj] = []
        self.best: Traj | None = None
        self.stats = {op: [0, 0] for op in OPS}         # attempts, global improvements
        self.iteration = 0
        self.restart_start = 0
        self.next_seed = 0
        self.pending = COLD_SEEDS
        self.dry = 0                                      # consecutive constructor seeds without arrival
        self.beam = Beam()

    # ---- population ---------------------------------------------------------------
    def offer(self, cand: Traj | None, parent: int | None = None) -> bool:
        if cand is None or not cand.arrived():
            return False
        improved = self.best is None or cand.key < self.best.key
        if improved:
            self.best = cand
            self.on_best(cand)
        acts = canon(cand.actions)
        if any(canon(m.actions) == acts for m in self.pop):
            return improved
        if len(self.pop) < POPULATION:
            self.pop.append(cand)
            return improved
        if parent is None:
            worst = max(range(len(self.pop)), key=lambda i: self.pop[i].key)
            if cand.key < self.pop[worst].key:
                self.pop[worst] = cand
            return improved
        old = self.pop[parent]
        protected = self.best is not None and old.key == self.best.key and not improved
        if cand.key < old.key or (not protected and self._anneal(cand, old)):
            self.pop[parent] = cand
        return improved

    def _anneal(self, cand: Traj, old: Traj) -> bool:
        span = max(1, RESTART)
        progress = min(1.0, (self.iteration - self.restart_start) / span)
        permille = 20 - 18 * progress                     # 2% -> 0.2%
        if self.ctx.objective == "sprint":
            ref, delta = self.best.end.state.tick, cand.end.state.tick - old.end.state.tick
        else:
            ref, delta = self.best.haul(), old.haul() - cand.haul()
        temperature = max(1.0, ref * permille / 1000)
        return float(self.rng.random()) < math.exp(-max(0, delta) / temperature)

    def select(self) -> int:
        n = len(self.pop)
        if float(self.rng.random()) < 0.5:
            return int(self.rng.integers(n))
        picks = [int(i) for i in self.rng.integers(n, size=min(3, n))]
        return min(picks, key=lambda i: self.pop[i].key)

    # ---- construction -----------------------------------------------------------------
    def construct_next(self) -> None:
        index = self.next_seed
        self.next_seed += 1
        self.pending = max(0, self.pending - 1)
        floor = self.best
        traj = construct(self.ctx, self.root, index, self.rng, work_cap=CONSTRUCT_WORK, floor=floor)
        self.dry = 0 if traj is not None else self.dry + 1
        self.offer(traj)

    # ---- destroy -------------------------------------------------------------------
    def destroy(self, op: str, traj: Traj):
        """(cut index, modified suffix intents, completion policy, final retains) or None."""
        rng = self.rng
        ints = [list(i) for i in traj.intents]
        policy = policy_for(int(rng.integers(len(POLICIES) * 2)))
        trips = [k for k, it in enumerate(ints) if it[0] == "trip"]
        if op == "trip" and trips:
            sub = int(rng.integers(5))
            if sub == 1 and len(trips) >= 2:            # reorder two trips
                a, b = sorted(int(v) for v in rng.choice(trips, 2, replace=False))
                ints[a], ints[b] = ints[b], ints[a]
                return a, ints[a:], policy, None
            if sub == 2 and len(trips) >= 2:            # merge two trips
                a, b = sorted(int(v) for v in rng.choice(trips, 2, replace=False))
                ints[a] = ["trip", ints[a][1] + ints[b][1], ints[a][2], ints[a][3]]
                del ints[b]
                return a, ints[a:], policy, None
            if sub == 3:                                # split one trip
                a = int(rng.choice(trips))
                sites = ints[a][1]
                if len(sites) >= 2:
                    p = int(rng.integers(1, len(sites)))
                    ints[a:a + 1] = [["trip", sites[:p], "foot", ints[a][3]], ["base", [{"type": "sell"}]],
                                     ["trip", sites[p:], ints[a][2], ints[a][3]]]
                    return a, ints[a:], policy, None
            if sub == 4:                                # grow one trip to four or more sites
                a = int(rng.choice(trips))
                extra = self._nearby(traj.marks[a].state, ints[a][1], 3)
                if extra:
                    ints[a] = ["trip", ints[a][1] + extra, ints[a][2], ints[a][3]]
                    return a, ints[a:], policy, None
            k = int(rng.integers(1, min(3, len(trips)) + 1))  # remove one to three trips
            gone = sorted(int(v) for v in rng.choice(trips, k, replace=False))
            for g in reversed(gone):
                del ints[g]
            return gone[0], ints[gone[0]:], policy, None
        if op == "purchase":
            bases = [k for k, it in enumerate(ints) if it[0] == "base" and any(a["type"] == "buy" for a in it[1])]
            if bases:
                k = int(rng.choice(bases))
                ops = list(ints[k][1])
                buys = [i for i, a in enumerate(ops) if a["type"] == "buy"]
                b = int(rng.choice(buys))
                sub = int(rng.integers(4))
                later = [j for j in range(k + 1, len(ints)) if ints[j][0] == "base"]
                earlier = [j for j in range(k) if ints[j][0] == "base"]
                if sub == 1 and later:                  # later tier/bit timing
                    j = later[0]
                    ints[j] = ["base", list(ints[j][1]) + [ops.pop(b)]]
                    ints[k] = ["base", ops]
                    return k, ints[k:], policy, None
                if sub == 2 and earlier:                # earlier timing
                    j = earlier[-1]
                    ints[j] = ["base", list(ints[j][1]) + [ops.pop(b)]]
                    ints[k] = ["base", ops]
                    return j, ints[j:], policy, None
                if sub == 3 and ops[b]["item"] in ("fuel_cell", "repair_kit", "charge", "refuel", "repair"):
                    old = ops[b].get("qty", 1 if ops[b]["item"] not in ("refuel", "repair") else 0)
                    q = int(rng.integers(1, 2 * max(1, old) + 2))
                    ops[b] = {"type": "buy", "item": ops[b]["item"], "qty": q} if q > 1 or ops[b]["item"] in (
                        "refuel", "repair") else {"type": "buy", "item": ops[b]["item"]}
                    ints[k] = ["base", ops]
                    return k, ints[k:], policy, None
                # remove the purchase block and its dependent suffix
                return k, [["base", [a for a in ops if a["type"] != "buy"]]], policy, None
        if op == "final":
            f = max((k for k, it in enumerate(ints) if it[0] in ("final", "raw")), default=len(ints))
            inside = [c for c in traj.cuts() if c[0] == f]
            if inside and float(rng.random()) < 0.5:   # rebuild the rest of the final excursion mid-way
                return inside[int(rng.integers(len(inside)))], [], policy, None
            cut = f - 1 if f > 0 and ints[f - 1][0] == "base" else f
            if cut < len(traj.marks):
                return cut, [], policy, self._retains(traj.marks[cut].state)
            return None
        if op == "local" and trips:
            a = int(rng.choice(trips))
            it = list(ints[a])
            sub = int(rng.integers(6))
            inside = [c for c in traj.cuts() if c[0] == a]
            if inside and sub in (0, 2, 3) and float(rng.random()) < 0.5:
                # re-decide the rest of this trip from a checkpoint inside it
                c = inside[int(rng.integers(len(inside)))]
                if sub == 0:
                    it[3] = int(rng.choice([p for p in range(len(PREFS)) if p != it[3]]))
                elif sub == 2 and len(it[1]) >= 2:
                    sites = list(it[1])
                    del sites[int(rng.integers(len(sites)))]
                    it[1] = sites
                elif sub == 3:
                    it[1] = it[1] + self._nearby(traj.marks[a].state, it[1], 1)
                return c, [it] + ints[a + 1:], policy, None
            if sub == 0:                                # another route preference (tunnel replacement)
                it[3] = int(rng.choice([p for p in range(len(PREFS)) if p != it[3]]))
            elif sub == 1:                              # recall as the elective return, or back on foot
                if it[2] == "recall":
                    it[2] = "foot"
                elif _recall_spent(traj.marks[a].state):
                    return None                         # dh-0.3: this game's one recall use is already spent
                else:
                    it[2] = "recall"
                    ints.insert(a, ["base", [{"type": "buy", "item": "recall"}]])
                    a_cut = a
                    ints[a + 1] = it
                    return a_cut, ints[a_cut:], policy, None
            elif sub == 2 and len(it[1]) >= 2:          # underfill: drop one pickup
                sites = list(it[1])
                del sites[int(rng.integers(len(sites)))]
                it[1] = sites
            elif sub == 3:                              # re-decide: one more local pickup
                extra = self._nearby(traj.marks[a].state, it[1], 1)
                if not extra:
                    return None
                it[1] = it[1] + extra
            elif sub == 4 and len(it[1]) >= 2:          # jettison the cheapest chunks before the rest
                p = int(rng.integers(1, len(it[1])))
                state = traj.marks[a].state
                cheap = min(range(6), key=lambda o: state.world.rules.price[o])
                ints[a:a + 1] = [["trip", it[1][:p], "none", it[3]], ["dump", {C.ORE_GLYPHS[cheap]: 3}],
                                 ["trip", it[1][p:], it[2], it[3]]]
                return a, ints[a:], policy, None
            elif sub == 5:                              # insert a charge: blast the keel crossing
                it[3] = BLAST_PREF
                ints.insert(a, ["base", [{"type": "buy", "item": "charge"}]])
                ints[a + 1] = it
                return a, ints[a:], policy, None
            ints[a] = it
            return a, ints[a:], policy, None
        # suffix: rebuild 50-100% of the trajectory from an early checkpoint under another policy
        n = len(ints)
        early = [c for c in traj.cuts() if c[1] * 2 <= len(traj.end.actions)]
        if early and float(rng.random()) < 0.5:          # the early checkpoint may lie inside a trip
            return early[int(rng.integers(len(early)))], [], policy, None
        cut = int(rng.integers(0, max(1, n // 2) + 1))
        return min(cut, len(traj.marks)) if n else 0, [], policy, None

    def _nearby(self, state, sites, k: int) -> list[list[int]]:
        have = {tuple(s) for s in sites}
        ax, ay = sites[-1] if sites else (state.rig.x, state.rig.y)
        h, w = state.ore.shape
        found = sorted((abs(x - ax) + abs(y - ay), y, x) for y in range(h) for x in range(w)
                       if state.ore[y, x] and (x, y) not in have)
        return [[x, y] for _, y, x in found[:k]]

    def _retains(self, state):
        """Exact small depot loads when the hold is small, else the coarse retain modes."""
        cargo = state.rig.cargo
        if 0 < math.prod(n + 1 for n in cargo) <= 32 and any(cargo):
            from .quantities import submaps
            return [{}] + submaps(cargo)
        return ["all", "none", "dense"]

    # ---- repair --------------------------------------------------------------------
    def repair(self, parent: Traj, cut, suffix, policy, retains) -> Traj | None:
        """`cut` is an intent index (a mark) or an (intent, actions, primitives) cut inside an intent."""
        node = node_at(parent, cut) if isinstance(cut, int) else node_at_cut(self.ctx, parent, cut)
        if node is None:
            return None
        for intent in suffix:
            if not node[0].live():
                break
            res = run_chain(self.ctx, node, [intent])
            if res is not None:
                node = res
        lab = node[0]
        if lab.state.outcome == "arrived":
            return make_traj(self.ctx.objective, node[1], node[2], lab)
        if not lab.live():
            return None
        return complete(self.ctx, node, policy, width=BEAM[self.schedule], rng=self.rng,
                        work_cap=REPAIR_WORK[self.schedule], floor=self.best, retains=retains, stats=self.beam)

    def iterate(self) -> None:
        parent_i = self.select()
        parent = self.pop[parent_i]
        weights = WEIGHTS[self.schedule]
        r = int(self.rng.integers(sum(weights)))
        op = OPS[next(i for i in range(len(OPS)) if r < sum(weights[:i + 1]))]
        plan = self.destroy(op, parent)
        if plan is None:
            op = "suffix"
            plan = self.destroy(op, parent)
        cut, suffix, policy, retains = plan
        cand = self.repair(parent, cut, suffix, policy, retains)
        self.stats[op][0] += 1
        if self.offer(cand, parent_i):
            self.stats[op][1] += 1
        self.iteration += 1
        if self.iteration - self.restart_start >= RESTART:
            self.restart_start = self.iteration
            self.construct_next()

    def step(self) -> None:
        """One committed unit of search: a constructor seed or one destroy/repair iteration."""
        if self.pending > 0 or not self.pop:
            self.construct_next()
        else:
            self.iterate()

    def exhausted(self) -> bool:
        """No arrival at all after every frozen policy has been tried four times over."""
        return not self.pop and self.dry >= 4 * len(POLICIES)
