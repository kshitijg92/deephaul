"""P_B's own integer proposal model.

The model is a *filter*: every candidate trajectory is accepted or rejected by
the engine alone (§6.4 obligation 2). It reads the true maps and HiddenRules,
because planners are clairvoyant, and the rig's known burn ceilings, because
affordability is knowledge-based (§1.5 refusal test 5).

Maps are flat row-major bytearrays so that the router and the simulator can
index them cheaply. The module imports only the C0 foundation.
"""
from __future__ import annotations

from deephaul.core import constants as C

OFF = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}
DIRS = "DLRU"                      # fixed successor order of every P_B search
OPEN, RUBBLE, KEEL, BASE, DEPOT = 1, 8, 9, 10, 11
FREE = (OPEN, BASE, DEPOT)
INTERRUPT = {"out_of_bounds": "blocked", "keel": "unexpected_terrain", "heat_lock": "heat_lock",
             "hold_full": "hold_full", "insufficient_fuel": "fuel_low", "budget": "budget"}
LINE = {name: i for i, name in enumerate(C.LINES)}
BIT = {name: i for i, name in enumerate(C.BITS)}
ITEM = {name: i for i, name in enumerate(C.ITEMS)}
GLYPH = {g: i for i, g in enumerate(C.ORE_GLYPHS)}
HOLD, TANK, HULL, SHIELD, SCANNER = LINE["hold"], LINE["tank"], LINE["hull"], LINE["shield"], LINE["scanner"]
CELL, KIT, CHARGE, RECALL = ITEM["fuel_cell"], ITEM["repair_kit"], ITEM["charge"], ITEM["recall"]


def heat_rows(prof) -> tuple[int, ...]:
    return tuple(C.heat_level(y, prof) for y in range(prof.height))


class Sim:
    """A mutable working copy of one exact checkpoint, in model arithmetic."""

    __slots__ = ("prof", "w", "h", "lvl", "t", "o", "z", "x", "y", "fuel", "hull", "credits", "cargo",
                 "tiers", "owned", "bit", "items", "tick", "calls", "budget", "cap", "sold", "blo", "bhi",
                 "price", "burn", "gas", "cave", "heat", "outcome", "prim_only", "hit", "latch",
                 "recalls", "rcap")

    @classmethod
    def of(cls, state) -> "Sim":
        s = cls.__new__(cls)
        prof = C.profile(state.config.profile)
        rules, rig, know = state.world.rules, state.rig, state.know
        s.prof, s.w, s.h, s.lvl = prof, prof.width, prof.height, heat_rows(prof)
        s.t = bytearray(state.terrain.tobytes())
        s.o = bytearray(state.ore.tobytes())
        s.z = bytearray(state.hazard.tobytes())
        s.x, s.y, s.fuel, s.hull, s.credits = rig.x, rig.y, rig.fuel, rig.hull, rig.credits
        s.cargo, s.tiers, s.items = list(rig.cargo), list(rig.tiers), list(rig.items)
        s.owned, s.bit = rig.bits_owned, rig.bit_active
        s.tick, s.calls = state.tick, state.calls
        s.budget, s.cap = state.config.tick_budget, state.config.call_cap
        s.sold, s.blo, s.bhi = list(state.sold_surface), list(know.burn_lo), list(know.burn_hi)
        s.price, s.burn = tuple(rules.price), tuple(rules.burn)
        s.gas, s.cave, s.heat = rules.gas_dmg, rules.cave_dmg, rules.heat_rate
        s.outcome, s.prim_only = state.outcome, state.config.action_set == "primitive"
        s.hit = s.latch = False
        # dh-0.3: at most one recall use per game (rcap None: no cap, dh-0.2.1)
        s.rcap = C.recall_cap(state.config.rules_version)
        s.recalls = state.recalls_used if s.rcap is not None else 0
        return s

    def clone(self) -> "Sim":
        s = Sim.__new__(Sim)
        for name in Sim.__slots__:
            setattr(s, name, getattr(self, name))
        s.t, s.o, s.z = bytearray(self.t), bytearray(self.o), bytearray(self.z)
        s.cargo, s.tiers, s.items = list(self.cargo), list(self.tiers), list(self.items)
        s.sold, s.blo, s.bhi = list(self.sold), list(self.blo), list(self.bhi)
        return s

    # ---- derived quantities -------------------------------------------------
    def value(self, line: int) -> int:
        return self.prof.tier_value[line][self.tiers[line]]

    @property
    def mass(self) -> int:
        return C.cargo_mass(self.cargo)

    def at_base(self) -> bool:
        lo, hi = self.prof.base_x
        return self.y == 0 and lo <= self.x <= hi

    def recall_spent(self) -> bool:
        """dh-0.3: the engine refuses recall use and purchase once the game's recall uses are spent."""
        return self.rcap is not None and self.recalls >= self.rcap

    def running(self) -> bool:
        return self.outcome == "running"

    def locked(self, y: int) -> bool:
        return self.lvl[y] - self.tiers[SHIELD] >= 2

    def heat_tick(self, y: int) -> int:
        """Applied heat damage of one tick spent in row y (0 where the deficit is not 1)."""
        return C.armour(self.heat, self.tiers[HULL]) if self.lvl[y] - self.tiers[SHIELD] == 1 else 0

    def costs(self, x: int, y: int, d: str, mass: int, bhi=None) -> tuple[int, int, int, int] | str:
        """(ticks, true fuel, admission need, terrain) of a primitive into (x, y), or a refusal."""
        if not (0 <= x < self.w and 0 <= y < self.h):
            return "out_of_bounds"
        i = y * self.w + x
        t = self.t[i]
        if t == KEEL:
            return "keel"
        if self.lvl[y] - self.tiers[SHIELD] >= 2:
            return "heat_lock"
        o = self.o[i]
        if o and self.lvl[y] > self.tiers[SHIELD]:
            return "heat_lock"
        if o and mass + C.ORE_MASS[o - 1] > self.value(HOLD):
            return "hold_full"
        up = d == "U"
        lf, lt = (C.lift_fuel(mass), C.lift_ticks(mass)) if up else (0, 0)
        if t in FREE:
            return 1 + lt, 1 + lf, 1 + lf, t
        slot = C.burn_slot(t)
        hi = (self.bhi if bhi is None else bhi)[slot]
        return (C.dig_ticks(t, self.bit) + lt, C.dig_fuel(self.burn[slot], t, self.bit) + lf,
                C.dig_fuel(hi, t, self.bit) + lf, t)

    # ---- damage ---------------------------------------------------------------
    def damage(self, raw: int) -> bool:
        """Apply one armoured damage event; True if the rig survives."""
        self.hull = max(0, self.hull - C.armour(raw, self.tiers[HULL]))
        if self.hull <= 0:
            self.outcome = "destroyed"
            return False
        return True

    def heat_for(self, y: int, ticks: int) -> bool:
        if self.lvl[y] - self.tiers[SHIELD] != 1:
            return True
        for _ in range(ticks):
            if not self.damage(self.heat):
                return False
        return True

    # ---- one primitive (§1.5 resolution order) --------------------------------
    def prim(self, d: str) -> str | None:
        dx, dy = OFF[d]
        nx, ny = self.x + dx, self.y + dy
        mass = self.mass
        c = self.costs(nx, ny, d, mass)
        if isinstance(c, str):
            return c
        ticks, fuel, need, t = c
        if self.fuel < need:
            return "insufficient_fuel"
        if self.tick + ticks > self.budget:
            return "budget"
        i = ny * self.w + nx
        self.fuel -= fuel
        self.tick += ticks
        self.x, self.y = nx, ny
        self.hit = False
        if t not in FREE:
            slot = C.burn_slot(t)
            self.blo[slot] = self.bhi[slot] = self.burn[slot]
            self.t[i] = OPEN
            ore = self.o[i]
            if ore:
                self.cargo[ore - 1] += 1
                self.o[i] = 0
            hz, self.z[i] = self.z[i], 0
            falls = []
            if hz == 1:
                self.hit = True
                if not self.damage(C.gas_after_shield(self.gas, self.tiers[SHIELD])):
                    return None
            elif hz == 2:
                self.hit = True
                if not self.damage(self.cave):
                    return None
                for yy in range(ny - 1, ny - 1 - C.RUBBLE_MAX, -1):
                    if yy <= 0 or self.t[yy * self.w + nx] != OPEN:
                        break
                    self.t[yy * self.w + nx] = RUBBLE
                for _ in range(C.FALL_MAX):
                    yb = self.y + 1
                    if (yb >= self.prof.depot_row or self.t[yb * self.w + nx] != OPEN
                            or self.locked(yb) or self.tick >= self.budget):
                        break
                    self.y = yb
                    self.tick += 1
                    falls.append(yb)
                    if not self.damage(C.FALL_DMG):
                        return None
            if not self.heat_for(ny, ticks):
                return None
            for yb in falls:
                if not self.heat_for(yb, 1):
                    return None
        elif not self.heat_for(ny, ticks):
            return None
        if self.y == self.prof.depot_row:
            self.credits += sum(C.unit_price(p, k) for p, n in zip(self.price, self.cargo) for k in range(n))
            self.cargo = [0] * 6
            self.outcome = "arrived"
        return None

    # ---- whole actions (§4.1 action-level semantics) --------------------------
    def stranded(self) -> bool:
        if self.at_base() or self.items[CELL] or (self.items[RECALL] and not self.recall_spent()):
            return False
        candidate = False
        for d in DIRS:
            dx, dy = OFF[d]
            c = self.costs(self.x + dx, self.y + dy, d, 0)
            if c in ("out_of_bounds", "keel", "heat_lock"):
                continue
            candidate = True
            if c == "hold_full" or self.fuel >= c[2]:
                return False
        return candidate

    def finish(self) -> None:
        if self.outcome != "running":
            return
        if self.stranded():
            self.outcome = "stranded"
        elif self.tick >= self.budget or self.latch:
            self.outcome = "timeout"
        elif self.calls >= self.cap:
            self.outcome = "call_cap"

    def moves(self, seq: str) -> tuple[int, str | None]:
        executed, interrupt = 0, None
        for d in seq:
            r = self.prim(d)
            if r is not None:
                interrupt = INTERRUPT[r]
                self.latch = self.latch or r == "budget"
                break
            executed += 1
            if self.hit:
                interrupt = "hazard_damage"
                break
            if self.outcome != "running" or self.tick == self.budget:
                break
        return executed, interrupt

    def act(self, action: dict) -> tuple[str | None, int, str | None]:
        """Apply one action. Returns (error, executed, interrupted)."""
        if self.outcome != "running":
            return "episode_over", 0, None
        self.calls += 1
        error, executed, interrupt = self._act(action)
        self.finish()
        return error, executed, interrupt

    def _reserve(self, ticks: int) -> bool:
        if self.tick + ticks > self.budget:
            self.latch = True
            return False
        self.tick += ticks
        return self.heat_for(self.y, ticks)

    def _act(self, a: dict):
        kind = a["type"]
        prof = self.prof
        if kind == "moves":
            if self.prim_only and len(a["seq"]) > 1:
                return "not_available", 0, None
            executed, interrupt = self.moves(a["seq"])
            return None, executed, interrupt
        if kind == "end_run":
            self.outcome = "abandoned"
            return None, 0, None
        if kind in ("move_to", "return_to_base"):
            return "not_available", 0, None        # never part of P_B's alphabet
        if kind == "buy" and not self._sold_here(a["item"], prof):
            return "not_available", 0, None        # §4.4: not_available precedes not_at_base
        if kind in ("sell", "buy", "switch_bit") and not self.at_base():
            return "not_at_base", 0, None
        if kind == "scan":
            if self.fuel < C.SCAN_FUEL:
                return "insufficient_fuel", 0, None
            if self.tick + C.SCAN_TICKS > self.budget:
                self.latch = True
                return "budget", 0, None
            self.fuel -= C.SCAN_FUEL
            if self._reserve(C.SCAN_TICKS):
                self._assay()
            return None, 0, None
        if kind in ("sell", "jettison"):
            counts = [0] * 6
            if "items" in a:
                for g, n in a["items"].items():
                    counts[GLYPH[g]] = n
            elif kind == "sell":
                counts = list(self.cargo)
                if not any(counts):
                    return "nothing_to_sell", 0, None
            if any(n > held for n, held in zip(counts, self.cargo)):
                return "insufficient_cargo", 0, None
            if not self._reserve(C.SELL_TICKS if kind == "sell" else C.JETTISON_TICKS):
                return ("budget" if self.latch else None), 0, None
            for o, n in enumerate(counts):
                if kind == "sell":
                    self.credits += sum(C.unit_price(self.price[o], self.sold[o] + k) for k in range(n))
                    self.sold[o] += n
                self.cargo[o] -= n
            return None, 0, None
        if kind == "switch_bit":
            b = BIT[a["bit"]]
            if not self.owned >> b & 1:
                return "not_owned", 0, None
            if b == self.bit:
                return "already_active", 0, None
            if not self._reserve(C.SWITCH_TICKS):
                return ("budget" if self.latch else None), 0, None
            self.bit = b
            return None, 0, None
        if kind == "buy":
            return self._buy(a, prof)
        if kind == "use":
            return self._use(a, prof)
        return "bad_action", 0, None

    @staticmethod
    def _sold_here(item: str, prof) -> bool:
        if item in LINE:
            return len(prof.tier_value[LINE[item]]) > 1
        if item in BIT:
            return BIT[item] != 0 and prof.bit_price[BIT[item]] >= 0
        if item in ITEM:
            return prof.item_max[ITEM[item]] > 0
        return True

    def _buy(self, a, prof):
        item = a["item"]
        if item in LINE:
            line = LINE[item]
            top = len(prof.tier_value[line]) - 1
            if top == 0:
                return "not_available", 0, None
            if self.tiers[line] >= top:
                return "tier_max", 0, None
            cost, ticks = prof.tier_price[line][self.tiers[line] + 1], C.BUY_TICKS
        elif item in BIT:
            b = BIT[item]
            if b == 0 or prof.bit_price[b] < 0:
                return "not_available", 0, None
            if self.owned >> b & 1:
                return "already_owned", 0, None
            cost, ticks = prof.bit_price[b], C.BUY_TICKS
        elif item in ITEM:
            i, n = ITEM[item], a.get("qty", 1)
            if prof.item_max[i] == 0:
                return "not_available", 0, None
            if i == RECALL and self.recall_spent():
                return "recall_limit", 0, None
            if self.items[i] + n > prof.item_max[i]:
                return "item_max", 0, None
            cost, ticks = n * prof.item_price[i], n * C.BUY_TICKS
        else:
            line = TANK if item == "refuel" else HULL
            have = self.fuel if item == "refuel" else self.hull
            room = self.value(line) - have
            q = min(a.get("qty", room), room)
            if q <= 0:
                return "already_full", 0, None
            cost = (q + C.REFUEL_FU_PER_CREDIT - 1) // C.REFUEL_FU_PER_CREDIT if item == "refuel" \
                else C.REPAIR_CREDITS_PER_HP * q
            ticks = C.SERVICE_TICKS
        if self.credits < cost:
            return "insufficient_credits", 0, None
        if self.tick + ticks > self.budget:
            self.latch = True
            return "budget", 0, None
        self.credits -= cost
        if not self._reserve(ticks):
            return None, 0, None
        if item in LINE:
            self.tiers[LINE[item]] += 1
        elif item in BIT:
            self.owned |= 1 << BIT[item]
            self.bit = BIT[item]
        elif item in ITEM:
            self.items[ITEM[item]] += a.get("qty", 1)
        elif item == "refuel":
            self.fuel += q
        else:
            self.hull += q
        return None, 0, None

    def _use(self, a, prof):
        i = ITEM[a["item"]]
        if i == RECALL and self.recall_spent():
            return "recall_limit", 0, None
        if not self.items[i]:
            return "no_item", 0, None
        if i == CELL and self.fuel >= self.value(TANK) or i == KIT and self.hull >= self.value(HULL):
            return "already_full", 0, None
        if i == CHARGE:
            dx, dy = OFF[a["dir"]]
            cx, cy = self.x + dx, self.y + dy
            if not (0 <= cx < self.w and 0 < cy < prof.depot_row):
                return "blocked", 0, None
        if self.tick + C.USE_TICKS[i] > self.budget:
            self.latch = True
            return "budget", 0, None
        self.items[i] -= 1
        if not self._reserve(C.USE_TICKS[i]):
            return None, 0, None
        if i == CELL:
            self.fuel = min(self.value(TANK), self.fuel + C.CELL_FU)
        elif i == KIT:
            self.hull = min(self.value(HULL), self.hull + C.KIT_HP)
        elif i == RECALL:
            self.x, self.y = prof.spawn
            if self.rcap is not None:
                self.recalls += 1
        else:
            for yy in range(cy - 1, cy + 2):
                for xx in range(cx - 1, cx + 2):
                    if 0 <= xx < self.w and 0 < yy < prof.depot_row:
                        j = yy * self.w + xx
                        if self.t[j] != OPEN:              # the engine blasts only tiles not yet open
                            self.t[j], self.o[j], self.z[j] = OPEN, 0, 0
        return None, 0, None

    def _assay(self) -> None:
        tier = self.tiers[SCANNER]
        r2 = C.SCAN_R[tier] ** 2
        seen = set()
        for yy in range(max(0, self.y - C.SCAN_R[tier]), min(self.h, self.y + C.SCAN_R[tier] + 1)):
            for xx in range(max(0, self.x - C.SCAN_R[tier]), min(self.w, self.x + C.SCAN_R[tier] + 1)):
                t = self.t[yy * self.w + xx]
                if (xx - self.x) ** 2 + (yy - self.y) ** 2 <= r2 and 2 <= t <= 8:
                    seen.add(C.burn_slot(t))
        for slot in sorted(seen):
            lo, hi = C.assay_interval(self.burn[slot], *C.BURN_RANGE[slot], C.ASSAY_BUCKETS[tier])
            self.blo[slot], self.bhi[slot] = max(self.blo[slot], lo), min(self.bhi[slot], hi)


def run(sim: Sim, actions) -> list[tuple[str | None, int, str | None]]:
    """Apply actions in order on the model; returns the per-action (error, executed, interrupted)."""
    return [sim.act(a) for a in actions]
