import numpy as np

from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
from dh_api import constants as C

W, H = 32, 120
BASE_ROW = 0
BASE_X = (12, 19)
DEPOT_ROW = 119
LODE_ROWS = (44, 70)     # search / mine window for lode veins
CORE_ROWS = (82, 118)    # Halvine veins
ORE_MASS = C.ORE_MASS
ORE_IDX = {g: i for i, g in enumerate(C.ORE_GLYPHS)}
RESERVE = 40             # credits kept back when buying upgrades
LODE_SEARCH = [(16, 50), (8, 56), (24, 56), (16, 62), (8, 66), (24, 66), (16, 68)]
CORE_SEARCH = [(16, 86), (8, 92), (24, 92), (16, 98), (8, 106), (24, 106), (16, 110)]


def _mid(lo, hi):
    return (lo + hi) / 2.0


class Policy:
    def reset(self, info):
        self.info = info
        self.deep = False
        self.reset_trip()
        self.last_key = None
        self.same = 0
        self.calls = 0
        self.trip_calls = 0

    def reset_trip(self):
        self.search = list(LODE_SEARCH)
        self.scanned = set()
        self.ban = set()
        self.last_scan_row = -99
        self.trip_calls = 0

    # ------------------------------------------------------------------ helpers
    def _move(self, seq):
        return {"type": "moves", "seq": seq[:64]}

    def _mass(self, kv):
        return C.cargo_mass(kv.rig.cargo)

    def _cap(self, kv):
        return C.profile(kv.profile).tier_value[2][kv.rig.tiers[2]]

    def _value(self, kv, glyph):
        i = ORE_IDX[glyph]
        return _mid(kv.know.price_lo[i], kv.know.price_hi[i])

    def _flagged(self, kv, x, y):
        t = int(kv.know.hz_tot[y, x])
        return t > 0 and 2 * int(kv.know.hz_pos[y, x]) >= t

    def _plan(self, kv, target):
        try:
            e = plan_path(kv, target, objective="fuel", avoid_flagged=True)
        except Exception:
            e = None
        return e

    def _up_cost(self, kv):
        e = self._plan(kv, (16, BASE_ROW))
        if e is None:
            return 10 ** 6
        return int(e["est_fuel"]["hi"] * 1.2) + 8

    def _ore_candidates(self, kv, lo_row, hi_row):
        out = []
        mass = self._mass(kv)
        cap = self._cap(kv)
        r = kv.rig
        ys, xs = np.nonzero(kv.know.ore_k)
        for x, y in zip(xs.tolist(), ys.tolist()):
            g = C.ORE_GLYPHS[kv.know.ore_k[y, x] - 1]
            if not (lo_row <= y <= hi_row):
                continue
            if (x, y) in self.ban or self._flagged(kv, x, y):
                continue
            m = ORE_MASS[ORE_IDX[g]]
            if mass + m > cap:
                continue
            out.append((abs(x - r.x) + abs(y - r.y), x, y, g))
        out.sort()
        return out[:6]

    def _best_ore(self, kv, lo_row, hi_row, fuel_budget):
        best = None
        for _, x, y, g in self._ore_candidates(kv, lo_row, hi_row):
            e = self._plan(kv, (x, y))
            if e is None:
                continue
            fuel = e["est_fuel"]["mid"]
            if fuel > fuel_budget:
                continue
            ticks = e["est_ticks"]["hi"]
            score = self._value(kv, g) / (1.0 + fuel + 0.25 * ticks)
            if best is None or score > best[0]:
                best = (score, x, y, g, e)
        return best

    # --------------------------------------------------------------- base logic
    def _base_action(self, kv):
        r = kv.rig
        cr = r.credits
        if sum(r.cargo) > 0:
            return {"type": "sell"}
        prof = C.profile(kv.profile)
        hull_cap = prof.tier_value[1][r.tiers[1]]
        tank_cap = prof.tier_value[0][r.tiers[0]]
        if r.hull < hull_cap and cr >= 2 * (hull_cap - r.hull) and not self.deep:
            return {"type": "buy", "item": "repair"}
        if r.fuel < tank_cap - 20 and cr >= (tank_cap - r.fuel) // 5 + 1:
            return {"type": "buy", "item": "refuel"}
        # Upgrades, strictly in priority order; never skip ahead of an unaffordable one.
        nxt = self._next_purchase(kv)
        if nxt is not None:
            action, price = nxt
            if cr - price >= RESERVE:
                return action
        return None

    def _next_purchase(self, kv):
        r = kv.rig
        prof = C.profile(kv.profile)
        owned = [C.BITS[i] for i in range(4) if r.bits_owned & (1 << i)]
        if "auger" not in owned:
            return ({"type": "buy", "item": "auger"}, prof.bit_price[3])
        plan = [("hold", 1), ("shield", 1), ("shield", 2), ("shield", 3),
                ("tank", 1), ("hold", 2), ("fuel_cell", 1)]
        for name, tgt in plan:
            if name in C.LINES:
                li = C.LINES.index(name)
                if r.tiers[li] < tgt:
                    price = prof.tier_price[li][r.tiers[li] + 1]
                    return ({"type": "buy", "item": name}, price)
            elif name == "fuel_cell":
                have = r.items[0]
                if have < tgt:
                    return ({"type": "buy", "item": "fuel_cell", "qty": tgt - have}, prof.item_price[0] * (tgt - have))
        return None

    def _is_deep_ready(self, kv):
        r = kv.rig
        return r.tiers[3] >= 3

    # ---------------------------------------------------------------- main loop
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            # Never crash the episode: fall back to a harmless scan.
            return {"type": "scan"}

    def _act(self, obs):
        kv = decode_obs(obs)
        r = kv.rig
        self.calls += 1
        at_base = r.y == 0 and BASE_X[0] <= r.x <= BASE_X[1]
        key = (r.x, r.y, kv.tick)
        self.same = self.same + 1 if key == self.last_key else 0
        self.last_key = key

        if at_base:
            if self._is_deep_ready(kv):
                self.deep = True
            a = self._base_action(kv)
            if a is not None:
                return a
            self.reset_trip()
            if self.deep:
                return self._deep_act(kv)
            return self._lode_act(kv)

        if self.same >= 3:
            # No progress: refresh knowledge, then fall back to digging downward.
            self.same = 0
            if self.calls % 2 == 0:
                return {"type": "scan"}
            return self._move("D")

        if self.deep:
            return self._deep_act(kv)
        return self._lode_act(kv)

    def _go_base(self, kv):
        e = self._plan(kv, (16, BASE_ROW))
        if e is None or not e["seq"]:
            return {"type": "scan"}
        return self._move(e["seq"])

    def _lode_act(self, kv):
        r = kv.rig
        mass, cap = self._mass(kv), self._cap(kv)
        up = self._up_cost(kv)
        self.trip_calls += 1
        if self.trip_calls > 70:
            return self._go_base(kv)
        at_base = r.y == 0
        if not at_base and (r.fuel - up < 15 or r.hull < 75 or (cap - mass < 12 and mass > 0)):
            if r.items[0] > 0 and r.fuel - up < 15:
                return {"type": "use", "item": "fuel_cell"}
            return self._go_base(kv)
        # Mine visible lode ore first.
        budget = r.fuel - up - 10
        best = self._best_ore(kv, LODE_ROWS[0], LODE_ROWS[1], budget)
        if best is not None:
            return self._move(best[4]["seq"])
        # Walk to the next search point; scan once on arrival.
        if not self.search:
            return self._go_base(kv)
        tx, ty = self.search[0]
        if abs(r.x - tx) <= 1 and abs(r.y - ty) <= 1:
            if (r.x, r.y) not in self.scanned:
                self.scanned.add((r.x, r.y))
                return {"type": "scan"}
            self.search.pop(0)
            return self._lode_act(kv) if self.search else self._go_base(kv)
        e = self._plan(kv, (tx, ty))
        if e is None or r.fuel - e["est_fuel"]["hi"] - up < 15:
            self.search.pop(0)
            return {"type": "scan"}
        return self._move(e["seq"])

    def _deep_act(self, kv):
        r = kv.rig
        up_to_depot = None
        e_depot = self._plan(kv, (16, DEPOT_ROW))
        if e_depot is None:
            return {"type": "scan"}
        need = e_depot["est_fuel"]["hi"] + 10
        if r.fuel < need and r.items[0] > 0:
            return {"type": "use", "item": "fuel_cell"}
        mass, cap = self._mass(kv), self._cap(kv)
        budget = r.fuel - need
        best = self._best_ore(kv, CORE_ROWS[0] - 1, CORE_ROWS[1], budget)
        if best is not None and best[3] == "h":
            return self._move(best[4]["seq"])
        if r.y >= CORE_ROWS[0] - 4 and r.y - self.last_scan_row >= 9 and (r.x, r.y) not in self.scanned:
            self.scanned.add((r.x, r.y))
            self.last_scan_row = r.y
            return {"type": "scan"}
        return self._move(e_depot["seq"])


def make_policy():
    return Policy()
