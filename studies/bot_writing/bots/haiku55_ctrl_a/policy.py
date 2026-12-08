"""DeepHaul controller: mine valuable ore, buy shields/auger/hold, then dive to the Floor Depot."""
import numpy as np

from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
from dh_api import constants as C

HOME = (16, 0)
DEPOT_ROW = 119
LINES = C.LINES
HOLD_CAP = (100, 140, 420, 550, 680)
TANK_CAP = (300, 390, 540, 780, 1100)
ORE_MASS = dict(zip(C.ORE_GLYPHS, C.ORE_MASS))
KIT = (("tank", 2), ("shield", 1), ("shield", 2), ("shield", 3), ("hold", 1), ("hold", 2))


def _tier_price(line, tier):
    # tier_price tuples from the public profile
    table = {
        "tank": (0, 160, 200, 280, 580),
        "hull": (0, 120, 160, 220, 340),
        "hold": (0, 360, 240, 330, 650),
        "shield": (0, 350, 700, 180, 220),
        "scanner": (0, 260, 160, 180, 280),
    }
    return table[line][tier]


class Policy:
    def reset(self, info):
        self.info = info
        self.scan_row = -99
        self.last_err = None
        self.explore_xs = [16, 8, 24, 4, 28, 12, 20]
        self.explore_i = 0
        self.explore_x = 16
        self.last_action = None
        self.refusals = 0
        self.tried_scan_at = set()

    # ---------- helpers ----------
    def _value(self, kv, g):
        i = C.ORE_GLYPHS.index(g)
        return (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2.0

    def _route(self, kv, target, cap=12):
        est = plan_path(kv, target, objective="fuel", avoid_flagged=True)
        if est is None:
            return None
        return est

    def _seq_action(self, est, cap=12):
        seq = est["seq"][:cap]
        if not seq:
            return None
        return {"type": "moves", "seq": seq}

    def _fuel_hi(self, est):
        return est["est_fuel"]["hi"]

    def _cargo_mass(self, kv):
        return C.cargo_mass(kv.rig.cargo)

    def _hold_cap(self, kv):
        return HOLD_CAP[kv.rig.tiers[LINES.index("hold")]]

    def _owned(self, kv, line):
        return kv.rig.tiers[LINES.index(line)]

    def _at_base(self, kv):
        r = kv.rig
        return r.y == 0 and 12 <= r.x <= 19

    # ---------- purchases ----------
    def _kit_remaining(self, kv):
        """Cost of the remaining dive kit (shields and hold) up to each line's target tier."""
        targets = {}
        for line, tier in KIT:
            targets[line] = max(targets.get(line, 0), tier)
        total = 0
        for line, tier in targets.items():
            for t in range(self._owned(kv, line) + 1, tier + 1):
                total += _tier_price(line, t)
        return total

    def _next_buy(self, kv):
        r = kv.rig
        cash = r.credits
        if not (r.bits_owned & (1 << C.BITS.index("auger"))):
            if cash >= 210:
                return {"type": "buy", "item": "auger"}
            return None
        if self._owned(kv, "tank") < 1 and cash >= 160:
            return {"type": "buy", "item": "tank"}
        # Dive kit: only start buying once it is fully affordable.
        if cash < self._kit_remaining(kv) + 60:
            return None
        for line, tier in KIT:
            cur = self._owned(kv, line)
            if cur >= tier:
                continue
            price = _tier_price(line, cur + 1)
            if cash >= price:
                return {"type": "buy", "item": line}
            return None
        if self._dive_ready(kv) and r.items[1] < 3 and cash >= 160:
            return {"type": "buy", "item": "repair_kit"}
        return None

    def _base_services(self, kv):
        r = kv.rig
        cap = TANK_CAP[self._owned(kv, "tank")]
        if r.fuel < cap and r.credits >= (cap - r.fuel + 4) // 5:
            return {"type": "buy", "item": "refuel"}
        hull_cap = C.profile("default").tier_value[LINES.index("hull")][self._owned(kv, "hull")]
        if r.hull < hull_cap and r.credits >= 2 * (hull_cap - r.hull):
            return {"type": "buy", "item": "repair"}
        return None

    def _dive_ready(self, kv):
        bit_owned = kv.rig.bits_owned
        return (bool(bit_owned & (1 << C.BITS.index("auger")))
                and self._owned(kv, "shield") >= 3)

    # ---------- main ----------
    def act(self, obs):
        kv = decode_obs(obs)
        r = kv.rig
        if self._at_base(kv):
            if sum(r.cargo) > 0:
                return {"type": "sell"}
            a = self._base_services(kv)
            if a is not None:
                return a
            a = self._next_buy(kv)
            if a is not None:
                return a
        if self.last_err:
            # Refused last action (e.g. keel or heat): look around before retrying.
            if (r.x, r.y) not in self.tried_scan_at:
                self.tried_scan_at.add((r.x, r.y))
                self.last_err = None
                return {"type": "scan"}
            self.last_err = None
        if self._dive_ready(kv):
            return self._dive(kv)
        return self._mine(kv)

    def _go_home(self, kv):
        est = self._route(kv, HOME)
        if est is None or not est["seq"]:
            # already home or unreachable: stay useful
            return {"type": "scan"}
        return self._seq_action(est, cap=64)

    def _mine(self, kv):
        r = kv.rig
        cap = self._hold_cap(kv)
        mass = self._cargo_mass(kv)
        fuel = r.fuel
        # 1. Head home if full or low on fuel.
        home_est = self._route(kv, HOME)
        home_fuel = self._fuel_hi(home_est) if home_est and home_est["seq"] else 0
        if mass > 0 and (mass + 12 > cap or fuel - home_fuel < 40):
            return self._go_home(kv)
        if r.hull < 65 and r.y > 0:
            return self._go_home(kv)
        if fuel - home_fuel < 25 and r.y > 0:
            return self._go_home(kv)
        # 2. Chase the best known ore we can carry and afford.
        tgt = self._pick_ore(kv, mass, cap, fuel, home_fuel, depth_limit=68, to_depot=False)
        if tgt is not None:
            est = self._route(kv, tgt)
            if est is not None and est["seq"]:
                return self._seq_action(est)
        # 3. Explore: scan periodically, else dig downward.
        if r.y > 0 and r.y - self.scan_row >= 8:
            self.scan_row = r.y
            return {"type": "scan"}
        if r.y >= 66:
            if mass > 0:
                return self._go_home(kv)
            # Nothing found in lode: sweep another column from the top.
            self.explore_i = (self.explore_i + 1) % len(self.explore_xs)
            self.explore_x = self.explore_xs[self.explore_i]
            self.scan_row = -99
            return self._go_home(kv)
        tx = self.explore_x if r.y <= 1 else r.x
        target = (tx, min(68, r.y + 8))
        est = self._route(kv, target)
        if est is None or not est["seq"]:
            return {"type": "scan"}
        return self._seq_action(est)

    def _pick_ore(self, kv, mass, cap, fuel, home_fuel, depth_limit, to_depot):
        know = kv.know
        r = kv.rig
        ore = np.asarray(know.ore_k)
        terr = np.asarray(know.terrain_k)
        ys, xs = np.nonzero((ore > 0) & (terr != 0))
        best = None
        best_score = 0.0
        for y, x in zip(ys.tolist(), xs.tolist()):
            if y > depth_limit or y == 0:
                continue
            g = C.ORE_GLYPHS[ore[y, x] - 1]
            m = ORE_MASS[g]
            if mass + m > cap:
                continue
            v = self._value(kv, g)
            if v / m < 2.5:
                continue
            d = abs(x - r.x) + abs(y - r.y)
            score = v / (d + 4)
            if score > best_score:
                best_score = score
                best = (x, y, v)
        if best is None:
            return None
        # Check the actual route cost including the trip home.
        est = self._route(kv, (best[0], best[1]))
        if est is None or not est["seq"]:
            return None
        need = self._fuel_hi(est) + (0 if to_depot else (abs(best[0] - HOME[0]) + best[1]) * 1 + 8)
        if need > fuel - 5:
            return None
        return (best[0], best[1])

    def _dive(self, kv):
        r = kv.rig
        if r.hull < 55 and r.items[1] > 0:
            return {"type": "use", "item": "repair_kit"}
        mass = self._cargo_mass(kv)
        cap = self._hold_cap(kv)
        depot_est = self._route(kv, (r.x, DEPOT_ROW))
        if r.y <= 90 and r.y - self.scan_row >= 8 and r.y >= 40:
            self.scan_row = r.y
            return {"type": "scan"}
        depot_route = plan_path(kv, (r.x, DEPOT_ROW), objective="fuel", avoid_flagged=True)
        ore_tgt = self._pick_ore(kv, mass, cap, r.fuel, 0, depth_limit=DEPOT_ROW - 1, to_depot=True)
        if ore_tgt is not None:
            est = self._route(kv, ore_tgt)
            if est is not None and est["seq"]:
                return self._seq_action(est)
        if depot_route is None or not depot_route["seq"]:
            # Find any reachable depot tile.
            best = None
            for x in range(kv.width):
                e = plan_path(kv, (x, DEPOT_ROW), objective="fuel", avoid_flagged=True)
                if e and e["seq"] and (best is None or self._fuel_hi(e) < self._fuel_hi(best)):
                    best = e
            if best is None:
                return {"type": "scan"}
            depot_route = best
        return self._seq_action(depot_route)


def make_policy():
    return Policy()
