"""DeepHaul controller: fog variant, Haul mode.

Score is the credit balance after the depot sale at row 119, so the whole
episode is planned around one question: how much can we carry into the core
and sell at the depot?  Halvine (350-1850 cr, 65 kg) is by far the best cargo,
so the plan is

  1. earn credits in the lode band with a few round trips (they also buy the
     tank/bit/hold needed for the dive),
  2. dive once, cross the vent heat gate with shield >= 2 (3 to cross clean),
  3. sweep the core for halvine, then walk into the Floor Depot.

Routing is A* over the decoded knowledge grid using conservative (upper bound)
fuel costs, expected-hazard costs, and hard blocks on keel and heavy hazards.
"""
import numpy as np

from dh_api import constants as C
from dh_api.obs import decode_obs

import routing as R

LINES = C.LINES
TANK, HULL, HOLD, SHIELD, SCAN = 0, 1, 2, 3, 4
MASS = list(C.ORE_MASS)
PROF = C.profile("default")
TP = PROF.tier_price
TV = PROF.tier_value
DEPOT = PROF.depot_row
BASELO, BASEHI = PROF.base_x
HOMEX = 16
HZ_BLOCK = 0.70
PRICE0 = [0.0, 1100.0, 25.0, 42.0, 105.0, 80.0, 280.0]

TICK_W = 1.0
FUEL_W = 0.5
HZ_COST = 26.0

DENS_EARN = 1.4
DENS_DIVE = 3.0


class Policy:
    def __init__(self):
        self.budget = 3000
        self.call_cap = 400
        self.mode = "earn"
        self.depth_max = 52
        self.price = list(PRICE0)
        self.sold = [0] * 6
        self.burn_seen = {}
        self.last_pos = None
        self.last_tick = -1
        self.last_scan = -99
        self.fails = 0
        self.sentries = {}
        self.home = None
        self.trip = 0
        self.log = []

    def reset(self, info):
        self.__init__()
        self.budget = info.get("tick_budget") or 3000
        self.call_cap = info.get("call_cap") or 400

    # ==================================================================
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            self.fails += 1
            if self.fails < 12:
                return {"type": "scan"}
            return {"type": "moves", "seq": "D"}

    def _act(self, obs):
        kv = decode_obs(obs)
        st = obs["status"]
        self.kv = kv
        self._learn(kv)
        w = R.World(kv, burns=self.burn_seen)
        self.w = w
        self.mass = C.cargo_mass(kv.rig.cargo)
        self.last_pos = (kv.rig.x, kv.rig.y)
        self.last_tick = kv.tick
        if st["at_base"]:
            return self.base(w)
        return self.field(w)

    def _learn(self, kv):
        know = kv.know
        for i in range(6):
            if know.burn_lo[i] == know.burn_hi[i]:
                self.burn_seen[i] = int(know.burn_lo[i])
            self.price[i + 1] = (know.price_lo[i] + know.price_hi[i]) / 2.0
        self.sold = list(kv.sold_surface)

    def left(self):
        return self.budget - self.kv.tick

    def pct(self, oid):
        return max(0.40, 1.0 - 0.02 * self.sold[oid - 1])

    def val(self, oid, dive):
        p = self.price[oid]
        return p if dive else p * self.pct(oid)

    # ==================================================================
    # base
    # ==================================================================
    def base(self, w):
        rig = self.kv.rig
        if sum(rig.cargo):
            return {"type": "sell"}
        if not (BASELO <= rig.x <= BASEHI):
            return self.move_route(w, ("cell", HOMEX, 0))
        self.decide(w)
        act = self.shop(w)
        if act is not None:
            return act
        return self.depart(w)

    def decide(self, w):
        rig = self.kv.rig
        t = list(rig.tiers)
        left = self.left()
        has_punch = bool(rig.bits_owned & 4)
        geared = t[SHIELD] >= 2 and has_punch
        if left < 700 or (geared and left < 1500 and t[HOLD] >= 1):
            if self.mode != "dive":
                self.mode = "dive"
                self.depth_max = DEPOT
        if self.mode != "dive":
            self.depth_max = 54 if t[HOLD] >= 1 else 48

    # ------------------------------------------------------------- shopping
    def shop(self, w):
        rig = self.kv.rig
        cr = rig.credits
        tiers = list(rig.tiers)
        items = list(rig.items)
        dive = self.mode == "dive"
        cap = max(BASEHI - BASELO, 1) * 0 + (w.tank_cap)

        if not (rig.bits_owned & 4):
            if cr >= PROF.bit_price[2]:
                return {"type": "buy", "item": "punch"}

        order_earn = [(TANK, 1), (HOLD, 1), (SHIELD, 1), (SHIELD, 2),
                      (HOLD, 2), (TANK, 2), (HULL, 1), (HOLD, 3)]
        order_dive = [(SHIELD, 2), (SHIELD, 3), (TANK, 1), (HOLD, 1),
                      (HOLD, 2), (HULL, 1), (HOLD, 3)]
        for li, tier in (order_dive if dive else order_earn):
            if tiers[li] >= tier:
                continue
            if tiers[li] != tier - 1:
                break
            if cr >= TP[li][tier]:
                return {"type": "buy", "item": LINES[li]}
            break

        cells = 2 if dive else 1
        if items[0] < cells and cr >= 110 * (cells - items[0]):
            return {"type": "buy", "item": "fuel_cell", "qty": cells - items[0]}
        if dive and items[1] < 1 and cr >= 160:
            return {"type": "buy", "item": "repair_kit"}
        want = cap if dive else min(cap, w.tank_cap)
        if rig.fuel < want:
            cost = (want - rig.fuel + 4) // 5
            if cr >= cost:
                return {"type": "buy", "item": "refuel", "qty": want - rig.fuel}
        if rig.hull < w.hull_cap:
            need = w.hull_cap - rig.hull
            if cr >= 2 * need:
                return {"type": "buy", "item": "repair", "qty": need}
        return None

    def depart(self, w):
        return self.move_route(w, ("cell", HOMEX, 2))

    # ==================================================================
    # field
    # ==================================================================
    def field(self, w):
        rig = self.kv.rig
        use = self.consume(w)
        if use is not None:
            return use
        if rig.y == 0:
            return self.move_route(w, ("cell", HOMEX, 0))
        if self.mode == "dive":
            return self.dive_step(w)
        return self.earn_step(w)

    def consume(self, w):
        rig = self.kv.rig
        items = rig.items
        home = self.home_route(w)
        hf = home[1] if home else 20 * rig.y + 60
        if items[0] and rig.fuel + 149 <= w.tank_cap:
            if self.mode == "dive":
                if rig.fuel < hf + 60:
                    return {"type": "use", "item": "fuel_cell"}
            elif rig.fuel < hf + 20:
                return {"type": "use", "item": "fuel_cell"}
        if items[1] and rig.hull < 0.35 * w.hull_cap:
            return {"type": "use", "item": "repair_kit"}
        return None

    def home_route(self, w):
        """(seq, fuel_upper, ticks, gain) route to the nearest base cell."""
        if w.rig.y == 0:
            return ("", 0, 0, 0)
        best = None
        seq = R.route(w, ("row", 0, BASELO, BASEHI), mass=self.mass, tick_w=1.0,
                      fuel_w=1.0, hz_cost=HZ_COST, hz_block=HZ_BLOCK)
        if seq is not None:
            r = R.walk(w, seq, mass=self.mass)
            if r is not None:
                best = (seq, r[3], r[2], r[5])
        return best

    # --------------------------------------------------------------- earn
    def earn_step(self, w):
        rig = self.kv.rig
        left = self.left()
        home = self.home_route(w)
        if home is None:
            # can't reach the surface: dig test / best effort
            return self.harvest(w, self.depth_max, dive=False)
        hseq, hfuel, hticks, _ = home
        free = w.hold - self.mass
        if (free < 18 or left < hticks + 90 or rig.fuel < hfuel + 25
                or rig.hull < 0.30 * w.hull_cap):
            self.trip += 1
            return self.emit(w, hseq)
        return self.harvest(w, self.depth_max, dive=False)

    # --------------------------------------------------------------- dive
    def dive_step(self, w):
        rig = self.kv.rig
        left = self.left()
        home = self.home_route(w)
        if home is not None:
            hseq, hfuel, hticks, _ = home
            if rig.y < 60 and (left < hticks + 420 or rig.fuel < hfuel + 60):
                # not committed yet: go back and sell rather than die
                return self.emit(w, hseq)
        free = w.hold - self.mass
        if free < 66 or left < 340:
            return self.to_depot(w)
        return self.harvest(w, DEPOT, dive=True)

    def to_depot(self, w):
        best = None
        for lo, hi in ((1, 30),):
            seq = R.route(w, ("row", DEPOT, lo, hi), mass=self.mass, tick_w=1.0,
                          fuel_w=0.5, hz_cost=HZ_COST, hz_block=HZ_BLOCK)
            if seq is None:
                continue
            r = R.walk(w, seq, mass=self.mass)
            if r is None:
                continue
            if best is None or r[2] < best[0]:
                best = (r[2], seq)
        if best is not None:
            return self.emit(w, best[1])
        if w.rig.y >= DEPOT - 3:
            return self.emit(w, "D" * max(0, DEPOT - w.rig.y))
        return self.harvest(w, DEPOT, dive=True)

    # --------------------------------------------------------------- mining
    def harvest(self, w, depth_max, dive):
        rig = self.kv.rig
        tgt = self.choose_ore(w, dive)
        if tgt is not None:
            seq = self.route(w, ("cell", tgt[0], tgt[1]), bonus=self.bonus(w, dive))
            if seq:
                return self.emit(w, seq)
        if rig.y < depth_max - 1:
            band = self.blocking_band(w, depth_max)
            if band is not None:
                act = self.keel_step(w, band)
                if act is not None:
                    return act
            seq = self.route(w, ("row", min(depth_max, rig.y + 6), 1, 30))
            if seq:
                return self.emit(w, seq)
        return self.search(w, dive)

    def blocking_band(self, w, depth_max):
        rig = self.kv.rig
        for bi, band in enumerate(w.keel_rows):
            if not band:
                continue
            if rig.y < band[0] <= depth_max and not w.gaps[bi]:
                return bi
        return None

    def keel_step(self, w, bi):
        band = w.keel_rows[bi]
        by = band[0]
        best = None
        for sx in (5, 26, 9, 22):
            if self.sentries.get((bi, sx)):
                continue
            seq = R.route(w, ("cell", sx, by - 3), mass=self.mass, tick_w=1.0,
                          fuel_w=0.5, hz_cost=HZ_COST, hz_block=HZ_BLOCK)
            if seq is None:
                seq = R.route(w, ("row", by - 3, max(1, sx - 2), sx + 2),
                              mass=self.mass, tick_w=1.0, fuel_w=0.5,
                              hz_cost=HZ_COST, hz_block=HZ_BLOCK)
            if seq is None:
                continue
            r = R.walk(w, seq, mass=self.mass)
            if r is None:
                continue
            key = r[2] + 2 * r[3]
            if best is None or key < best[0]:
                best = (key, seq, sx)
        if best is None:
            # already at a sentry?
            for sx in (5, 26, 9, 22):
                if abs(w.rig.x - sx) <= 2 and abs(w.rig.y - (by - 3)) <= 2:
                    self.sentries[(bi, sx)] = 1
                    return {"type": "scan"}
            return None
        self.sentries[(bi, best[2])] = 1
        return self.emit(w, best[1])

    def search(self, w, dive):
        rig = self.kv.rig
        if rig.fuel >= 11 and self.kv.tick - self.last_scan >= 3:
            self.last_scan = self.kv.tick
            return {"type": "scan"}
        best = None
        for dx in range(1, 13):
            for tx in (rig.x + dx, rig.x - dx):
                if not (1 <= tx <= 30):
                    continue
                seq = R.route(w, ("cell", tx, rig.y), mass=self.mass, tick_w=1.0,
                              fuel_w=1.0, hz_cost=HZ_COST, hz_block=HZ_BLOCK)
                if seq is None:
                    continue
                r = R.walk(w, seq, mass=self.mass)
                if r is None or r[3] > rig.fuel - 20:
                    continue
                key = abs(tx - rig.x) + 2 * r[2]
                if best is None or key < best[0]:
                    best = (key, seq)
            if best is not None and dx > 4:
                break
        if best is not None:
            return self.emit(w, best[1])
        if rig.y < DEPOT - 2:
            seq = self.route(w, ("row", min(DEPOT, rig.y + 3), 1, 30))
            if seq:
                return self.emit(w, seq)
        return self.emergency(w)

    def emergency(self, w):
        rig = self.kv.rig
        opts = []
        for d in ("D", "L", "R", "U"):
            dx, dy = R.OFF[d]
            nx, ny = rig.x + dx, rig.y + dy
            if not (0 <= nx < w.w and 0 <= ny < w.h):
                continue
            if w.block[ny, nx]:
                continue
            f = float(w.fhi_g[ny, nx])
            if d == "U":
                f += self.mass // C.UP_FUEL_KG
            if f <= rig.fuel:
                opts.append((f + 3 * w.bel[ny, nx], d))
        if opts:
            opts.sort()
            return {"type": "moves", "seq": opts[0][1]}
        return {"type": "scan"}

    # ---------------------------------------------------------- ore choice
    def choose_ore(self, w, dive):
        rig = self.kv.rig
        ys, xs = np.nonzero(w.ore_g)
        if len(ys) == 0:
            return None
        best = None
        dens_min = DENS_DIVE if dive else DENS_EARN
        rad = 16 if dive else 14
        for x, y in zip(xs.tolist(), ys.tolist()):
            if abs(y - rig.y) > rad or abs(x - rig.x) > rad + 4:
                continue
            if not dive and (y > self.depth_max + 6 or y < rig.y - 8):
                continue
            oid = int(w.ore_g[y, x])
            m = MASS[oid - 1]
            if self.mass + m > w.hold:
                continue
            p = self.val(oid, dive)
            if p / m < dens_min:
                continue
            d = abs(x - rig.x) + abs(y - rig.y)
            score = p - 3.0 * d - 3.0 * m
            if dive:
                score += 60 * (p / m)
            if best is None or score > best[0]:
                best = (score, x, y)
        if best is None:
            return None
        return (best[1], best[2])

    def bonus(self, w, dive):
        rig = self.kv.rig
        out = {}
        dens_min = DENS_DIVE if dive else DENS_EARN
        ys, xs = np.nonzero(w.ore_g)
        for x, y in zip(xs.tolist(), ys.tolist()):
            if abs(y - rig.y) > 16 or abs(x - rig.x) > 18:
                continue
            oid = int(w.ore_g[y, x])
            m = MASS[oid - 1]
            if self.mass + m > w.hold:
                continue
            p = self.val(oid, dive)
            if p / m < dens_min:
                continue
            out[(x, y)] = p * 0.25
        return out or None

    # -------------------------------------------------------------- routes
    def route(self, w, goal, bonus=None):
        return R.route(w, goal, mass=self.mass, tick_w=TICK_W, fuel_w=FUEL_W,
                       hz_cost=HZ_COST, hz_block=HZ_BLOCK, bonus=bonus)

    def move_route(self, w, goal):
        seq = R.route(w, goal, mass=self.mass, tick_w=TICK_W, fuel_w=FUEL_W,
                      hz_cost=HZ_COST, hz_block=HZ_BLOCK)
        if not seq:
            return self.search(w, self.mode == "dive")
        return self.emit(w, seq)

    # --------------------------------------------------------------- emit
    def emit(self, w, seq, limit=64):
        rig = self.kv.rig
        mass = self.mass
        hold = w.hold
        fuel = rig.fuel
        tick = self.kv.tick
        x, y = rig.x, rig.y
        bel = w.bel
        block = w.block
        up_f = mass // C.UP_FUEL_KG
        up_t = mass // C.UP_TICKS_KG
        out = []
        for d in seq:
            dx, dy = R.OFF[d]
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= w.w or ny < 0 or ny >= w.h or block[ny, nx]:
                break
            if bel[ny, nx] > HZ_BLOCK:
                break
            tt = float(w.tick_g[ny, nx])
            hi = float(w.fhi_g[ny, nx])
            if d == "U":
                tt += up_t
                hi += up_f
            if fuel < hi or tick + tt > self.budget - 1:
                break
            o = int(w.ore_g[ny, nx])
            if o:
                m = MASS[o - 1]
                if mass + m > hold:
                    break
                mass += m
                up_f = mass // C.UP_FUEL_KG
                up_t = mass // C.UP_TICKS_KG
            fuel -= hi
            tick += tt
            out.append(d)
            x, y = nx, ny
            if len(out) >= limit:
                break
        if not out:
            return self.blocked(w)
        return {"type": "moves", "seq": "".join(out)}

    def blocked(self, w):
        rig = self.kv.rig
        if rig.y >= DEPOT - 2:
            return self.emergency(w)
        if rig.fuel >= 11 and self.kv.tick - self.last_scan >= 2:
            self.last_scan = self.kv.tick
            return {"type": "scan"}
        return self.emergency(w)


def make_policy():
    return Policy()
