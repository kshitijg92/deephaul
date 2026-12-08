import heapq
import numpy as np
from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
BASE = (16, 0)
ORE_PRICE_MID = [(lo + hi) / 2 for lo, hi in C.PRICE_RANGE]
KEEL_ROWS = {30, 31, 57, 98, 99}
INF = 1e9
# terrain code -> burn slot for diggable
HEAT = [0] * H
for lo, hi, lv in ((70, 73, 1), (74, 77, 2), (78, 81, 3)):
    for y in range(lo, hi + 1):
        HEAT[y] = lv
BAND_MIX = {}
for (nm, a, b), mix in zip((("crust", 1, 17), ("shelf", 18, 45), ("lode", 46, 69), ("vent", 70, 81), ("core", 82, 118)), C.BAND_MIX):
    for y in range(a, b + 1):
        BAND_MIX[y] = mix
BAND_MIX[0] = ((1, 1000),)
BAND_MIX[119] = ((11, 1000),)


class Pol:
    def reset(self, info):
        self.info = info
        self.mode = "trip"
        self.returning = False
        self.scans = []  # positions scanned
        self.bad = 0
        self.last_key = None
        self.same = 0
        self.trips = 0
        self.max_depth = 0
        self.dive_started = False
        self.svc_fail = 0
        self.lastscan_pos = None

    # ---------- cost model ----------
    def costs(self, kv, tick_w=0.3, free=None):
        k = kv.know
        bit = kv.rig.bit_active
        shield = kv.rig.tiers[3]
        T = k.terrain_k
        cost = np.full((H, W), INF)
        burn_mid = [(lo + hi) / 2 for lo, hi in zip(k.burn_lo, k.burn_hi)]
        tcost = {}
        for t in range(0, 12):
            if t == 0 or t == 9:
                continue
            if t in (1, 10, 11):
                tcost[t] = 1 + tick_w
            else:
                slot = C.burn_slot(t)
                tcost[t] = C.dig_fuel(burn_mid[slot], t, bit) + tick_w * C.dig_ticks(t, bit)
        # per-row unknown cost
        for y in range(H):
            row = T[y]
            for t, c in tcost.items():
                cost[y][row == t] = c
            m = row == 0
            if m.any():
                mix = BAND_MIX[y]
                tot = sum(w for _, w in mix)
                ec = sum(tcost[t] * w for t, w in mix) / tot + 0.5
                if y in KEEL_ROWS:
                    ec = 45
                cost[y][m] = ec
        # heat
        for y in range(H):
            lv = HEAT[y]
            if lv:
                d = lv - shield
                if d >= 2:
                    cost[y, :] = INF
                elif d == 1:
                    cost[y, :] += 6.5 * 4 * 0.8
        # sealed ore in heat rows
        ore = k.ore_k
        for y in range(H):
            if HEAT[y] > shield:
                cost[y][(ore[y] > 0) & (T[y] != 0)] = INF
        # ring danger around known ore in shelf/lode
        om_known = (ore > 0) & (T != 0)
        om_known[:18] = False
        om_known[70:] = False
        if om_known.any():
            ring = np.zeros((H, W), dtype=bool)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ys0, ys1 = max(0, dy), min(H, H + dy)
                    xs0, xs1 = max(0, dx), min(W, W + dx)
                    ring[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] |= om_known[ys0:ys1, xs0:xs1] if False else om_known[ys0:ys1, xs0:xs1][:ys1 - ys0, :xs1 - xs0] if False else False
            ys_, xs_ = np.nonzero(om_known)
            for y0, x0 in zip(ys_.tolist(), xs_.tolist()):
                ring[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3] = True
            solid = ~np.isin(T, (0, 1, 9, 10, 11))
            cost += np.where(ring & solid & (ore == 0), 14, 0)
        # ore that would overflow the hold
        if free is not None:
            om = np.array([0] + list(C.ORE_MASS))
            cost[(om[ore] > free) & (T != 0)] = INF
        # hazards
        hp = k.hz_pos.astype(float)
        ht = np.maximum(k.hz_tot, 1).astype(float)
        frac = hp / ht
        cost = cost + np.where(frac >= 0.5, 70, np.where(hp > 0, 25, 0))
        return cost

    def dijkstra(self, cost, src, mass, up_w=1.0):
        dist = np.full(H * W, INF)
        prev = np.full(H * W, -1, dtype=np.int64)
        s = src[1] * W + src[0]
        dist[s] = 0
        pq = [(0.0, s)]
        lift = (mass // 80) * up_w + (mass // 400) * 0.3
        flat = cost.ravel()
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            y, x = divmod(u, W)
            for dx, dy, up in ((0, 1, 0), (-1, 0, 0), (1, 0, 0), (0, -1, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H:
                    v = ny * W + nx
                    c = flat[v]
                    if c >= INF:
                        continue
                    nd = d + c + (lift if up else 0)
                    if nd < dist[v]:
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(pq, (nd, v))
        return dist, prev

    def path_to(self, prev, src, dst):
        s = src[1] * W + src[0]
        v = dst[1] * W + dst[0]
        seq = []
        cells = []
        while v != s:
            u = prev[v]
            if u < 0:
                return None, None
            uy, ux = divmod(u, W)
            vy, vx = divmod(v, W)
            seq.append({(0, 1): "D", (-1, 0): "L", (1, 0): "R", (0, -1): "U"}[(vx - ux, vy - uy)])
            cells.append((vx, vy))
            v = u
        seq.reverse()
        cells.reverse()
        return "".join(seq), cells

    # ---------- helpers ----------
    def at_base(self, kv):
        return kv.rig.y == 0 and 12 <= kv.rig.x <= 19

    def fuel_need(self, kv, dst, mass_override=None, free=None):
        """pessimistic fuel to reach dst (upper burn bounds, known tiles)"""
        k = kv.know
        cost = self.costs_fuel_hi(kv, free=free)
        mass = mass_override if mass_override is not None else C.cargo_mass(kv.rig.cargo)
        dist, prev = self.dijkstra(cost, (kv.rig.x, kv.rig.y), mass)
        return dist[dst[1] * W + dst[0]]

    def costs_fuel_hi(self, kv, free=None, dig_pen=0):
        k = kv.know
        saved = (k.burn_lo, k.burn_hi)
        # emulate by building cost with hi burns
        bit = kv.rig.bit_active
        T = k.terrain_k
        cost = np.full((H, W), INF)
        tcost = {}
        for t in range(1, 12):
            if t == 9:
                continue
            if t in (1, 10, 11):
                tcost[t] = 1
            else:
                slot = C.burn_slot(t)
                tcost[t] = C.dig_fuel(k.burn_hi[slot], t, bit)
        for y in range(H):
            row = T[y]
            for t, c in tcost.items():
                cost[y][row == t] = c
            m = row == 0
            if m.any():
                mix = BAND_MIX[y]
                ec = max(tcost[t] for t, w in mix)
                cost[y][m] = 45 if y in KEEL_ROWS else ec
        if free is not None:
            om = np.array([0] + list(C.ORE_MASS))
            cost[(om[k.ore_k] > free) & (T != 0)] = INF
        if dig_pen:
            cost = cost + np.where(np.isin(T, (1, 10, 11)), 0, dig_pen)
        return cost

    def value_density(self, kv, i):
        lo, hi = kv.know.price_lo[i], kv.know.price_hi[i]
        p = (lo + hi) / 2
        pct = C.unit_price(100, kv.sold_surface[i]) / 100 if self.mode == "trip" else 1.0
        return p * pct / C.ORE_MASS[i], p * pct

    # ---------- main ----------
    def act(self, obs):
        kv = decode_obs(obs)
        rec = obs.get("last_receipt") or {}
        if rec and not rec.get("ok", True):
            self.bad += 1
        else:
            self.bad = 0
        try:
            a = self.decide(kv, obs, rec)
        except Exception as e:  # never crash
            a = None
        if a is None:
            a = self.fallback(kv)
        key = (kv.rig.x, kv.rig.y, kv.rig.fuel, kv.tick, kv.rig.credits)
        if key == self.last_key:
            self.same += 1
        else:
            self.same = 0
        self.last_key = key
        return a

    def fallback(self, kv):
        r = kv.rig
        if r.items[0] > 0 and r.y > 0:
            return {"type": "use", "item": "fuel_cell"}
        if self.same >= 2:
            # try something harmless
            return {"type": "scan"} if kv.rig.fuel > 4 else {"type": "moves", "seq": "U"}
        return {"type": "moves", "seq": "D"}

    def need_scan(self, kv, seq, cells):
        x, y = kv.rig.x, kv.rig.y
        if y < 16:
            return False
        if kv.rig.fuel < 20:
            return False
        T = kv.know.terrain_k
        unknown = sum(1 for (cx, cy) in cells[:7] if T[cy, cx] == 0)
        if unknown < 3:
            return False
        for (sx, sy) in self.scans[-6:]:
            if max(abs(sx - x), abs(sy - y)) < 4:
                return False
        return True

    def decide(self, kv, obs, rec):
        r = kv.rig
        st = obs["status"]
        pos = (r.x, r.y)
        self.max_depth = max(self.max_depth, r.y)
        cap = C.profile("default").tier_value[2][r.tiers[2]]
        mass = C.cargo_mass(r.cargo)
        if rec and rec.get("events"):
            for e in rec["events"]:
                if e.get("e") == "scan":
                    self.scans.append(pos)
        if rec and not rec.get("ok", True) and rec.get("action") == "buy":
            self.svc_fail += 1
        elif not self.at_base(kv):
            self.svc_fail = 0
        if rec and rec.get("interrupted") == "hold_full" and sum(r.cargo) > 0 and not self.at_base(kv):
            best = None
            for i, n in enumerate(r.cargo):
                if n > 0:
                    d = (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2 / C.ORE_MASS[i]
                    if best is None or d < best[0]:
                        best = (d, i)
            return {"type": "jettison", "items": {C.ORE_GLYPHS[best[1]]: 1}}
        if self.at_base(kv):
            a = self.base_logic(kv, st, cap)
            if a:
                return a
        if self.mode == "dive":
            return self.dive_logic(kv, st, cap, mass)
        return self.trip_logic(kv, st, cap, mass)

    # ---------- base ----------
    def base_logic(self, kv, st, cap):
        r = kv.rig
        prof = C.profile("default")
        if sum(r.cargo) > 0 and self.mode == "trip":
            self.returning = False
            return {"type": "sell"}
        tiers = r.tiers
        credits = r.credits
        if self.mode == "trip" and not (r.bits_owned & 8) and credits >= 210 + 20:
            return {"type": "buy", "item": "auger"}
        # shopping plan
        def price(line, tier):
            return prof.tier_price[C.LINES.index(line)][tier]
        ladder = [("shield", 1), ("shield", 2), ("shield", 3)]
        if self.mode == "trip":
            for line, t in ladder:
                li = C.LINES.index(line)
                if tiers[li] == t - 1:
                    p = price(line, t)
                    reserve = 110
                    if credits >= p + reserve:
                        return {"type": "buy", "item": line}
                    break
                if tiers[li] >= t:
                    continue
            # recall for heavy holds
            if tiers[2] >= 2 and r.items[3] == 0 and credits >= 220 + 70 + (0 if tiers[3] >= 3 else 0):
                if tiers[3] >= 3 or credits >= 220 + 70:
                    # only buy recall if next ladder item is not immediately affordable
                    return {"type": "buy", "item": "recall", "qty": 1}
        # decide mode
        ticks_left = kv.tick_budget - kv.tick
        if self.mode == "trip":
            if tiers[3] >= 3 or (tiers[3] >= 2 and ticks_left < 500):
                self.mode = "dive"
        if self.mode == "dive" and not self.dive_started:
            # final shopping
            if r.items[0] < 3 and credits >= 110 + 30:
                n = min(3 - r.items[0], (credits - 30) // 110)
                if r.items[0] + n > 0 and n > 0:
                    return {"type": "buy", "item": "fuel_cell", "qty": int(n)}
            if tiers[2] == 0 and credits >= 360 + 110 and ticks_left > 900:
                return {"type": "buy", "item": "hold"}
            if r.items[1] < 1 and credits >= 160 + 150:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
        # services
        fuel_cap = prof.tier_value[0][tiers[0]]
        hull_cap = prof.tier_value[1][tiers[1]]
        if r.hull < hull_cap and credits >= 2 and self.svc_fail < 2:
            hp = int(min(hull_cap - r.hull, credits // 2))
            return {"type": "buy", "item": "repair", "qty": hp}
        if r.fuel < fuel_cap and credits >= 1 and self.svc_fail < 2:
            fu = int(min(fuel_cap - r.fuel, credits * 5))
            return {"type": "buy", "item": "refuel", "qty": fu}
        if self.mode == "dive":
            self.dive_started = True
        self.returning = False
        return None

    # ---------- movement ----------
    def go(self, kv, target, cost, mass, chunk=6, allow_scan=True):
        r = kv.rig
        dist, prev = self.dijkstra(cost, (r.x, r.y), mass)
        if dist[target[1] * W + target[0]] >= INF:
            return None
        seq, cells = self.path_to(prev, (r.x, r.y), target)
        if not seq:
            return None
        if allow_scan and self.need_scan(kv, seq, cells):
            return {"type": "scan"}
        T = kv.know.terrain_k
        n = 0
        # extend chunk across known open tiles
        lim = chunk
        for i, (cx, cy) in enumerate(cells):
            if i >= 30:
                break
            if T[cy, cx] in (1, 10, 11) and kv.know.ore_k[cy, cx] == 0:
                lim = max(lim, i + 1)
            else:
                if i >= chunk:
                    break
        n = min(len(seq), lim, 30)
        # stop chunk right after an ore pickup? keep simple
        return {"type": "moves", "seq": seq[:n]}

    # ---------- trip ----------
    def trip_logic(self, kv, st, cap, mass):
        r = kv.rig
        pos = (r.x, r.y)
        prof = C.profile("default")
        hull_cap = prof.tier_value[1][r.tiers[1]]
        fuel_cap = prof.tier_value[0][r.tiers[0]]
        cap_eff = cap if r.items[3] > 0 else min(cap, 140)
        cost = self.costs(kv, free=cap_eff - mass)
        # return feasibility
        ret_fuel = self.fuel_need(kv, BASE, free=cap - mass)
        import os
        if os.environ.get("DBG"):
            print("   DBG pos", pos, "fuel", r.fuel, "ret", ret_fuel, "mass", mass, "cap", cap, flush=True)
        usable_cap = cap
        have_recall = r.items[3] > 0
        if not have_recall:
            usable_cap = min(cap, 140)
        if r.items[0] > 0 and fuel_cap - r.fuel >= 110 and r.fuel < ret_fuel * 1.3 + 70 and r.y > 0:
            return {"type": "use", "item": "fuel_cell"}
        if not self.returning:
            if mass >= usable_cap - 12:
                self.returning = True
            ret2 = self.fuel_need(kv, BASE, mass_override=mass + 45, free=cap - mass)
            if r.fuel < ret2 * 1.3 + 40:
                self.returning = True
            if r.hull < max(60, 0.6 * hull_cap) and r.y > 0:
                self.returning = True
            if kv.tick > kv.tick_budget - 900 and r.y > 0:
                self.returning = True
        if self.returning:
            if r.fuel < ret_fuel * 1.08 + 4 and r.y > 3:
                if have_recall:
                    return {"type": "use", "item": "recall"}
                if sum(r.cargo) > 0:
                    best = None
                    for i, n in enumerate(r.cargo):
                        if n > 0:
                            d = (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2 / C.ORE_MASS[i]
                            if best is None or d < best[0]:
                                best = (d, i)
                    return {"type": "jettison", "items": {C.ORE_GLYPHS[best[1]]: 1}}
            if have_recall and mass >= 150 and r.y > 10:
                # recall is cheaper than lifting
                if ret_fuel > 0.5 * r.fuel or mass >= 280:
                    return {"type": "use", "item": "recall"}
            if r.items[0] > 0 and fuel_cap - r.fuel >= 110 and r.fuel < ret_fuel * 1.15 + 30:
                return {"type": "use", "item": "fuel_cell"}
            a = self.go(kv, BASE, self.costs_fuel_hi(kv, free=cap - mass, dig_pen=6), mass, chunk=10, allow_scan=False)
            return a
        # choose target
        k = kv.know
        free = usable_cap - mass
        dist, prev = self.dijkstra(cost, pos, mass)
        ys, xs = np.nonzero((k.ore_k > 0) & (k.terrain_k != 0))
        best = None
        for x, y in zip(xs.tolist(), ys.tolist()):
            i = int(k.ore_k[y, x]) - 1
            if C.ORE_MASS[i] > free:
                continue
            dens, val = self.value_density(kv, i)
            if dens < 3.8:
                continue
            d = dist[y * W + x]
            if d >= INF:
                continue
            score = val / (d + 15)
            if best is None or score > best[0]:
                best = (score, (x, y))
        if best is not None:
            a = self.go(kv, best[1], cost, mass, chunk=5)
            if a:
                return a
        # explore
        wp = self.next_waypoint(kv)
        if max(abs(wp[0] - r.x), abs(wp[1] - r.y)) <= 2 and r.fuel > 12:
            return {"type": "scan"}
        a = self.go(kv, wp, cost, mass, chunk=6)
        return a

    def next_waypoint(self, kv):
        r = kv.rig
        done = self.scans
        # exploration points in lode band
        cands = [(16, 48), (9, 52), (23, 52), (9, 64), (23, 64), (16, 66), (3, 55), (29, 55), (4, 64), (28, 64), (16, 56)]
        pos = (r.x, r.y)
        for (x, y) in cands:
            if not any(max(abs(sx - x), abs(sy - y)) <= 3 for sx, sy in done):
                # keel rows: ensure target not keel
                return (x, y)
        return (16, 60)

    # ---------- dive ----------
    def dive_logic(self, kv, st, cap, mass):
        r = kv.rig
        pos = (r.x, r.y)
        k = kv.know
        cost = self.costs(kv, tick_w=0.2, free=cap - mass)
        depot = (16, 119)
        # use items
        prof = C.profile("default")
        hull_cap = prof.tier_value[1][r.tiers[1]]
        fuel_cap = prof.tier_value[0][r.tiers[0]]
        if r.y > 0 and HEAT[r.y] == 0 and r.hull <= hull_cap - 60 and r.items[1] > 0 and r.hull < 50:
            return {"type": "use", "item": "repair_kit"}
        if r.y > 0 and r.fuel < 110 and r.items[0] > 0 and fuel_cap - r.fuel >= 100:
            return {"type": "use", "item": "fuel_cell"}
        free = cap - mass
        dist, prev = self.dijkstra(cost, pos, mass)
        dd = dist[depot[1] * W + depot[0]]
        # pick best Halvine / valuable
        best = None
        ys, xs = np.nonzero((k.ore_k > 0) & (k.terrain_k != 0))
        fuel_budget = r.fuel + 150 * r.items[0]
        for x, y in zip(xs.tolist(), ys.tolist()):
            i = int(k.ore_k[y, x]) - 1
            if C.ORE_MASS[i] > free or y < r.y - 3:
                continue
            dens, val = self.value_density(kv, i)
            if dens < 6.0:
                continue
            d = dist[y * W + x]
            if d >= INF:
                continue
            # then from there to depot approx
            extra = d + abs(depot[1] - y) * 3 - dd
            if d + max(0, abs(depot[1] - y)) * 5 > fuel_budget * 0.5:
                continue
            score = val / (d + 20)
            if best is None or score > best[0]:
                best = (score, (x, y))
        # fuel safety: if can't afford, nothing to do but go
        target = best[1] if best else depot
        a = self.go(kv, target, cost, mass, chunk=5 if best else 6)
        if a is None:
            a = self.go(kv, depot, cost, mass, chunk=6)
        return a


def make_policy():
    return Pol()
