import heapq
import numpy as np
from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
KEEL_BANDS = ((30, 31), (57, 57), (98, 99))
INF = 1e9
BASE_X = (12, 19)
ORE_MASS = (65, 20, 12, 25, 18, 40)
HEAT = [0] * H
for lo, hi, lv in ((70, 73, 1), (74, 77, 2), (78, 81, 3)):
    for _y in range(lo, hi + 1):
        HEAT[_y] = lv
BANDS = (('crust', 1, 17), ('shelf', 18, 45), ('lode', 46, 69), ('vent', 70, 81), ('core', 82, 118))
BAND_ROWS = {}
for _i, (_n, _a, _b) in enumerate(BANDS):
    for _y in range(_a, _b + 1):
        BAND_ROWS[_y] = _i
MIXES = (((2, 700), (3, 300)), ((2, 150), (3, 550), (4, 300)), ((3, 200), (4, 550), (5, 250)),
         ((6, 1000),), ((7, 600), (5, 400)))


def in_base(x, y):
    return y == 0 and BASE_X[0] <= x <= BASE_X[1]


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "start"
        self.queue = []
        self.visited_wp = set()
        self.last_scan = None      # (x, y, calls)
        self.scan_calls = -10
        self.avoid = set()
        self.trip = 0
        self.stuck = 0
        self.last_pos = None
        self.same_count = 0
        self.wp_i = 0
        self.dive_started = False
        self.trip_start_tick = 0
        self.prev_action = None
        self.gap_fail = 0
        self.earn_scans = 0
        self.prev_kind = None
        self.last_first = None

    # ------------------------------------------------------------ costs
    def build_costs(self, kv, mass, fuel_only=False):
        bit = kv.rig.bit_active
        know = kv.know
        shield = kv.rig.tiers[3]
        T = know.terrain_k
        # per-terrain costs (ticks, fuel) using mid / hi estimate
        tf = {}
        for code in range(2, 9):
            slot = C.burn_slot(code)
            lo, hi = know.burn_lo[slot], know.burn_hi[slot]
            fuel = C.dig_fuel((lo + hi + 1) // 2 if not fuel_only else hi, code, bit)
            tf[code] = (C.dig_ticks(code, bit), fuel)
        wf = 1.0
        tw = 0.0 if fuel_only else 1.0
        def comb(t, f):
            return t * tw + f * wf
        row_unknown = np.full(H, INF)
        for y in range(1, H - 1):
            if any(y in range(a, b + 1) for a, b in KEEL_BANDS):
                continue
            b = BAND_ROWS.get(y)
            if b is None:
                continue
            tot = sum(w for _, w in MIXES[b])
            row_unknown[y] = sum(w * comb(*tf[c]) for c, w in MIXES[b]) / tot + 0.5
        lut = np.full(12, INF)
        lut[1] = comb(1, 1)
        lut[10] = comb(1, 1)
        lut[11] = comb(1, 1)
        for code in range(2, 9):
            lut[code] = comb(*tf[code])
        cost = lut[T].astype(float)
        unk = (T == 0)
        cost[unk] = np.broadcast_to(row_unknown[:, None], (H, W))[unk]
        cost[T == 9] = INF
        cost[H - 1, T[H - 1] == 0] = 2.0
        # heat
        for y in range(H):
            lv = HEAT[y]
            if lv:
                deficit = lv - shield
                if deficit >= 2:
                    cost[y, :] = INF
                elif deficit == 1:
                    cost[y, :] += 40 if not fuel_only else 0
        # sealed ore in heat rows
        oreh = (know.ore_k > 0) & (T != 0)
        for y in range(H):
            if HEAT[y] > shield:
                cost[y, oreh[y]] = INF
        # ore that would overflow the hold
        capk = C.profile(kv.profile).tier_value[2][kv.rig.tiers[2]]
        room = capk - C.cargo_mass(kv.rig.cargo)
        for oid in range(1, 7):
            if ORE_MASS[oid - 1] > room:
                cost[(know.ore_k == oid) & (T != 0)] = INF
        opp = 8.0 if getattr(self, "phase", "") == "dive" else 4.5
        for oid in range(1, 7):
            v = (know.price_lo[oid - 1] + know.price_hi[oid - 1]) / 2.0
            pen = max(0.0, opp * ORE_MASS[oid - 1] - v) * 0.5
            if pen > 0:
                m = (know.ore_k == oid) & (T != 0) & (cost < INF)
                cost[m] += pen
        # hazards
        pos, tot = know.hz_pos, know.hz_tot
        flagged = pos > 0
        pen = np.where(pos * 2 >= tot, 70.0, 25.0)
        cost = cost + np.where(flagged & (cost < INF), pen, 0)
        for (x, y) in self.avoid:
            cost[y, x] = INF
        return cost

    def dijkstra(self, kv, cost, src, goal_fn, mass, ore_bonus=None, up_extra=True):
        # returns (path list of (x,y) excluding src, total cost) to nearest goal
        sx, sy = src
        dist = np.full((H, W), INF)
        prev = {}
        dist[sy, sx] = 0
        pq = [(0.0, sx, sy)]
        lift = (mass // 80) + (mass // 400)
        costl = cost.tolist()
        distl = dist.tolist()
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > distl[y][x]:
                continue
            if goal_fn(x, y) and (x, y) != src:
                path = []
                cur = (x, y)
                while cur != src:
                    path.append(cur)
                    cur = prev[cur]
                path.reverse()
                return path, d
            for dx, dy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                c = costl[ny][nx]
                if c >= INF:
                    continue
                if dy == -1:
                    c += lift
                nd = d + c
                if ore_bonus is not None:
                    nd -= ore_bonus.get((nx, ny), 0)
                    if nd < d:
                        nd = d + 0.01
                if nd < distl[ny][nx]:
                    distl[ny][nx] = nd
                    prev[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (nd, nx, ny))
        return None, INF

    # ------------------------------------------------------------ helpers
    def ore_value(self, kv, oid):
        lo, hi = kv.know.price_lo[oid - 1], kv.know.price_hi[oid - 1]
        return (lo + hi) / 2.0

    def path_to_moves(self, path, src):
        s = ""
        x, y = src
        for (nx, ny) in path:
            if nx == x + 1:
                s += "R"
            elif nx == x - 1:
                s += "L"
            elif ny == y + 1:
                s += "D"
            else:
                s += "U"
            x, y = nx, ny
        return s

    def move_action(self, kv, path, maxn=12):
        """Follow path; stop before a tile that has not been scanned (unless open)."""
        T = kv.know.terrain_k
        tot = kv.know.hz_tot
        src = (kv.rig.x, kv.rig.y)
        seg = []
        unscanned_hit = 0
        for (x, y) in path[:maxn]:
            seg.append((x, y))
        return self.path_to_moves(seg, src)

    def need_scan(self, kv, path, look=5):
        T = kv.know.terrain_k
        tot = kv.know.hz_tot
        if kv.calls - self.scan_calls < 2 and False:
            return False
        for (x, y) in path[:look]:
            t = T[y, x]
            if t in (1, 8, 10, 11):
                continue
            if tot[y, x] == 0:
                return True
        return False

    def can_scan(self, kv):
        return kv.rig.fuel > 12

    def band_open(self, kv, a, b):
        T = kv.know.terrain_k
        for x in range(W):
            col = T[a:b + 1, x]
            if np.all((col >= 1) & (col <= 8)):
                return True
        return False

    def keel_blocking_band(self, kv, target_row):
        y = kv.rig.y
        for a, b in KEEL_BANDS:
            if b >= y and a <= target_row and not self.band_open(kv, a, b):
                if a > y:
                    return (a, b)
        return None

    def keel_explore(self, kv):
        """Return an action to find a gap in the next keel band below."""
        band = self.keel_blocking_band(kv, 119)
        if band is None:
            return None
        a, b = band
        T = kv.know.terrain_k
        top = a - 1
        rig = kv.rig
        # candidate standing points
        stands = []
        for sx, cols in ((24, range(22, 31)), (6, range(0, 11))):
            if any(T[a, c] == 0 or T[b, c] == 0 for c in cols):
                stands.append(sx)
        if not stands:
            stands = [24, 6]
        stands.sort(key=lambda sx: abs(sx - rig.x))
        sx = stands[0]
        if (rig.x, rig.y) == (sx, top) or (abs(rig.x - sx) <= 1 and rig.y == top):
            if self.scan_calls != kv.calls - 1:
                pass
        return (sx, top)

    # ------------------------------------------------------------ main
    def act(self, obs):
        try:
            a = self._act(obs)
            self.prev_kind = a.get("type")
            return a
        except Exception as e:  # never crash
            import traceback
            self.last_err = traceback.format_exc()
            if getattr(self, "debug", False):
                raise
            return {"type": "scan"}

    def _act(self, obs):
        kv = decode_obs(obs)
        rig = kv.rig
        st = obs["status"]
        rec = obs.get("last_receipt")
        pos = (rig.x, rig.y)
        if rec and rec.get("error") or (rec and rec.get("interrupted") in ("hold_full",)):
            pass
        # stuck detection
        if pos == self.last_pos:
            self.same_count += 1
        else:
            self.same_count = 0
        self.last_pos = pos
        if self.same_count >= 2 and getattr(self, "last_first", None) is not None and self.prev_kind == "moves":
            self.avoid.add(self.last_first)
        mass = C.cargo_mass(rig.cargo)
        cap = C.profile(kv.profile).tier_value[2][rig.tiers[2]]
        if self.same_count >= 3 and not in_base(rig.x, rig.y) and self.prev_kind in ("scan", "moves", "jettison"):
            k = self.same_count - 3
            if k % 6 == 0:
                self.avoid.clear()
            if mass > 0 and k % 3 == 0:
                best = None
                for i, n in enumerate(rig.cargo):
                    if n > 0:
                        v = (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2.0 / ORE_MASS[i]
                        if best is None or v < best[0]:
                            best = (v, i)
                return {"type": "jettison", "items": {C.ORE_GLYPHS[best[1]]: 1}}
            d = "ULRD"[k % 4]
            return {"type": "moves", "seq": d}

        if not in_base(rig.x, rig.y):
            self.base_block = False
        elif rec and rec.get("error") and self.prev_kind in ("buy", "sell", "use", "switch_bit"):
            self.base_block = True
        if in_base(rig.x, rig.y) and not getattr(self, "base_block", False):
            act = self.base_logic(kv, st, mass, cap)
            if act is not None:
                return act
        if self.phase == "start":
            self.phase = "earn"
        if self.phase == "dive":
            return self.dive_logic(kv, st, mass, cap)
        return self.earn_logic(kv, st, mass, cap)

    # ------------------------------------------------------------ base
    def base_logic(self, kv, st, mass, cap):
        rig = kv.rig
        tiers = rig.tiers
        cr = rig.credits
        items = dict(zip(C.ITEMS, rig.items))
        prof = C.profile(kv.profile)
        if self.phase == "start" or self.phase == "earn" or self.phase == "return":
            # sell
            if mass > 0:
                return {"type": "sell"}
            if rig.fuel < st["fuel_cap"] - 10 and cr >= 1 and (rig.fuel < 0.6 * st["fuel_cap"] or rig.bits_owned & 8 == 0):
                q = min(st["fuel_cap"] - rig.fuel, cr * 5)
                return {"type": "buy", "item": "refuel", "qty": q}
            # first time purchase: auger
            if not (rig.bits_owned & 8):
                if cr >= 210:
                    return {"type": "buy", "item": "auger"}
            elif rig.bit_active != 3:
                return {"type": "switch_bit", "bit": "auger"}
            if tiers[0] < 1 and cr >= 160:
                return {"type": "buy", "item": "tank"}
            if tiers[1] < 1 and cr >= 120 + 120 and rig.bits_owned & 8 and tiers[0] >= 1:
                return {"type": "buy", "item": "hull"}
            if rig.hull < st["hull_cap"] - 5 and cr >= 2 * (st["hull_cap"] - rig.hull) + 80:
                return {"type": "buy", "item": "repair"}
            # decide whether to dive
            tick = kv.tick
            need_shield = 3
            cost_shield = sum(prof.tier_price[3][t] for t in range(tiers[3] + 1, need_shield + 1))
            reserve = 290 + (600 if tick < 1500 else 0)
            ready = cr >= cost_shield + reserve
            late = tick > 2000 or kv.calls > 240
            if ready or (late and cr >= cost_shield + 60):
                self.phase = "dive_prep"
            else:
                if self.phase != "earn":
                    self.phase = "earn"
                    self.trip += 1
                    self.trip_start_tick = tick
                    self.visited_wp = set()
                    self.avoid = set()
                    self.wp_i = 0
                    self.earn_scans = 0
                # refuel
                if rig.fuel < st["fuel_cap"] - 10 and cr >= 1:
                    q = min(st["fuel_cap"] - rig.fuel, cr * 5)
                    return {"type": "buy", "item": "refuel", "qty": q}
                if rig.hull < st["hull_cap"] - 5 and cr >= 2:
                    return {"type": "buy", "item": "repair", "qty": min(st["hull_cap"] - rig.hull, cr // 2)}
                return None
        if self.phase == "dive_prep":
            # purchases in priority
            if mass > 0:
                return {"type": "sell"}
            if tiers[3] < 3 and cr >= prof.tier_price[3][tiers[3] + 1]:
                return {"type": "buy", "item": "shield"}
            if tiers[3] < 3:
                # cannot afford: go earn more
                self.phase = "earn"
                self.trip += 1
                self.trip_start_tick = kv.tick
                self.visited_wp = set()
                self.wp_i = 0
                self.avoid = set()
                self.earn_scans = 0
                return None
            if not (rig.bits_owned & 8) and cr >= 210:
                return {"type": "buy", "item": "auger"}
            if rig.bit_active != 3 and rig.bits_owned & 8:
                return {"type": "switch_bit", "bit": "auger"}
            if items["fuel_cell"] < 2 and cr >= 110:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            S = 60
            if tiers[2] < 2:
                p1 = prof.tier_price[2][tiers[2] + 1]
                if cr - p1 >= S:
                    return {"type": "buy", "item": "hold"}
            if tiers[0] < 1 and cr - 160 >= S + 110:
                return {"type": "buy", "item": "tank"}
            if rig.hull < st["hull_cap"] and cr >= 2 * (st["hull_cap"] - rig.hull):
                return {"type": "buy", "item": "repair"}
            if rig.fuel < st["fuel_cap"] and cr >= 1:
                return {"type": "buy", "item": "refuel"}
            if items["fuel_cell"] < 1 and cr >= 110:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if items["fuel_cell"] < 2 and cr >= 110 + 120:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if tiers[1] < 1 and cr >= prof.tier_price[1][1] + 160:
                return {"type": "buy", "item": "hull"}
            if items["repair_kit"] < 1 and cr >= 160 + 100:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            if items["fuel_cell"] < 3 and cr >= 110 + 250:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            self.phase = "dive"
            self.dive_started = True
            return None
        return None

    # ------------------------------------------------------------ scanning logic
    def scan_if_needed(self, kv, path, look=5):
        if self.can_scan(kv) and self.need_scan(kv, path, look):
            if (kv.rig.x, kv.rig.y, kv.rig.y) != self.last_scan or True:
                key = (kv.rig.x, kv.rig.y)
                if self.last_scan == key and kv.calls - self.scan_calls < 3:
                    return None
                self.last_scan = key
                self.scan_calls = kv.calls
                return {"type": "scan"}
        return None

    def go(self, kv, cost, goal_fn, mass, maxn=10, scan_look=5, ore_bonus=None):
        src = (kv.rig.x, kv.rig.y)
        path, d = self.dijkstra(kv, cost, src, goal_fn, mass, ore_bonus=ore_bonus)
        if path is None:
            return None, None
        a = self.scan_if_needed(kv, path, scan_look)
        if a:
            self.prev_kind = "scan"
            return a, path
        # limit chunk: stop after a hazard-flagged tile? take moves up to maxn
        seg = []
        T = kv.know.terrain_k
        tot = kv.know.hz_tot
        for (x, y) in path[:maxn]:
            if seg and T[y, x] not in (1, 8, 10, 11) and tot[y, x] == 0:
                break
            seg.append((x, y))
        self.last_first = seg[0]
        return {"type": "moves", "seq": self.path_to_moves(seg, src)}, path

    # ------------------------------------------------------------ safety
    def fuel_to_base(self, kv, mass):
        cost = self.build_costs(kv, mass, fuel_only=True)
        path, d = self.dijkstra(kv, cost, (kv.rig.x, kv.rig.y), lambda x, y: in_base(x, y), mass)
        if path is None:
            return INF
        return d

    # ------------------------------------------------------------ earn
    def earn_logic(self, kv, st, mass, cap):
        rig = kv.rig
        pos = (rig.x, rig.y)
        T = kv.know.terrain_k
        tick = kv.tick
        cost = self.build_costs(kv, mass)
        # return conditions
        if in_base(*pos) and self.phase == "return":
            self.phase = "earn"
        back = self.fuel_to_base(kv, max(mass, min(cap, 80)))
        want_return = False
        import os
        if os.environ.get("DHDBG"):
            print("   back", back, "fuel", rig.fuel, "pos", pos, "mass", mass, "phase", self.phase)
        if self.phase == "return":
            want_return = True
        if back >= INF:
            back = 2 * rig.y + 30
        if rig.fuel < back * 1.2 + 30:
            want_return = True
        if rig.hull < max(45, 0.55 * st["hull_cap"]):
            want_return = True
        if cap - mass < 12:
            want_return = True
        if tick - self.trip_start_tick > 450 and mass > 0:
            want_return = True
        if kv.calls > 340:
            want_return = True
        if want_return:
            self.phase = "return"
            if in_base(*pos):
                self.phase = "earn"
            a, path = self.go(kv, cost, lambda x, y: in_base(x, y), mass, maxn=20, scan_look=3)
            if a:
                return a
            return {"type": "scan"}
        # find ore target
        ore = kv.know.ore_k
        ys, xs = np.nonzero((ore > 0) & (T != 0))
        room = cap - mass
        cands = []
        for x, y in zip(xs.tolist(), ys.tolist()):
            oid = int(ore[y, x])
            if (x, y) in self.avoid:
                continue
            if ORE_MASS[oid - 1] > room:
                continue
            if HEAT[y] > rig.tiers[3]:
                continue
            if y < 3:
                continue
            v = self.ore_value(kv, oid)
            cands.append((x, y, oid, v))
        target = None
        if cands:
            # compute distances from rig via one dijkstra-all
            dist = self.dist_all(kv, cost, pos, mass)
            best = -1e9
            for x, y, oid, v in cands:
                d = dist[y, x]
                if d >= INF:
                    continue
                dens = v / ORE_MASS[oid - 1]
                if v < 25:
                    continue
                s = dens - 0.02 * d
                if s > best:
                    best = s
                    target = (x, y)
        if target is not None:
            tx, ty = target
            a, path = self.go(kv, cost, lambda x, y: (x, y) == (tx, ty), mass, maxn=8)
            if a:
                return a
            self.avoid.add(target)
        return self.explore(kv, cost, mass)

    def dist_all(self, kv, cost, src, mass):
        sx, sy = src
        dist = np.full((H, W), INF)
        dist[sy, sx] = 0
        pq = [(0.0, sx, sy)]
        costl = cost.tolist()
        distl = dist.tolist()
        lift = (mass // 80) + (mass // 400)
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > distl[y][x]:
                continue
            for dx, dy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                c = costl[ny][nx]
                if c >= INF:
                    continue
                if dy == -1:
                    c += lift
                nd = d + c
                if nd < distl[ny][nx]:
                    distl[ny][nx] = nd
                    heapq.heappush(pq, (nd, nx, ny))
        return np.array(distl)

    WAYPOINTS = [(16, 50), (7, 52), (25, 52), (16, 63), (7, 64), (25, 64), (4, 48), (28, 48), (12, 66), (20, 66)]

    def explore(self, kv, cost, mass):
        rig = kv.rig
        pos = (rig.x, rig.y)
        # choose waypoint
        while self.wp_i < len(self.WAYPOINTS):
            wx, wy = self.WAYPOINTS[self.wp_i]
            if (wx, wy) in self.visited_wp:
                self.wp_i += 1
                continue
            if max(abs(rig.x - wx), abs(rig.y - wy)) <= 1:
                # scan here once
                self.visited_wp.add((wx, wy))
                self.wp_i += 1
                if self.can_scan(kv):
                    self.last_scan = pos
                    self.scan_calls = kv.calls
                    return {"type": "scan"}
                continue
            break
        if self.wp_i >= len(self.WAYPOINTS):
            # nothing left: go home and dive/earn
            self.phase = "return"
            a, path = self.go(kv, cost, lambda x, y: in_base(x, y), mass, maxn=20, scan_look=3)
            return a or {"type": "scan"}
        wx, wy = self.WAYPOINTS[self.wp_i]
        # keel handling: if waypoint beyond a keel band and no path, explore gap
        a, path = self.go(kv, cost, lambda x, y: (x, y) == (wx, wy), mass, maxn=10)
        if a:
            return a
        return self.gap_search(kv, cost, mass, wy)

    def gap_search(self, kv, cost, mass, target_row):
        rig = kv.rig
        band = self.keel_blocking_band(kv, target_row)
        if band is None:
            self.wp_i += 1
            return {"type": "scan"} if self.same_count < 3 else self.wiggle(kv, cost, mass)
        a_, b_ = band
        T = kv.know.terrain_k
        top = a_ - 1
        done = self.__dict__.setdefault("stand_done", set())
        stands = []
        for sx, cols in ((24, range(22, 31)), (6, range(0, 11))):
            if (a_, sx) in done:
                continue
            if any(T[a_, c] == 0 for c in cols):
                stands.append(sx)
        if not stands:
            done.clear()
            self.wp_i += 1
            return self.wiggle(kv, cost, mass)
        stands.sort(key=lambda sx: abs(sx - rig.x))
        sx = stands[0]
        if abs(rig.x - sx) <= 1 and abs(rig.y - top) <= 1:
            done.add((a_, sx))
            self.last_scan = (rig.x, rig.y)
            self.scan_calls = kv.calls
            return {"type": "scan"}
        a, path = self.go(kv, cost, lambda x, y: (x, y) == (sx, top), mass, maxn=10)
        if a:
            return a
        return self.wiggle(kv, cost, mass)

    def wiggle(self, kv, cost, mass):
        rig = kv.rig
        # fallback: try to move down-ish toward any reachable tile lower than current
        a, path = self.go(kv, cost, lambda x, y: y > rig.y, mass, maxn=3)
        if a:
            return a
        return {"type": "scan"}

    # ------------------------------------------------------------ dive
    SWEEP_ROWS = (79, 90, 108)

    def sweep_wp(self, kv, room):
        rig = kv.rig
        state = self.__dict__.setdefault("sweep", {})
        for r in self.SWEEP_ROWS:
            if r in state and state[r].get("done"):
                continue
            if rig.y > r + 3:
                continue
            if rig.y < r - 10:
                return None
            st = state.setdefault(r, {"xs": None, "i": 0, "done": False})
            if st["xs"] is None:
                f = min(max(rig.x, 6), 26)
                others = [x for x in (5, 16, 27) if abs(x - f) > 8]
                others.sort(key=lambda x: abs(x - f))
                st["xs"] = [f] + others
            if st["i"] >= len(st["xs"]):
                st["done"] = True
                continue
            return r, st, st["xs"][st["i"]]
        return None

    def dive_logic(self, kv, st, mass, cap):
        rig = kv.rig
        pos = (rig.x, rig.y)
        T = kv.know.terrain_k
        items = dict(zip(C.ITEMS, rig.items))
        if rig.hull < 45 and items["repair_kit"] > 0 and HEAT[rig.y] <= rig.tiers[3]:
            return {"type": "use", "item": "repair_kit"}
        cost = self.build_costs(kv, mass)
        gcost = self.build_costs(kv, mass, fuel_only=True)
        dpath, dfuel = self.dijkstra(kv, gcost, pos, lambda x, y: y == 119, mass)
        if dpath is None:
            dfuel = 150
        if rig.fuel < dfuel * 1.2 + 25 and items["fuel_cell"] > 0 and st["fuel_cap"] - rig.fuel >= 100:
            return {"type": "use", "item": "fuel_cell"}
        if rig.fuel < 40 and items["fuel_cell"] > 0:
            return {"type": "use", "item": "fuel_cell"}
        # resources for detours: spare fuel and time
        spare_fuel = rig.fuel + 150 * items["fuel_cell"] - dfuel * 1.25 - 30
        dcost_all = self.dijkstra(kv, cost, pos, lambda x, y: y == 119, mass)
        base_cost = dcost_all[1] if dcost_all[0] is not None else 300
        spare_time = 3000 - kv.tick - base_cost * 0.9 - 120
        calls_ok = kv.calls < 360
        allow_extra = spare_fuel > 30 and spare_time > 60 and calls_ok
        target = None
        ore = kv.know.ore_k
        room = cap - mass
        ys, xs = np.nonzero((ore > 0) & (T != 0))
        if allow_extra and len(xs) and room >= 12 and rig.y > 60:
            dist = self.dist_all(kv, cost, pos, mass)
            best = 0
            for x, y in zip(xs.tolist(), ys.tolist()):
                oid = int(ore[y, x])
                if (x, y) in self.avoid or ORE_MASS[oid - 1] > room or HEAT[y] > rig.tiers[3]:
                    continue
                if y < rig.y - 3:
                    continue
                d = dist[y, x]
                if d >= INF:
                    continue
                v = self.ore_value(kv, oid)
                if oid not in (1, 6) and v < 150:
                    continue
                detour = d + 5 * (119 - y) - base_cost
                gain = v / 5.0 - detour
                if d > spare_fuel * 3 or d > spare_time:
                    continue
                if gain > best:
                    best = gain
                    target = (x, y)
        if target is not None:
            tx, ty = target
            a, path = self.go(kv, cost, lambda x, y: (x, y) == (tx, ty), mass, maxn=8)
            if a:
                return a
            self.avoid.add(target)
        if allow_extra and room >= 40:
            w = self.sweep_wp(kv, room)
            if w is not None:
                r, stt, wx = w
                if max(abs(rig.x - wx), abs(rig.y - r)) <= 2 and rig.y >= r - 3:
                    stt["i"] += 1
                    self.last_scan = pos
                    self.scan_calls = kv.calls
                    return {"type": "scan"}
                a, path = self.go(kv, cost, lambda x, y: (x, y) == (wx, r) or (abs(x - wx) <= 1 and abs(y - r) <= 1 and T[y, x] == 1), mass, maxn=10)
                if a:
                    return a
                stt["i"] += 1
                if T[r, wx] == 0 or True:
                    pass
                return self.dive_gap(kv, cost, mass)
        a, path = self.go(kv, cost, lambda x, y: y == 119, mass, maxn=10)
        if a:
            return a
        return self.dive_gap(kv, cost, mass)

    def dive_gap(self, kv, cost, mass):
        rig = kv.rig
        band = self.keel_blocking_band(kv, 119)
        if band is None:
            return {"type": "scan"}
        return self.gap_search(kv, cost, mass, 119)


def make_policy():
    return Policy()
