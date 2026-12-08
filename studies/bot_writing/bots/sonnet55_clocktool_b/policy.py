import heapq
import math
import os
import sys

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

H, W = 120, 32
DEBUG = bool(os.environ.get("DHDBG"))
INF = 1e9
KEEL_TOPS = (30, 57, 98)
KEEL_ROWS = {30: (30, 31), 57: (57,), 98: (98, 99)}
BAND_ROWS = ((1, 17), (18, 45), (46, 69), (70, 81), (82, 118))
BAND_MIX = C.BAND_MIX
ORE_MASS = (0,) + tuple(C.ORE_MASS)
SCAN_COLS = (16, 7, 25)
HOLD = (100, 140, 420, 550, 680)
KEEL_SET = {30, 31, 57, 98, 99}


def log(*a):
    if DEBUG:
        print(*a, file=sys.stderr)


def heat_level(y):
    for lo, hi, lv in ((70, 73, 1), (74, 77, 2), (78, 81, 3)):
        if lo <= y <= hi:
            return lv
    return 0


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "mine"
        self.last_action = None
        self.last_err = None
        self.fails = 0
        self.wp_idx = 0
        self.scout_idx = {}
        self.trips = 0
        self.last_scan_pos = None
        self.scouted = set()
        self.cur_unwanted = None
        self.scan_streak = 0

    # ------------------------------------------------------------ maps
    def build(self, kv):
        r = kv.rig
        k = kv.know
        T = k.terrain_k.astype(np.int64)
        ore = np.where(T != 0, k.ore_k, 0).astype(np.int64)
        bit = r.bit_active
        shield = r.tiers[3]
        burn_mid = [(lo + hi) / 2.0 for lo, hi in zip(k.burn_lo, k.burn_hi)]
        tk = np.full((H, W), INF)
        fu = np.full((H, W), INF)
        for code in (1, 10, 11):
            tk[T == code] = 1
            fu[T == code] = 1
        for code in range(2, 9):
            slot = C.burn_slot(code)
            t = C.BIT_TICKS[bit][slot]
            f = math.ceil(burn_mid[slot] * C.BIT_FUEL_PCT[bit][slot] / 100.0)
            tk[T == code] = t
            fu[T == code] = f
        for y in range(H):
            row = T[y] == 0
            if not row.any():
                continue
            if y == 0 or y == 119:
                tk[y][row] = 1
                fu[y][row] = 1
                continue
            if y in KEEL_SET:
                tk[y][row] = 300
                fu[y][row] = 300
                continue
            for bi, (a, b) in enumerate(BAND_ROWS):
                if a <= y <= b:
                    mix = BAND_MIX[bi]
                    tt = ff = 0.0
                    tot = sum(w for _, w in mix)
                    for code, w in mix:
                        slot = C.burn_slot(code)
                        tt += w * C.BIT_TICKS[bit][slot]
                        ff += w * math.ceil(burn_mid[slot] * C.BIT_FUEL_PCT[bit][slot] / 100.0)
                    tk[y][row] = tt / tot
                    fu[y][row] = ff / tot
        heat_extra = np.zeros((H, W))
        for y in range(70, 82):
            lv = heat_level(y)
            d = lv - shield
            if d >= 2:
                tk[y, :] = INF
                fu[y, :] = INF
            elif d == 1:
                rate = k.heat_rate_seen if k.heat_rate_seen > 0 else 7
                heat_extra[y, :] = 2.0 * rate * C.ARMOUR_PCT[r.tiers[1]] / 100.0 * np.where(tk[y] < INF, tk[y], 0)
                ore_rows = ore[y] > 0
                tk[y][ore_rows] = INF
                fu[y][ore_rows] = INF
        # hazard probabilities
        ys = np.arange(H)
        gas = (C.GAS_PPM_BASE + C.GAS_PPM_DEPTH * ys // (H - 1)) * 120 // 100
        cav = (C.CAVE_PPM_BASE + C.CAVE_PPM_DEPTH * ys // (H - 1)) * 120 // 100
        prior = np.clip((gas + cav) / 1e6, 1e-4, 0.9)[:, None] * np.ones((1, W))
        orem = (ore > 0)
        orem[:18] = False
        orem[70:] = False
        near = np.zeros((H, W), dtype=bool)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                sh = np.zeros((H, W), dtype=bool)
                ys0, ys1 = max(0, dy), min(H, H + dy)
                xs0, xs1 = max(0, dx), min(W, W + dx)
                sh[ys0:ys1, xs0:xs1] = orem[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                near |= sh
        ringp = np.where(ys[:, None] >= 46, 0.3, 0.15) * np.ones((1, W))
        prior = np.where(near, np.maximum(prior, ringp), prior)
        tier = r.tiers[4]
        fn = C.FN_PERMILLE[tier] / 1000.0
        fp = C.FP_PERMILLE[tier] / 1000.0
        n = k.hz_tot.astype(np.float64)
        pos = k.hz_pos.astype(np.float64)
        lo = np.log(prior / (1 - prior))
        lo = lo + pos * math.log((1 - fn) / fp) + (n - pos) * math.log(fn / (1 - fp))
        p = 1 / (1 + np.exp(-np.clip(lo, -30, 30)))
        p[(T == 1) | (T == 8) | (T >= 9)] = 0
        p[ore > 0] = 0
        p[:4] = 0
        p[T == 0] = np.minimum(prior[T == 0], 0.1)
        hzw = 60.0 if r.hull >= 70 else (150.0 if r.hull >= 50 else 400.0)
        return dict(T=T, ore=ore, tk=tk, fu=fu, hz=p * hzw, heat=heat_extra, p=p)

    def values(self, kv):
        k = kv.know
        v = [0.0] * 7
        for i in range(6):
            v[i + 1] = (k.price_lo[i] + k.price_hi[i]) / 2.0
        return v

    def dijkstra(self, kv, M, srcs, unwanted=None):
        r = kv.rig
        mass = C.cargo_mass(r.cargo)
        lf = mass // 80
        lt = mass // 400
        base = M["tk"] + M["fu"] + M["hz"] + M["heat"]
        if unwanted is None:
            unwanted = self.cur_unwanted
        if unwanted is not None:
            base = base + unwanted
        cost = base.ravel().tolist()
        tkl = M["tk"].ravel().tolist()
        ful = M["fu"].ravel().tolist()
        N = H * W
        dist = [INF] * N
        prev = [-1] * N
        tacc = [0.0] * N
        facc = [0.0] * N
        pq = []
        for (x, y) in srcs:
            i = y * W + x
            dist[i] = 0
            pq.append((0, i))
        heapq.heapify(pq)
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist[i]:
                continue
            y, x = divmod(i, W)
            for dy, dx in ((1, 0), (0, -1), (0, 1), (-1, 0)):
                ny, nx = y + dy, x + dx
                if ny < 0 or ny >= H or nx < 0 or nx >= W:
                    continue
                j = ny * W + nx
                c = cost[j]
                if c >= 1e8:
                    continue
                t = tkl[j]
                f = ful[j]
                if dy == -1:
                    c += lf + lt
                    t += lt
                    f += lf
                nd = d + c
                if nd < dist[j]:
                    dist[j] = nd
                    prev[j] = i
                    tacc[j] = tacc[i] + t
                    facc[j] = facc[i] + f
                    heapq.heappush(pq, (nd, j))
        return dist, prev, tacc, facc

    def path_to(self, prev, src, dst):
        seq = []
        cells = []
        j = dst[1] * W + dst[0]
        si = src[1] * W + src[0]
        while j != si:
            i = prev[j]
            if i < 0:
                return None, None
            y, x = divmod(j, W)
            yi, xi = divmod(i, W)
            seq.append({(1, 0): "D", (-1, 0): "U", (0, 1): "R", (0, -1): "L"}[(y - yi, x - xi)])
            cells.append((x, y))
            j = i
        seq.reverse()
        cells.reverse()
        return seq, cells

    # ------------------------------------------------------------ actions
    def move_along(self, kv, prev, src, dst, maxlen=64, fbudget=None, M=None):
        seq, cells = self.path_to(prev, src, dst)
        if not seq:
            return None
        k = kv.know
        T = k.terrain_k
        out = []
        digs = 0
        fuel_left = kv.rig.fuel
        for d, (x, y) in zip(seq, cells):
            t = T[y, x]
            solid = t == 0 or 2 <= t <= 8
            if solid and k.hz_tot[y, x] == 0 and y != 0 and y != 119 and t != 8 and not (self.phase == 'dive' and y < 56 and t != 0):
                if not out:
                    return {"type": "scan"}
                break
            if solid:
                digs += 1
            if fbudget is not None:
                fc = float(M["fu"][y, x]) + 2
                if fc > fbudget and out:
                    break
                fbudget -= fc
            out.append(d)
            if len(out) >= maxlen or digs >= 10:
                break
        if not out:
            return None
        return {"type": "moves", "seq": "".join(out)}

    def want_ore(self, phase, v):
        w = {}
        for i in range(1, 7):
            dens = v[i] / ORE_MASS[i]
            w[i] = dens >= (6.0 if phase == "dive" else 3.0)
        return w

    def choose_target(self, kv, M, dist, facc, phase, spare):
        r = kv.rig
        v = self.values(kv)
        want = self.want_ore(phase, v)
        room = HOLD[r.tiers[2]] - C.cargo_mass(r.cargo)
        ore = M["ore"]
        ys, xs = np.nonzero(ore)
        best = None
        bs = -1e9
        for y, x in zip(ys.tolist(), xs.tolist()):
            o = int(ore[y, x])
            if not want[o] or ORE_MASS[o] > room:
                continue
            if phase == "dive" and y < 78:
                continue
            i = y * W + x
            d = dist[i]
            if d >= 1e8 or facc[i] > spare:
                continue
            score = v[o] * 0.85 - 0.6 * d - 0.0 * ORE_MASS[o]
            if score > bs and score > 15:
                bs = score
                best = (x, y)
        return best

    # ------------------------------------------------------------ base
    def base(self, kv):
        r = kv.rig
        prof = C.profile("default")
        credits = r.credits
        tiers = r.tiers
        if C.cargo_mass(r.cargo) > 0:
            return {"type": "sell"}
        tank = prof.tier_value[0][tiers[0]]
        hullcap = prof.tier_value[1][tiers[1]]
        if r.fuel < tank - 4 and credits >= 1:
            return {"type": "buy", "item": "refuel"}
        if r.hull < hullcap and credits >= 2:
            return {"type": "buy", "item": "repair"}
        sh = tiers[3]

        def price(line, t):
            return prof.tier_price[C.LINES.index(line)][t]

        need = sum(price("shield", t) for t in range(sh + 1, 4))
        auger_owned = bool(r.bits_owned & 8)
        if not auger_owned:
            need += 210
        ncells = r.items[0]
        need_cells = max(0, 2 - ncells) * 110
        need += need_cells
        late = kv.tick > 1700
        if credits >= need + 20 or (late and credits >= need - need_cells):
            if sh < 3:
                return {"type": "buy", "item": "shield"}
            if not auger_owned:
                return {"type": "buy", "item": "auger"}
            if r.bit_active != 3:
                return {"type": "switch_bit", "bit": "auger"}
            if ncells < 2 and credits >= 120:
                return {"type": "buy", "item": "fuel_cell", "qty": min(2 - ncells, credits // 110)}
            if ncells < 3 and credits >= 115:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            h = tiers[2]
            if h < 3 and credits >= price("hold", h + 1) + 5:
                return {"type": "buy", "item": "hold"}
            self.phase = "dive"
            return None
        if not auger_owned and credits >= 210 + 20:
            return {"type": "buy", "item": "auger"}
        if r.bit_active == 3 or not auger_owned:
            pass
        elif auger_owned:
            return {"type": "switch_bit", "bit": "auger"}
        h = tiers[2]
        if h < 2 and credits >= price("hold", h + 1) + 25:
            return {"type": "buy", "item": "hold"}
        self.phase = "mine"
        self.trips += 1
        return None

    # ------------------------------------------------------------ main
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            if DEBUG:
                import traceback
                traceback.print_exc()
            return {"type": "scan"}

    def _act(self, obs):
        kv = decode_obs(obs)
        rec = obs.get("last_receipt")
        self.last_err = rec.get("error") if isinstance(rec, dict) else None
        r = kv.rig
        at_base = r.y == 0 and 12 <= r.x <= 19
        if at_base:
            a = self.base(kv)
            if a is not None:
                if self.last_err and a == self.last_action:
                    self.fails += 1
                    if self.fails > 2:
                        a = None
                        self.fails = 0
                if a is not None:
                    self.last_action = a
                    return a
        elif self.phase == "base":
            self.phase = "mine"
        if at_base and self.phase == "return":
            self.phase = "mine"

        prof = C.profile("default")
        tankcap = prof.tier_value[0][r.tiers[0]]
        if r.y > 0 and r.items[0] > 0 and ((r.fuel <= tankcap - 145 and r.fuel < 140) or r.fuel < 45 or
                                           (self.last_err == "insufficient_fuel" and r.fuel < tankcap - 20)):
            a = {"type": "use", "item": "fuel_cell"}
            self.last_action = a
            return a

        M = self.build(kv)
        src = (r.x, r.y)
        if self.phase == "dive":
            a = self.dive(kv, M, src)
        else:
            a = self.mine(kv, M, src)
        if a is None:
            a = {"type": "scan"} if r.fuel > 6 else {"type": "moves", "seq": "U"}
        if a.get("type") == "scan" and self.last_action == a:
            self.scan_streak += 1
        else:
            self.scan_streak = 0
        if self.scan_streak >= 2:
            a = self.fallback(kv)
            self.fails = self.scan_streak
        elif self.last_err and a == self.last_action:
            self.fails += 1
            if self.fails >= 3:
                a = self.fallback(kv)
        else:
            self.fails = 0
        self.last_action = a
        return a

    def fallback(self, kv):
        r = kv.rig
        n = self.fails
        log("FALLBACK", n, self.last_err)
        if r.cargo[1] and n % 3 == 0:
            return {"type": "jettison", "items": {"c": r.cargo[1]}}
        seq = "DLRU"[n % 4]
        return {"type": "moves", "seq": seq}

    # ------------------------------------------------------------ keel scouting
    def keel_waypoint(self, kv, y_limit=None):
        r = kv.rig
        T = kv.know.terrain_k
        for top in KEEL_TOPS:
            if r.y >= top:
                continue
            rows = KEEL_ROWS[top]
            known_gap = any(np.any((T[y] != 0) & (T[y] != 9)) for y in rows)
            if known_gap:
                continue
            return top, top - 2, self.scout_idx.get(top, 0)
        return None

    def explore_keel(self, kv, M, src, top, y, idx):
        r = kv.rig
        tx = SCAN_COLS[idx % 3]
        if r.y == y and abs(r.x - tx) <= 1:
            key = (r.x, r.y)
            if key not in self.scouted:
                self.scouted.add(key)
                return {"type": "scan"}
            self.scout_idx[top] = idx + 1
            tx = SCAN_COLS[(idx + 1) % 3]
        dist, prev, tacc, facc = self.dijkstra(kv, M, [src])
        if dist[y * W + tx] >= 1e8:
            return None
        if (r.x, r.y) == (tx, y):
            return {"type": "scan"}
        return self.move_along(kv, prev, src, (tx, y))

    # ------------------------------------------------------------ mine
    def mine(self, kv, M, src):
        r = kv.rig
        v = self.values(kv)
        room = HOLD[r.tiers[2]] - C.cargo_mass(r.cargo)
        unwanted = np.zeros((H, W))
        want = self.want_ore("mine", v)
        ore = M["ore"]
        for o in range(1, 7):
            m = ore == o
            if not m.any():
                continue
            if not want[o]:
                unwanted[m] += 25.0
            if ORE_MASS[o] > room:
                unwanted[m] += 1e9
        self.cur_unwanted = unwanted
        dist, prev, tacc, facc = self.dijkstra(kv, M, [src], unwanted=unwanted)
        # distances home: reverse is not symmetric (lift) but use forward search from src to base
        home = min(range(12, 20), key=lambda x: dist[x])
        fuel_home = facc[home] if dist[home] < 1e8 else 60
        ticks_home = tacc[home] if dist[home] < 1e8 else 100
        hull_bad = r.hull < 55
        fuel_bad = r.fuel < fuel_home * 1.3 + 25
        time_bad = kv.tick + ticks_home * 1.5 > 1500 + 150 * self.trips or kv.calls > 340
        if self.phase == "return" or hull_bad or fuel_bad or time_bad:
            if self.phase != "return":
                log("RETURN", hull_bad, fuel_bad, time_bad, kv.tick, r.fuel, fuel_home)
            self.phase = "return"
            return self.go_home(kv, prev, dist, src, home)
        spare = r.fuel - fuel_home * 1.3 - 30
        tgt = self.choose_target(kv, M, dist, facc, "mine", spare)
        if tgt is None:
            wp = self.mine_waypoints(src)
            if wp is None:
                self.phase = "return"
                return self.go_home(kv, prev, dist, src, home)
            kw = self.keel_waypoint(kv)
            if kw is not None and wp[1] > kw[0]:
                ex = self.explore_keel(kv, M, src, *kw)
                if ex is not None:
                    return ex
            tgt = wp
            if dist[tgt[1] * W + tgt[0]] >= 1e8:
                self.wp_idx += 1
                return {"type": "scan"}
        else:
            kw = self.keel_waypoint(kv)
            if kw is not None and tgt[1] > kw[0]:
                ex = self.explore_keel(kv, M, src, *kw)
                if ex is not None:
                    return ex
        if (r.x, r.y) == tgt:
            self.wp_idx += 1
            return {"type": "scan"}
        return self.move_along(kv, prev, src, tgt, fbudget=max(spare, 8), M=M)

    def mine_waypoints(self, src):
        wps = [(16, 40), (8, 50), (8, 62), (24, 62), (24, 50), (16, 66)]
        while self.wp_idx < len(wps):
            wx, wy = wps[self.wp_idx]
            if abs(src[0] - wx) <= 1 and abs(src[1] - wy) <= 2:
                self.wp_idx += 1
                continue
            return (wx, wy)
        return None

    def go_home(self, kv, prev, dist, src, home):
        if dist[home] >= 1e8:
            return {"type": "scan"}
        return self.move_along(kv, prev, src, (home, 0))

    # ------------------------------------------------------------ dive
    def dive(self, kv, M, src):
        r = kv.rig
        v = self.values(kv)
        room = HOLD[r.tiers[2]] - C.cargo_mass(r.cargo)
        want = self.want_ore("dive", v)
        ore = M["ore"]
        unwanted = np.zeros((H, W))
        for o in range(1, 7):
            m = ore == o
            if not m.any():
                continue
            if not want[o]:
                unwanted[m] += 40.0
            if ORE_MASS[o] > room:
                unwanted[m] += 1e9
        self.cur_unwanted = unwanted
        dist, prev, tacc, facc = self.dijkstra(kv, M, [src], unwanted=unwanted)
        dx = min(range(W), key=lambda x: dist[119 * W + x])
        if dist[119 * W + dx] >= 1e8:
            return {"type": "scan"}
        fdep = facc[119 * W + dx]
        fuel_total = r.fuel + 150 * r.items[0]
        spare = (fuel_total - fdep * 1.5 - 60) / 2.5
        tgt = None
        if r.y < 117:
            tgt = self.choose_target(kv, M, dist, facc, "dive", spare)
        goal = tgt if tgt is not None else (dx, 119)
        kw = self.keel_waypoint(kv)
        if kw is not None and goal[1] > kw[0]:
            ex = self.explore_keel(kv, M, src, *kw)
            if ex is not None:
                return ex
        return self.move_along(kv, prev, src, goal)


def make_policy():
    return Policy()
