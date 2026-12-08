import os
import sys
from heapq import heappush, heappop

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
KEELS = ((30, 31), (57,), (98, 99))
KEEL_ROWS = {r for k in KEELS for r in k}
ORE_MASS = C.ORE_MASS
DEBUG = bool(os.environ.get("DH_DEBUG"))
DIRS = (("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U", 0, -1))
DXY = {"D": (0, 1), "L": (-1, 0), "R": (1, 0), "U": (0, -1)}
INF = 10 ** 9
MINE_ZONES = ((46, 56, 51), (58, 69, 63), (32, 45, 39), (18, 29, 24))
CORE_ZONES = ((84, 95, 89), (102, 115, 108))


def band_of(y):
    for i, (_, a, b) in enumerate(C.profile("default").bands):
        if a <= y <= b:
            return i
    return -1


def heat_level(y):
    if 70 <= y <= 73:
        return 1
    if 74 <= y <= 77:
        return 2
    if 78 <= y <= 81:
        return 3
    return 0


def dijkstra(cost, starts, lift, rev=False):
    dist = [INF] * (W * H)
    prev = [-1] * (W * H)
    pq = []
    for s in starts:
        dist[s] = 0
        pq.append((0, s))
    while pq:
        d, c = heappop(pq)
        if d > dist[c]:
            continue
        x = c % W
        cc = cost[c]
        for n in (c + W, c - 1, c + 1, c - W):
            if n < 0 or n >= W * H:
                continue
            if n == c - 1 and x == 0:
                continue
            if n == c + 1 and x == W - 1:
                continue
            if rev:
                # moving from n to c (toward start): enter c
                if cost[n] is None or cc is None:
                    continue
                nd = d + cc + (lift if n == c + W else 0)
            else:
                cn = cost[n]
                if cn is None:
                    continue
                nd = d + cn + (lift if n == c - W else 0)
            if nd < dist[n]:
                dist[n] = nd
                prev[n] = c
                heappush(pq, (nd, n))
    return dist, prev


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "mine"
        self.banned = set()
        self.last_first = None
        self.last_scan = None
        self.want_charge = True
        self.skip_zones = set()
        self.nfail = 0
        self.cleared_skip = False
        self.final_fail = 0
        self.desperate = False
        self.wish_done = False
        self.deep = 0
        self.returning = False
        self.final_returns = 0

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            if DEBUG:
                import traceback
                traceback.print_exc()
            a = None
        if DEBUG:
            print("   goal", self.phase, getattr(self, "goal", None), "free", getattr(self, "free", None), file=sys.stderr)
            self.goal = None
        if a is None:
            self.nfail += 1
            a = {"type": "scan"} if self.nfail % 2 else {"type": "moves", "seq": "D"}
        return a

    # ------------------------------------------------------------------
    def price(self, o):
        k = self.kv.know
        return (k.price_lo[o] + k.price_hi[o]) / 2.0

    def value(self, o, extra=0):
        # o: ore index 0..5
        p = self.price(o)
        if self.phase == "final":
            n = self.rig.cargo[o] + extra
        else:
            n = self.kv.sold_surface[o] + self.rig.cargo[o] + extra
        return p * max(40, 100 - 2 * n) / 100.0

    def density(self, o):
        return self.value(o) / ORE_MASS[o]

    def jett_plan(self, o, force=False):
        """Jettison plan to make room for ore o, or None."""
        need = ORE_MASS[o] - self.free
        if need <= 0:
            return {}
        if self.phase != "final":
            return None
        d0 = self.price(o) / ORE_MASS[o]
        cands = sorted((self.price(i) / ORE_MASS[i], i) for i in range(6)
                       if self.rig.cargo[i] > 0 and (i != o or force))
        plan = {}
        for d, i in cands:
            if d >= d0 * 0.7 and not force:
                break
            n = min(self.rig.cargo[i], -(-need // ORE_MASS[i]))
            plan[C.ORE_GLYPHS[i]] = n
            need -= n * ORE_MASS[i]
            if need <= 0:
                return plan
        return None

    # ------------------------------------------------------------------
    def build(self):
        kv, rig = self.kv, self.rig
        know = kv.know
        T = know.terrain_k
        O = np.where(T != 0, know.ore_k, 0)
        hp, ht = know.hz_pos, know.hz_tot
        bit = rig.bit_active
        shield = rig.tiers[3]
        fhi = {}
        for code in range(2, 9):
            s = C.burn_slot(code)
            fhi[code] = C.dig_fuel(know.burn_hi[s], code, bit)
        prof = C.profile("default")
        rowhi = [1] * H
        for (_, a, b), terr in zip(prof.bands, prof.band_terrains):
            m = max(fhi[t] for t in terr)
            for y in range(a, b + 1):
                rowhi[y] = m
        self.rowhi = rowhi
        self.fhi = fhi
        real = np.zeros((H, W), dtype=np.int64)
        blocked = np.zeros((H, W), dtype=bool)
        rowexp = [1] * H
        for (_, a, b), mix in zip(prof.bands, C.BAND_MIX):
            e = 0.0
            for code, wgt in mix:
                s_ = C.burn_slot(code)
                e += wgt / 1000.0 * C.dig_fuel((know.burn_lo[s_] + know.burn_hi[s_] + 1) // 2, code, bit)
            for y in range(a, b + 1):
                rowexp[y] = int(e + 0.999)
        rowarr = np.array(rowexp)[:, None]
        real[:] = rowarr
        for code in range(2, 9):
            real[T == code] = fhi[code]
        openm = (T == 1) | (T == 10) | (T == 11)
        real[openm] = 1
        real[0, :] = np.where(T[0] == 0, 1, real[0])
        real[H - 1, :] = 1
        blocked |= (T == 9)
        for r in KEEL_ROWS:
            blocked[r] |= (T[r] == 0)
        for y in range(70, 82):
            lvl = heat_level(y)
            if lvl - shield >= 1:
                blocked[y, :] = True
        # ore that cannot be held
        soft = np.zeros((H, W), dtype=bool)
        self.ore_ok = {}
        for o in range(6):
            ok = self.jett_plan(o) is not None
            self.ore_ok[o] = ok
            if not ok:
                if self.phase == "final" and self.mass > 0:
                    soft |= (O == o + 1)
                else:
                    blocked |= (O == o + 1)
        for (x, y) in self.banned:
            blocked[y, x] = True
        solid = ~openm
        pen = real.copy()
        pen[soft] += 30
        flagged = hp > 0
        pen[flagged] += (150 if rig.hull > 70 else (600 if rig.hull > 45 else 3000))
        self.real_safe = [None if b else r for r, b in zip((real + np.where(flagged, 25 if rig.hull >= 70 else (150 if rig.hull > 45 else 1500), 0)).ravel().tolist(), blocked.ravel().tolist())]
        oremask = O > 0
        near = np.zeros((H, W), dtype=bool)
        ys, xs = np.nonzero(oremask)
        for x, y in zip(xs.tolist(), ys.tolist()):
            if 18 <= y <= 69:
                near[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = True
        unsc = solid & (ht == 0) & ~oremask
        unsc[:4, :] = False
        pen[unsc] += 4
        pen[unsc & near] += 25
        pen[solid & near & ~oremask & ~flagged & (ht > 0)] += 3
        self.T = T.tolist()
        self.O = O.tolist()
        self.ht = ht.tolist()
        self.hp = hp.tolist()
        self.realn = real
        self.blockedn = blocked
        realf = real.ravel().tolist()
        penf = pen.ravel().tolist()
        bl = blocked.ravel().tolist()
        self.real = [None if b else r for r, b in zip(realf, bl)]
        self.pen = [None if b else p for p, b in zip(penf, bl)]
        hic = np.where(T == 0, np.array(rowhi)[:, None], real)
        hic[0, :] = 1
        hic[H - 1, :] = 1
        hicf = hic.ravel().tolist()
        self.hic = [None if b else r for r, b in zip(hicf, bl)]
        homec = (real + 150 * flagged).ravel().tolist()
        self.homec = [None if b else p for p, b in zip(homec, bl)]
        self.Tn = T

    def path_to(self, t):
        seq = []
        c = t
        while self.prev[c] != -1:
            p = self.prev[c]
            d = c - p
            seq.append("D" if d == W else "U" if d == -W else "R" if d == 1 else "L")
            c = p
        seq.reverse()
        return "".join(seq)

    def real_cost(self, t):
        """Real hi fuel along the planned path to t."""
        tot = 0
        c = t
        lift = self.mass // 80
        while self.prev[c] != -1:
            p = self.prev[c]
            tot += self.real[c] + (lift if c == p - W else 0)
            c = p
        return tot

    def home_via(self, t):
        """Fuel to get home from t after walking the planned path (return through the dug tunnel)."""
        steps = 0
        downs = 0
        c = t
        while self.prev[c] != -1:
            p = self.prev[c]
            steps += 1
            if c == p + W:
                downs += 1
            c = p
        lift = (self.mass + 40) // 80
        return min(self.home[t], steps + downs * lift + self.home[c])

    def path_mass(self, t):
        m = self.mass
        c = t
        while self.prev[c] != -1:
            o = self.O[c // W][c % W]
            if o:
                m += ORE_MASS[o - 1]
            c = self.prev[c]
        return m

    def need_depot(self, y):
        return sum(self.rowhi[r] if r not in KEEL_ROWS else 1 for r in range(y + 1, H))

    def passage(self, k):
        rows = KEELS[k]
        for x in range(W):
            if all(self.T[r][x] == 1 for r in rows):
                return True
        return False

    # ------------------------------------------------------------------
    def go(self, t):
        path = self.path_to(t)
        if not path:
            return None
        rig = self.rig
        x, y = rig.x, rig.y
        seq = ""
        m = self.mass
        for i, d in enumerate(path[:64]):
            dx, dy = DXY[d]
            nx, ny = x + dx, y + dy
            tt = self.T[ny][nx]
            o = self.O[ny][nx] if tt != 0 else 0
            solid = tt not in (1, 10, 11)
            if solid and ny >= 4 and self.ht[ny][nx] == 0 and not o and tt != 9 and ny < H - 1 and not self.no_scan:
                if i == 0:
                    if self.last_scan != (rig.x, rig.y, self.kv.tick):
                        return self.scan()
                    seq += d
                break
            if o:
                m += ORE_MASS[o - 1]
                if m > self.cap:
                    if i == 0:
                        plan = self.jett_plan(o - 1)
                        if not plan and self.phase == "final":
                            plan = self.jett_plan(o - 1, force=True)
                        if plan:
                            return {"type": "jettison", "items": plan}
                        self.banned.add((nx, ny))
                        return self.scan()
                    break
            seq += d
            x, y = nx, ny
        if not seq:
            return None
        dx, dy = DXY[seq[0]]
        self.last_first = (rig.x + dx, rig.y + dy)
        return {"type": "moves", "seq": seq}

    def scan(self):
        self.last_scan = (self.rig.x, self.rig.y, self.kv.tick + 3)
        return {"type": "scan"}

    def idx(self, x, y):
        return y * W + x

    def safe_home(self):
        rig = self.rig
        here = self.idx(rig.x, rig.y)
        if self.home[here] < INF and rig.fuel < self.home[here] + 2 and not self.at_base:
            if rig.items[0] > 0:
                return {"type": "use", "item": "fuel_cell"}
            if self.mass > 0:
                cands = sorted((self.density(o), o) for o in range(6) if rig.cargo[o] > 0)
                o = cands[0][1]
                n = min(rig.cargo[o], max(1, -(-80 // ORE_MASS[o])))
                return {"type": "jettison", "items": {C.ORE_GLYPHS[o]: n}}
        return self.go_home()

    def go_home(self):
        best = min(range(12, 20), key=lambda x: self.dist[x])
        if self.dist[best] >= INF:
            return None
        return self.go(best)

    def blast_route(self, k, check_home=False):
        """Go to the row above keel band k and blast."""
        rig = self.rig
        top = KEELS[k][0]
        row = top - 1
        if check_home and rig.y != row:
            bx = min(range(W), key=lambda x: (self.dist[self.idx(x, row)], abs(x - 16)))
            bi = self.idx(bx, row)
            if self.dist[bi] >= INF or rig.fuel - self.real_cost(bi) - self.home_via(bi) < 40:
                return None
        if rig.y == row:
            if rig.items[2] > 0:
                self.want_charge = False
                return {"type": "use", "item": "charge", "dir": "D"}
            return None
        best = min(range(W), key=lambda x: (self.dist[self.idx(x, row)], abs(x - 16)))
        if self.dist[self.idx(best, row)] >= INF:
            return None
        return self.go(self.idx(best, row))

    def first_blocked_keel(self):
        for k in range(3):
            if KEELS[k][0] > self.rig.y and not self.passage(k):
                return k
        return None

    # ------------------------------------------------------------------
    def explore(self, zones, fuel_avail, need_fn):
        """Return ('act', action) / ('keel', k) / ('fuel', None) / None."""
        rig = self.rig
        R = C.SCAN_R[rig.tiers[4]]
        unk = (self.Tn == 0)
        result = None
        for zi, (r0, r1, mid) in enumerate(zones):
            if (r0, r1) in self.skip_zones:
                continue
            cands = []
            for cx in range(1, W - 1):
                cnt = 0
                for y in range(max(r0, mid - R), min(r1, mid + R) + 1):
                    dy = y - mid
                    hw = int((R * R - dy * dy) ** 0.5)
                    cnt += int(unk[y, max(0, cx - hw):cx + hw + 1].sum())
                if cnt >= 14:
                    cands.append((cx, cnt))
            if not cands:
                continue
            best = None
            any_reach = False
            for cx, cnt in cands:
                i = self.idx(cx, mid)
                d = self.dist[i]
                if d >= INF:
                    continue
                any_reach = True
                rc = self.real_cost(i)
                ext = 0
                if self.phase == "mine":
                    ext = max(0, self.path_mass(i) // 80 - (self.mass + 40) // 80) * mid
                if fuel_avail - rc - need_fn(i) - ext < 20:
                    continue
                sc = cnt / (d + 10.0)
                if best is None or sc > best[0]:
                    best = (sc, i, cx)
            if best is not None:
                _, i, cx = best
                if (rig.x, rig.y) == (cx, mid):
                    return ("act", self.scan())
                a = self.go(i)
                if a:
                    return ("act", a)
                continue
            if not any_reach:
                # which keel blocks?
                k = self.first_blocked_keel()
                if k is not None and KEELS[k][0] < mid:
                    return ("keel", k)
                continue
            if result is None:
                result = ("fuel", (r0, r1))
        return result

    # ------------------------------------------------------------------
    def mine_plan(self):
        rig = self.rig
        at_base = self.at_base
        if not at_base:
            if rig.hull < 50:
                if rig.items[1] > 0 and rig.hull <= self.hullcap - 60:
                    return {"type": "use", "item": "repair_kit"}
                return self.safe_home()
        # known ore targets
        best = None
        fuel = rig.fuel
        ys, xs = np.nonzero(np.array(self.O) > 0)
        for x, y in zip(xs.tolist(), ys.tolist()):
            o = self.O[y][x] - 1
            if ORE_MASS[o] > self.free:
                continue
            i = self.idx(x, y)
            d = self.dist[i]
            if d >= INF:
                continue
            v = self.value(o)
            if v / ORE_MASS[o] < (0.4 if self.desperate else 2.0):
                continue
            rc = self.real_cost(i)
            lift_extra = max(0, self.path_mass(i) // 80 - (self.mass + 40) // 80) * y + 8
            if fuel - rc - self.home_via(i) - lift_extra < 20:
                continue
            sc = v / (d + 6.0)
            if best is None or sc > best[0]:
                best = (sc, i)
        if best is not None:
            a = self.go(best[1])
            if DEBUG:
                i = best[1]
                print("ORE", (i % W, i // W), "fuel", fuel, "rc", self.real_cost(i), "homevia", self.home_via(i), "home_t", self.home[i],
                      "home_here", self.home[self.idx(rig.x, rig.y)], "mass", self.mass, "pm", self.path_mass(i), a, file=sys.stderr)
            self.goal = ("ore", best[1] % W, best[1] // W, round(best[0], 2))
            if a:
                return a
        if self.free >= 25 or self.mass == 0:
            res = self.explore(MINE_ZONES, fuel - 4, self.home_via)
            if res is not None:
                kind, val = res
                self.goal = (kind, str(val)[:60])
                if kind == "act":
                    return val
                if kind == "keel":
                    if rig.items[2] > 0:
                        a = self.blast_route(val, True)
                        if a:
                            return a
                    else:
                        self.want_charge = True
                        if at_base and rig.credits < 200:
                            pass
                elif kind == "fuel" and at_base:
                    self.skip_zones.add(val)
        if at_base:
            return None
        return self.safe_home()

    # ------------------------------------------------------------------
    def need(self, i):
        d = self.todep[i]
        y = i // W
        return (d if d < INF else self.need_depot(y)) + int(max(0, H - 1 - max(y, self.deep)) * 0.7) + 6

    def final_plan(self):
        rig = self.rig
        kv = self.kv
        eff = rig.fuel + 150 * rig.items[0]
        ticks_left = kv.tick_budget - kv.tick
        calls_left = kv.call_cap - kv.calls
        here = self.idx(rig.x, rig.y)
        has_recall = rig.items[3] > 0
        self.deep = max(self.deep, rig.y)
        if rig.y <= self.deep:
            tneed = int((self.deep - rig.y) * 1.3 + (H - 1 - self.deep) * 7.5) + 60
        else:
            tneed = int((H - 1 - rig.y) * 7.5) + 60
        rows_left = H - 1 - rig.y
        slack_t = ticks_left - tneed
        slack_c = calls_left - rows_left // 4 - 12
        self.no_scan = slack_t < 15 or slack_c < 0
        loop_ok = has_recall and ticks_left > 700 and calls_left > 110
        Oa = np.array(self.O)
        nh = 0
        ys, xs = np.nonzero(Oa == 1)
        for x, y in zip(xs.tolist(), ys.tolist()):
            if self.dist[self.idx(x, y)] < INF or True:
                nh += 1
        if not self.at_base:
            if rig.items[0] > 0 and rig.fuel <= self.fuelcap - 150:
                return {"type": "use", "item": "fuel_cell"}
            if rig.items[1] > 0 and rig.hull <= 55:
                return {"type": "use", "item": "repair_kit"}
            t_back = int(self.deep * 1.3 + (H - 1 - self.deep) * 7.5) + 130
            if has_recall and ticks_left > t_back:
                if loop_ok and self.free < 65 and rig.cargo[0] >= 1 and nh >= 2:
                    return {"type": "use", "item": "recall"}
                if eff < self.need(here) + 5 and rig.y > 20:
                    return {"type": "use", "item": "recall"}
                if rig.hull < 30 and ticks_left > 600:
                    return {"type": "use", "item": "recall"}
            if (not has_recall and (eff < self.need(here) + 5 or self.returning) and self.final_returns < 3
                    and rig.credits >= 40):
                hc = self.home[here]
                t_again = int(rig.y * 2.5 + self.deep * 1.3 + (H - 1 - self.deep) * 7.5) + 150
                if hc < INF and rig.fuel >= hc + 3 and ticks_left > t_again:
                    a = self.go_home()
                    if a:
                        if not self.returning:
                            self.final_returns += 1
                        self.returning = True
                        return a
        if DEBUG:
            print("FIN eff", eff, "need", self.need(here), "todep", self.todep[here], "nd", self.need_depot(rig.y), "slack_t", slack_t,
                  "loop", loop_ok, "burnhi", kv.know.burn_hi, "bit", rig.bit_active, file=sys.stderr)
        best = None
        if slack_t > 60 and slack_c > 8:
            ys, xs = np.nonzero(Oa > 0)
            for x, y in zip(xs.tolist(), ys.tolist()):
                o = self.O[y][x] - 1
                if not self.ore_ok[o]:
                    continue
                if y < rig.y - 8:
                    continue
                i = self.idx(x, y)
                d = self.dist[i]
                if d >= INF:
                    continue
                v = self.value(o)
                if v / ORE_MASS[o] < 3.0:
                    continue
                if y < 70 and d > 40:
                    continue
                if ORE_MASS[o] > self.free and v < 300:
                    continue
                rc = self.real_cost(i)
                if loop_ok:
                    if eff - rc < 15:
                        continue
                elif eff - rc - self.need(i) < 25:
                    continue
                if rc * 2 > slack_t:
                    continue
                sc = v / (d + 6.0)
                if best is None or sc > best[0]:
                    best = (sc, i)
        if best is not None:
            a = self.go(best[1])
            if a:
                return a
        # explore core for Halvine
        if rig.y >= 80 and slack_t > 150 and slack_c > 25 and self.ore_ok[0]:
            if loop_ok:
                res = self.explore(CORE_ZONES, eff - 4, lambda i: 0)
            else:
                res = self.explore(CORE_ZONES, eff - 4, lambda i: self.need(i) + 10)
            if res is not None and res[0] == "act":
                return res[1]
        # descend
        row = H - 1
        best = min(range(W), key=lambda x: self.dist[self.idx(x, row)])
        if self.dist[self.idx(best, row)] < INF:
            bi = self.idx(best, row)
            if self.real_cost(bi) > eff - 8 or slack_t < 40:
                self.dist, self.prev = dijkstra(self.real_safe, [here], 0)
                best = min(range(W), key=lambda x: self.dist[self.idx(x, row)])
                bi = self.idx(best, row)
            a = self.go(bi)
            if a:
                return a
        k = self.first_blocked_keel()
        if k is not None:
            a = self.blast_route(k)
            if a:
                return a
        if DEBUG:
            print("FINAL NONE", rig, file=sys.stderr)
        return None

    # ------------------------------------------------------------------
    def shop(self, urgent):
        rig = self.rig
        cr = rig.credits
        t = rig.tiers
        prof = C.profile("default")
        if rig.hull < self.hullcap and cr >= 2:
            return {"type": "buy", "item": "repair", "qty": min(self.hullcap - rig.hull, cr // 2)}
        if rig.fuel < self.fuelcap and cr >= 1:
            return {"type": "buy", "item": "refuel", "qty": min(self.fuelcap - rig.fuel, cr * 5)}
        need_ch = sum(1 for k in range(3) if not self.passage(k))
        owned_auger = bool(rig.bits_owned & 8)

        def up(line, tier):
            li = C.LINES.index(line)
            if t[li] < tier:
                return (line, prof.tier_price[li][t[li] + 1])
            return None

        def item(name, n):
            ii = C.ITEMS.index(name)
            if rig.items[ii] < n:
                return (name, prof.item_price[ii])
            return None

        tick = self.kv.tick
        rec = item("recall", 1)
        if self.phase == "final":
            wants = [item("charge", min(3, need_ch)), up("shield", 3),
                     None if owned_auger else ("auger", 210),
                     item("fuel_cell", 1), rec if tick < 1900 else None, item("fuel_cell", 2),
                     up("hold", 2), up("tank", 1), up("hold", 3), up("hold", 4),
                     item("repair_kit", 1), item("fuel_cell", 3), up("tank", 2), item("repair_kit", 2)]
            strict = False
        else:
            if urgent:
                wants = [item("charge", 1) if self.want_charge and need_ch else None,
                         up("shield", 3), item("charge", min(3, need_ch)),
                         None if owned_auger else ("auger", 210), item("fuel_cell", 2)]
            else:
                wants = [item("charge", 1) if self.want_charge and need_ch else None,
                         up("hold", 2), up("tank", 1), up("shield", 3),
                         item("charge", min(3, need_ch)),
                         None if owned_auger else ("auger", 210), item("fuel_cell", 2),
                         rec if tick < 1500 else None, item("fuel_cell", 3)]
            self.wish_done = all(w is None for w in wants)
            strict = True
        for w in wants:
            if w is None:
                continue
            name, price = w
            if cr >= price + (0 if self.phase == "final" else (250 if (name == "charge" and need_ch < 3 and rig.tiers[3] < 3) else 90)):
                return {"type": "buy", "item": name}
            if strict:
                break
        if rig.bits_owned & 8 and rig.bit_active != 3 and self.phase == "final":
            return {"type": "switch_bit", "bit": "auger"}
        return None

    def ready(self, urgent):
        rig = self.rig
        need_ch = sum(1 for k in range(3) if not self.passage(k))
        if rig.tiers[3] < 3 or rig.items[2] < need_ch:
            return False
        auger = bool(rig.bits_owned & 8)
        effcap = self.fuelcap + 150 * rig.items[0]
        minimal = (auger and effcap >= 560) or effcap >= 840
        if urgent:
            return minimal or self.kv.tick > 2250
        if not minimal:
            return False
        self.shop(False)
        return self.wish_done

    # ------------------------------------------------------------------
    def _act(self, obs):
        kv = decode_obs(obs)
        self.kv = kv
        rig = kv.rig
        self.rig = rig
        prof = C.profile("default")
        self.fuelcap = prof.tier_value[0][rig.tiers[0]]
        self.hullcap = prof.tier_value[1][rig.tiers[1]]
        self.cap = prof.tier_value[2][rig.tiers[2]]
        self.mass = C.cargo_mass(rig.cargo)
        self.free = self.cap - self.mass
        self.at_base = rig.y == 0 and 12 <= rig.x <= 19
        rec = obs.get("last_receipt")
        if rec and rec.get("kind") == "result" and rec.get("action") == "moves":
            if rec.get("executed", 1) == 0 and self.last_first is not None and (
                    rec.get("error") or rec.get("interrupted")):
                self.banned.add(self.last_first)
        self.last_first = None
        self.build()
        start = self.idx(rig.x, rig.y)
        self.dist, self.prev = dijkstra(self.pen, [start], self.mass // 80)
        urgent = kv.tick > 1700 or kv.calls > 230
        self.no_scan = False

        lift = (self.mass + 40) // 80
        self.home, _ = dijkstra(self.homec, [self.idx(x, 0) for x in range(12, 20)], lift, rev=True)
        if self.phase == "final" or self.at_base:
            self.todep, _ = dijkstra(self.hic, [self.idx(x, H - 1) for x in range(W)], 0, rev=True)
        if self.phase == "mine":
            if self.at_base:
                if self.mass > 0:
                    return {"type": "sell"}
                if self.ready(urgent):
                    self.phase = "final"
                else:
                    a = self.shop(urgent)
                    if a:
                        return a
                    plan = self.mine_plan()
                    a = self.shop(urgent)
                    if a:
                        return a
                    if plan:
                        return plan
                    if self.skip_zones and not self.cleared_skip:
                        self.cleared_skip = True
                        self.skip_zones = set()
                        plan = self.mine_plan()
                        if plan:
                            return plan
                    if not self.desperate:
                        self.desperate = True
                        plan = self.mine_plan()
                        if plan:
                            return plan
                    if DEBUG:
                        print("FORCED FINAL tick", kv.tick, "cr", rig.credits, "tiers", rig.tiers, "items", rig.items, "skip", self.skip_zones,
                              "want", self.want_charge, "knownore", int((np.array(self.O) > 0).sum()), "fuel", rig.fuel, file=sys.stderr)
                    self.phase = "final"
            else:
                a = self.mine_plan()
                if a:
                    return a
                if rig.items[0] > 0 and rig.fuel <= self.fuelcap - 150:
                    return {"type": "use", "item": "fuel_cell"}
                self.phase = "final"
        # final
        if self.at_base:
            self.returning = False
            if self.mass > 0 and rig.tiers[3] >= 3:
                # keep cargo only if low value?  sell everything; depot counters are fresh anyway
                return {"type": "sell"}
            a = self.shop(urgent)
            if a:
                return a
        a = self.final_plan()
        if a is None and not self.at_base and self.final_fail < 2:
            self.final_fail += 1
            self.phase = "mine"
            self.want_charge = True
            return self.go_home()
        return a


def make_policy():
    return Policy()
