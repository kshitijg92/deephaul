import heapq
import math

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
N = W * H
INF = float("inf")
ORE_MASS = (0,) + tuple(C.ORE_MASS)
BASE_X = (12, 19)
KEEL_ROWS = {30, 31, 57, 98, 99}
GAP_COLS = set()
for g in C.KEEL_GAP_LEFT:
    GAP_COLS.add(g)
    GAP_COLS.add(g + 1)
BANDS = (('crust', 1, 17, (2, 3)), ('shelf', 18, 45, (2, 3, 4)), ('lode', 46, 69, (3, 4, 5)),
         ('vent', 70, 81, (6,)), ('core', 82, 118, (5, 7)))
ROW_TERRAINS = [()] * H
for _, a, b, ts in BANDS:
    for y in range(a, b + 1):
        ROW_TERRAINS[y] = ts


def heat_level(y):
    if 70 <= y <= 73:
        return 1
    if 74 <= y <= 77:
        return 2
    if 78 <= y <= 81:
        return 3
    return 0


SHIELD_TARGET = 3
SHIELD_COST = (350, 700, 180, 220)
HOLD_COST = (360, 240, 330, 650)
TANK_COST = (160, 200, 280, 580)


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "mine"
        self.last_scan_pos = None
        self.scan_positions = []
        self.scanned = []
        self.need_more = False
        self.errs = 0
        self.last_action = None
        self.final_tick = 2050

    # ------------------------------------------------------------------ costs
    def build_costs(self, kv, final):
        know = kv.know
        T = know.terrain_k.tolist()
        O = know.ore_k.tolist()
        HP = know.hz_pos.tolist()
        HT = know.hz_tot.tolist()
        rig = kv.rig
        bit = rig.bit_active
        shield = rig.tiers[3]
        mass = C.cargo_mass(rig.cargo)
        cap = (100, 140, 420, 550, 680)[rig.tiers[2]]
        nonh = mass - rig.cargo[0] * ORE_MASS[1]
        h_ok = final and cap - mass + nonh >= 65
        dig = {}
        for t in range(2, 9):
            s = C.burn_slot(t)
            dig[t] = (C.dig_fuel(know.burn_hi[s], t, bit), C.dig_ticks(t, bit),
                      C.dig_fuel((know.burn_lo[s] + know.burn_hi[s] + 1) // 2, t, bit))
        # lode-ore proximity for ring risk
        near_lode = set()
        for y in range(44, 72):
            row = O[y]
            Ty = T[y]
            for x in range(W):
                if row[x] and Ty[x] and y >= 46:
                    for yy in range(y - 2, y + 3):
                        for xx in range(x - 2, x + 3):
                            near_lode.add(yy * W + xx)
        fuel = [0] * N
        ticks = [0] * N
        wcost = [0.0] * N  # 0 => blocked
        for y in range(H):
            lvl = heat_level(y)
            deficit = lvl - shield
            row_block = deficit >= 2 or (not final and y >= 70)
            for x in range(W):
                i = y * W + x
                if row_block:
                    continue
                t = T[y][x]
                o = O[y][x] if t else 0
                pen = 0.0
                if t in (1, 10, 11):
                    f, tk = 1, 1
                elif t == 9:
                    continue
                elif t == 0:
                    if y in KEEL_ROWS:
                        if x not in GAP_COLS:
                            continue
                        f, tk = dig[4][0] + 25, dig[4][1] + 10
                        pen = 25
                    else:
                        ts = ROW_TERRAINS[y]
                        if not ts:
                            f, tk = 1, 1
                        else:
                            f = max(dig[tt][0] for tt in ts)
                            tk = max(dig[tt][1] for tt in ts)
                        pen = 3
                else:
                    f, tk, _ = dig[t]
                    if o:
                        if lvl > shield:
                            continue
                        if mass + ORE_MASS[o] > cap and not (o == 1 and h_ok):
                            continue
                    elif y >= 4:
                        ht = HT[y][x]
                        hp = HP[y][x]
                        if ht == 0:
                            pen = 3 + (40 if i in near_lode else 0)
                        elif hp:
                            pen = 300 if 2 * hp >= ht else 150
                            if rig.hull <= 50:
                                pen *= 10
                if deficit == 1:
                    pen += 9 * tk * 3
                fuel[i] = f
                ticks[i] = tk
                wcost[i] = f + 0.4 * tk + pen + 0.01
        return fuel, ticks, wcost, T, O, HP, HT, mass, cap

    def dijkstra_fwd(self, src, fuel, ticks, wcost, lift):
        dist = [INF] * N
        df = [0] * N
        dt = [0] * N
        prev = [-1] * N
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d, c = heapq.heappop(pq)
            if d > dist[c]:
                continue
            y, x = divmod(c, W)
            for n, up in ((c + W if y < H - 1 else -1, 0), (c - W if y > 0 else -1, 1),
                          (c - 1 if x > 0 else -1, 0), (c + 1 if x < W - 1 else -1, 0)):
                if n < 0:
                    continue
                wc = wcost[n]
                if not wc:
                    continue
                nd = d + wc + (lift if up else 0)
                if nd < dist[n]:
                    dist[n] = nd
                    df[n] = df[c] + fuel[n] + (lift if up else 0)
                    dt[n] = dt[c] + ticks[n]
                    prev[n] = c
                    heapq.heappush(pq, (nd, n))
        return dist, df, dt, prev

    def dijkstra_rev(self, targets, fuel, ticks, wcost, lift):
        dist = [INF] * N
        df = [0] * N
        dt = [0] * N
        nxt = [-1] * N
        pq = []
        for t in targets:
            if wcost[t]:
                dist[t] = 0.0
                pq.append((0.0, t))
        heapq.heapify(pq)
        while pq:
            d, n = heapq.heappop(pq)
            if d > dist[n]:
                continue
            if not wcost[n]:
                continue
            y, x = divmod(n, W)
            # predecessor c moves into n
            for c, up in ((n - W if y > 0 else -1, 0), (n + W if y < H - 1 else -1, 1),
                          (n - 1 if x > 0 else -1, 0), (n + 1 if x < W - 1 else -1, 0)):
                if c < 0:
                    continue
                nd = d + wcost[n] + (lift if up else 0)
                if nd < dist[c]:
                    dist[c] = nd
                    df[c] = df[n] + fuel[n] + (lift if up else 0)
                    dt[c] = dt[n] + ticks[n]
                    nxt[c] = n
                    heapq.heappush(pq, (nd, c))
        return dist, df, dt, nxt

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def dir_of(a, b):
        if b == a + W:
            return "D"
        if b == a - W:
            return "U"
        if b == a - 1:
            return "L"
        return "R"

    def path_fwd(self, prev, src, dst):
        p = []
        c = dst
        while c != src and c >= 0:
            p.append(c)
            c = prev[c]
        p.reverse()
        return p

    def path_rev(self, nxt, src, limit=200):
        p = []
        c = src
        while nxt[c] >= 0 and len(p) < limit:
            c = nxt[c]
            p.append(c)
        return p

    def walk(self, kv, src, path, T, O, HT, mass, cap):
        """Return move string for the safe prefix of path, or '' if scan needed."""
        seq = []
        c = src
        for n in path[:40]:
            y, x = divmod(n, W)
            t = T[y][x]
            o = O[y][x] if t else 0
            safe = (t in (1, 10, 11) or (t != 0 and o) or y < 4 or (t not in (0,) and HT[y][x] > 0)
                    or (t == 8))
            if not safe:
                break
            if o:
                if mass + ORE_MASS[o] > cap:
                    break
                mass += ORE_MASS[o]
            seq.append(self.dir_of(c, n))
            c = n
            if t == 0:
                break
        return "".join(seq)

    def go(self, kv, src, path, T, O, HT, mass, cap):
        if not path:
            return None
        seq = self.walk(kv, src, path, T, O, HT, mass, cap)
        if seq:
            return {"type": "moves", "seq": seq}
        n0 = path[0]
        o0 = O[n0 // W][n0 % W] if T[n0 // W][n0 % W] else 0
        if o0 and mass + ORE_MASS[o0] > cap:
            return None
        # need scan
        if self.last_scan_pos != (kv.rig.x, kv.rig.y, kv.tick) and kv.rig.fuel > 8:
            pos = (kv.rig.x, kv.rig.y)
            if pos not in self.scan_positions[-3:]:
                self.scan_positions.append(pos)
                return {"type": "scan"}
        n = path[0]
        y, x = divmod(n, W)
        o = O[y][x] if T[y][x] else 0
        if o and mass + ORE_MASS[o] > cap:
            return None
        return {"type": "moves", "seq": self.dir_of(src, n)}

    def ore_value(self, kv, o, surface, extra_sold=0):
        lo = kv.know.price_lo[o - 1]
        hi = kv.know.price_hi[o - 1]
        p = (lo + hi) // 2
        if surface:
            sold = kv.sold_surface[o - 1] + kv.rig.cargo[o - 1] + extra_sold
            return C.unit_price(p, sold)
        return p

    def jettison_set(self, kv, need):
        items = []
        for k in range(1, 6):
            for _ in range(kv.rig.cargo[k]):
                o = k + 1
                items.append((self.ore_value(kv, o, False) / ORE_MASS[o], o))
        items.sort()
        out = {}
        got = 0
        for _, o in items:
            if got >= need:
                break
            g = C.ORE_GLYPHS[o - 1]
            out[g] = out.get(g, 0) + 1
            got += ORE_MASS[o]
        return out if got >= need else None

    def jettison_loss(self, kv, need):
        j = self.jettison_set(kv, need)
        if j is None:
            return 10 ** 9
        return sum(self.ore_value(kv, C.ORE_GLYPHS.index(g) + 1, False) * n for g, n in j.items())

    # ------------------------------------------------------------------ act
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            import traceback
            traceback.print_exc()
            a = {"type": "scan"}
        self.last_action = a
        return a

    def _act(self, obs):
        kv = decode_obs(obs)
        rec0 = obs.get("last_receipt") or {}
        if rec0.get("action") == "scan" and rec0.get("ok"):
            self.scanned.append((kv.rig.x, kv.rig.y))
        rig = kv.rig
        rec = obs.get("last_receipt") or {}
        if rec.get("error"):
            self.errs += 1
        else:
            self.errs = 0
        at_base = rig.y == 0 and BASE_X[0] <= rig.x <= BASE_X[1]
        cr = rig.credits
        tiers = rig.tiers
        fuel_cap = (300, 390, 540, 780, 1100)[tiers[0]]
        hull_cap = (100, 130, 170, 225, 300)[tiers[1]]

        # phase switch
        shield_need = sum(SHIELD_COST[i] for i in range(tiers[3], SHIELD_TARGET))
        cargo_val = sum(self.ore_value(kv, o, True) * rig.cargo[o - 1] * 0.9 for o in range(1, 7))
        if self.phase == "mine" and shield_need == 0 and self.need_more:
            if (kv.tick >= 2150 or (rig.items[0] < 3 and cr + cargo_val >= 110 + 80)) and at_base:
                self.phase = "final_go"
        elif self.phase == "mine":
            rich = cr + cargo_val >= shield_need + 360 + 160 + 240 + 230
            have = cr + cargo_val
            if rich and have >= shield_need + 1400 and kv.tick >= 1500:
                self.phase = "final_go"
            elif kv.tick >= self.final_tick and have >= shield_need + 300:
                self.phase = "final_go"
            elif (kv.tick >= 2200 or kv.calls >= 300) and have >= shield_need + 50:
                self.phase = "final_go"
            elif kv.tick >= 2300:
                self.phase = "final_go"

        if at_base:
            a = self.base_actions(kv, cr, tiers, fuel_cap, hull_cap)
            if a and rec.get("error") and a == self.last_action:
                a = None
            if a:
                return a
            if self.phase == "final_go" and tiers[3] >= SHIELD_TARGET and kv.tick < 2150:
                fuel, ticks, wcost, T, O, HP, HT, mass, cap = self.build_costs(kv, True)
                R = self.dijkstra_rev([(H - 1) * W + x for x in range(W)], fuel, ticks, wcost, 0)
                src = rig.y * W + rig.x
                if rig.fuel + 150 * rig.items[0] < 0.85 * R[1][src]:
                    self.phase = "mine"
                    self.need_more = True

        final = self.phase in ("final", "final_go") and tiers[3] >= 2
        if self.phase == "final_go" and not final:
            # return to base to buy shields
            return self.go_base(kv)
        if self.phase == "final_go" and final:
            self.phase = "final"
        if self.phase == "final":
            return self.final_step(kv)
        return self.mine_step(kv)

    def base_actions(self, kv, cr, tiers, fuel_cap, hull_cap):
        rig = kv.rig
        if any(rig.cargo):
            return {"type": "sell"}
        if not (rig.bits_owned & 8) and cr >= 210 + 40:
            return {"type": "buy", "item": "auger"}
        if rig.bit_active != 3 and (rig.bits_owned & 8):
            return {"type": "switch_bit", "bit": "auger"}
        if self.phase in ("final_go", "final"):
            # shields
            if tiers[3] < SHIELD_TARGET:
                if cr >= SHIELD_COST[tiers[3]]:
                    return {"type": "buy", "item": "shield"}
            # reserve for fuel + repair
            reserve = 260
            if tiers[3] >= SHIELD_TARGET:
                if tiers[2] < 2 and cr >= HOLD_COST[tiers[2]] + reserve:
                    return {"type": "buy", "item": "hold"}
                if tiers[0] < 1 and cr >= TANK_COST[0] + reserve:
                    return {"type": "buy", "item": "tank"}
                if tiers[0] < 2 and tiers[2] >= 2 and cr >= TANK_COST[1] + reserve:
                    return {"type": "buy", "item": "tank"}
            if rig.hull < hull_cap and cr >= 2:
                return self.repair(rig, hull_cap, cr)
            if rig.fuel < fuel_cap and cr >= 1:
                return self.refuel(rig, fuel_cap, cr)
            if rig.items[0] < 2 and cr >= 110 + 20:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if rig.items[1] < 1 and cr >= 160 + 20 and tiers[2] >= 1:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            return None
        if rig.hull < hull_cap and cr >= 2:
            return self.repair(rig, hull_cap, cr)
        if rig.fuel < fuel_cap and cr >= 1:
            return self.refuel(rig, fuel_cap, cr)
        return None

    @staticmethod
    def refuel(rig, fuel_cap, cr):
        miss = fuel_cap - rig.fuel
        if (miss + 4) // 5 <= cr:
            return {"type": "buy", "item": "refuel"}
        return {"type": "buy", "item": "refuel", "qty": cr * 5}

    @staticmethod
    def repair(rig, hull_cap, cr):
        miss = hull_cap - rig.hull
        if 2 * miss <= cr:
            return {"type": "buy", "item": "repair"}
        return {"type": "buy", "item": "repair", "qty": cr // 2}

    def go_base(self, kv):
        fuel, ticks, wcost, T, O, HP, HT, mass, cap = self.build_costs(kv, False)
        rig = kv.rig
        src = rig.y * W + rig.x
        lift = mass // 80
        targets = [x for x in range(BASE_X[0], BASE_X[1] + 1)]
        R = self.dijkstra_rev(targets, fuel, ticks, wcost, lift)
        path = self.path_rev(R[3], src)
        a = self.go(kv, src, path, T, O, HT, mass, cap)
        if a:
            return a
        return {"type": "moves", "seq": "U"} if rig.y > 0 else {"type": "moves", "seq": "R" if rig.x < 12 else "L"}

    def mine_step(self, kv):
        rig = kv.rig
        fuel, ticks, wcost, T, O, HP, HT, mass, cap = self.build_costs(kv, False)
        src = rig.y * W + rig.x
        lift = mass // 80
        targets = list(range(BASE_X[0], BASE_X[1] + 1))
        R = self.dijkstra_rev(targets, fuel, ticks, wcost, max(1, (cap) // 80))
        F = self.dijkstra_fwd(src, fuel, ticks, wcost, lift)
        rfuel = R[1]
        margin = 15
        avail = rig.fuel
        if avail < rfuel[src] + margin or (rig.hull < 45 and rig.y > 0):
            return self.go_base(kv)
        # candidates
        best = None
        free = cap - mass
        for i in range(N):
            if F[0][i] == INF or i == src:
                continue
            y, x = divmod(i, W)
            t = T[y][x]
            if not t:
                continue
            o = O[y][x]
            if not o or y >= 70:
                continue
            if ORE_MASS[o] > free:
                continue
            v = self.ore_value(kv, o, True)
            if v < 8 or v < 2.2 * ORE_MASS[o]:
                continue
            need = F[1][i] + rfuel[i] + margin
            if need > avail:
                continue
            if kv.tick + F[2][i] + R[2][i] + 30 > self.final_tick + 200:
                continue
            sc = v / (F[0][i] + 4)
            if best is None or sc > best[0]:
                best = (sc, i)
        if best is None:
            # hold has meaningful cargo -> go home; else explore
            if mass > 0 and (free < 25 or True):
                if mass >= 0.5 * cap or not self.explore_target(kv, F, R, T, avail, margin):
                    return self.go_base(kv)
            tgt = self.explore_target(kv, F, R, T, avail, margin)
            if tgt is None:
                if rig.y == 0:
                    # nothing to do; wait by scanning cheaply or proceed to final
                    self.phase = "final_go"
                    return {"type": "scan"}
                return self.go_base(kv)
            if tgt == src:
                return {"type": "scan"}
            path = self.path_fwd(F[3], src, tgt)
            a = self.go(kv, src, path, T, O, HT, mass, cap)
            return a or self.go_base(kv)
        path = self.path_fwd(F[3], src, best[1])
        a = self.go(kv, src, path, T, O, HT, mass, cap)
        return a or self.go_base(kv)

    def explore_target(self, kv, F, R, T, avail, margin, final=False):
        best = None
        for y in range(6, 118 if final else 68, 3):
            if final and y < kv.rig.y - 3:
                continue
            for x in range(2, 30, 3):
                i = y * W + x
                if F[0][i] == INF:
                    continue
                if any(abs(px - x) <= 3 and abs(py - y) <= 3 for px, py in self.scanned):
                    continue
                if F[1][i] + R[1][i] + margin + 8 > avail:
                    continue
                unk = 0
                for yy in range(max(0, y - 6), min(H, y + 7), 2):
                    row = T[yy]
                    for xx in range(max(0, x - 6), min(W, x + 7), 2):
                        if row[xx] == 0:
                            unk += 1
                if unk < 6:
                    continue
                wgt = 1.0
                if 46 <= y <= 69 and not final:
                    wgt = 2.5
                if final and y >= 82:
                    wgt = 4.0
                sc = unk * wgt / (F[0][i] + 30)
                if best is None or sc > best[0]:
                    best = (sc, i)
        return None if best is None else best[1]

    def go_final(self, kv, src, path, T, O, HT, mass, cap):
        a = self.go(kv, src, path, T, O, HT, mass, cap)
        if a:
            return a
        if path:
            n = path[0]
            o = O[n // W][n % W] if T[n // W][n % W] else 0
            if o and mass + ORE_MASS[o] > cap:
                j = self.jettison_set(kv, mass + ORE_MASS[o] - cap)
                if j:
                    return {"type": "jettison", "items": j}
        return None

    def final_step(self, kv):
        rig = kv.rig
        fuel, ticks, wcost, T, O, HP, HT, mass, cap = self.build_costs(kv, True)
        src = rig.y * W + rig.x
        lift = mass // 80
        targets = [(H - 1) * W + x for x in range(W)]
        R = self.dijkstra_rev(targets, fuel, ticks, wcost, lift)
        F = self.dijkstra_fwd(src, fuel, ticks, wcost, lift)
        cells = rig.items[0]
        fuel_cap = (300, 390, 540, 780, 1100)[rig.tiers[0]]
        avail = rig.fuel + cells * 150
        margin = 20 + int(0.08 * R[1][src]) if R[1][src] < INF else 25
        import os
        if os.environ.get("DHDBG"):
            print("DBG", (rig.x, rig.y), "fuel", rig.fuel, "cells", cells, "R", R[1][src], "Rt", R[2][src], "burn", kv.know.burn_lo, kv.know.burn_hi)
        tick_left = kv.tick_budget - kv.tick
        calls_left = kv.call_cap - kv.calls
        # use fuel cell if needed
        if cells and rig.fuel + 150 <= fuel_cap + 10 and rig.fuel < R[1][src] + margin + 40:
            return {"type": "use", "item": "fuel_cell"}
        if rig.items[1] and rig.hull < 40:
            return {"type": "use", "item": "repair_kit"}
        free = cap - mass
        best = None
        if tick_left > R[2][src] + 60 and calls_left > 25:
            for i in range(N):
                if F[0][i] == INF or i == src:
                    continue
                y, x = divmod(i, W)
                t = T[y][x]
                if not t:
                    continue
                o = O[y][x]
                if not o:
                    continue
                v = self.ore_value(kv, o, False)
                if y < rig.y - 2 and v < 300:
                    continue
                if ORE_MASS[o] > free:
                    if o != 1 or cap < 65:
                        continue
                    if any(rig.cargo[0:1]) and free + sum(rig.cargo[k] * ORE_MASS[k + 1] for k in range(1, 6)) < 65:
                        continue
                    v -= self.jettison_loss(kv, 65 - free)
                    if v <= 0:
                        continue
                elif v < 1.5 * ORE_MASS[o]:
                    continue
                need = F[1][i] + R[1][i] + margin
                if need > avail:
                    continue
                if F[2][i] + R[2][i] + 80 > tick_left:
                    continue
                sc = v / (F[0][i] + 8)
                if best is None or sc > best[0]:
                    best = (sc, i)
        if best is not None:
            path = self.path_fwd(F[3], src, best[1])
            a = self.go_final(kv, src, path, T, O, HT, mass, cap)
            if a:
                return a
            if path:
                n = path[0]
                o = O[n // W][n % W]
                if o and mass + ORE_MASS[o] > cap:
                    j = self.jettison_set(kv, mass + ORE_MASS[o] - cap)
                    if j:
                        return {"type": "jettison", "items": j}
        # core sweep waypoints
        if tick_left > R[2][src] + 200 and calls_left > 40 and rig.y >= 66:
            bestw = None
            for (wx, wy) in ((8, 89), (23, 89), (23, 108), (8, 108)):
                if any(abs(px - wx) <= 3 and abs(py - wy) <= 3 for px, py in self.scanned):
                    continue
                if wy < rig.y - 4:
                    continue
                i = wy * W + wx
                if F[0][i] == INF or F[1][i] + R[1][i] + margin + 20 > avail:
                    continue
                if F[2][i] + R[2][i] + 120 > tick_left:
                    continue
                if bestw is None or F[0][i] < bestw[0]:
                    bestw = (F[0][i], i)
            if bestw is not None:
                if bestw[1] == src:
                    return {"type": "scan"}
                path = self.path_fwd(F[3], src, bestw[1])
                a = self.go_final(kv, src, path, T, O, HT, mass, cap)
                if a:
                    return a
        # explore toward core if time / fuel allow, else depot
        if tick_left > R[2][src] + 250 and calls_left > 40 and rig.y < 112:
            tgt = self.explore_target(kv, F, R, T, avail, margin + 30, final=True)
            if tgt == src:
                return {"type": "scan"}
            if tgt is not None and tgt // W >= rig.y - 2:
                path = self.path_fwd(F[3], src, tgt)
                a = self.go_final(kv, src, path, T, O, HT, mass, cap)
                if a:
                    return a
        path = self.path_rev(R[3], src)
        tight = rig.y >= 85 and rig.fuel + 150 * cells < R[1][src] + 10
        R2 = None
        if tight:
            w2 = [(fuel[i] + 0.01) if wcost[i] else 0 for i in range(N)]
            R2 = self.dijkstra_rev(targets, fuel, ticks, w2, lift)
            scans_needed = 4 * ((H - 1 - rig.y) // 7 + 1)
            tight = rig.fuel + 150 * cells < R2[1][src] + 6 + scans_needed
        if tick_left < R[2][src] + 12 or calls_left < 12 or tight:
            # hurry: skip scans
            if tight:
                path = self.path_rev(R2[3], src)
            seq = "".join(self.dir_of(a, b) for a, b in zip([src] + path, path))[:64]
            if seq:
                if os.environ.get("DHDBG"):
                    print("DBG hurry", tight, tick_left, R[2][src], calls_left)
                return {"type": "moves", "seq": seq}
        if R2 is not None:
            path = self.path_rev(R2[3], src)
        a = self.go_final(kv, src, path, T, O, HT, mass, cap)
        if a:
            return a
        return {"type": "moves", "seq": "D"}


def make_policy():
    return Policy()
