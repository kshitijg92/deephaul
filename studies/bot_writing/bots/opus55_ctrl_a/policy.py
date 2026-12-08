import heapq
import math

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
ORE_MASS = C.ORE_MASS
GL = C.ORE_GLYPHS
BURN_G = C.TERRAIN_GLYPHS[2:8]
PROF = C.profile("default")
BANDS = PROF.bands
KEEL_ROWS = {30, 31, 57, 98, 99}
INF = float("inf")

SHIELD_PRICE = (0, 350, 700, 180, 220)
HOLD_PRICE = (0, 360, 240, 330, 650)


def band_of(y):
    for i, (_, a, b) in enumerate(BANDS):
        if a <= y <= b:
            return i
    return -1


def heat_level(y):
    return C.heat_level(y, PROF)


class Policy:
    def reset(self, info):
        self.info = info
        self.scans = []  # scan centres
        self.phase = "earn"
        self.err_streak = 0
        self.last_action = {}
        self.bought_descent = False
        self.ret_mode = False
        self.stuck = 0
        self.last_key = None

    # ------------------------------------------------------------ costs
    def tile_costs(self, kv, mode):
        """Return (cost_mid, cost_hi, risk) arrays as lists of lists (entry cost, before lift)."""
        know = kv.know
        bit = kv.rig.bit_active
        shield = kv.rig.tiers[3]
        mass = C.cargo_mass(kv.rig.cargo)
        cap = PROF.tier_value[2][kv.rig.tiers[2]]
        free = cap - mass
        dig_mid = {}
        dig_hi = {}
        for code in range(2, 9):
            s = C.burn_slot(code)
            lo, hi = know.burn_lo[s], know.burn_hi[s]
            dig_mid[code] = C.dig_fuel((lo + hi + 1) // 2, code, bit)
            dig_hi[code] = C.dig_fuel(hi, code, bit)
        # unknown per row
        unk_mid = [0.0] * H
        unk_hi = [0] * H
        for bi, (_, a, b) in enumerate(BANDS):
            mix = C.BAND_MIX[bi]
            em = sum(dig_mid[c] * w for c, w in mix) / 1000.0
            eh = max(dig_hi[c] for c, w in mix)
            for y in range(a, b + 1):
                unk_mid[y] = em
                unk_hi[y] = eh
        tk = know.terrain_k
        ok = know.ore_k
        hp = know.hz_pos
        ht = know.hz_tot
        gapcols = {}
        for band in ((30, 31), (57,), (98, 99)):
            cols = set()
            for xx in range(W):
                for yy in band:
                    if tk[yy, xx] not in (0, 9):
                        cols.add(xx)
            for yy in band:
                gapcols[yy] = cols
        cm = [[INF] * W for _ in range(H)]
        ch = [[INF] * W for _ in range(H)]
        risk = [[0.0] * W for _ in range(H)]
        # lode ore set for ring risk
        lode_ore = set()
        for y in range(46, 70):
            for x in range(W):
                if tk[y, x] != 0 and ok[y, x] and tk[y, x] != 1:
                    lode_ore.add((x, y))
        ring = set()
        for (x, y) in lode_ore:
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ring.add((x + dx, y + dy))
        for y in range(H):
            hl = heat_level(y)
            deficit = hl - shield
            if mode == "descend_est":
                deficit = min(deficit, 0)
            if deficit >= 2 or (deficit == 1 and mode != "descend"):
                continue  # never enter heat rows that hurt or lock
            base_rate = (1800 + 10200 * y // 119 + 1500 + 8500 * y // 119) / 1e6
            for x in range(W):
                t = int(tk[y, x])
                if t == 0:
                    if y == 0 or y == H - 1:
                        m = h = 1
                    elif y in KEEL_ROWS:
                        if x not in gapcols[y]:
                            continue
                        m, h = dig_mid[4], dig_hi[4]
                    else:
                        m, h = unk_mid[y], unk_hi[y]
                elif t in (1, 10, 11):
                    m = h = 1
                elif t == 9:
                    continue
                else:
                    m, h = dig_mid[t], dig_hi[t]
                o = int(ok[y, x]) if t != 0 else 0
                if o:
                    if ORE_MASS[o - 1] > free:
                        continue
                    if deficit > 0:
                        continue
                if deficit == 1:
                    m += 40
                cm[y][x] = m
                ch[y][x] = h
                # hazard risk
                if t in (0, 2, 3, 4, 5, 6, 7) and not o and y >= 4:
                    if hp[y, x] > 0:
                        r = 0.85
                    elif ht[y, x] > 0:
                        r = base_rate * 0.1 + (0.03 if (x, y) in ring else 0)
                    else:
                        r = base_rate * 1.3 + (0.45 if (x, y) in ring else 0)
                    risk[y][x] = r
        return cm, ch, risk

    def dijkstra(self, src, cm, risk, mass, pen, reverse=False):
        """Forward: cost to reach each tile from src. Reverse: cost from each tile to src."""
        dist = [[INF] * W for _ in range(H)]
        prev = {}
        sx, sy = src
        dist[sy][sx] = 0.0
        pq = [(0.0, sx, sy)]
        lift = mass // 80
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > dist[y][x]:
                continue
            for dx, dy, ch in ((0, 1, "D"), (-1, 0, "L"), (1, 0, "R"), (0, -1, "U")):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if not reverse:
                    c = cm[ny][nx]
                    if c == INF:
                        continue
                    c = c + pen * risk[ny][nx]
                    if dy < 0:
                        c += lift
                else:
                    # actual move is (nx,ny)->(x,y)
                    if cm[ny][nx] == INF and not (nx, ny) == src:
                        continue
                    c = cm[y][x]
                    if c == INF:
                        continue
                    c = c + pen * risk[y][x]
                    if dy > 0:  # moving from lower (ny) up to y
                        c += lift
                nd = d + c
                if nd < dist[ny][nx] - 1e-9:
                    dist[ny][nx] = nd
                    prev[(nx, ny)] = (x, y, ch)
                    heapq.heappush(pq, (nd, nx, ny))
        return dist, prev

    def path_to(self, prev, src, tgt):
        seq = []
        cur = tgt
        while cur != src:
            if cur not in prev:
                return None
            px, py, ch = prev[cur]
            seq.append(ch)
            cur = (px, py)
        return "".join(reversed(seq))

    # ------------------------------------------------------------ helpers
    def ore_value(self, kv, o, depot=False):
        i = o - 1
        lo, hi = kv.know.price_lo[i], kv.know.price_hi[i]
        p = (lo + hi) / 2.0
        if depot:
            return p
        sold = kv.sold_surface[i]
        return p * max(40, 100 - 2 * sold) / 100.0

    def scanned_near(self, x, y, r=5):
        for (sx, sy) in self.scans:
            if (sx - x) ** 2 + (sy - y) ** 2 <= r * r:
                return True
        return False

    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            a = None
        if a is None:
            a = {"type": "scan"}
        try:
            st = obs["status"]
            key = tuple(st["pos"])
            if key == self.last_key and self.last_action.get("type") in ("scan", "moves"):
                self.stuck += 1
            else:
                self.stuck = 0
            self.last_key = key
            if self.stuck >= 2 and a.get("type") in ("scan", "moves"):
                a = self.unstick(obs)
        except Exception:
            pass
        self.last_action = a
        return a

    def unstick(self, obs):
        st = obs["status"]
        cargo = {g: n for g, n in st["cargo"].items() if n}
        if cargo:
            # jettison one unit of lowest value per kg
            best = None
            for g, n in cargo.items():
                lo, hi = st["prices"][g]
                v = (lo + hi) / 2.0 / ORE_MASS[GL.index(g)]
                if best is None or v < best[0]:
                    best = (v, g)
            return {"type": "jettison", "items": {best[1]: 1}}
        import random
        return {"type": "moves", "seq": random.choice("DLR")}

    # ------------------------------------------------------------ main
    def _act(self, obs):
        kv = decode_obs(obs)
        st = obs["status"]
        rec = obs.get("last_receipt")
        if rec and rec.get("error"):
            self.err_streak += 1
        else:
            self.err_streak = 0
        rig = kv.rig
        x, y = rig.x, rig.y
        at_base = st["at_base"]
        mass = st["cargo_mass"]
        cap = st["cargo_cap"]
        fuel = rig.fuel
        tick, calls = kv.tick, kv.calls
        ticks_left = kv.tick_budget - tick
        calls_left = kv.call_cap - calls
        shield = rig.tiers[3]

        if self.phase == "earn":
            need = self.descent_need(kv)
            late = tick >= 1750 or calls >= 250
            very_late = tick >= 2150 or calls >= 320
            if (late and rig.credits + self.cargo_value(kv) >= need) or very_late:
                self.phase = "go_descend"
        if self.phase == "go_descend":
            if at_base:
                a = self.base_shop_descent(kv, st)
                if a is not None:
                    return a
                if shield >= 2:
                    self.phase = "descend"
                elif rig.credits < need_min(kv):
                    # cannot afford: keep earning if time remains
                    if tick < 2400 and calls < 360:
                        self.phase = "earn2"
                    else:
                        self.phase = "descend_fail"
            else:
                return self.go_home(kv)
        if self.phase == "earn2":
            if rig.credits + self.cargo_value(kv) >= need_min(kv) or tick >= 2400 or calls >= 360:
                self.phase = "go_descend"
                if not at_base:
                    return self.go_home(kv)
                return self._act_retry(obs)
            return self.earn(kv, st)
        if self.phase in ("descend", "descend_fail"):
            return self.descend(kv, st)
        return self.earn(kv, st)

    def _act_retry(self, obs):
        return self._act(obs)

    def descent_fuel_est(self, kv):
        cm, ch, risk = self.tile_costs(kv, "descend_est")
        dist, _ = self.dijkstra((kv.rig.x, kv.rig.y), cm, risk, 0, 0.0)
        best = min(dist[H - 1])
        if best == INF:
            return 600
        return best + 50

    def cargo_value(self, kv):
        v = 0
        for i, n in enumerate(kv.rig.cargo):
            if n:
                v += n * self.ore_value(kv, i + 1) * 0.9
        return v

    def descent_need(self, kv):
        n = need_min(kv)
        return n + 120

    # ------------------------------------------------------------ base
    def base_service(self, kv, st, keep_credits=0):
        rig = kv.rig
        if any(rig.cargo):
            return {"type": "sell"}
        if rig.hull < st["hull_cap"] - 5 and rig.credits - keep_credits >= 20:
            if self.last_action.get("item") != "repair":
                missing = st["hull_cap"] - rig.hull
                q = min(missing, (rig.credits - keep_credits) // 2)
                return {"type": "buy", "item": "repair", "qty": q}
        if rig.fuel < st["fuel_cap"] and rig.credits - keep_credits >= 5:
            if self.last_action != {"type": "buy", "item": "refuel"}:
                return {"type": "buy", "item": "refuel"}
        return None

    def base_shop_descent(self, kv, st):
        rig = kv.rig
        if any(rig.cargo):
            return {"type": "sell"}
        cr = rig.credits
        tiers = rig.tiers
        # shield to 2 (mandatory)
        if tiers[3] < 2:
            price = SHIELD_PRICE[tiers[3] + 1]
            if cr >= price:
                return {"type": "buy", "item": "shield"}
            return None
        # refuel first (partial if needed)
        if rig.fuel < st["fuel_cap"] and cr >= 1 and self.last_action.get("item") != "refuel":
            missing = st["fuel_cap"] - rig.fuel
            cost = (missing + 4) // 5
            if cr >= cost:
                return {"type": "buy", "item": "refuel"}
            return {"type": "buy", "item": "refuel", "qty": cr * 5}
        if tiers[3] < 3 and cr >= SHIELD_PRICE[3]:
            return {"type": "buy", "item": "shield"}
        if tiers[3] >= 2:
            if not (rig.bits_owned & 8) and cr >= 210 + 60:
                return {"type": "buy", "item": "auger"}
            a = self.base_service(kv, st)
            if a is not None:
                return a
            cr = rig.credits
            if rig.items[0] < 3 and cr >= 110 + 10:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            # extra tank if descent looks expensive
            est = self.descent_fuel_est(kv)
            have = st["fuel_cap"] + 150 * rig.items[0]
            if have < est * 1.25 + 60 and tiers[0] < 2:
                price = PROF.tier_price[0][tiers[0] + 1]
                if cr >= price + 10:
                    return {"type": "buy", "item": "tank"}
            if rig.items[1] < 1 and cr >= 160 + 150:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
        return None

    # ------------------------------------------------------------ earning
    def go_home(self, kv):
        rig = kv.rig
        mass = C.cargo_mass(rig.cargo)
        cm, ch, risk = self.tile_costs(kv, "earn")
        dist, prev = self.dijkstra((rig.x, rig.y), cm, risk, mass, 300)
        best = None
        for bx in range(12, 20):
            d = dist[0][bx]
            if best is None or d < best[0]:
                best = (d, bx)
        if best is None or best[0] == INF:
            return {"type": "scan"}
        seq = self.path_to(prev, (rig.x, rig.y), (best[1], 0))
        if not seq:
            return {"type": "scan"}
        return {"type": "moves", "seq": seq[:64]}

    def earn(self, kv, st):
        rig = kv.rig
        x, y = rig.x, rig.y
        at_base = st["at_base"]
        mass = st["cargo_mass"]
        cap = st["cargo_cap"]
        if at_base:
            # buy auger first
            if not (rig.bits_owned & 8) and rig.credits >= 210 and not any(rig.cargo):
                return {"type": "buy", "item": "auger"}
            a = self.base_service(kv, st)
            if a is not None:
                return a
            if rig.items[0] < 1 and rig.credits >= 500:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            self.ret_mode = False
        else:
            if self.ret_mode:
                return self.go_home(kv)

        # emergency fuel cell
        if rig.fuel < 25 and rig.items[0] > 0:
            return {"type": "use", "item": "fuel_cell"}

        cm, ch, risk = self.tile_costs(kv, "earn")
        PEN = 150.0 * (100.0 / max(rig.hull, 10)) ** 2
        seen = max(kv.know.dmg_seen)
        hull_thr = max(50, int(1.5 * seen) + 5) if seen > 0 else 50
        # return cost from every tile (hi costs, with current mass + 40kg buffer)
        retd, _ = self.dijkstra((16, 0), ch, risk, mass + 40, 0.0, reverse=True)
        here_ret = retd[y][x]
        margin = 30 + 0.2 * here_ret
        if not at_base and (rig.fuel < here_ret + margin or rig.hull < hull_thr
                            or kv.tick_budget - kv.tick < 300):
            self.ret_mode = True
            return self.go_home(kv)

        # scan if useful
        if y >= 3 and not self.scanned_near(x, y, 5) and rig.fuel > here_ret + margin + 6:
            self.scans.append((x, y))
            return {"type": "scan"}

        dist, prev = self.dijkstra((x, y), cm, risk, mass, PEN)
        disth, _ = self.dijkstra((x, y), ch, risk, mass, 0.0)
        know = kv.know
        tk, ok = know.terrain_k, know.ore_k
        free = cap - mass
        best = None
        for yy in range(1, 70):
            for xx in range(W):
                o = int(ok[yy, xx])
                if not o or tk[yy, xx] == 0 or tk[yy, xx] == 1:
                    continue
                if ORE_MASS[o - 1] > free:
                    continue
                d = dist[yy][xx]
                if d == INF:
                    continue
                if rig.fuel < disth[yy][xx] + retd[yy][xx] + margin:
                    continue
                v = self.ore_value(kv, o)
                sc = v - 1.0 * d
                if sc > 0 and (best is None or sc > best[0]):
                    best = (sc, xx, yy)
        if best is not None:
            seq = self.path_to(prev, (x, y), (best[1], best[2]))
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
        # nothing collectable: if cargo, maybe go home when nearly full
        if free < 20 and any(rig.cargo):
            self.ret_mode = True
            return self.go_home(kv)
        # explore
        ex = self.explore_target(kv, dist, disth, retd, margin)
        if ex is not None:
            seq = self.path_to(prev, (x, y), ex)
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
            if (x, y) == ex:
                self.scans.append((x, y))
                return {"type": "scan"}
        if at_base:
            # nothing to do: force descent
            self.phase = "go_descend"
            return {"type": "scan"} if not any(rig.cargo) else {"type": "sell"}
        self.ret_mode = True
        return self.go_home(kv)

    def chunk(self, kv, seq):
        # cut at a moderate length; shorter when entering unknown terrain
        x, y = kv.rig.x, kv.rig.y
        tk = kv.know.terrain_k
        n = 0
        unk = 0
        for ch in seq:
            dx, dy = C.DIRECTION_OFFSETS[ch]
            x, y = x + dx, y + dy
            n += 1
            if tk[y, x] == 0:
                unk += 1
                if unk >= 3:
                    break
            if n >= 40:
                break
        return seq[:n]

    def explore_target(self, kv, dist, disth, retd, margin):
        rig = kv.rig
        best = None
        tk = kv.know.terrain_k
        gap_known = any(tk[31, gx] not in (0, 9) or tk[30, gx] not in (0, 9) for gx in range(W))
        if not any(dist[32][xx] < INF for xx in range(W)):
            t = self.keel_scout(kv, dist)
            if t is not None and rig.fuel >= disth[t[1]][t[0]] + retd[t[1]][t[0]] + margin + 5:
                return t
        for yy in list(range(5, 70, 4)):
            for xx in (3, 8, 13, 18, 23, 28):
                if self.scanned_near(xx, yy, 6):
                    continue
                d = dist[yy][xx]
                if d == INF:
                    continue
                if rig.fuel < disth[yy][xx] + retd[yy][xx] + margin + 5:
                    continue
                b = band_of(yy)
                des = (25, 45, 110, 0, 0)[b] if b >= 0 else 0
                if not gap_known and 24 <= yy <= 29 and (xx <= 9 or xx >= 22):
                    des += 60
                sc = des - 0.8 * d
                if best is None or sc > best[0]:
                    best = (sc, xx, yy)
        if best is None:
            return None
        return (best[1], best[2])

    # ------------------------------------------------------------ descent
    def descend(self, kv, st):
        rig = kv.rig
        x, y = rig.x, rig.y
        mass = st["cargo_mass"]
        cap = st["cargo_cap"]
        if st["at_base"]:
            a = self.base_shop_descent(kv, st)
            if a is not None:
                return a
        if rig.hull < 45 and rig.items[1] > 0:
            return {"type": "use", "item": "repair_kit"}
        seen = max(kv.know.dmg_seen)
        thr = max(50, int(1.5 * seen) + 5) if seen > 0 else 50
        if (not st["at_base"] and rig.hull < thr and rig.items[1] == 0 and rig.credits >= 60
                and y < 70 and kv.tick_budget - kv.tick > y * 2 + 650 and kv.call_cap - kv.calls > 60):
            self.phase = "go_descend"
            return self.go_home(kv)
        if rig.fuel < 70 and rig.items[0] > 0 and st["fuel_cap"] - rig.fuel >= 140:
            return {"type": "use", "item": "fuel_cell"}
        if rig.fuel < 30 and rig.items[0] > 0 and st["fuel_cap"] - rig.fuel >= 60:
            return {"type": "use", "item": "fuel_cell"}
        cm, ch, risk = self.tile_costs(kv, "descend")
        PEN = 100.0 * (100.0 / max(rig.hull, 10)) ** 2
        if y >= 40 and not self.scanned_near(x, y, 5) and rig.fuel > 30:
            self.scans.append((x, y))
            return {"type": "scan"}
        dist, prev = self.dijkstra((x, y), cm, risk, mass, PEN)
        # to depot
        bestd = None
        for xx in range(W):
            d = dist[H - 1][xx]
            if d < INF and (bestd is None or d < bestd[0]):
                bestd = (d, xx)
        # opportunistic valuable ore (depot value)
        know = kv.know
        tk, ok = know.terrain_k, know.ore_k
        free = cap - mass
        best = None
        if bestd is not None:
            # remaining depot cost from each tile
            dd, _ = self.dijkstra((bestd[1], H - 1), cm, risk, mass + 65, PEN, reverse=True)
            fuel_avail = rig.fuel + 150 * rig.items[0]
            for yy in range(max(72, y - 6), H - 1):
                for xx in range(W):
                    o = int(ok[yy, xx])
                    if not o or tk[yy, xx] in (0, 1):
                        continue
                    if ORE_MASS[o - 1] > free:
                        continue
                    d = dist[yy][xx]
                    if d == INF or dd[yy][xx] == INF:
                        continue
                    extra = d + dd[yy][xx] - bestd[0]
                    if fuel_avail < (d + dd[yy][xx]) * 1.3 + 60:
                        continue
                    v = self.ore_value(kv, o, depot=True)
                    sc = v - 4.0 * max(0.0, extra)
                    if sc > 30 and (best is None or sc > best[0]):
                        best = (sc, xx, yy)
            if kv.tick_budget - kv.tick < 500:
                best = None
        if best is not None:
            seq = self.path_to(prev, (x, y), (best[1], best[2]))
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
        if bestd is not None:
            seq = self.path_to(prev, (x, y), (bestd[1], H - 1))
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
        # no route to depot known: scout keel gaps below
        tgt = self.keel_scout(kv, dist)
        if tgt is not None:
            if tgt == (x, y):
                self.scans.append((x, y))
                return {"type": "scan"}
            seq = self.path_to(prev, (x, y), tgt)
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
        # fallback: deepest reachable tile
        best = None
        for yy in range(H):
            for xx in range(W):
                if dist[yy][xx] < INF:
                    k = (yy, -dist[yy][xx])
                    if best is None or k > best[0]:
                        best = (k, xx, yy)
        if best is not None and (best[1], best[2]) != (x, y):
            seq = self.path_to(prev, (x, y), (best[1], best[2]))
            if seq:
                return {"type": "moves", "seq": self.chunk(kv, seq)}
        self.scans.append((x, y))
        return {"type": "scan"}

    def keel_scout(self, kv, dist):
        tk = kv.know.terrain_k
        # find first keel band that blocks: band whose bottom row has no known passable tile reachable
        for band in ((30, 31), (57,), (98, 99)):
            top, bot = band[0], band[-1]
            below = bot + 1
            if any(dist[below][xx] < INF for xx in range(W)):
                continue
            # need to find gap in this band
            best = None
            for sy in (top - 2, top - 3, top - 1):
                for sx in (5, 26, 3, 8, 23, 28, 1, 30):
                    if self.scanned_near(sx, sy, 3):
                        continue
                    d = dist[sy][sx]
                    if d == INF:
                        continue
                    if best is None or d < best[0]:
                        best = (d, sx, sy)
            if best is not None:
                return (best[1], best[2])
            return None
        return None


def need_min(kv):
    t = kv.rig.tiers[3]
    need = sum(SHIELD_PRICE[i] for i in range(t + 1, 4))
    if not (kv.rig.bits_owned & 8):
        need += 210
    need += 60 + 330
    return need


def make_policy():
    return Policy()
