import heapq

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
N = W * H
INF = 1e9
KEELS = ((30, 31), (57,), (98, 99))
KEEL_ROWS = {30, 31, 57, 98, 99}
ORE_G = "hctaqn"
MASS = C.ORE_MASS
DIRS = (("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U", 0, -1))
HOME_LATTICE = [(16, 9), (16, 21), (16, 38), (16, 49), (6, 50), (26, 50), (16, 63), (6, 64), (26, 64)]
HOME_LATTICE2 = [(6, 22), (26, 22), (6, 38), (26, 38), (6, 10), (26, 10), (11, 44), (21, 44), (11, 56), (21, 56)]
CORE_LATTICE = [(16, 76), (16, 88), (6, 89), (26, 89), (16, 107), (6, 108), (26, 108)]


def skipped_blast_check(pol, y, opened):
    """True when no unopened keel band (above the vent) lies below with unexplored lattice points."""
    for b, o in zip(KEELS[:2], opened[:2]):
        if not o and b[0] > y:
            # only blast once the lattice above this band is exhausted
            for p in HOME_LATTICE:
                if p[1] < b[0] and not pol.scanned(p):
                    return True
            return False
    return True


def heat_level(y):
    if 70 <= y <= 73:
        return 1
    if 74 <= y <= 77:
        return 2
    if 78 <= y <= 81:
        return 3
    return 0


def band_of(y):
    if y <= 17:
        return 0
    if y <= 45:
        return 1
    if y <= 69:
        return 2
    if y <= 81:
        return 3
    return 4


class Policy:
    def reset(self, info):
        self.info = info
        self.scans = set()
        self.core_trip = False
        self.base_done = False
        self.last_sig = None
        self.stuck = 0
        self.trips = 0
        self.empty_trips = 0
        self.was_under = False
        self.trip_start_mass = 0
        self.desperate = 0
        self.trip_hull = 100

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            a = None
        if a is None:
            try:
                st = obs["status"]
                if st["pos"][1] == 0 and st["cargo_mass"] > 0 and st["at_base"]:
                    a = {"type": "sell"}
                else:
                    a = {"type": "moves", "seq": "D"}
            except Exception:
                a = {"type": "scan"}
        return a

    # ------------------------------------------------------------------
    def build(self, keel_pass=False):
        """Entry cost grids from the current knowledge."""
        T, O = self.T, self.O
        bit = self.bit
        code_t = [0] * 12
        code_f = [0] * 12
        for code in range(2, 9):
            slot = C.burn_slot(code)
            code_t[code] = C.BIT_TICKS[bit][slot]
            code_f[code] = C.dig_fuel(self.burn_hi[slot], code, bit)
        for code in (1, 10, 11):
            code_t[code] = 1
            code_f[code] = 1
        band_terr = C.BAND_MIX
        ent_f = [0] * N
        ent_t = [0] * N
        pen = [0.0] * N
        blk = [False] * N
        term = [False] * N
        shield = self.shield
        hzp, hzt = self.hzp, self.hzt
        near = self.near_ore
        for y in range(H):
            lvl = heat_level(y)
            locked = lvl - shield >= 1
            b = band_of(y)
            if y == 0 or y == H - 1:
                uf, ut = 1, 1
            else:
                codes = [c for c, _ in band_terr[b]]
                uf = max(code_f[c] for c in codes)
                ut = max(code_t[c] for c in codes)
            keelrow = y in KEEL_ROWS
            base = y * W
            Ty = T[y]
            Oy = O[y]
            for x in range(W):
                i = base + x
                t = Ty[x]
                if locked:
                    blk[i] = True
                    continue
                if t == 9 or (t == 0 and keelrow):
                    if keel_pass:
                        ent_f[i] = 6
                        ent_t[i] = 6
                    else:
                        blk[i] = True
                    continue
                if t == 0:
                    ent_f[i] = uf
                    ent_t[i] = ut
                    if y >= 4 and 0 < y < H - 1:
                        pen[i] = 2 + y / 25.0
                    continue
                ent_f[i] = code_f[t]
                ent_t[i] = code_t[t]
                if Oy[x]:
                    term[i] = True
                    blk[i] = True  # enabled individually when wanted
                    continue
                if t in (1, 10, 11):
                    continue
                if hzp[y][x] > 0:
                    pen[i] = 1000.0
                elif hzt[y][x] == 0:
                    if y >= 4:
                        pen[i] = 2 + y / 25.0
                        if near[y][x]:
                            pen[i] += 45 if y >= 46 else 20
                else:
                    if near[y][x]:
                        pen[i] = 3.0
        return ent_f, ent_t, pen, blk, term

    def dijk(self, G, sx, sy, mass, reverse=False, sources=None, hazw=1.0):
        ent_f, ent_t, pen, blk, term = G
        dist = [INF] * N
        fu = [0] * N
        tk = [0] * N
        prev = [-1] * N
        pq = []
        if sources is None:
            sources = [sy * W + sx]
        for s in sources:
            dist[s] = 0.0
            pq.append((0.0, s))
        heapq.heapify(pq)
        lift = mass // 80
        liftt = mass // 400
        srcset = set(sources)
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist[i]:
                continue
            if term[i] and i not in srcset:
                continue
            y, x = divmod(i, W)
            if not reverse and y == H - 1 and i not in srcset:
                continue
            for dc, dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                j = ny * W + nx
                if blk[j]:
                    continue
                if reverse:
                    # travelling j -> i : pay entry of i
                    if blk[i]:
                        continue
                    f = ent_f[i]
                    t = ent_t[i]
                    p = pen[i]
                    if dy == 1:  # j is below i, so j->i is up
                        f += lift
                        t += liftt
                else:
                    f = ent_f[j]
                    t = ent_t[j]
                    p = pen[j]
                    if dy == -1:
                        f += lift
                        t += liftt
                nd = d + f + 0.5 * t + p * hazw
                if nd < dist[j]:
                    dist[j] = nd
                    fu[j] = fu[i] + f
                    tk[j] = tk[i] + t
                    prev[j] = i
                    heapq.heappush(pq, (nd, j))
        return dist, fu, tk, prev

    @staticmethod
    def path(prev, src, j):
        seq = []
        cells = []
        while j != src and j != -1:
            i = prev[j]
            if i == -1:
                return None, None
            d = j - i
            seq.append("D" if d == W else "U" if d == -W else "R" if d == 1 else "L")
            cells.append(j)
            j = i
        seq.reverse()
        cells.reverse()
        return "".join(seq), cells

    # ------------------------------------------------------------------
    def keel_open(self, band):
        T = self.T
        rng = range(W) if band[0] > 90 else range(7, 26)
        for x in rng:
            if all(T[r][x] not in (0, 9) for r in band):
                return True
        return False

    def ore_value(self, oid, surface):
        g = ORE_G[oid - 1]
        lo, hi = self.st["prices"][g]
        v = (lo + hi) / 2.0
        if lo != hi:
            v = lo + (hi - lo) * 0.45
        if surface:
            v *= max(40, 100 - 2 * self.st["sold_surface"][g]) / 100.0
        return v

    def wanted(self, oid, y, core):
        m = MASS[oid - 1]
        v = self.ore_value(oid, not core)
        dens = v / m
        if core:
            return dens >= self.core_dens
        return dens >= (2.0 if not self.desperate else 0.3)

    # ------------------------------------------------------------------
    def _act(self, obs):
        kv = decode_obs(obs)
        st = obs["status"]
        self.st = st
        kn = kv.know
        T = kn.terrain_k
        self.T = T.tolist()
        Oarr = np.where(T != 0, kn.ore_k, 0)
        self.O = Oarr.tolist()
        self.hzp = kn.hz_pos.tolist()
        self.hzt = kn.hz_tot.tolist()
        self.burn_hi = kn.burn_hi
        rig = kv.rig
        x, y = rig.x, rig.y
        self.bit = rig.bit_active
        tiers = st["tiers"]
        self.shield = tiers["shield"]
        fuel, hull, credits = st["fuel"], st["hull"], st["credits"]
        mass, cap = st["cargo_mass"], st["cargo_cap"]
        items = st["items"]
        ticks_left = st["tick_budget"] - st["tick"]
        calls_left = st["call_cap"] - st["calls_used"]
        self.core_dens = 6.0

        # ring proximity mask (Chebyshev 2 around ore in shelf / lode rows)
        om = Oarr > 0
        om[:18] = False
        om[70:] = False
        near = np.zeros_like(om)
        if om.any():
            p = np.pad(om, 2)
            for dy in range(5):
                for dx in range(5):
                    near |= p[dy:dy + H, dx:dx + W]
        self.near_ore = near.tolist()

        sig = (x, y, st["tick"], mass, credits, fuel, tuple(items.values()), tuple(tiers.values()))
        if sig == self.last_sig:
            self.stuck += 1
        else:
            self.stuck = 0
        self.last_sig = sig

        opened = [self.keel_open(b) for b in KEELS]
        self.opened = opened

        if y > 0:
            self.base_done = False
            self.was_under = True

        # ---------------- base ----------------
        if st["at_base"] and not self.base_done:
            a = self.base_logic(st, opened, ticks_left, calls_left)
            if a is not None:
                return a
            self.base_done = True
            self.trip_hull = st["hull"]
            self.trips += 1
            self.trip_start_mass = 0

        if self.stuck >= 3:
            # break out of loops
            if self.stuck % 2 == 1 and fuel >= 4:
                self.scans.add((x, y))
                return {"type": "scan"}
            if items["fuel_cell"] and fuel < st["fuel_cap"]:
                return {"type": "use", "item": "fuel_cell"}

        return self.field_logic(st, x, y, opened, ticks_left, calls_left)

    # ------------------------------------------------------------------
    def base_logic(self, st, opened, ticks_left, calls_left):
        credits = st["credits"]
        tiers = st["tiers"]
        items = st["items"]
        fuel, fcap = st["fuel"], st["fuel_cap"]
        hull, hcap = st["hull"], st["hull_cap"]
        if st["cargo_mass"] > 0:
            return {"type": "sell"}
        if self.was_under:
            self.was_under = False
        if hull <= hcap - 8 and credits >= 2:
            want = min(hcap - hull, credits // 2)
            if want > 0:
                return {"type": "buy", "item": "repair", "qty": want}
        owned = st["bits"]["owned"]
        need_ch = sum(1 for o in opened if not o)
        ch = items["charge"]
        refuel_cost = (max(0, fcap - fuel) + 4) // 5
        budget = credits - refuel_cost

        def up(line, tier, price):
            return tiers[line] == tier - 1 and budget >= price

        late = ticks_left < 1100 or calls_left < 130
        # priority list
        if not opened[0] and ch == 0:
            if budget >= 200:
                return {"type": "buy", "item": "charge", "qty": 1}
        elif tiers["tank"] == 0:
            if budget >= 160 + 18:
                return {"type": "buy", "item": "tank"}
        elif late and tiers["shield"] < 3:
            # rush shields
            if budget >= (350, 700, 180)[tiers["shield"]]:
                return {"type": "buy", "item": "shield"}
        elif tiers["hold"] == 0:
            if budget >= 360:
                return {"type": "buy", "item": "hold"}
        elif tiers["hold"] == 1:
            if budget >= 240:
                return {"type": "buy", "item": "hold"}
        elif tiers["tank"] == 1:
            if budget >= 200 + 30:
                return {"type": "buy", "item": "tank"}
        elif not opened[1] and ch == 0 and tiers["shield"] < 3:
            if budget >= 200:
                return {"type": "buy", "item": "charge", "qty": 1}
        elif tiers["shield"] < 3:
            if budget >= (350, 700, 180)[tiers["shield"]]:
                return {"type": "buy", "item": "shield"}
        else:
            # core kit
            if "auger" in owned and st["bits"]["active"] != "auger":
                return {"type": "switch_bit", "bit": "auger"}
            need_fu = self.depot_need(st) + 70
            have_fu = fcap + 150 * items["fuel_cell"]
            if ch < need_ch:
                if budget >= 200:
                    return {"type": "buy", "item": "charge", "qty": 1}
            elif "auger" not in owned and budget >= 210 and (self.core_visits == 0 or have_fu < need_fu):
                return {"type": "buy", "item": "auger"}
            elif have_fu < need_fu and items["fuel_cell"] < 3:
                if budget >= 110:
                    return {"type": "buy", "item": "fuel_cell", "qty": 1}
            elif have_fu < need_fu and tiers["tank"] < 4:
                if budget >= (0, 160, 200, 280, 580)[tiers["tank"] + 1] + 60:
                    return {"type": "buy", "item": "tank"}
            elif tiers["hold"] == 2 and budget >= 330 + 300 and self.core_visits > 0:
                return {"type": "buy", "item": "hold"}
            elif tiers["hold"] == 3 and budget >= 650 + 300 and self.core_visits > 0:
                return {"type": "buy", "item": "hold"}
            elif items["recall"] < 1 and budget >= 220 and self.want_recall(ticks_left, calls_left):
                return {"type": "buy", "item": "recall", "qty": 1}
            elif items["repair_kit"] < 1 and budget >= 160 + 150:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            elif items["fuel_cell"] < 2 and budget >= 110 + 300:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
        if st["bits"]["active"] != "auger" and "auger" in owned and tiers["shield"] >= 3:
            return {"type": "switch_bit", "bit": "auger"}
        if fuel < fcap and credits >= 1:
            amt = min(fcap - fuel, credits * 5)
            if amt > 0:
                return {"type": "buy", "item": "refuel", "qty": int(amt)}
        # decide trip type
        self.core_trip = tiers["shield"] >= 3 and items["charge"] >= need_ch
        if self.core_trip:
            need_fu = self.depot_need(st) + 70
            have_fu = st["fuel"] + 150 * items["fuel_cell"]
            if have_fu < need_fu and not (late or self.empty_trips >= 2 or self.force_core):
                self.core_trip = False
        if not self.core_trip:
            if credits == self.last_base_credits:
                self.empty_trips += 1
            self.last_base_credits = credits
        if self.core_trip:
            self.core_visits += 1
        return None

    core_visits = 0
    force_core = False
    last_base_credits = -1

    def depot_need(self, st):
        Gx = self.build(keel_pass=True)
        sources = [(H - 1) * W + xx for xx in range(W)]
        xd, xfu, xtk, xprev = self.dijk(Gx, 0, 0, 0, reverse=True, sources=sources, hazw=0.0)
        j = st["pos"][1] * W + st["pos"][0]
        return xfu[j] if xd[j] < INF else 900

    def want_recall(self, ticks_left, calls_left):
        if ticks_left < 900 or calls_left < 110:
            return False
        if self.core_visits == 0:
            return True
        return self.remaining_rich() >= 1 or self.unscanned_core() >= 2

    def remaining_rich(self):
        O = self.O
        n = 0
        for yy in range(70, H - 1):
            row = O[yy]
            lvl = heat_level(yy)
            for xx in range(W):
                o = row[xx]
                if o and self.wanted(o, yy, True) and lvl <= self.shield:
                    n += 1
        return n

    def unscanned_core(self):
        return sum(1 for p in CORE_LATTICE if not self.scanned(p))

    def scanned(self, p):
        px, py = p
        for sx, sy in self.scans:
            if (sx - px) ** 2 + (sy - py) ** 2 <= 16:
                return True
        return False

    # ------------------------------------------------------------------
    def field_logic(self, st, x, y, opened, ticks_left, calls_left):
        tiers = st["tiers"]
        items = st["items"]
        fuel, hull = st["fuel"], st["hull"]
        mass, cap = st["cargo_mass"], st["cargo_cap"]
        core = self.core_trip
        src = y * W + x
        G = self.build()
        ent_f, ent_t, pen, blk, term = G
        O = self.O

        # ---- exit estimate (reverse dijkstra) ----
        exit_mass = min(cap, mass + 80)
        if core:
            Gx = self.build(keel_pass=True)
            sources = [(H - 1) * W + xx for xx in range(W)]
        else:
            Gx = G
            sources = [xx for xx in range(12, 20)]
        # allow ore tiles as leaf nodes in the exit search
        gx_blk = list(Gx[3])
        Gx = (Gx[0], Gx[1], Gx[2], gx_blk, Gx[4])
        xd, xfu, xtk, xprev = self.dijk(Gx, 0, 0, exit_mass, reverse=True, sources=sources, hazw=0.3)
        # exit cost from ore tiles: min over neighbours
        cells = items["fuel_cell"]
        fuel_eff = fuel + 150 * cells
        margin = 12 if not core else 20
        time_res = 90 if core else 0

        def exit_fu(j):
            if xd[j] < INF:
                return xfu[j], xtk[j]
            jy, jx = divmod(j, W)
            best = None
            for dc, dx, dy in DIRS:
                nx, ny = jx + dx, jy + dy
                if 0 <= nx < W and 0 <= ny < H:
                    k = ny * W + nx
                    if xd[k] < INF:
                        f = xfu[k] + Gx[0][k] + (exit_mass // 80 if dy == -1 else 0)
                        t = xtk[k] + Gx[1][k]
                        if best is None or f < best[0]:
                            best = (f, t)
            return best if best else (INF, INF)

        here_exit = exit_fu(src)
        # reserve: in home mode we still need a full final descent later
        tick_reserve = 40 if core else 750
        call_reserve = 12 if core else 85
        must_exit = False
        if ticks_left - here_exit[1] < tick_reserve + 60 or calls_left < call_reserve + 8:
            must_exit = True
        if hull < (32 if core else 38) and (core or hull < self.trip_hull):
            if items["repair_kit"] and hull <= st["hull_cap"] - 60:
                return {"type": "use", "item": "repair_kit"}
            must_exit = True
        elif core and items["repair_kit"] and hull <= min(45, st["hull_cap"] - 70):
            return {"type": "use", "item": "repair_kit"}
        if fuel < here_exit[0] + margin and cells and fuel <= st["fuel_cap"] - 150:
            return {"type": "use", "item": "fuel_cell"}
        if fuel_eff < here_exit[0] + margin:
            must_exit = True

        # ---- mining candidates ----
        if not must_exit:
            a = self.plan_mining(G, exit_fu, x, y, mass, cap, fuel_eff - margin, ticks_left - tick_reserve,
                                 core, fuel)
            if a is not None:
                return a

        full = cap - mass < 12 or (core and cap - mass < 40 and self.remaining_fit(mass, cap) == 0)
        # ---- exploration ----
        if not must_exit and not full and calls_left > call_reserve + 25:
            a = self.explore(G, exit_fu, x, y, mass, fuel_eff - margin, ticks_left - tick_reserve, core, opened,
                             items, fuel)
            if a is not None:
                return a

        # ---- exit ----
        if core:
            return self.go_depot(G, x, y, mass, st, items, opened, ticks_left, calls_left)
        return self.go_home(G, x, y, mass, st, items, fuel)

    def remaining_fit(self, mass, cap):
        n = 0
        for yy in range(70, H - 1):
            row = self.O[yy]
            for xx in range(W):
                o = row[xx]
                if o and MASS[o - 1] + mass <= cap and self.wanted(o, yy, True) and heat_level(yy) <= self.shield:
                    n += 1
        return n

    # ------------------------------------------------------------------
    def safe_cut(self, seq, cells, x, y):
        """Truncate before the first unscanned solid tile (so that we scan first)."""
        T, hzt, O = self.T, self.hzt, self.O
        out = 0
        for k, j in enumerate(cells):
            jy, jx = divmod(j, W)
            t = T[jy][jx]
            solid = t not in (1, 10, 11)
            if solid and jy >= 4 and jy < H - 1 and hzt[jy][jx] == 0 and not (t != 0 and O[jy][jx]):
                break
            out = k + 1
        return seq[:out]

    def moves_or_scan(self, seq, cells, x, y, fuel):
        cut = self.safe_cut(seq, cells, x, y)
        if cut:
            return {"type": "moves", "seq": cut[:64]}
        if (x, y) not in self.scans and fuel >= 4 + 8:
            self.scans.add((x, y))
            return {"type": "scan"}
        # already scanned here: step on
        n = 1
        return {"type": "moves", "seq": seq[:n]}

    def plan_mining(self, G, exit_fu, x, y, mass, cap, fuel_avail, ticks_avail, core, fuel):
        ent_f, ent_t, pen, blk, term = G
        O = self.O
        src = y * W + x
        # enable wanted ores
        cand = []
        for yy in range(1, H - 1):
            row = O[yy]
            lvl = heat_level(yy)
            for xx in range(W):
                o = row[xx]
                if not o:
                    continue
                if lvl > self.shield:
                    continue
                if MASS[o - 1] + mass > cap:
                    continue
                if not self.wanted(o, yy, core):
                    continue
                if core and yy < 60:
                    continue
                cand.append(yy * W + xx)
        if not cand:
            return None
        for j in cand:
            blk[j] = False
        dist, fu, tk, prev = self.dijk(G, x, y, mass)
        best = None
        maxcost = 400 if core else 260
        if self.desperate:
            maxcost = 420
        for j in cand:
            d = dist[j]
            if d >= maxcost:
                continue
            jy, jx = divmod(j, W)
            o = O[jy][jx]
            ef, et = exit_fu(j)
            if fu[j] + ef > fuel_avail:
                continue
            if tk[j] + et > ticks_avail:
                continue
            v = self.ore_value(o, not core)
            score = v / (d + 12.0)
            if best is None or score > best[0]:
                best = (score, j)
        for j in cand:
            blk[j] = True
        if best is None:
            return None
        j = best[1]
        for jj in cand:
            blk[jj] = False
        seq, cells = self.path(prev, src, j)
        for jj in cand:
            blk[jj] = True
        if not seq:
            return None
        # greedy chain: continue to adjacent wanted ores of the same blob
        cur = j
        curmass = mass + MASS[O[j // W][j % W] - 1]
        taken = {j}
        usedf = fu[j]
        full_seq = seq
        full_cells = list(cells)
        candset = set(cand)
        for _ in range(12):
            cy, cx = divmod(cur, W)
            nxt = None
            for dc, dx, dy in DIRS:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < W and 0 < ny < H - 1):
                    continue
                k = ny * W + nx
                if k in candset and k not in taken:
                    o = O[ny][nx]
                    if curmass + MASS[o - 1] > cap:
                        continue
                    f = ent_f[k] + (curmass // 80 if dy == -1 else 0)
                    ef, et = exit_fu(k)
                    if usedf + f + ef + (curmass // 80) * 3 > fuel_avail:
                        continue
                    nxt = (k, dc, f, o)
                    break
            if nxt is None:
                break
            k, dc, f, o = nxt
            full_seq += dc
            full_cells.append(k)
            taken.add(k)
            usedf += f
            curmass += MASS[o - 1]
            cur = k
        return self.moves_or_scan(full_seq, full_cells, x, y, fuel)

    def explore(self, G, exit_fu, x, y, mass, fuel_avail, ticks_avail, core, opened, items, fuel):
        src = y * W + x
        lattice = CORE_LATTICE if core else (HOME_LATTICE + HOME_LATTICE2 if self.desperate else HOME_LATTICE)
        pts = [p for p in lattice if not self.scanned(p)]
        if core:
            if self.remaining_known_none_and_scanned():
                pass
        else:
            # do not explore deeper than needed on first trips with a small hold
            pass
        if not pts:
            if core:
                return None
            return None
        dist, fu, tk, prev = self.dijk(G, x, y, mass)
        best = None
        unreachable = []
        skipped = 0
        for p in pts:
            j = p[1] * W + p[0]
            if G[3][j]:
                # blocked tile (ore / keel) - try neighbours
                alt = None
                for dc, dx, dy in DIRS:
                    k = (p[1] + dy) * W + p[0] + dx
                    if not G[3][k] and dist[k] < INF:
                        alt = k
                        break
                if alt is None:
                    unreachable.append(p)
                    continue
                j = alt
            if dist[j] >= INF:
                unreachable.append(p)
                continue
            if dist[j] >= 900:
                self.scans.add(p)
                continue
            ef, et = exit_fu(j)
            if fu[j] + 4 + ef > fuel_avail or tk[j] + 3 + et > ticks_avail:
                skipped += 1
                continue
            d = dist[j]
            if core and p[1] < y - 6:
                continue
            if best is None or d < best[0]:
                best = (d, j, p)
        if not core and items["charge"] > 0 and not skipped_blast_check(self, y, opened):
            a = self.blast_next(G, x, y, mass, opened, fuel, exit_fu=exit_fu, fuel_avail=fuel_avail, core=core)
            if a is not None:
                return a
        if best is not None:
            d, j, p = best
            if j == src:
                self.scans.add((x, y))
                self.scans.add(p)
                return {"type": "scan"}
            seq, cells = self.path(prev, src, j)
            if not seq:
                self.scans.add(p)
                return None
            a = self.moves_or_scan(seq, cells, x, y, fuel)
            if a["type"] == "moves" and len(a["seq"]) > 10:
                a["seq"] = a["seq"][:10]
            return a
        if unreachable and items["charge"] > 0 and not skipped:
            return self.blast_next(G, x, y, mass, opened, fuel, exit_fu=exit_fu, fuel_avail=fuel_avail,
                                   core=core)
        return None

    def remaining_known_none_and_scanned(self):
        return False

    def blast_next(self, G, x, y, mass, opened, fuel, exit_fu=None, fuel_avail=None, core=True):
        """Go to above the first unopened keel band below us and blast."""
        src = y * W + x
        band = None
        for b, o in zip(KEELS, opened):
            if not o and b[0] > y:
                band = b
                break
        if band is None:
            return None
        ry = band[0] - 1
        if (x, y) == (x, ry):
            pass
        dist, fu, tk, prev = self.dijk(G, x, y, mass)
        best = None
        for xx in range(2, W - 2):
            j = ry * W + xx
            if dist[j] >= INF:
                continue
            # avoid blasting ore
            bad = 0
            for yy in range(ry, ry + 3):
                for x2 in range(xx - 1, xx + 2):
                    if self.O[yy][x2]:
                        bad += 1
            d = dist[j] + 80 * bad + abs(xx - 16) * 0.5
            if best is None or d < best[0]:
                best = (d, j)
        if best is None:
            return None
        j = best[1]
        if exit_fu is not None:
            ef, et = exit_fu(j)
            extra = 0 if core else 40
            if fu[j] + ef + extra > fuel_avail:
                return None
        if j == src:
            return {"type": "use", "item": "charge", "dir": "D"}
        seq, cells = self.path(prev, src, j)
        if not seq:
            return None
        return self.moves_or_scan(seq, cells, x, y, fuel)

    def go_home(self, G, x, y, mass, st, items, fuel):
        src = y * W + x
        if y == 0 and 12 <= x <= 19:
            # at base with nothing to do: force a new base pass
            self.base_done = False
            self.empty_trips += 1
            self.desperate += 1
            if self.desperate >= 3 and st["tiers"]["shield"] >= 3:
                self.force_core = True
            if (x, y) not in self.scans and fuel >= 4:
                self.scans.add((x, y))
                return {"type": "scan"}
            return {"type": "moves", "seq": "L" if x > 12 else "R"}
        dist, fu, tk, prev = self.dijk(G, x, y, mass, hazw=1.0)
        best = None
        for xx in range(12, 20):
            if dist[xx] < INF and (best is None or dist[xx] < best[0]):
                best = (dist[xx], xx)
        if best is None:
            return None
        j = best[1]
        need = fu[j]
        if need > fuel:
            if items["fuel_cell"] and fuel <= st["fuel_cap"] - 100:
                return {"type": "use", "item": "fuel_cell"}
            if items["recall"]:
                return {"type": "use", "item": "recall"}
            if mass >= 80:
                # drop the cheapest (per kg) units to reduce lift
                return self.jettison_some(st)
        seq, cells = self.path(prev, src, j)
        if not seq:
            return None
        return {"type": "moves", "seq": seq[:64]}

    def jettison_some(self, st):
        cargo = st["cargo"]
        best = None
        for i, g in enumerate(ORE_G):
            if cargo[g] > 0:
                dens = self.ore_value(i + 1, True) / MASS[i]
                if best is None or dens < best[0]:
                    best = (dens, g)
        if best is None:
            return None
        g = best[1]
        n = max(1, min(cargo[g], 80 // MASS[ORE_G.index(g)] + 1))
        return {"type": "jettison", "items": {g: n}}

    def cargo_value(self, st, surface=True):
        tot = 0.0
        for i, g in enumerate(ORE_G):
            n = st["cargo"][g]
            if not n:
                continue
            lo, hi = st["prices"][g]
            p = (lo + hi) / 2.0
            sold = st["sold_surface"][g] if surface else 0
            for k in range(n):
                tot += p * max(40, 100 - 2 * (sold + k)) / 100.0
        return tot

    def go_depot(self, G, x, y, mass, st, items, opened, ticks_left, calls_left):
        src = y * W + x
        fuel = st["fuel"]
        # recall decision
        if items["recall"] and y >= 70 and ticks_left >= 650 and calls_left >= 75:
            val = self.cargo_value(st, True)
            rem = self.remaining_rich()
            uns = self.unscanned_core()
            if val >= 700 and (rem >= 1 or uns >= 2):
                return {"type": "use", "item": "recall"}
        dist, fu, tk, prev = self.dijk(G, x, y, mass)
        best = None
        for xx in range(W):
            j = (H - 1) * W + xx
            if dist[j] < INF and (best is None or dist[j] < best[0]):
                best = (dist[j], j)
        if best is None:
            a = self.blast_next(G, x, y, mass, opened, fuel)
            if a is not None:
                return a
            return None
        j = best[1]
        if fu[j] > fuel:
            if items["fuel_cell"] and fuel <= st["fuel_cap"] - 120:
                return {"type": "use", "item": "fuel_cell"}
        seq, cells = self.path(prev, src, j)
        if not seq:
            return None
        if calls_left < 14 or ticks_left - tk[j] < 30:
            return {"type": "moves", "seq": seq[:64]}
        return self.moves_or_scan(seq, cells, x, y, fuel)


def make_policy():
    return Policy()
