import heapq
import numpy as np

W, H = 32, 120
N = W * H
INF = 1e18
GLY = {g: i for i, g in enumerate("~.:=#%^&;X$_")}
ORES = "hctaqn"
ORE_MASS = (0, 65, 20, 12, 25, 18, 40)
BIT_TICKS = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6), (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))
BIT_FUEL = ((100,) * 6, (100, 75, 125, 150, 150, 150), (125, 125, 135, 135, 140, 140), (50,) * 6)
BITS = ("stock", "comb", "punch", "auger")
BAND_TERR = ((1, 17, (2, 3)), (18, 45, (2, 3, 4)), (46, 69, (3, 4, 5)), (70, 81, (6,)), (82, 118, (5, 7)))
KEEL_ROWS = (30, 31, 57, 98, 99)
KEEL_BANDS = ((30, 31), (57, 57), (98, 99))
HOLD_VAL = (100, 140, 420, 550, 680)
HOLD_PRICE = (0, 360, 240, 330, 650)
SHIELD_PRICE = (0, 350, 700, 180, 220)
TANK_VAL = (300, 390, 540, 780, 1100)
DIRS = (("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U", 0, -1))
SCAN_R = (7, 9, 11, 13, 15)


def heat_level(y):
    if 70 <= y <= 73:
        return 1
    if 74 <= y <= 77:
        return 2
    if 78 <= y <= 81:
        return 3
    return 0


def band_of(y):
    for lo, hi, t in BAND_TERR:
        if lo <= y <= hi:
            return t
    return ()


class Policy:
    def reset(self, info):
        self.info = info
        self.mode = "earn"
        self.scanned = set()
        self.last_sig = None
        self.stuck = 0
        self.finish = False
        self.debug = False
        self.cycles = 0
        self.poor = False
        self.returning = False
        self.been_core = False
        self.commit_all = False

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception as e:  # never crash
            if self.debug:
                raise
            a = self._fallback(obs)
        return a

    def _fallback(self, obs):
        try:
            st = obs["status"]
            x, y = st["pos"]
            if y < H - 1:
                return {"type": "moves", "seq": "D"}
        except Exception:
            pass
        return {"type": "scan"}

    # ------------------------------------------------------------------
    def _parse(self, obs):
        st = obs["status"]
        self.st = st
        T = [GLY[ch] for row in obs["known_terrain"] for ch in row]
        ore = [0] * N
        for x, y, g in obs["ores"]:
            ore[y * W + x] = ORES.index(g) + 1
        hzt = [0] * N
        for key, counts in obs["scan_tot"].items():
            yy = int(key)
            hzt[yy * W:(yy + 1) * W] = counts
        hzp = [0] * N
        for x, y, p, n in obs["hz"]:
            hzp[y * W + x] = p
        self.T, self.ore, self.hzt, self.hzp = T, ore, hzt, hzp
        self.x, self.y = st["pos"]
        self.pos = self.y * W + self.x
        self.fuel = st["fuel"]
        self.hull = st["hull"]
        self.cr = st["credits"]
        self.mass = st["cargo_mass"]
        self.cap = st["cargo_cap"]
        self.tiers = st["tiers"]
        self.items = st["items"]
        self.bit = BITS.index(st["bits"]["active"])
        self.owned = st["bits"]["owned"]
        self.tick = st["tick"]
        self.tleft = st["tick_budget"] - st["tick"]
        self.cleft = st["call_cap"] - st["calls_used"]
        self.shield = self.tiers["shield"]
        self.cellfu = 150 * self.items["fuel_cell"] if self.shield >= 3 else 0
        self.pmid = [0] + [(st["prices"][g][0] + st["prices"][g][1]) / 2 for g in ORES]
        self.burn_hi = [st["burn"][g][1] for g in ":=#%^&"]
        self.burn_lo = [st["burn"][g][0] for g in ":=#%^&"]

    def _costs(self):
        T, ore, hzt, hzp = self.T, self.ore, self.hzt, self.hzp
        bit = self.bit
        free = self.cap - self.mass
        deep = self.mode == "deep"
        tk = [1] * N
        fh = [1] * N
        g = [0.0] * N
        blocked = [False] * N
        risk = [0.0] * N
        needscan = [False] * N
        ukeel = [False] * N
        hullf = 300 if self.hull > 70 else (1200 if self.hull > 45 else 3000)
        # ring prior near ore
        oremask = np.array(ore, dtype=np.int16).reshape(H, W) > 0
        pad = np.pad(oremask, 2)
        near = np.zeros((H, W), dtype=bool)
        for dy in range(5):
            for dx in range(5):
                near |= pad[dy:dy + H, dx:dx + W]
        near = near.ravel().tolist()
        # per-terrain dig cost for current bit
        dt = {}
        for t in range(2, 9):
            s = 0 if t == 8 else t - 2
            dt[t] = (BIT_TICKS[bit][s], (self.burn_hi[s] * BIT_FUEL[bit][s] + 99) // 100,
                     ((self.burn_hi[s] + self.burn_lo[s]) / 2 * BIT_FUEL[bit][s]) / 100)
        unk = {}
        for lo, hi, terr in BAND_TERR:
            c = (max(dt[t][0] for t in terr), max(dt[t][1] for t in terr), max(dt[t][2] for t in terr))
            for y in range(lo, hi + 1):
                unk[y] = c
        wanted = self._wanted()
        for i in range(N):
            t = T[i]
            y = i // W
            if t == 9:
                blocked[i] = True
                continue
            if heat_level(y) > self.shield:
                blocked[i] = True
                continue
            if t == 1 or t == 10 or t == 11:
                g[i] = 1.5
                continue
            if t == 0:
                if y in KEEL_ROWS:
                    xx = i % W
                    if 1 <= xx <= 10 or 22 <= xx <= 30:
                        ukeel[i] = True
                        a, b, c = dt[4]
                        tk[i], fh[i] = a, b
                        g[i] = 120.0
                    else:
                        blocked[i] = True
                    continue
                if y == 0 or y == H - 1:
                    g[i] = 1.5
                    continue
                a, b, c = unk[y]
                tk[i], fh[i] = a, b
                p = 0.0
                if y >= 4 and not (70 <= y <= 81):
                    p = (3300 + 18700 * y / 119) / 1e6 * 1.3
                    needscan[i] = True
                risk[i] = p
                g[i] = c + 0.5 * a + p * 300 + 1.0
                continue
            a, b, c = dt[t]
            tk[i], fh[i] = a, b
            o = ore[i]
            if o:
                if ORE_MASS[o] > free or (o not in wanted) or (deep and o == 6 and y < 82 and (not self.been_core or self.y >= 70)):
                    blocked[i] = True
                g[i] = c + 0.5 * a
                continue
            p = 0.0
            if t != 8 and y >= 4 and not (70 <= y <= 81):
                p = (3300 + 18700 * y / 119) / 1e6 * 1.3
                if near[i]:
                    if 46 <= y <= 69:
                        p = 0.45
                    elif 18 <= y <= 45:
                        p = 0.2
                n = hzt[i]
                if n == 0:
                    needscan[i] = True
                else:
                    k = hzp[i]
                    odds = p / (1 - p) * (47.5 ** k) * (0.051 ** (n - k))
                    p = odds / (1 + odds)
            risk[i] = p
            g[i] = c + 0.5 * a + p * hullf
        self.ukeel = ukeel
        self.blocked_strict = [blocked[i] or ukeel[i] for i in range(N)]
        self.tk, self.fh, self.g, self.blocked, self.risk, self.needscan = tk, fh, g, blocked, risk, needscan

    def _wanted(self):
        if self.mode == "deep":
            return (1, 6)
        return (1, 2, 3, 4, 5, 6)

    def _dij(self, srcs, cost, lift, reverse=False, extra=None, blocked=None):
        dist = [INF] * N
        prev = [-1] * N
        ex = [0] * N
        heap = []
        for s in srcs:
            dist[s] = 0
            heap.append((0, s))
        heapq.heapify(heap)
        if blocked is None:
            blocked = self.blocked
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, u = pop(heap)
            if d > dist[u]:
                continue
            ux = u % W
            for v, up in ((u + W, False), (u - 1, False), (u + 1, False), (u - W, True)):
                if v < 0 or v >= N:
                    continue
                if (v == u - 1 and ux == 0) or (v == u + 1 and ux == W - 1):
                    continue
                if blocked[v]:
                    continue
                if reverse:
                    # move v -> u ; up if u above v
                    nd = d + cost[u] + (lift if v == u + W else 0)
                else:
                    nd = d + cost[v] + (lift if up else 0)
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    if extra is not None:
                        ex[v] = ex[u] + (extra[u] if reverse else extra[v])
                    push(heap, (nd, v))
        return dist, prev, ex

    def _seq_to(self, prev, target):
        path = []
        v = target
        while prev[v] != -1:
            u = prev[v]
            d = v - u
            path.append("D" if d == W else "U" if d == -W else "R" if d == 1 else "L")
            v = u
        path.reverse()
        return "".join(path)

    def _seq_rev(self, prev, start):
        # prev from reverse dijkstra: prev[v] = next tile toward target
        path = []
        v = start
        while prev[v] != -1:
            u = prev[v]
            d = u - v
            path.append("D" if d == W else "U" if d == -W else "R" if d == 1 else "L")
            v = u
        return "".join(path)

    # ------------------------------------------------------------------
    def _emit(self, seq, rush=False, check_fuel=True):
        """simulate and truncate seq; returns action or None"""
        if not seq:
            return None
        pos = self.pos
        mass = self.mass
        fuel = self.fuel
        out = []
        marg = 12
        for k, ch in enumerate(seq[:64]):
            v = pos + (W if ch == "D" else -W if ch == "U" else 1 if ch == "R" else -1)
            if self.blocked[v] and self.T[v] == 9:
                break
            if self.ukeel[v]:
                if k == 0 and (self.x, self.y) not in self.scanned and self.fuel > 8:
                    return {"type": "scan"}
                break
            o = self.ore[v] if self.T[v] not in (0, 1) else 0
            if o and mass + ORE_MASS[o] > self.cap:
                break
            if self.needscan[v] and not rush:
                if k == 0:
                    if (self.x, self.y) not in self.scanned and self.fuel > 8:
                        return {"type": "scan"}
                    # scanned here already; step anyway
                else:
                    break
            f = self.fh[v] + (mass // 80 if ch == "U" else 0)
            nf = fuel - f
            if check_fuel:
                td = self.tod[v]
                if td >= INF:
                    td = self.todL[v] + 60
                need = min(self.tob[v], td)
                if nf + self.cellfu < need * 1.15 + marg + 8:
                    break
            if nf < 0:
                break
            fuel = nf
            if o:
                mass += ORE_MASS[o]
            out.append(ch)
            pos = v
        if not out:
            return None
        return {"type": "moves", "seq": "".join(out)}

    # ------------------------------------------------------------------
    def _act(self, obs):
        self._parse(obs)
        st = self.st
        sig = (self.pos, self.tick, self.cr, self.fuel, self.mass, tuple(sorted(self.items.items())),
               tuple(sorted(self.tiers.items())), len(self.owned), self.bit)
        if sig == self.last_sig:
            self.stuck += 1
        else:
            self.stuck = 0
        self.last_sig = sig
        lr = obs.get("last_receipt") or {}
        if lr.get("action") == "scan" and lr.get("ok"):
            pass
        if self.y >= 82:
            self.been_core = True
        self.mode = "deep" if (self.shield >= 3 and not self.poor) else "earn"
        if st["at_base"]:
            self.returning = False
        self._costs()
        a = self._decide(obs)
        if a is None:
            a = {"type": "scan"}
        if a.get("type") == "scan":
            self.scanned.add((self.x, self.y))
        if self.stuck >= 2:
            # break loops
            alt = self._unstick()
            if alt is not None:
                a = alt
        if self.debug:
            print("   ", self.mode, a)
        return a

    def _unstick(self):
        if self.stuck >= 6 and self.mass > 0 and not self.st["at_base"]:
            for g in ORES[::-1]:
                if self.st["cargo"][g] > 0 and g != "h":
                    return {"type": "jettison", "items": {g: 1}}
        if (self.x, self.y) not in self.scanned and self.fuel > 8:
            self.scanned.add((self.x, self.y))
            return {"type": "scan"}
        # try any single legal move, prefer toward goal
        order = "DLRU" if self.mode == "deep" else "ULRD"
        order = order[self.stuck % 4:] + order[:self.stuck % 4]
        for ch in order:
            v = self.pos + (W if ch == "D" else -W if ch == "U" else 1 if ch == "R" else -1)
            if v < 0 or v >= N:
                continue
            if ch == "L" and self.x == 0 or ch == "R" and self.x == W - 1:
                continue
            if self.blocked[v]:
                continue
            return {"type": "moves", "seq": ch}
        return None

    # ------------------------------------------------------------------
    def _reverse_maps(self):
        if self.mode == "earn":
            lift = self.cap // 80
        else:
            lift = min(self.cap, self.mass + 65) // 80
        base = [i for i in range(12, 20)]
        self.tob, self.tob_prev, self.tob_t = self._dij(base, self.fh, lift, reverse=True, extra=self.tk, blocked=self.blocked_strict)
        depot = [(H - 1) * W + x for x in range(W)]
        self.tod, self.tod_prev, self.tod_t = self._dij(depot, self.fh, lift, reverse=True, extra=self.tk, blocked=self.blocked_strict)
        if self.tod[self.pos] >= INF:
            self.todL, _, self.todL_t = self._dij(depot, self.fh, lift, reverse=True, extra=self.tk)
        else:
            self.todL, self.todL_t = self.tod, self.tod_t

    def _decide(self, obs):
        st = self.st
        self._reverse_maps()
        at_base = st["at_base"]
        # generic safety: repair kit / fuel cell
        if not at_base:
            if self.items["repair_kit"] > 0 and self.hull <= 56 and st["hull_cap"] - self.hull >= 40:
                return {"type": "use", "item": "repair_kit"}
        if self.mode == "earn":
            return self._earn(at_base)
        return self._deep(at_base)

    # ------------------------------------------------------------------
    def _go_base(self):
        if self.tob[self.pos] >= INF:
            return None
        seq = self._seq_rev(self.tob_prev, self.pos)
        # prefer risk-aware path if fuel allows
        dist, prev, _ = self._dij([self.pos], self.g, self.mass // 80, blocked=self.blocked_strict)
        best = min(range(12, 20), key=lambda i: dist[i])
        if dist[best] < INF:
            seq2 = self._seq_to(prev, best)
            fu = self._fuel_of(seq2)
            if fu * 1.1 + 25 <= self.fuel:
                seq = seq2
        return self._emit(seq, rush=False, check_fuel=False) or self._emit(seq, rush=True, check_fuel=False)

    def _fuel_of(self, seq):
        pos = self.pos
        f = 0
        lift = self.mass // 80
        for ch in seq:
            pos += (W if ch == "D" else -W if ch == "U" else 1 if ch == "R" else -1)
            f += self.fh[pos] + (lift if ch == "U" else 0)
        return f

    def _go_depot(self, rush, commit=False):
        if self.tod[self.pos] >= INF:
            dist, prev, _ = self._dij([self.pos], self.g, self.mass // 80)
            best = min(range((H - 1) * W, N), key=lambda i: dist[i])
            if dist[best] >= INF:
                return None
            seq = self._seq_to(prev, best)
            a = self._keel_redirect(seq, dist, prev, check_fuel=not commit)
            if a == "fuel":
                return None
            if a is None:
                a = self._emit(seq, rush=rush, check_fuel=not commit)
            return a
        dist, prev, _ = self._dij([self.pos], self.g, self.mass // 80, blocked=self.blocked_strict)
        seq = None
        have = self.fuel + self.cellfu
        if have < self.tod[self.pos] * 1.25 + 30:
            rush = True
        if not rush:
            best = min(range((H - 1) * W, N), key=lambda i: dist[i])
            if dist[best] < INF:
                seq2 = self._seq_to(prev, best)
                if self._fuel_of(seq2) * 1.2 + 30 <= have:
                    seq = seq2
        if seq is None:
            seq = self._seq_rev(self.tod_prev, self.pos)
        return self._emit(seq, rush=rush, check_fuel=False) or self._emit(seq, rush=True, check_fuel=False)

    def _explore_gain(self, wrow):
        T = np.array(self.T, dtype=np.int16).reshape(H, W)
        U = (T == 0).astype(np.float64) * np.array(wrow)[:, None]
        r = SCAN_R[self.tiers["scanner"]]
        P = np.pad(U, r)
        gain = np.zeros((H, W))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    gain += P[r + dy:r + dy + H, r + dx:r + dx + W]
        return gain.ravel().tolist()

    def _keel_scan_target(self, dist):
        # find first keel band that blocks progress; return scan target idx
        for top, bot in KEEL_BANDS:
            if self.y > bot:
                continue
            below = (bot + 1) * W
            if any(dist[below + x] < INF for x in range(W)):
                continue
            for sx in (5, 26, 10, 21, 2, 29, 15):
                for sy in (top - 3, top - 2, top - 4):
                    if (sx, sy) in self.scanned:
                        continue
                    i = sy * W + sx
                    if dist[i] < INF:
                        return i
            return None
        return None

    def _keel_redirect(self, seq, dist, prev, check_fuel=True):
        """if seq crosses an unknown keel tile, return (action) heading to a scan point first"""
        pos = self.pos
        for ch in seq:
            pos += (W if ch == "D" else -W if ch == "U" else 1 if ch == "R" else -1)
            if self.ukeel[pos]:
                break
        else:
            return None
        x, y = pos % W, pos // W
        top = next(t for t, b in KEEL_BANDS if t <= y <= b)
        sx = 5 if x <= 10 else 26
        cands = [(sx, top - 3), (sx, top - 2), (x, top - 1), (min(30, x + 3), top - 1), (max(1, x - 3), top - 1)]
        for cx, cy in cands:
            if (cx, cy) in self.scanned:
                continue
            i = cy * W + cx
            if self.blocked[i] or dist[i] >= INF:
                continue
            if i == self.pos:
                return {"type": "scan"}
            s2 = self._seq_to(prev, i)
            if any(self.ukeel[q] for q in self._tiles(s2)):
                continue
            a = self._emit(s2, check_fuel=check_fuel)
            if a is not None:
                return a
            return "fuel"
        return None

    def _tiles(self, seq):
        pos = self.pos
        out = []
        for ch in seq:
            pos += (W if ch == "D" else -W if ch == "U" else 1 if ch == "R" else -1)
            out.append(pos)
        return out

    def _pick(self, dist, wanted, valfn, wrow, explore_min, explore_ok=True, rowmin=0):
        free = self.cap - self.mass
        best = None
        bs = 0
        T, ore = self.T, self.ore
        for i in range(N):
            o = ore[i]
            if o and T[i] > 1 and o in wanted and ORE_MASS[o] <= free and dist[i] < INF and not self.blocked[i]:
                v = valfn(o)
                if v <= 0:
                    continue
                s = v / (dist[i] + 6)
                if s > bs:
                    bs, best = s, ("ore", i)
        if explore_ok:
            gain = self._explore_gain(wrow)
            for i in range(rowmin * W, N - W):
                gi = gain[i]
                if gi >= explore_min and dist[i] < INF and (i % W, i // W) not in self.scanned:
                    s = gi * self.explore_w / (dist[i] + 12)
                    if s > bs:
                        bs, best = s, ("scan", i)
        return best

    # ------------------------------------------------------------------
    def _refuel(self):
        miss = self.st["fuel_cap"] - self.fuel
        q = min(miss, 5 * self.cr)
        if q <= 0:
            return None
        return {"type": "buy", "item": "refuel", "qty": int(q)}

    def _go_budget(self):
        if self.shield >= 3:
            return getattr(self, "poor_budget", 300)
        need = 1230 - sum(SHIELD_PRICE[1:self.shield + 1])
        if self.tick < 1200 and self.cleft > 240:
            extra = 210 + 220 + 160 + 60 + 50 + 700
        elif self.tick < 1500 and self.cleft > 200:
            extra = 210 + 220 + 160 + 60 + 50 + 280
        elif self.tick < 1850 and self.cleft > 170:
            extra = 210 + 110 + 60 + 20 + 220
        else:
            extra = 210 + 110 + 60 + 20
        return need + extra

    def _cargo_value(self):
        v = 0
        for k, g in enumerate(ORES):
            n = self.st["cargo"][g]
            v += n * self.pmid[k + 1] * self.st["surface_market_pct"][g] / 100 * 0.9
        return v

    def _earn(self, at_base):
        st = self.st
        budget = self._go_budget()
        if at_base:
            if self.mass > 0:
                return {"type": "sell"}
            if self.cr >= budget or self.shield > 0:
                if self.shield < 3 and self.cr >= SHIELD_PRICE[self.shield + 1]:
                    return {"type": "buy", "item": "shield"}
            if self.hull < 80 and self.cr >= 2 * (st["hull_cap"] - self.hull):
                return {"type": "buy", "item": "repair"}
            if self.poor and self.cr >= self._go_budget():
                self.poor = False
                return self._refuel() or {"type": "scan"}
            if self.fuel < st["fuel_cap"] - 20 and self.cr >= 5:
                return self._refuel()
        else:
            if self.hull < 57 or self.cr + self._cargo_value() >= budget + 40:
                a = self._go_base()
                if a:
                    return a
        lift = self.cap // 80
        dist, prev, _ = self._dij([self.pos], self.g, lift)
        pct = st["surface_market_pct"]
        valfn = lambda o: self.pmid[o] * pct[ORES[o - 1]] / 100
        wrow = [1.0 if 1 <= y <= 69 else 0.0 for y in range(H)]
        self.explore_w = 0.5
        free = self.cap - self.mass
        tgt = self._pick(dist, (1, 2, 3, 4, 5, 6), valfn, wrow, 15, explore_ok=free >= 20)
        if tgt is None:
            k = self._keel_scan_target(dist)
            if k is not None and free >= 20:
                tgt = ("scan", k)
        if tgt is None:
            if at_base:
                # nothing to do: lower standards
                if self.shield < 3 and self.cr >= SHIELD_PRICE[self.shield + 1] and self.cr >= 1230 - sum(SHIELD_PRICE[1:self.shield + 1]):
                    return {"type": "buy", "item": "shield"}
                return {"type": "scan"} if (self.x, self.y) not in self.scanned else {"type": "moves", "seq": "D"}
            return self._go_base()
        kind, i = tgt
        if i == self.pos:
            return {"type": "scan"}
        seq = self._seq_to(prev, i)
        a = self._keel_redirect(seq, dist, prev)
        if a == "fuel":
            a = None
        elif a is None:
            a = self._emit(seq)
        if a is None:
            if at_base:
                if (self.x, self.y) not in self.scanned:
                    return {"type": "scan"}
                if self.shield >= 3 and self.tod[self.pos] + 5 <= self.fuel + self.cellfu:
                    self.poor = False
                    self.finish = True
                    return self._go_depot(False)
                if self.fuel >= 60:
                    return self._emit(seq, check_fuel=False)
                return {"type": "scan"}
            return self._go_base()
        return a

    # ------------------------------------------------------------------
    def _known_valuable_mass(self):
        m = 0
        cnt = 0
        self.rem_h = self.rem_n = 0
        for i in range(N):
            o = self.ore[i]
            if o in (1, 6) and self.T[i] > 1 and not (self.T[i] == 9):
                m += ORE_MASS[o]
                cnt += 1
                if o == 1:
                    self.rem_h += 1
                else:
                    self.rem_n += 1
        self.rem_value = self.rem_h * self.pmid[1] + self.rem_n * self.pmid[6]
        return m, cnt

    def _retreat(self, rush=False):
        """cannot continue the plan on fuel: pick base (light cargo) or depot"""
        have = self.fuel + self.cellfu
        known = self.tod[self.pos] < INF
        depot_est = self.tod[self.pos] if known else self.todL[self.pos] + 60
        base_cost = self.tob[self.pos]
        base_ok = base_cost * 1.1 + 15 <= have
        depot_ok = depot_est * 1.1 + 15 <= have
        dticks = self.tod_t[self.pos] if known else self.todL_t[self.pos] + 60
        if self.tleft < 2 * self.tob_t[self.pos] + dticks * 1.15 + 80:
            base_ok = False
            rush = True
        if base_ok and not rush and (self.mass < 80 or not depot_ok):
            self.returning = True
            a = self._go_base()
            if a:
                return a
        if depot_ok or depot_est <= base_cost or rush:
            self.finish = True
            self.returning = False
            a = self._go_depot(rush, commit=True)
            if a:
                return a
        self.returning = True
        return self._go_base()

    def _deep(self, at_base):
        st = self.st
        tod_here = self.tod[self.pos]
        known = tod_here < INF
        if known:
            depth_ticks = self.tod_t[self.pos]
            depot_fuel = tod_here
        else:
            depth_ticks = self.todL_t[self.pos] + 60
            depot_fuel = self.todL[self.pos] + 50
        rush = self.tleft < depth_ticks * 1.15 + 50 or self.cleft < 14 + (H - 1 - self.y) / 3
        if rush:
            self.finish = True
        elif at_base and self.tleft > 800 and self.cleft > 110:
            self.finish = False
        vm, vcnt = self._known_valuable_mass()
        up_t = self.tob_t[self.pos] if self.tob[self.pos] < INF else 9999
        if self.items["recall"] > 0:
            up_t2 = 20 + up_t
        else:
            up_t2 = 2 * up_t
        cycle_ok = self.tleft >= up_t2 + depth_ticks * 1.15 + 160 and self.cleft >= 60
        cells = self.items["fuel_cell"]
        if at_base:
            if self.mass > 0 and (not self.finish or self.cr < (st["fuel_cap"] - self.fuel) / 5 + 250):
                return {"type": "sell"}
            if "auger" not in self.owned and self.cr >= 210 + 110:
                return {"type": "buy", "item": "auger"}
            if "auger" in self.owned and self.bit != 3:
                return {"type": "switch_bit", "bit": "auger"}
            if self.fuel < st["fuel_cap"] and self.cr >= 1:
                return self._refuel()
            if self.fuel < st["fuel_cap"] - 60 and not self.finish:
                self.poor = True
                return {"type": "scan"}
            miss = st["hull_cap"] - self.hull
            if miss > 10 and self.cr >= 2 * miss + 60:
                return {"type": "buy", "item": "repair"}
            if self.hull < 60 and self.cr >= 60:
                return {"type": "buy", "item": "repair", "qty": int(min(miss, (self.cr - 40) // 2))}
            ht = self.tiers["hold"]
            need = depot_fuel * 1.1 + 40
            if (not self.finish and not self.been_core and ht < 2 and self.items["recall"] < 1
                    and self.cr >= 220 + 130 and self.tleft >= 900 and self.tick >= 1200):
                return {"type": "buy", "item": "recall", "qty": 1}
            if need > self.fuel + 150 * cells and cells < 3 and self.cr >= 110 + 15:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if (not self.finish and not self.been_core and ht < 2 and self.tick < 1300
                    and self.cr >= (600 if ht == 0 else 240) + 200):
                return {"type": "buy", "item": "hold"}
            if (not self.finish and ht < 2 and self.rem_h >= 1 and self.tleft >= 700
                    and self.cr >= (600 if ht == 0 else 240) + 150):
                return {"type": "buy", "item": "hold"}
            if not self.finish and ht < 4 and vm > self.cap and self.cr >= HOLD_PRICE[ht + 1] + 80:
                dens = max(self.pmid[1] / 65 if self.rem_h else 0, self.pmid[6] / 40 if self.rem_n else 0)
                add = min(max(0, self.rem_value - self.cap * dens), (HOLD_VAL[min(4, ht + 2)] - self.cap) * dens)
                if add >= 1.2 * HOLD_PRICE[ht + 1]:
                    return {"type": "buy", "item": "hold"}
            if not self.finish and self.fuel + 150 * cells < 0.8 * need and self.tick < 2000:
                self.poor = True
                self.poor_budget = 110 * min(3 - cells, int((need - self.fuel - 150 * cells) / 150) + 1) + 40
                return {"type": "scan"} if (self.x, self.y) not in self.scanned else {"type": "moves", "seq": "L" if self.x > 13 else "R"}
            if (not self.finish and not self.been_core and ht < 2 and self.items["recall"] < 1
                    and self.cr >= 220 + 20 and self.tleft >= 900):
                return {"type": "buy", "item": "recall", "qty": 1}
            if self.items["repair_kit"] < 1 and self.cr >= 160 + 80:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            if not self.finish and self.items["recall"] < 1 and vm > self.cap and self.cr >= 220 + 100 and self.tleft >= 900:
                return {"type": "buy", "item": "recall", "qty": 1}
            if not self.finish and self.tiers["tank"] < 2 and self.cr >= (160, 200)[self.tiers["tank"]] + 250:
                return {"type": "buy", "item": "tank"}
            if self.items["repair_kit"] < 2 and self.cr >= 160 + 600:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            if (self.tick >= 2000 and self.fuel + 150 * cells < 0.8 * need and self.cr < 125
                    and self.mass == 0):
                self.finish = True
                self.commit_all = True
            if cells < 3 and self.cr >= 110 + 900:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if not self.finish and self.tiers["tank"] < 3 and self.cr >= 280 + 1500:
                return {"type": "buy", "item": "tank"}
            if self.tiers["hull"] < 2 and self.cr >= (120, 160)[self.tiers["hull"]] + 1500:
                return {"type": "buy", "item": "hull"}
        # fuel cell use
        if not at_base and cells > 0:
            if self.fuel <= st["fuel_cap"] - 150 and ((known and self.fuel < tod_here + 30) or self.fuel < 60):
                return {"type": "use", "item": "fuel_cell"}
            if self.fuel < 40:
                return {"type": "use", "item": "fuel_cell"}
        free = self.cap - self.mass
        if not at_base and not rush and free < 65 and self.rem_h > 0 and self.y >= 76:
            needk = 65 - free
            cand = sorted((self.pmid[k + 1] / ORE_MASS[k + 1], k) for k in range(1, 6) if st["cargo"][ORES[k]] > 0)
            drop = {}
            dv = 0
            for dens, k in cand:
                cnt = st["cargo"][ORES[k]]
                while cnt > 0 and needk > 0:
                    drop[ORES[k]] = drop.get(ORES[k], 0) + 1
                    cnt -= 1
                    needk -= ORE_MASS[k + 1]
                    dv += self.pmid[k + 1]
            if needk <= 0 and dv < 0.8 * self.pmid[1]:
                self.finish = False
                return {"type": "jettison", "items": drop}
        if self.finish:
            a = self._go_depot(rush or self.commit_all, commit=self.commit_all)
            if a:
                return a
            if not at_base:
                return self._retreat(rush or self.commit_all)
        if (not at_base and not self.finish and self.hull < 45 and self.items["repair_kit"] == 0
                and self.y < 70 and self.cr >= 60 and self.tleft > 900):
            self.returning = True
        if self.returning and not at_base:
            if self.tob[self.pos] + 5 > self.fuel + self.cellfu:
                return self._retreat(rush)
            a = self._go_base()
            if a:
                return a
        free = self.cap - self.mass
        lift = self.mass // 80
        dist, prev, _ = self._dij([self.pos], self.g, lift)
        valfn = lambda o: self.pmid[o]
        wrow = [0.0] * H
        for y in range(H):
            if 84 <= y <= 95 or 102 <= y <= 115:
                wrow[y] = 1.0
            elif 78 <= y <= 81:
                wrow[y] = 0.6
            elif 82 <= y <= 118:
                wrow[y] = 0.2
        # vent-province detection: plenty of core seen but no ore at all there
        core_known = 0
        core_ore = 0
        T, ore = self.T, self.ore
        for i in range(82 * W, 119 * W):
            if T[i] > 1:
                core_known += 1
                if ore[i]:
                    core_ore += 1
        if core_known >= 170 and core_ore == 0:
            seam_unknown = sum(1 for i in range(78 * W, 82 * W) if T[i] == 0)
            if seam_unknown >= 8:
                for y in range(H):
                    wrow[y] = 3.0 if 78 <= y <= 81 else 0.0
            else:
                for y in range(82, 119):
                    wrow[y] *= 0.3
        self.explore_w = 2.0
        eff_free = self.cap - 65 * st["cargo"]["h"]
        explore_ok = ((free >= 40 or eff_free >= 65) and self.tleft > depth_ticks * 1.15 + 250 and self.cleft > 60
                      and (self.mass < 160 or self.fuel + self.cellfu >= depot_fuel * 1.3 + 80))
        tgt = None
        if not self.finish:
            tgt = self._pick(dist, (1, 6), valfn, wrow, 22, explore_ok=explore_ok, rowmin=76)
        if tgt is not None:
            kind, i = tgt
            if i == self.pos:
                return {"type": "scan"}
            seq = self._seq_to(prev, i)
            a = self._keel_redirect(seq, dist, prev)
            if a == "fuel":
                a = None
            elif a is None:
                a = self._emit(seq)
            if a is not None:
                return a
            # fuel constraint: can't proceed. finish or go refuel
            if known and tod_here + 12 <= self.fuel + self.cellfu:
                self.finish = True
                a = self._go_depot(False)
                if a:
                    return a
            if at_base:
                if not known or self.tod[self.pos] > self.fuel + self.cellfu:
                    return self._emit(seq, check_fuel=False) or {"type": "scan"}
                self.finish = True
                return self._go_depot(False)
            return self._retreat(rush)
        # nothing more to pick: cycle or finish
        remaining = any(self.ore[i] in (1, 6) and self.T[i] > 1 and not (heat_level(i // W) > self.shield)
                        for i in range(N))
        if not at_base and not self.finish and remaining and cycle_ok and self.mass > 0 and self.rem_value >= 600:
            if self.items["recall"] > 0:
                return {"type": "use", "item": "recall"}
            if self.tob[self.pos] * 1.15 + 40 <= self.fuel + self.cellfu:
                self.returning = True
                a = self._go_base()
                if a:
                    return a
        self.finish = True
        a = self._go_depot(rush)
        if a:
            return a
        if at_base:
            return self._go_depot(rush, commit=True) or {"type": "moves", "seq": "D"}
        return self._retreat(rush)


def make_policy():
    return Policy()
