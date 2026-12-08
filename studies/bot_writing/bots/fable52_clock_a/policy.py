import heapq

W, H = 32, 120
N = W * H
GLY = {c: i for i, c in enumerate("~.:=#%^&;X$_")}
ORES = "hctaqn"
OMASS = dict(zip(ORES, (65, 20, 12, 25, 18, 40)))
BITS = ('stock', 'comb', 'punch', 'auger')
BIT_T = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6), (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))
BIT_F = ((100,) * 6, (100, 75, 125, 150, 150, 150), (125, 125, 135, 135, 140, 140), (50,) * 6)
BURN_G = ":=#%^&"
KEEL = (30, 31, 57, 98, 99)
BANDS = ((1, 17, ((2, 700), (3, 300))), (18, 45, ((2, 150), (3, 550), (4, 300))),
         (46, 69, ((3, 200), (4, 550), (5, 250))), (70, 81, ((6, 1000),)), (82, 118, ((7, 600), (5, 400))))
SCAN_R = (7, 9, 11, 13, 15)
SHIELD_P = (350, 700, 180)
HOLD_P = (360, 240, 330, 650)
SCAN_P = (260, 160, 180, 280)
INF = 1e18
TW = 0.25
EARN_WP = ((6, 40), (6, 48), (13, 50), (6, 54), (20, 50), (27, 50), (6, 62), (14, 64), (22, 64), (28, 62),
           (16, 40), (26, 40), (26, 24), (16, 22))
CORE_WP = ((6, 88), (17, 89), (27, 89), (6, 106), (17, 108), (27, 108), (11, 113), (22, 113))


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = 'earn'
        self.scans = []
        self.tblock = {}
        self.last_step = None
        self.fail = 0
        self.trips = 0
        self.no_explore = False

    # ------------------------------------------------------------------ parse
    def parse(self, obs):
        s = obs['status']
        self.s = s
        self.x, self.y = s['pos']
        self.fuel = s['fuel']
        self.hull = s['hull']
        self.cr = s['credits']
        self.mass = s['cargo_mass']
        self.cap = s['cargo_cap']
        self.tiers = s['tiers']
        self.items = s['items']
        self.tick = s['tick']
        self.calls = s['calls_used']
        self.bit = BITS.index(s['bits']['active'])
        g = GLY
        self.terr = [g[c] for row in obs['known_terrain'] for c in row]
        self.ore = {}
        for ox, oy, og in obs['ores']:
            self.ore[oy * W + ox] = og
        self.hz = {}
        for hx, hy, p, t in obs['hz']:
            self.hz[hy * W + hx] = p
        tot = [0] * N
        for k, row in obs['scan_tot'].items():
            b = int(k) * W
            tot[b:b + W] = row
        self.tot = tot
        self.shield = self.tiers['shield']
        final = self.phase == 'final'
        self.val = {}
        for o in ORES:
            lo, hi = s['prices'][o]
            v = (lo + hi) / 2.0
            if not final:
                v = v * s['surface_market_pct'][o] / 100.0
            self.val[o] = v
        thr = 1.0 if self.cap <= 140 else 0.8
        self.wanted = {o for o in ORES if self.val[o] / OMASS[o] >= thr and self.val[o] >= 14}

    # ------------------------------------------------------------------ costs
    def build(self, allcols=False, flag_ok=False):
        s = self.s
        bit = self.bit
        bh = [s['burn'][c][1] for c in BURN_G]
        df = [(bh[i] * BIT_F[bit][i] + 99) // 100 for i in range(6)]
        dt = BIT_T[bit]
        codef = [0, 1, df[0], df[1], df[2], df[3], df[4], df[5], df[0], -1, 1, 1]
        codet = [0, 1, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5], dt[0], 1, 1, 1]
        rowf = [1.0] * H
        rowt = [1.0] * H
        for a, b, mix in BANDS:
            f = sum(codef[c] * w for c, w in mix) / 1000.0
            t = sum(codet[c] * w for c, w in mix) / 1000.0
            for yy in range(a, b + 1):
                rowf[yy] = f
                rowt[yy] = t
        EF = [0.0] * N
        ET = [0.0] * N
        PEN = [0.0] * N
        LEAF = [False] * N
        terr = self.terr
        heat_block = self.shield < 3 and not getattr(self, 'heat_override', False)
        flagpen = 150.0 if self.phase == 'final' else 60.0
        capleft = self.cap - self.mass
        hull_ok = self.hull >= 60 or flag_ok
        for i in range(N):
            c = terr[i]
            yy = i // W
            if c == 0:
                if yy in KEEL:
                    xx = i - yy * W
                    if 1 <= xx <= 10 or (22 <= xx <= 30):
                        EF[i] = codef[4]
                        ET[i] = codet[4]
                        PEN[i] = 8.0 if xx <= 10 else 45.0
                    else:
                        EF[i] = -1
                elif yy == 0 or yy == H - 1:
                    EF[i] = 1
                    ET[i] = 1
                else:
                    EF[i] = rowf[yy]
                    ET[i] = rowt[yy]
                    PEN[i] = 0.5
            else:
                EF[i] = codef[c]
                ET[i] = codet[c]
            if heat_block and 70 <= yy <= 81:
                EF[i] = -1
        for i, p in self.hz.items():
            if p > 0 and terr[i] not in (1, 8, 10, 11):
                if hull_ok:
                    PEN[i] += flagpen
                else:
                    EF[i] = -1
        for i, o in self.ore.items():
            if terr[i] in (0, 1):
                continue
            if o not in self.wanted or OMASS[o] > capleft:
                LEAF[i] = True
        for i, exp in list(self.tblock.items()):
            if exp < self.calls:
                del self.tblock[i]
            else:
                EF[i] = -1
        self.EF, self.ET, self.PEN, self.LEAF = EF, ET, PEN, LEAF

    def dijk(self, start, mass):
        EF, ET, PEN, LEAF = self.EF, self.ET, self.PEN, self.LEAF
        dist = [INF] * N
        fuel = [0.0] * N
        tick = [0.0] * N
        pred = [-1] * N
        lf = mass // 80
        lt = mass // 400
        dist[start] = 0.0
        heap = [(0.0, start)]
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, i = pop(heap)
            if d > dist[i]:
                continue
            if LEAF[i] and i != start:
                continue
            x = i % W
            fi = fuel[i]
            ti = tick[i]
            for k in range(4):
                if k == 0:
                    j = i + W
                    if j >= N:
                        continue
                elif k == 1:
                    if x == 0:
                        continue
                    j = i - 1
                elif k == 2:
                    if x == W - 1:
                        continue
                    j = i + 1
                else:
                    j = i - W
                    if j < 0:
                        continue
                ef = EF[j]
                if ef < 0:
                    continue
                et = ET[j]
                if k == 3:
                    ef += lf
                    et += lt
                nd = d + ef + TW * et + PEN[j]
                if nd < dist[j]:
                    dist[j] = nd
                    fuel[j] = fi + ef
                    tick[j] = ti + et
                    pred[j] = i
                    push(heap, (nd, j))
        return dist, fuel, tick, pred

    def dijk_after(self, D, target, mass):
        # Dijkstra from target assuming the path to it has been dug open
        EF, ET, PEN = self.EF, self.ET, self.PEN
        saved = []
        pred = D[3]
        j = target
        while j != -1:
            saved.append((j, EF[j], ET[j], PEN[j]))
            if EF[j] >= 0:
                EF[j] = 1
                ET[j] = 1
                PEN[j] = 0.0
            j = pred[j]
        try:
            return self.dijk(target, mass)
        finally:
            for j, a, b, c in saved:
                EF[j] = a
                ET[j] = b
                PEN[j] = c

    def path_to(self, D, target):
        pred = D[3]
        p = []
        j = target
        while pred[j] != -1:
            p.append(j)
            j = pred[j]
        p.reverse()
        return p

    def need_scan(self, j):
        y = j // W
        if y < 4:
            return False
        c = self.terr[j]
        if c == 0:
            return True
        if 2 <= c <= 7 and self.tot[j] == 0 and j not in self.ore:
            return True
        return False

    def scan(self):
        self.scans.append((self.x, self.y))
        return {"type": "scan"}

    def follow(self, path, noscan=False):
        if not path:
            return None
        cur = self.y * W + self.x
        seq = ""
        for j in path[:64]:
            if self.need_scan(j) and not noscan:
                break
            d = j - cur
            seq += 'D' if d == W else 'U' if d == -W else 'R' if d == 1 else 'L'
            cur = j
        if not seq:
            if (self.x, self.y) not in self.scans:
                return self.scan()
            j = path[0]
            d = j - cur
            seq = 'D' if d == W else 'U' if d == -W else 'R' if d == 1 else 'L'
        self.last_step = path[0]
        return {"type": "moves", "seq": seq}

    def scanned_near(self, wx, wy, r=4.5):
        for sx, sy in self.scans:
            if (sx - wx) ** 2 + (sy - wy) ** 2 <= r * r:
                return True
        return False

    # ------------------------------------------------------------------ base
    def buy(self, item, qty=None):
        a = {"type": "buy", "item": item}
        if qty:
            a["qty"] = qty
        return a

    def base(self):
        s = self.s
        cr = self.cr
        t = self.tiers
        it = self.items
        if self.mass > 0:
            return {"type": "sell"}
        owned = s['bits']['owned']
        if 'auger' not in owned:
            if cr >= 210:
                return self.buy('auger')
        elif s['bits']['active'] != 'auger':
            return {"type": "switch_bit", "bit": "auger"}
        fuel_missing = s['fuel_cap'] - self.fuel
        refuel_cost = (fuel_missing + 4) // 5
        hull_missing = s['hull_cap'] - self.hull
        cells_needed = 1
        if cr >= sum(SHIELD_P[t['shield']:]):
            try:
                self.heat_override = True
                self.build()
                Db = self.dijk(self.y * W + self.x, 0)
                g = self.depot_idx(Db)
                if Db[0][g] < INF:
                    F = self.reserve(Db, g, 0) + 40
                    cells_needed = max(1, min(3, int(-(-(F - s['fuel_cap']) // 150))))
                else:
                    cells_needed = 3
            finally:
                self.heat_override = False
        if self.phase == 'earn':
            shield_cost = sum(SHIELD_P[t['shield']:])
            hold_cost = sum(HOLD_P[t['hold']:2])
            late = self.tick > 1500 or self.calls > 210 or getattr(self, 'idle', 0) >= 2
            need = shield_cost + refuel_cost + 110 * cells_needed + 2 * hull_missing
            if cr >= need + 220 + (0 if late else hold_cost) or (late and cr >= need):
                self.phase = 'final'
            elif self.tick > 1900 and cr >= shield_cost + refuel_cost + 2 * hull_missing:
                self.phase = 'final'
        if self.phase == 'final':
            if t['shield'] < 3:
                if cr >= SHIELD_P[t['shield']]:
                    return self.buy('shield')
                self.phase = 'earn'
            else:
                if hull_missing > 0 and cr >= 2:
                    return self.buy('repair')
                if fuel_missing > 0 and cr >= 1:
                    if cr >= refuel_cost:
                        return self.buy('refuel')
                    return self.buy('refuel', cr * 5)
                if it['fuel_cell'] < cells_needed and cr >= 110:
                    return self.buy('fuel_cell', 1)
                spare = cr
                nh = sum(1 for i, o in self.ore.items() if o == 'h' and self.terr[i] not in (0, 1))
                can_loop = self.tick < 1900 and self.calls < 250
                if it['recall'] < 1 and can_loop and self.tick < 1500 and 220 <= spare < 820:
                    return self.buy('recall', 1)
                if t['hold'] < 2 and spare >= sum(HOLD_P[t['hold']:2]) + 20:
                    return self.buy('hold')
                if it['recall'] < 1 and can_loop and spare >= 220:
                    return self.buy('recall', 1)
                if it['fuel_cell'] < 3 and cr >= 110:
                    return self.buy('fuel_cell', 1)
                if t['tank'] < 1 and spare >= 160 + 18 + 40:
                    return self.buy('tank')
                if it['repair_kit'] < 1 and spare >= 160 + 60:
                    return self.buy('repair_kit', 1)
                if 2 <= t['hold'] < 4 and nh * 65 > self.cap and spare >= HOLD_P[t['hold']] + 100:
                    return self.buy('hold')
                if t['tank'] < 2 and spare >= 200 + 30 + 600:
                    return self.buy('tank')
                if t['scanner'] < 2 and spare >= sum(SCAN_P[t['scanner']:2]) + 150 and self.tick < 2100:
                    return self.buy('scanner')
                return None
        # earn phase purchases
        if hull_missing > 0 and self.hull < 75 and cr >= 2 * hull_missing + refuel_cost:
            return self.buy('repair')
        R = self.known_revenue()
        early = self.tick < 1300 and self.calls < 180
        if t['hold'] == 1 and cr >= 240 + refuel_cost:
            return self.buy('hold')
        if t['hold'] == 0 and cr >= 600 + refuel_cost and R >= 350 and early:
            return self.buy('hold')
        if t['hold'] >= 2 and it['recall'] < 1 and cr >= 220 + refuel_cost and R >= 500 and early:
            return self.buy('recall', 1)
        if fuel_missing > 0 and cr >= 1:
            if cr >= refuel_cost:
                return self.buy('refuel')
            return self.buy('refuel', cr * 5)
        return None

    def known_revenue(self):
        s = self.s
        cnt = {}
        for i, o in self.ore.items():
            if i // W <= 69 and self.terr[i] not in (0, 1):
                cnt[o] = cnt.get(o, 0) + 1
        R = 0.0
        for o, n in cnt.items():
            lo, hi = s['prices'][o]
            p = (lo + hi) / 2.0
            k0 = s['sold_surface'][o]
            for k in range(k0, k0 + n):
                u = p * max(40, 100 - 2 * k) / 100.0
                if u >= 14:
                    R += u
        return R

    # ------------------------------------------------------------------ field
    def base_idx(self, D):
        best = None
        for bx in range(12, 20):
            if best is None or D[0][bx] < D[0][best]:
                best = bx
        return best

    def go_home(self, D):
        for i in self.ore:
            if self.terr[i] not in (0, 1):
                self.LEAF[i] = True
        D = self.dijk(self.y * W + self.x, self.mass)
        b = self.base_idx(D)
        if D[0][b] < INF and D[1][b] <= self.fuel - 8:
            return self.follow(self.path_to(D, b))
        if self.items['recall'] > 0:
            return {"type": "use", "item": "recall"}
        if self.items['fuel_cell'] > 0 and self.s['fuel_cap'] - self.fuel >= 60:
            return {"type": "use", "item": "fuel_cell"}
        if self.mass > 0:
            cargo = dict(self.s['cargo'])
            L = self.mass // 80
            cur = self.y * W + self.x
            while L > 0:
                L -= 1
                lim = L * 80 + 79
                Dm = self.dijk(cur, lim)
                b2 = self.base_idx(Dm)
                if L == 0 or (Dm[0][b2] < INF and Dm[1][b2] <= self.fuel - 9):
                    need = self.mass - lim
                    drop = {}
                    for o in sorted(ORES, key=lambda q: self.val[q] / OMASS[q]):
                        while cargo.get(o, 0) > 0 and need > 0:
                            cargo[o] -= 1
                            drop[o] = drop.get(o, 0) + 1
                            need -= OMASS[o]
                    if drop:
                        return {"type": "jettison", "items": drop}
                    break
        if D[0][b] < INF:
            return self.follow(self.path_to(D, b))
        return self.scan()

    def earn(self, D):
        cur = self.y * W + self.x
        capleft = self.cap - self.mass
        at_base = self.s['at_base']
        fuel = self.fuel
        if (self.hull < 60 or self.tick > 2400) and not at_base:
            return self.go_home(D)
        dist = D[0]
        cands = []
        for i, o in self.ore.items():
            if o not in self.wanted or OMASS[o] > capleft or dist[i] >= INF or i // W > 69:
                continue
            if self.terr[i] in (0, 1):
                continue
            dens = self.val[o] / OMASS[o]
            w = min(1.0, dens / 2.5) if self.cap <= 140 else min(1.0, dens / 1.2)
            cands.append((self.val[o] * w / (dist[i] + 4.0), i, o))
        cands.sort(reverse=True)
        recall = self.items['recall'] > 0
        tried = 0
        for sc, i, o in cands:
            if recall:
                ok = D[1][i] <= fuel - 10
            else:
                if D[1][i] * 1.5 + 15 > fuel:
                    continue
                tried += 1
                if tried > 10:
                    break
                D2 = self.dijk_after(D, i, self.mass + OMASS[o] + 40)
                b = self.base_idx(D2)
                ok = D[1][i] + D2[1][b] + 15 <= fuel
            if ok:
                self.idle = 0
                return self.follow(self.path_to(D, i))
        if capleft < 12 or self.mass >= 0.6 * self.cap:
            if not at_base:
                return self.go_home(D)
        # explore
        best = None
        for wx, wy in EARN_WP:
            j = wy * W + wx
            if dist[j] >= INF or self.scanned_near(wx, wy):
                continue
            if best is None or dist[j] < dist[best]:
                best = j
        if best is not None:
            if best == cur:
                return self.scan()
            if recall:
                ok = D[1][best] <= fuel - 10
            else:
                D2 = self.dijk_after(D, best, self.mass)
                b = self.base_idx(D2)
                ok = D[1][best] + D2[1][b] + 20 <= fuel
            if ok:
                return self.follow(self.path_to(D, best))
        if not at_base:
            return self.go_home(D)
        # at base with nothing feasible: take the best candidate anyway or scan
        self.scans = []
        self.idle = getattr(self, 'idle', 0) + 1
        if self.idle > 2:
            deep = None
            for j in range(N):
                if dist[j] < INF and D[1][j] <= fuel * 0.45 and (deep is None or j > deep):
                    deep = j
            if deep is not None and deep != cur:
                return self.follow(self.path_to(D, deep))
        return self.scan()

    def unk_bands(self, y):
        n = 0
        for r in (30, 57, 98):
            if r <= y:
                continue
            base = r * W
            known = False
            for x in range(W):
                if 1 <= self.terr[base + x] <= 8:
                    known = True
                    break
            if not known:
                n += 1
        return n

    def reserve(self, D, g, y):
        return D[1][g] * 1.25 + 40 * self.unk_bands(y) + 25

    def treserve(self, D, g, y):
        return D[2][g] * 1.2 + 60 * self.unk_bands(y) + 90

    def depot_idx(self, D):
        best = None
        base = (H - 1) * W
        for x in range(W):
            if best is None or D[0][base + x] < D[0][best]:
                best = base + x
        return best

    def descend(self, D):
        cur = self.y * W + self.x
        dist = D[0]
        g = self.depot_idx(D)
        if dist[g] >= INF:
            self.build(allcols=True, flag_ok=True)
            D = self.dijk(cur, self.mass)
            dist = D[0]
            g = self.depot_idx(D)
            if dist[g] >= INF:
                self.tblock.clear()
                return self.scan() if (self.x, self.y) not in self.scans else {"type": "moves", "seq": "D"}
        avail = self.fuel + 150 * self.items['fuel_cell']
        tleft = self.s['tick_budget'] - self.tick
        cleft = self.s['call_cap'] - self.calls
        capleft = self.cap - self.mass
        cargo = self.s['cargo']
        if (self.items['recall'] > 0 and self.y >= 82 and tleft >= 700 and cleft >= 110
                and capleft < 65 and cargo['h'] >= 1):
            nh = sum(1 for i, o in self.ore.items() if o == 'h' and self.terr[i] not in (0, 1) and dist[i] < INF)
            if nh >= 2:
                return {"type": "use", "item": "recall"}
        if self.items['recall'] > 0 and self.items['fuel_cell'] == 0 and self.y > 0:
            if self.fuel < 16 or (avail + 5 < D[1][g] * 0.75 and tleft >= 450):
                return {"type": "use", "item": "recall"}
        straight_ok = cleft > 45 and tleft > self.treserve(D, g, self.y) + 40 and self.hull >= 50
        if straight_ok:
            cands = []
            for i, o in self.ore.items():
                if o not in self.wanted or dist[i] >= INF or self.terr[i] in (0, 1):
                    continue
                v = self.val[o]
                if v < 1.5 * dist[i]:
                    continue
                jet = None
                if OMASS[o] > capleft:
                    # jettison cheaper cargo to make room
                    dens = v / OMASS[o]
                    worst = None
                    for c2, n in cargo.items():
                        if n > 0 and self.val[c2] / OMASS[c2] * 2.0 < dens:
                            if worst is None or self.val[c2] / OMASS[c2] < self.val[worst] / OMASS[worst]:
                                worst = c2
                    if worst is None:
                        continue
                    need = OMASS[o] - capleft
                    k = -(-need // OMASS[worst])
                    if k > cargo[worst]:
                        k = cargo[worst]
                    jet = {worst: k}
                cands.append((v / (dist[i] + 4.0), i, o, jet))
            cands.sort(reverse=True)
            for sc, i, o, jet in cands[:3]:
                D2 = self.dijk_after(D, i, self.mass)
                g2 = self.depot_idx(D2)
                if D2[0][g2] >= INF:
                    continue
                if D[1][i] + self.reserve(D2, g2, i // W) + 20 > avail:
                    continue
                if D[2][i] + self.treserve(D2, g2, i // W) + 30 > tleft:
                    continue
                if jet:
                    return {"type": "jettison", "items": jet}
                return self.follow(self.path_to(D, i))
            # explore core for veins
            if self.y >= 76 and not self.no_explore and cleft > 70:
                best = None
                for wx, wy in CORE_WP:
                    j = wy * W + wx
                    if dist[j] >= INF or self.scanned_near(wx, wy, self.scan_r * 0.55):
                        continue
                    if wy < self.y - 6:
                        continue
                    if best is None or dist[j] < dist[best]:
                        best = j
                if best is not None:
                    if best == cur:
                        return self.scan()
                    D2 = self.dijk_after(D, best, self.mass)
                    g2 = self.depot_idx(D2)
                    if (D2[0][g2] < INF and D[1][best] + self.reserve(D2, g2, best // W) + 35 <= avail
                            and D[2][best] + self.treserve(D2, g2, best // W) + 150 <= tleft):
                        return self.follow(self.path_to(D, best))
        tight = avail < self.reserve(D, g, self.y) or tleft < self.treserve(D, g, self.y) or cleft < 30
        hard = avail < D[1][g] + 12
        return self.follow(self.path_to(D, g), noscan=(tight and self.hull >= 60) or hard)

    # ------------------------------------------------------------------ act
    def _act(self, obs):
        self.parse(obs)
        s = self.s
        self.scan_r = SCAN_R[self.tiers['scanner']]
        r = obs.get('last_receipt')
        if r and r.get('kind') == 'result':
            if r.get('action') == 'moves' and r.get('executed', 1) == 0 and self.last_step is not None:
                self.tblock[self.last_step] = self.calls + 6
            if r.get('error'):
                self.fail += 1
            else:
                self.fail = 0
        self.last_step = None
        if self.shield >= 3:
            self.phase = 'final'
        if s['at_base']:
            a = self.base()
            if a and self.fail < 3:
                return a
            if self.phase == 'earn':
                self.trips += 1
        else:
            if self.fuel < 45 and self.items['fuel_cell'] > 0 and s['fuel_cap'] - self.fuel >= 100:
                return {"type": "use", "item": "fuel_cell"}
            if self.hull <= 55 and self.items['repair_kit'] > 0 and (self.y < 70 or self.y > 81):
                return {"type": "use", "item": "repair_kit"}
        self.build()
        cur = self.y * W + self.x
        D = self.dijk(cur, self.mass)
        if self.phase == 'final' and self.shield >= 3:
            a = self.descend(D)
        else:
            a = self.earn(D)
        if a is None:
            a = self.scan()
        return a

    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            try:
                s = obs['status']
                if s['pos'][1] == 0:
                    return {"type": "moves", "seq": "L" if s['pos'][0] > 6 else "D"}
            except Exception:
                pass
            return {"type": "moves", "seq": "D"}


def make_policy():
    return Policy()
