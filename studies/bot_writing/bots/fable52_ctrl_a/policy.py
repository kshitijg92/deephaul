import heapq

from dh_api.obs import decode_obs
from dh_api import constants as C

import os
DEBUG = bool(os.environ.get('DH_DEBUG'))
W, H = 32, 120
N = W * H
INF = 1e18
BASE_T = 12 * 1 + 0  # index of base tile (12,0)
SHAFT_X = 7
KEEL = {30, 31, 57, 98, 99}
DIRS = ((0, 1, 'D'), (-1, 0, 'L'), (1, 0, 'R'), (0, -1, 'U'))
MASS = C.ORE_MASS
BANDS = ((1, 17), (18, 45), (46, 69), (70, 81), (82, 118))
SHIELD_PRICE = (0, 350, 700, 180, 220)
HOLD_PRICE = (0, 360, 240, 330, 650)
HOLD_CAP = (100, 140, 420, 550, 680)
TANK_CAP = (300, 390, 540, 780, 1100)
HULL_CAP = (100, 130, 170, 225, 300)


def band_of(y):
    for i, (a, b) in enumerate(BANDS):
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


class Policy:
    def reset(self, info):
        self.info = info
        self.mode = 'BASE'
        self.final = False
        self.done_wp = set()
        self.scan_pos = None
        self.scan_streak = 0
        self.trips = 0
        self.empty_trips = 0
        self.trip_had_cargo = False
        self.last_action = None
        self.err_streak = 0
        self.buy_block = set()
        self.force_move = False

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            a = None
            if DEBUG:
                import traceback
                traceback.print_exc()
        if not a:
            a = {"type": "scan"}
        try:
            st = obs["status"]
            key = (tuple(st["pos"]), st["tick"], repr(a))
            if key == getattr(self, "_rk", None):
                self._rn += 1
            else:
                self._rk = key
                self._rn = 0
            if self._rn >= 2:
                cargo = st["cargo"]
                held = [g for g in "ctqanh" if cargo.get(g, 0) > 0]
                if held and a.get("type") == "moves":
                    a = {"type": "jettison", "items": {held[0]: 1}}
                elif a.get("type") == "moves":
                    a = {"type": "scan"}
                else:
                    a = {"type": "moves", "seq": "D"}
        except Exception:
            pass
        self.last_action = a
        return a

    # ------------------------------------------------------------------
    def _load(self, obs):
        kv = decode_obs(obs)
        self.kv = kv
        rig = kv.rig
        self.rig = rig
        k = kv.know
        self.terr = k.terrain_k.ravel().tolist()
        self.ore = k.ore_k.ravel().tolist()
        self.hpos = k.hz_pos.ravel().tolist()
        self.htot = k.hz_tot.ravel().tolist()
        self.tiers = rig.tiers
        self.cap = HOLD_CAP[rig.tiers[2]]
        self.tank = TANK_CAP[rig.tiers[0]]
        self.hullcap = HULL_CAP[rig.tiers[1]]
        self.shield = rig.tiers[3]
        self.scan_r = C.SCAN_R[rig.tiers[4]]
        self.mass = sum(c * m for c, m in zip(rig.cargo, MASS))
        self.cells = rig.items[0]
        self.kits = rig.items[1]
        self.pos = rig.y * W + rig.x
        self.at_base = rig.y == 0 and 12 <= rig.x <= 19
        self.tick_left = kv.tick_budget - kv.tick
        self.calls_left = kv.call_cap - kv.calls
        # ore values
        self.val = []
        for o in range(6):
            mid = (k.price_lo[o] + k.price_hi[o]) / 2.0
            prior = rig.cargo[o] + (0 if self.final else kv.sold_surface[o])
            self.val.append(mid * max(40, 100 - 2 * prior) / 100.0)
        self.dens = [self.val[o] / MASS[o] for o in range(6)]

    def _wanted(self, o):
        return self.dens[o] >= 1.8

    def _fit(self, o):
        """0 = does not fit, 1 = fits, 2 = fits after jettison."""
        free = self.cap - self.mass
        if free >= MASS[o]:
            return 1
        drop = sum(self.rig.cargo[j] * MASS[j] for j in range(6) if self.dens[j] < 0.6 * self.dens[o])
        if free + drop >= MASS[o]:
            return 2
        return 0

    def _build(self):
        kv = self.kv
        k = kv.know
        bit = self.rig.bit_active
        terr, ore, hpos, htot = self.terr, self.ore, self.hpos, self.htot
        # per terrain costs
        tcost = {}
        for t in range(2, 9):
            s = C.burn_slot(t)
            ticks = C.BIT_TICKS[bit][s]
            fm = C.dig_fuel((k.burn_lo[s] + k.burn_hi[s] + 1) // 2, t, bit)
            fh = C.dig_fuel(k.burn_hi[s], t, bit)
            tcost[t] = (ticks, fm, fh)
        unk = [None] * H
        for bi, (a, b) in enumerate(BANDS):
            mix = C.BAND_MIX[bi]
            tk = sum(tcost[t][0] * w for t, w in mix) / 1000.0
            fm = sum(tcost[t][1] * w for t, w in mix) / 1000.0
            fh = max(tcost[t][2] for t, w in mix)
            for y in range(a, b + 1):
                unk[y] = (tk, fm, fh)
        # ring-risk tiles (need two clean scans)
        ring = set()
        cautious = self.rig.hull < 40
        ore_list = []
        for i in range(N):
            if ore[i] and 2 <= terr[i] <= 8:
                ore_list.append(i)
                y = i // W
                if 18 <= y <= 69:
                    x = i % W
                    for yy in range(max(0, y - 2), min(H, y + 3)):
                        for xx in range(max(0, x - 2), min(W, x + 3)):
                            ring.add(yy * W + xx)
        self.ore_list = ore_list
        enter = [INF] * N
        fhi = [INF] * N
        need = [False] * N
        flag = [False] * N
        term = [False] * N
        shield = self.shield
        for i in range(N):
            y = i // W
            t = terr[i]
            if y == 0 or y == H - 1 or t == 1 or t == 10 or t == 11:
                enter[i] = 2.0
                fhi[i] = 1
                continue
            if t == 9:
                continue
            hl = heat_level(y)
            if hl > shield:
                continue
            if t == 0:
                if y in KEEL:
                    continue
                tk, fm, fh = unk[y]
                enter[i] = tk + fm
                fhi[i] = fh
                if y >= 4 and not hl:
                    need[i] = True
                continue
            tk, fm, fh = tcost[t]
            c = tk + fm
            if ore[i]:
                o = ore[i] - 1
                f = self._fit(o)
                if f == 0:
                    continue
                if f == 2:
                    term[i] = True
                if not self._wanted(o):
                    c += 40
                enter[i] = c
                fhi[i] = fh
                continue
            if t != 8 and y >= 4 and not hl:
                if hpos[i] > 0:
                    flag[i] = True
                    c += 300
                    fh += 60
                req = 2 if (i in ring or cautious) else 1
                if htot[i] < req:
                    need[i] = True
            enter[i] = c
            fhi[i] = fh
        self.enter, self.fhi, self.need, self.flag, self.term = enter, fhi, need, flag, term

    def _dijk(self, src, cost, lift, term=None):
        dist = [INF] * N
        prev = [-1] * N
        dist[src] = 0.0
        heap = [(0.0, src)]
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, u = pop(heap)
            if d > dist[u]:
                continue
            if term is not None and term[u] and u != src:
                continue
            x = u % W
            if u + W < N:
                v = u + W
                c = cost[v]
                if c < INF and d + c < dist[v]:
                    dist[v] = d + c
                    prev[v] = u
                    push(heap, (d + c, v))
            if x > 0:
                v = u - 1
                c = cost[v]
                if c < INF and d + c < dist[v]:
                    dist[v] = d + c
                    prev[v] = u
                    push(heap, (d + c, v))
            if x < W - 1:
                v = u + 1
                c = cost[v]
                if c < INF and d + c < dist[v]:
                    dist[v] = d + c
                    prev[v] = u
                    push(heap, (d + c, v))
            if u >= W:
                v = u - W
                c = cost[v]
                if c < INF and d + c + lift < dist[v]:
                    dist[v] = d + c + lift
                    prev[v] = u
                    push(heap, (d + c + lift, v))
        return dist, prev

    def _path(self, prev, tgt):
        seq = []
        tiles = []
        u = tgt
        while prev[u] != -1:
            p = prev[u]
            d = u - p
            seq.append('D' if d == W else 'U' if d == -W else 'R' if d == 1 else 'L')
            tiles.append(u)
            u = p
        seq.reverse()
        tiles.reverse()
        return seq, tiles

    # ------------------------------------------------------------------
    def _act(self, obs):
        self._load(obs)
        rig = self.rig
        rec = obs.get('last_receipt') or {}
        if rec.get('error'):
            self.err_streak += 1
            la = self.last_action or {}
            if la.get('type') == 'buy':
                self.buy_block.add(la.get('item'))
        else:
            self.err_streak = 0
            if (self.last_action or {}).get('type') != 'buy':
                self.buy_block.clear()
        if any(rig.cargo):
            self.trip_had_cargo = True

        # consumables
        if self.cells and rig.fuel <= self.tank - 150 and rig.fuel < 90 and not self.at_base:
            return {"type": "use", "item": "fuel_cell"}
        if self.kits and rig.hull <= min(self.hullcap - 70, 55) and not self.at_base \
                and heat_level(rig.y) <= self.shield:
            return {"type": "use", "item": "repair_kit"}

        if self.at_base and self.mode in ('BASE', 'RETURN'):
            self.mode = 'BASE'
            a = self._base()
            if a:
                return a
        self._build()
        lift = self.mass // 80 + self.mass // 400
        self.d1, self.p1 = self._dijk(self.pos, self.enter, lift, self.term)
        liftf = min(self.cap, self.mass + 30) // 80
        self.d2, self.p2 = self._dijk(self.pos, self.fhi, liftf, self.term)
        self.eff_fuel = rig.fuel + 150 * self.cells

        if self.mode == 'FINAL':
            return self._final()
        if self.mode == 'RETURN':
            return self._goto(BASE_T, self.p2, check=False)
        return self._mine()

    # ------------------------------------------------------------------
    def _ready(self):
        return self.shield >= 3 and self.tank + 150 * self.cells >= 690

    def _known_ore_mass(self):
        m = 0
        for i in range(N):
            o = self.ore[i]
            if o and 2 <= self.terr[i] <= 8 and i // W < 70 and self._wanted(o - 1) and not self.flag_near(i):
                m += MASS[o - 1]
        return m

    def flag_near(self, i):
        return False

    def _base(self):
        rig = self.rig
        kv = self.kv
        cr = rig.credits
        if any(rig.cargo) and not self.final:
            return {"type": "sell"}
        if self.trip_had_cargo:
            self.empty_trips = 0
        missing_h = self.hullcap - rig.hull
        if missing_h > 0 and cr >= 2 and 'repair' not in self.buy_block:
            q = min(missing_h, cr // 2)
            if q > 0:
                return {"type": "buy", "item": "repair", "qty": q}
        reserve = (self.tank - rig.fuel + 4) // 5 + 5

        def can(p):
            return cr - p >= reserve

        owned = rig.bits_owned
        if not owned & 8 and can(210) and 'auger' not in self.buy_block:
            return {"type": "buy", "item": "auger"}
        if rig.tiers[0] < 1 and cr - 160 >= (390 - rig.fuel + 4) // 5 + 2 and 'tank' not in self.buy_block:
            return {"type": "buy", "item": "tank"}
        known = self._known_ore_mass()
        rich = known >= 1.5 * self.cap
        hold = rig.tiers[2]
        going_final = self._ready() and not (
            known >= 0.6 * self.cap and kv.tick < 1700 and kv.calls < 240 and self.empty_trips < 1)
        late = kv.tick > 2000 or kv.calls > 260
        wish = []
        if self.shield < 3:
            wish.append(('shield', SHIELD_PRICE[self.shield + 1]))
        else:
            if self.cells < 2:
                wish.append(('fuel_cell', 110))
            if hold < 2 and cr >= HOLD_PRICE[1] + HOLD_PRICE[2] - (HOLD_PRICE[1] if hold else 0) + reserve:
                wish.append(('hold', HOLD_PRICE[hold + 1]))
            if self.cells < 2:
                wish.append(('fuel_cell', 110))
            if self.kits < 1:
                wish.append(('repair_kit', 160))
            if hold == 2 and cr >= 330 + 250:
                wish.append(('hold', 330))
            if self.cells < 3 and cr >= 110 + 200:
                wish.append(('fuel_cell', 110))
        for item, price in wish:
            if item in self.buy_block:
                continue
            if can(price):
                if item in ('fuel_cell', 'repair_kit'):
                    return {"type": "buy", "item": item, "qty": 1}
                return {"type": "buy", "item": item}
            if item == 'shield' or (item == 'fuel_cell' and self.cells < 2):
                break  # save up for essentials
        if rig.fuel < self.tank and cr >= 1 and 'refuel' not in self.buy_block:
            q = min(self.tank - rig.fuel, cr * 5)
            return {"type": "buy", "item": "refuel", "qty": q}
        # leave base
        self.trips += 1
        if not self.trip_had_cargo and self.trips > 1:
            self.empty_trips += 1
        self.trip_had_cargo = False
        going_final = self._ready() and not (
            known >= 0.6 * self.cap and kv.tick < 1700 and kv.calls < 240 and self.empty_trips < 1)
        if going_final:
            self.mode = 'FINAL'
            self.final = True
            self._load_vals()
        else:
            self.mode = 'MINE'
        return None

    def _load_vals(self):
        k = self.kv.know
        self.val = []
        for o in range(6):
            mid = (k.price_lo[o] + k.price_hi[o]) / 2.0
            self.val.append(mid * max(40, 100 - 2 * self.rig.cargo[o]) / 100.0)
        self.dens = [self.val[o] / MASS[o] for o in range(6)]

    # ------------------------------------------------------------------
    def _goto(self, tgt, prev, check=True, ret_need=0.0):
        """Move along path to tgt, scanning as needed. Returns action or None."""
        seq, tiles = self._path(prev, tgt)
        if not seq:
            return None
        rig = self.rig
        need = self.need
        first = None
        for j, t in enumerate(tiles):
            if need[t]:
                first = j
                break
        if self.mode == 'FINAL' and (self.calls_left < 25 or getattr(self, 'tight', False)):
            first = None  # no calls to spare for scanning
        if first is not None:
            t = tiles[first]
            dx = t % W - rig.x
            dy = t // W - rig.y
            inr = dx * dx + dy * dy <= self.scan_r * self.scan_r
            if first == 0 or (first <= 2 and inr):
                if self.scan_pos == self.pos:
                    self.scan_streak += 1
                else:
                    self.scan_pos = self.pos
                    self.scan_streak = 1
                if self.scan_streak <= 3 and rig.fuel >= 4:
                    return {"type": "scan"}
                first = max(first, 1)
            seq = seq[:first]
            tiles = tiles[:first]
        if first is None and self.ore[tgt] and 2 <= self.terr[tgt] <= 8:
            # chain adjacent wanted ore tiles into the same call
            seen = set(tiles)
            seen.add(self.pos)
            m = self.mass + sum(MASS[self.ore[t] - 1] for t in tiles if self.ore[t] and 2 <= self.terr[t] <= 8)
            cur = tgt
            while len(seq) < 40:
                nxt = None
                for dd, ch in ((W, 'D'), (-1, 'L'), (1, 'R'), (-W, 'U')):
                    v = cur + dd
                    if v < W or v >= N - W or v in seen:
                        continue
                    if (ch == 'L' and cur % W == 0) or (ch == 'R' and cur % W == W - 1):
                        continue
                    o = self.ore[v]
                    if not o or not 2 <= self.terr[v] <= 8 or self.enter[v] >= INF:
                        continue
                    if not self._wanted(o - 1) or m + MASS[o - 1] > self.cap:
                        continue
                    nxt = (v, ch)
                    break
                if nxt is None:
                    break
                cur = nxt[0]
                seen.add(cur)
                m += MASS[self.ore[cur] - 1]
                seq.append(nxt[1])
                tiles.append(cur)
        seq = seq[:64]
        tiles = tiles[:64]
        if check:
            # fuel check for trip: after moving we must still be able to get home
            liftf = min(self.cap, self.mass + 40) // 80
            fstep = 0
            ok_n = 0
            for j, t in enumerate(tiles):
                fstep += self.fhi[t] + (liftf if seq[j] == 'U' else 0)
                back = (j + 1) * (1 + liftf)
                if self.eff_fuel - fstep - back - ret_need < 20:
                    break
                ok_n = j + 1
            if ok_n == 0:
                return None
            seq = seq[:ok_n]
        return {"type": "moves", "seq": "".join(seq)}

    def _best_ore(self, final):
        best = None
        bs = 0.0
        d1 = self.d1
        for i in self.ore_list:
            d = d1[i]
            if d >= 250:
                continue
            o = self.ore[i] - 1
            if not self._wanted(o):
                continue
            if final and o != 0 and d > 45:
                continue
            s = self.val[o] / (d + 10.0)
            if s > bs:
                bs = s
                best = i
        return best

    def _jettison_for(self, o):
        free = self.cap - self.mass
        needm = MASS[o] - free
        if needm <= 0:
            return None
        items = {}
        order = sorted(range(6), key=lambda j: self.dens[j])
        for j in order:
            if self.dens[j] >= 0.6 * self.dens[o]:
                break
            c = self.rig.cargo[j]
            n = 0
            while c > 0 and needm > 0:
                c -= 1
                n += 1
                needm -= MASS[j]
            if n:
                items[C.ORE_GLYPHS[j]] = n
            if needm <= 0:
                break
        if needm > 0 or not items:
            return None
        return {"type": "jettison", "items": items}

    def _mine(self):
        rig = self.rig
        kv = self.kv
        ret_need = self.d2[BASE_T]
        # termination checks
        go_home = False
        if rig.hull <= 50 and not self.kits:
            go_home = True
        if self.eff_fuel < ret_need + 30:
            go_home = True
        if self.cap - self.mass < 12:
            go_home = True
        if self._ready() and (kv.tick > 2000 or kv.calls > 280):
            go_home = True
        if not go_home:
            tgt = self._best_ore(False)
            if tgt is not None:
                o = self.ore[tgt] - 1
                # rough round-trip feasibility
                ty = tgt // W
                m2 = min(self.cap, self.mass + MASS[o] + 20)
                if self.eff_fuel < self.d2[tgt] + ty * (1 + m2 // 80) + 25 + abs(tgt % W - 12) // 2:
                    tgt = None
            if tgt is not None:
                if self.term[tgt]:
                    seq, tiles = self._path(self.p1, tgt)
                    if len(seq) <= 1 or not any(self.need[t] for t in tiles):
                        j = self._jettison_for(self.ore[tgt] - 1)
                        if j:
                            return j
                a = self._goto(tgt, self.p1, check=True, ret_need=ret_need)
                if a:
                    return a
                go_home = True
            else:
                wp = self._next_wp()
                if wp is not None:
                    if self.pos == wp:
                        self.done_wp.add(wp)
                        if rig.fuel >= 4:
                            return {"type": "scan"}
                    a = self._goto(wp, self.p1, check=True, ret_need=ret_need)
                    if a:
                        return a
                go_home = True
        self.mode = 'RETURN'
        if self.at_base:
            self.mode = 'BASE'
            a = self._base()
            if a:
                return a
            # nothing to do at base: force something
            if self.mode == 'FINAL':
                return self._final()
            return {"type": "scan"}
        a = self._goto(BASE_T, self.p2, check=False)
        return a

    def _next_wp(self):
        """Exploration waypoints for bootstrap mining."""
        shaft = [(SHAFT_X, y) for y in (6, 13, 20, 27, 34, 41, 48, 54, 61, 67)]
        maxy = 69 if self.shield < 3 else 69
        for x, y in shaft:
            i = y * W + x
            if i in self.done_wp or y > maxy:
                continue
            if self.d1[i] >= INF:
                self.done_wp.add(i)
                continue
            return i
        lat = [(16, 64), (25, 64), (16, 50), (25, 50), (16, 40), (25, 40), (16, 22), (25, 22), (25, 10)]
        best = None
        bd = INF
        for x, y in lat:
            i = y * W + x
            if i in self.done_wp:
                continue
            d = self.d1[i]
            if d < bd:
                bd = d
                best = i
        return best

    # ------------------------------------------------------------------
    def _final(self):
        rig = self.rig
        kv = self.kv
        d1, d2 = self.d1, self.d2
        row = (H - 1) * W
        dep = min(range(row, row + W), key=lambda i: d1[i])
        if d1[dep] >= INF:
            # keel gap unknown: explore for it
            return self._find_gap()
        need_dep = min(d2[i] for i in range(row, row + W))
        ticks_dep = d1[dep]
        calls_dep = (H - 1 - rig.y) / 7.0 * 2.3 + 12
        slack_f = self.eff_fuel - need_dep - 30
        self.tight = self.eff_fuel < need_dep + 45 and rig.y > 60
        slack_t = self.tick_left - ticks_dep * 1.2 - 80
        slack_c = self.calls_left - calls_dep - 6
        hfree = self.cap - 65 * rig.cargo[0]
        if slack_c > 0 and slack_t > 0 and slack_f > 0 and rig.hull > 30:
            tgt = self._best_ore(True)
            if tgt is not None:
                if 1.4 * d2[tgt] + 10 <= slack_f and 2 * d1[tgt] <= slack_t:
                    if self.term[tgt]:
                        seq, tiles = self._path(self.p1, tgt)
                        if len(seq) <= 1 or not any(self.need[t] for t in tiles):
                            j = self._jettison_for(self.ore[tgt] - 1)
                            if j:
                                return j
                    a = self._goto(tgt, self.p1, check=False)
                    if a:
                        return a
            # halvine exploration
            if hfree >= 65:
                wps = []
                if rig.y >= 100:
                    wps = [(5, 108), (16, 108), (27, 108)]
                elif 82 <= rig.y <= 95:
                    wps = [(16, 89), (26, 89)]
                best = None
                bd = INF
                for x, y in wps:
                    i = y * W + x
                    if i in self.done_wp or d1[i] >= INF:
                        continue
                    extra = 150 if y < 98 else 0
                    if 1.2 * d2[i] + 15 + extra > slack_f or 2 * d1[i] > slack_t - (300 if y < 98 else 0):
                        continue
                    if d1[i] < bd:
                        bd = d1[i]
                        best = i
                if best is not None:
                    if self.pos == best:
                        self.done_wp.add(best)
                        if rig.fuel >= 4:
                            return {"type": "scan"}
                    a = self._goto(best, self.p1, check=False)
                    if a:
                        return a
        a = self._goto(dep, self.p1, check=False)
        if a:
            return a
        return {"type": "moves", "seq": "D"}

    def _find_gap(self):
        rig = self.rig
        terr = self.terr
        kk = None
        for k in (30, 57, 98):
            if rig.y < k and not any(terr[k * W + x] not in (0, 9) for x in range(W)):
                kk = k
                break
        if kk is None:
            for k in (30, 57, 98):
                if rig.y < k:
                    kk = k
                    break
        if kk is None:
            return {"type": "moves", "seq": "D"}
        k = kk
        cands = [(SHAFT_X, k - 3), (3, k - 2), (11, k - 2), (24, k - 3), (28, k - 2)]
        for x, y in cands:
            i = y * W + x
            if (i, 'g') in self.done_wp or self.d1[i] >= INF:
                continue
            if self.pos == i:
                self.done_wp.add((i, 'g'))
                return {"type": "scan"}
            a = self._goto(i, self.p1, check=False)
            if a:
                return a
        # desperate: walk along the row above the keel
        return {"type": "moves", "seq": "L" if rig.x > 1 else "R"}


def make_policy():
    return Policy()
