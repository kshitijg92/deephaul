"""DeepHaul controller: trunk-tunnel mining trips, then a scanned final descent."""
from heapq import heappop, heappush

import os
DEBUG = bool(os.environ.get('DH_DEBUG'))
W, H = 32, 120
N = W * H
INF = 1e18
TG = '~.:=#%^&;X$_'
TMAP = {ch: i for i, ch in enumerate(TG)}
ORE_G = 'hctaqn'
ORE_MASS = (0, 65, 20, 12, 25, 18, 40)
BIT_TICKS = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6), (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))
BIT_FUEL = ((100,) * 6, (100, 75, 125, 150, 150, 150), (125, 125, 135, 135, 140, 140), (50,) * 6)
BITS = ('stock', 'comb', 'punch', 'auger')
BURN_G = ':=#%^&'
KEEL_BANDS = ((30, 31), (57,), (98, 99))
KEEL_ROWS = {30, 31, 57, 98, 99}
BAND_TERR = ((1, 17, (2, 3)), (18, 45, (2, 3, 4)), (46, 69, (3, 4, 5)), (70, 81, (6,)), (82, 118, (5, 7)))
SHIELD_PRICE = (350, 700, 180, 220)
HOLD_PRICE = (360, 240, 330, 650)
HOLD_VAL = (100, 140, 420, 550, 680)
LINE_PRICE = {'tank': (160, 200, 280, 580), 'hull': (120, 160, 220, 340), 'hold': HOLD_PRICE,
              'shield': SHIELD_PRICE, 'scanner': (260, 160, 180, 280)}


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
        self.final = False
        self.trunks = [8, 24]
        self.ti = 0
        self.scanned_at = set()
        self.bad = {}          # ore idx -> tank cap at which it was infeasible
        self.last_sig = None
        self.repeat = 0
        self.keel_tries = {}
        self.home_fail = 0
        self.t_final = 1600
        self.rem_val = 0
        self.fb = 0
        self.recalls = 0
        self.wps = [(15, 86), (15, 97), (15, 108)]
        self.jett = None

    # ------------------------------------------------------------------ parse
    def parse(self, obs):
        st = obs['status']
        self.st = st
        self.x, self.y = st['pos']
        self.fuel = st['fuel']
        self.fcap = st['fuel_cap']
        self.hull = st['hull']
        self.hcap = st['hull_cap']
        self.cr = st['credits']
        self.mass = st['cargo_mass']
        self.cap = st['cargo_cap']
        self.tick = st['tick']
        self.calls = st['calls_used']
        self.tiers = st['tiers']
        self.items = st['items']
        self.bit = BITS.index(st['bits']['active'])
        self.owned = st['bits']['owned']
        self.at_base = st['at_base']
        T = []
        for row in obs['known_terrain']:
            T.extend([TMAP[ch] for ch in row])
        self.T = T
        ore = [0] * N
        for x, y, g in obs['ores']:
            ore[y * W + x] = ORE_G.index(g) + 1
        self.ore = ore
        tot = [0] * N
        for k, counts in obs['scan_tot'].items():
            b = int(k) * W
            tot[b:b + W] = counts
        self.tot = tot
        flag = [False] * N
        for x, y, p, n in obs['hz']:
            if 2 * p >= n:
                flag[y * W + x] = True
        self.flag = flag
        self.burn_hi = [st['burn'][g][1] for g in BURN_G]
        self.price = [0] + [(st['prices'][g][0] + st['prices'][g][1]) / 2 for g in ORE_G]
        self.mkt = [100] + [st['surface_market_pct'][g] for g in ORE_G]
        self.shield = self.tiers['shield']

    # ------------------------------------------------------------------ costs
    def build_costs(self, flag_block):
        T, ore, tot, flag = self.T, self.ore, self.tot, self.flag
        bit = self.bit
        tc = [None] * 12
        tc[1] = tc[10] = tc[11] = (1, 1)
        for c in range(2, 9):
            slot = 0 if c == 8 else c - 2
            tc[c] = ((self.burn_hi[slot] * BIT_FUEL[bit][slot] + 99) // 100, BIT_TICKS[bit][slot])
        unk = [None] * H
        unk[0] = unk[H - 1] = (1, 1)
        for lo, hi, terr in BAND_TERR:
            c = (max(tc[t][0] for t in terr), max(tc[t][1] for t in terr))
            for y in range(lo, hi + 1):
                unk[y] = c
        fuel = [0] * N
        ticks = [0] * N
        pen = [0.0] * N
        shield = self.shield
        for y in range(H):
            lvl = heat_level(y)
            base = y * W
            if lvl - shield >= 1:
                continue
            keel = y in KEEL_ROWS
            for x in range(W):
                i = base + x
                t = T[i]
                if t == 9:
                    continue
                if t == 0:
                    if keel:
                        continue
                    f, k = unk[y]
                    fuel[i] = f
                    ticks[i] = k
                    if 4 <= y < H - 1:
                        pen[i] = 2.0
                    continue
                f, k = tc[t]
                if t in (1, 10, 11):
                    fuel[i] = f
                    ticks[i] = k
                    continue
                if ore[i]:
                    fuel[i] = f
                    ticks[i] = k
                    continue
                if flag[i]:
                    if flag_block:
                        continue
                    pen[i] = 400.0
                elif tot[i] == 0 and y >= 4:
                    pen[i] = 2.0
                fuel[i] = f
                ticks[i] = k
        return fuel, ticks, pen

    def dijk(self, src, mass, fuel, ticks, pen, ore, goal=None, goal_row=None, goal_base=False, ore_block=False, free_ore=False):
        """Returns (dist, fu, tk, prev, goal_idx)."""
        lf = mass // 80
        lt = mass // 400
        room = -1 if ore_block else (10 ** 6 if free_ore else self.cap - mass)
        dist = [INF] * N
        fu = [0] * N
        tk = [0] * N
        prev = [-1] * N
        dist[src] = 0.0
        heap = [(0.0, src)]
        found = -1
        while heap:
            d, i = heappop(heap)
            if d > dist[i]:
                continue
            y = i // W
            if goal is not None:
                if i == goal:
                    found = i
                    break
            elif goal_row is not None:
                if y == goal_row:
                    found = i
                    break
            elif goal_base:
                if y == 0 and 12 <= i <= 19:
                    found = i
                    break
            x = i - y * W
            fi = fu[i]
            ti = tk[i]
            if y < H - 1:
                j = i + W
                f = fuel[j]
                if f and (not ore[j] or ORE_MASS[ore[j]] <= room):
                    nd = d + f + 0.4 * ticks[j] + pen[j]
                    if nd < dist[j]:
                        dist[j] = nd; fu[j] = fi + f; tk[j] = ti + ticks[j]; prev[j] = i
                        heappush(heap, (nd, j))
            if x > 0:
                j = i - 1
                f = fuel[j]
                if f and (not ore[j] or ORE_MASS[ore[j]] <= room):
                    nd = d + f + 0.4 * ticks[j] + pen[j]
                    if nd < dist[j]:
                        dist[j] = nd; fu[j] = fi + f; tk[j] = ti + ticks[j]; prev[j] = i
                        heappush(heap, (nd, j))
            if x < W - 1:
                j = i + 1
                f = fuel[j]
                if f and (not ore[j] or ORE_MASS[ore[j]] <= room):
                    nd = d + f + 0.4 * ticks[j] + pen[j]
                    if nd < dist[j]:
                        dist[j] = nd; fu[j] = fi + f; tk[j] = ti + ticks[j]; prev[j] = i
                        heappush(heap, (nd, j))
            if y > 0:
                j = i - W
                f = fuel[j]
                if f and (not ore[j] or ORE_MASS[ore[j]] <= room):
                    f2 = f + lf
                    t2 = ticks[j] + lt
                    nd = d + f2 + 0.4 * t2 + pen[j]
                    if nd < dist[j]:
                        dist[j] = nd; fu[j] = fi + f2; tk[j] = ti + t2; prev[j] = i
                        heappush(heap, (nd, j))
        return dist, fu, tk, prev, found

    @staticmethod
    def path_of(prev, goal):
        p = []
        i = goal
        while i != -1:
            p.append(i)
            i = prev[i]
        p.reverse()
        return p

    @staticmethod
    def seq_of(path):
        s = []
        for a, b in zip(path, path[1:]):
            d = b - a
            s.append('D' if d == W else 'U' if d == -W else 'R' if d == 1 else 'L')
        return ''.join(s)

    # ------------------------------------------------------------------ helpers
    def exit_cost(self, pos, mass, fuel, ticks, pen, ore):
        """Fuel/ticks upper bound to finish (base in trip mode, depot in final)."""
        if self.final:
            d, fu, tk, pv, g = self.dijk(pos, mass, fuel, ticks, pen, ore, goal_row=H - 1, ore_block=True)
        else:
            d, fu, tk, pv, g = self.dijk(pos, mass, fuel, ticks, pen, ore, goal_base=True, ore_block=True)
        if g < 0:
            return None
        return fu[g], tk[g]

    def fuel_avail(self):
        if self.final:
            return self.fuel + 150 * self.items['fuel_cell']
        return self.fuel

    def ore_value(self, o):
        if self.final:
            return self.price[o]
        return self.price[o] * self.mkt[o] / 100.0

    def exec_seq(self, path, allow_scan=True):
        """Turn an index path (starting at the rig) into an action with scan/fuel truncation."""
        T, ore, tot = self.T, self.ore, self.tot
        cur = path[0]
        n = 0
        fuel_left = self.fuel
        lf = self.mass // 80
        for a, b in zip(path, path[1:]):
            t = T[b]
            y = b // W
            solid = t == 0 or (2 <= t <= 8)
            if allow_scan and solid and not ore[b] and tot[b] == 0 and 4 <= y < H - 1:
                if (cur, t) not in self.scanned_at or t == 0:
                    if a not in self.scanned_at:
                        break
            f = self.cfuel[b] + (lf if b == a - W else 0)
            if fuel_left - f < 3:
                break
            fuel_left -= f
            n += 1
            if n >= 64:
                break
        if n == 0:
            b = path[1]
            f = self.cfuel[b] + (lf if b == path[0] - W else 0)
            if self.fuel - f < 3:
                if self.items['fuel_cell'] > 0:
                    return {"type": "use", "item": "fuel_cell"}
                if self.fuel - f < 0:
                    return None
                return {"type": "moves", "seq": self.seq_of(path[:2])}
            if cur not in self.scanned_at:
                self.scanned_at.add(cur)
                return {"type": "scan"}
            return {"type": "moves", "seq": self.seq_of(path[:2])}
        return {"type": "moves", "seq": self.seq_of(path[:n + 1])}

    # ------------------------------------------------------------------ mining tour
    def exit_arrays(self):
        fuel, ticks, pen = self.build_costs(flag_block=False)
        if self.final:
            T = self.T
            for y in KEEL_ROWS:
                if y <= self.y:
                    continue
                for x in range(W):
                    i = y * W + x
                    if T[i] == 0:
                        fuel[i] = 60
                        ticks[i] = 50
        return fuel, ticks, pen

    def density(self, o):
        return self.ore_value(o) / ORE_MASS[o]

    def ideal(self, dist, ore_idx):
        """Final mode: best hold content among cargo and reachable known ore.
        Returns (want set of ore idx, drop dict of cargo to jettison)."""
        items = []
        cargo = self.st['cargo']
        for o in range(1, 7):
            n = cargo[ORE_G[o - 1]]
            dn = self.density(o)
            for _ in range(n):
                items.append((dn, 0, o))
        for i in ore_idx:
            if dist[i] >= INF or i // W < self.y - 6:
                continue
            o = self.ore[i]
            items.append((self.density(o) * 0.7, i + 1, o))
        items.sort(key=lambda t: -t[0])
        room = self.cap
        want = set()
        drop = {}
        for dn, ref, o in items:
            m = ORE_MASS[o]
            if m <= room:
                room -= m
                if ref:
                    want.add(ref - 1)
            elif not ref:
                drop[ORE_G[o - 1]] = drop.get(ORE_G[o - 1], 0) + 1
        return want, drop

    def plan_tour(self):
        cross = (not self.final) and self.hull >= 61
        fuel, ticks, pen = self.build_costs(flag_block=not cross)
        if cross:
            flag = self.flag
            for i in range(N):
                if pen[i] >= 400.0:
                    pen[i] = 160.0
        efuel, eticks, epen = self.exit_arrays()
        ore = list(self.ore)
        pos = self.y * W + self.x
        mass = self.mass
        avail = self.fuel_avail()
        tick_now = self.tick
        full = []
        ntarget = 0
        shield = self.shield
        ore_idx = [i for i in range(N) if ore[i] and self.T[i] != 0 and heat_level(i // W) <= shield]
        self.jett = None
        want = None
        if self.final:
            save_cap = self.cap
            d0, _, _, _, _ = self.dijk(pos, 0, fuel, ticks, pen, ore)
            want, drop = self.ideal(d0, ore_idx)
            rem = sorted(((self.density(ore[i]), ORE_MASS[ore[i]], self.ore_value(ore[i])) for i in ore_idx
                          if d0[i] < INF and self.density(ore[i]) >= 4.0), reverse=True)
            room_r = self.cap
            self.rem_val = 0
            for dn, m_, v_ in rem:
                if m_ <= room_r:
                    room_r -= m_
                    self.rem_val += v_
            if drop and want and not self.at_base:
                need = sum(ORE_MASS[ore[i]] for i in want)
                if self.cap - self.mass < need:
                    self.jett = drop
                    return []
        else:
            d0, _, _, _, _ = self.dijk(pos, 0, fuel, ticks, pen, ore, free_ore=True)
            items = sorted(((self.density(ore[i]) / (1.0 + d0[i] / 200.0), i) for i in ore_idx
                            if d0[i] < INF and self.bad.get(i, -1) != self.fcap), reverse=True)
            room_w = self.cap - self.mass
            want = set()
            for sc_, i in items:
                m_ = ORE_MASS[ore[i]]
                if m_ <= room_w:
                    room_w -= m_
                    want.add(i)
        margin = 25 if self.final else 45
        tick_end = 3000 - 110 if self.final else (self.t_final + 150 if getattr(self, 'est_cr', 0) >= self.need_min() else 2400)
        while len(full) < 56 and ntarget < 6:
            room = self.cap - mass
            cands = [i for i in ore_idx if ore[i] and ORE_MASS[ore[i]] <= room
                     and self.bad.get(i, -1) != self.fcap and self.ore_value(ore[i]) >= 6
                     and (want is None or i in want)]
            if not cands:
                break
            dist, fu, tk, prev, _ = self.dijk(pos, mass, fuel, ticks, pen, ore)
            best = None
            bs = 0
            for i in cands:
                d = dist[i]
                if d >= INF:
                    continue
                if self.final and i // W < self.y - 6:
                    continue
                sc = self.ore_value(ore[i]) / (d + 6.0)
                if sc > bs:
                    bs = sc
                    best = i
            if best is None:
                break
            path = self.path_of(prev, best)
            m = mass
            f_used = 0
            t_used = 0
            ok = True
            for u, v in zip(path, path[1:]):
                f_used += fuel[v] + (m // 80 if v == u - W else 0)
                t_used += ticks[v] + (m // 400 if v == u - W else 0)
                if ore[v]:
                    if m + ORE_MASS[ore[v]] > self.cap:
                        ok = False
                        break
                    m += ORE_MASS[ore[v]]
            if not ok:
                ore_idx = [i for i in ore_idx if i != best]
                ntarget += 1
                continue
            saved = [(v, fuel[v], ticks[v], ore[v], efuel[v], eticks[v], epen[v]) for v in path[1:]]
            for v in path[1:]:
                fuel[v] = 1; ticks[v] = 1; ore[v] = 0
                efuel[v] = 1; eticks[v] = 1; epen[v] = 0.0
            ec = self.exit_cost(best, m, efuel, eticks, epen, ore)
            feasible = ec is not None and avail - f_used - ec[0] >= margin and \
                tick_now + t_used + ec[1] <= tick_end
            if not feasible:
                if DEBUG:
                    import sys
                    print("INFEAS", self.tick, (self.x, self.y), (best % W, best // W), "f_used", f_used, "ec", ec,
                          "avail", avail, "m", m, "tend", tick_end, file=sys.stderr)
                for v, f0, t0, o0, f1, t1, p1 in saved:
                    fuel[v] = f0; ticks[v] = t0; ore[v] = o0
                    efuel[v] = f1; eticks[v] = t1; epen[v] = p1
                if full:
                    break
                if self.at_base and self.fuel >= self.fcap - 5 and not self.final:
                    self.bad[best] = self.fcap
                ore_idx = [i for i in ore_idx if i != best]
                ntarget += 1
                continue
            full.extend(path[1:] if full else path)
            pos = best
            mass = m
            avail -= f_used
            tick_now += t_used
            ntarget += 1
        return full

    # ------------------------------------------------------------------ explore
    def explore_target(self):
        """First unknown tile down the current trunk column (trip mode)."""
        while self.ti < len(self.trunks):
            tx = self.trunks[self.ti]
            limit = 69 if self.shield < 3 else 118
            for y in range(1, limit + 1):
                if y in KEEL_ROWS:
                    continue
                if self.T[y * W + tx] == 0:
                    return y * W + tx
            self.ti += 1
        return None

    def keel_scan_spot(self, fuel, ticks, pen, src):
        """Position above the first keel band without a known gap, to scan from."""
        T = self.T
        for band in KEEL_BANDS:
            top = band[0]
            if self.y >= top:
                continue
            gap = False
            for x in range(W):
                if all(T[r * W + x] not in (0, 9) for r in band):
                    gap = True
                    break
            if gap:
                continue
            return top - 1
        return None

    # ------------------------------------------------------------------ base
    def need_min(self):
        n = sum(SHIELD_PRICE[self.shield:3]) + 60
        cells = self.items['fuel_cell']
        if self.tick > 2150:
            return n + 110 * max(0, (1 if self.fcap >= 540 else 2) - cells)
        if 'auger' not in self.owned:
            n += 210
        want = 0 if self.fcap >= 540 else (1 if self.fcap >= 390 else 2)
        n += 110 * max(0, want - cells)
        return n

    def base_action(self):
        if self.mass > 0:
            return {"type": "sell"}
        cr = self.cr
        tiers = self.tiers
        hold = tiers['hold']
        sh = self.shield
        if not self.final:
            need = self.need_min()
            done = self.ti >= len(self.trunks) and not self.any_ore
            rich = sum(SHIELD_PRICE[sh:3]) + 60 + (0 if 'auger' in self.owned else 210) + 330
            rich += (sum(HOLD_PRICE[hold:2]) if hold < 2 else 0) + sum(LINE_PRICE['scanner'][tiers['scanner']:3])
            rich += sum(LINE_PRICE['tank'][tiers['tank']:2]) + 160 + 220
            if (cr >= rich and self.tick > 300) or (cr >= need and (self.tick > self.t_final or done)):
                self.final = True
            elif self.tick < 1300 and hold < 2 and cr >= HOLD_PRICE[hold] + 35:
                return {"type": "buy", "item": "hold"}
            elif self.tick < 1700 and hold >= 2 and tiers['tank'] < 2 and cr >= LINE_PRICE['tank'][tiers['tank']] + 70:
                return {"type": "buy", "item": "tank"}
        if self.final:
            if sh < 3:
                if cr >= SHIELD_PRICE[sh]:
                    return {"type": "buy", "item": "shield"}
                return None
            if 'auger' not in self.owned and cr >= 210 + 170:
                return {"type": "buy", "item": "auger"}
            if 'auger' in self.owned and self.bit != 3:
                return {"type": "switch_bit", "bit": "auger"}
            want_cells = 3
            if self.items['fuel_cell'] < want_cells and cr >= 110 + 60 + 2 * max(0, self.hcap - self.hull):
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            # provision against the worst-case burn to the depot
            efuel, eticks, epen = self.exit_arrays()
            ec = self.exit_cost(self.y * W + self.x, 0, efuel, eticks, epen, self.ore)
            need_fu = (ec[0] if ec else 600) + 150
            have_fu = self.fcap + 150 * self.items['fuel_cell']
            if have_fu < need_fu:
                if self.items['fuel_cell'] < 3 and cr >= 110 + 60:
                    return {"type": "buy", "item": "fuel_cell", "qty": 1}
                if tiers['tank'] < 3 and cr >= LINE_PRICE['tank'][tiers['tank']] + 60:
                    return {"type": "buy", "item": "tank"}
            if hold < 2 and cr >= sum(HOLD_PRICE[hold:2]) + 100:
                return {"type": "buy", "item": "hold"}
            early = self.tick < 2300
            sc, tk_ = tiers['scanner'], tiers['tank']
            order = []
            if sc < 1:
                order.append(('scanner', 260))
            if tk_ < 1:
                order.append(('tank', 160))
            if sc < 2:
                order.append(('scanner', LINE_PRICE['scanner'][sc] if sc == 1 else 10 ** 9))
            if tk_ < 2:
                order.append(('tank', LINE_PRICE['tank'][tk_] if tk_ == 1 else 10 ** 9))
            if early:
                for line, price in order:
                    if price < 10 ** 8 and cr >= price + 90:
                        return {"type": "buy", "item": line}
                    break
            if self.items['repair_kit'] < 1 and cr >= 160 + 90:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            if self.items['recall'] < 1 and cr >= 220 + 90 and self.tick < 2100 and self.recalls < 3:
                return {"type": "buy", "item": "recall", "qty": 1}
            if early and sc == 2 and cr >= 180 + 150:
                return {"type": "buy", "item": "scanner"}
            if self.items['fuel_cell'] < 3 and cr >= 110 + 150:
                return {"type": "buy", "item": "fuel_cell", "qty": 1}
            if early and hold == 2 and cr >= 330 + 300:
                return {"type": "buy", "item": "hold"}
            if early and tk_ == 2 and cr >= 280 + 600:
                return {"type": "buy", "item": "tank"}
            if hold == 3 and cr >= 650 + 1200 and self.tick < 2100:
                return {"type": "buy", "item": "hold"}
            if sc == 3 and cr >= 280 + 1500 and self.tick < 2100:
                return {"type": "buy", "item": "scanner"}
        if self.hull < self.hcap and cr >= 2 * (self.hcap - self.hull) + 60:
            return {"type": "buy", "item": "repair"}
        if self.hull < self.hcap - 30 and cr > 70:
            return {"type": "buy", "item": "repair", "qty": min(self.hcap - self.hull, (cr - 60) // 2)}
        if self.fuel < self.fcap and cr > 0:
            miss = self.fcap - self.fuel
            if cr * 5 < miss:
                return {"type": "buy", "item": "refuel", "qty": cr * 5}
            return {"type": "buy", "item": "refuel"}
        return None

    # ------------------------------------------------------------------ act
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            if DEBUG:
                import traceback, sys
                traceback.print_exc(file=sys.stderr)
            a = None
        if a is None and DEBUG:
            import sys
            print("FALLBACK at", self.x, self.y, file=sys.stderr)
        if a is None:
            a = self.fallback()
        sig = (repr(a), self.x, self.y, self.fuel, self.tick)
        if sig == self.last_sig:
            self.repeat += 1
            if self.repeat >= 2:
                a = self.fallback(alt=self.repeat)
        else:
            self.repeat = 0
        self.last_sig = sig
        return a

    def fallback(self, alt=0):
        try:
            self.fb = getattr(self, 'fb', 0) + 1
            if self.at_base and self.mass > 0 and alt < 3:
                return {"type": "sell"}
            if self.fuel < 20 and self.items['fuel_cell'] > 0:
                return {"type": "use", "item": "fuel_cell"}
            k = self.fb % 6
            if k == 1:
                return {"type": "scan"}
            pref = "DLRDRL" if self.final else "ULRURL"
            return {"type": "moves", "seq": pref[k]}
        except Exception:
            return {"type": "scan"}

    def route(self, fuel, ticks, pen, **goal):
        """Path to a goal: avoid ore unless that forces a big detour / flagged tiles;
        then pass through ore, jettisoning the cheapest cargo if it does not fit."""
        pos = self.y * W + self.x
        sets = []
        if self.hull < 60:
            sets.append(self.build_costs(flag_block=True))
        sets.append((fuel, ticks, pen))
        for bf, bt, bp in sets:
            dA, fu, tk, prevA, gA = self.dijk(pos, self.mass, bf, bt, bp, self.ore, ore_block=True, **goal)
            dC, fu, tk, prevC, gC = self.dijk(pos, self.mass, bf, bt, bp, self.ore, free_ore=True, **goal)
            if gA >= 0 and (gC < 0 or dA[gA] <= dC[gC] + 300):
                return self.path_of(prevA, gA), None
            if gC >= 0:
                path = self.path_of(prevC, gC)
                m = self.mass
                for v in path[1:]:
                    o = self.ore[v]
                    if o:
                        m += ORE_MASS[o]
                if m > self.cap:
                    j = self.make_room(m - self.cap)
                    if j:
                        return None, j
                return path, None
        return None, None

    def make_room(self, kg):
        cargo = self.st['cargo']
        units = []
        for o in range(1, 7):
            units += [(self.density(o), o)] * cargo[ORE_G[o - 1]]
        units.sort()
        drop = {}
        freed = 0
        for dn, o in units:
            if freed >= kg:
                break
            drop[ORE_G[o - 1]] = drop.get(ORE_G[o - 1], 0) + 1
            freed += ORE_MASS[o]
        if not drop:
            return None
        return {"type": "jettison", "items": drop}

    def sim_path(self, path):
        """Simulate an index path: (fuel_ub, ticks, mass_after)."""
        m = self.mass
        f = 0
        t = 0
        fuel, ticks = self.cfuel, self.cticks
        ore = self.ore
        seen = set()
        for u, v in zip(path, path[1:]):
            up = v == u - W
            if v in seen:
                f += 1 + (m // 80 if up else 0)
                t += 1 + (m // 400 if up else 0)
                continue
            seen.add(v)
            f += fuel[v] + (m // 80 if up else 0)
            t += ticks[v] + (m // 400 if up else 0)
            if ore[v]:
                m += ORE_MASS[ore[v]]
        return f, t, m

    def exit_after(self, path):
        """(fuel left after path and exit, ticks at exit) assuming path tiles become open."""
        f, t, m = self.sim_path(path)
        efuel, eticks, epen = self.exit_arrays()
        ore = list(self.ore)
        for v in path[1:]:
            if efuel[v]:
                efuel[v] = 1
                eticks[v] = 1
                epen[v] = 0.0
            ore[v] = 0
        ec = self.exit_cost(path[-1], m, efuel, eticks, epen, ore)
        if ec is None:
            return None
        return self.fuel_avail() - f - ec[0], self.tick + t + ec[1]

    def reserve(self, y=None):
        if not self.final:
            return 45
        y = self.y if y is None else y
        return 40 + int((H - 1 - y) * 1.2)

    def path_prefix(self, action, path):
        if action and action.get("type") == "moves":
            return path[:len(action["seq"]) + 1]
        return None

    def go_home(self, fuel, ticks, pen):
        if self.at_base:
            return None
        pos0 = self.y * W + self.x
        if self.mass >= 80 and self.items['fuel_cell'] == 0:
            ec = self.exit_cost(pos0, self.mass, fuel, ticks, pen, self.ore)
            if ec is not None and self.fuel < ec[0] + 8:
                for lf in range(self.mass // 80 - 1, -1, -1):
                    tm = lf * 80 + 79
                    ec2 = self.exit_cost(pos0, tm, fuel, ticks, pen, self.ore)
                    if ec2 is not None and self.fuel >= ec2[0] + 8:
                        j = self.make_room(self.mass - tm)
                        if j:
                            return j
                        break
                else:
                    j = self.make_room(self.mass)
                    if j:
                        return j
        path, j = self.route(fuel, ticks, pen, goal_base=True)
        if j:
            return j
        if not path or len(path) < 2:
            return None
        return self.exec_seq(path)

    def _act(self, obs):
        self.parse(obs)
        pos = self.y * W + self.x
        self.any_ore = False
        # emergency consumables
        if self.hull <= min(55, self.hcap - 45) and self.items['repair_kit'] > 0:
            return {"type": "use", "item": "repair_kit"}
        if self.fuel < 25 and self.items['fuel_cell'] > 0 and not self.at_base:
            return {"type": "use", "item": "fuel_cell"}

        fuel, ticks, pen = self.build_costs(flag_block=False)
        self.cfuel = fuel
        self.cticks = ticks

        if not self.final:
            cargo = self.st['cargo']
            self.est_cr = self.cr + sum(cargo[ORE_G[o - 1]] * self.ore_value(o) for o in range(1, 7)) * 0.8
            late = (self.tick > self.t_final + 160 or self.calls > 290) and self.est_cr >= self.need_min()
            if late and not self.at_base:
                a = self.go_home(fuel, ticks, pen)
                if a:
                    return a
            # hull safety: go home to repair
            if self.hull < 61 and self.hull < self.hcap and not self.at_base:
                a = self.go_home(fuel, ticks, pen)
                if a:
                    return a
        tour = self.plan_tour()
        self.any_ore = bool(tour)
        if self.jett:
            return {"type": "jettison", "items": self.jett}
        if self.at_base:
            a = self.base_action()
            if a:
                return a
        if tour:
            a = self.exec_seq(tour)
            pp = self.path_prefix(a, tour)
            if pp:
                ea = self.exit_after(pp)
                if DEBUG:
                    import sys
                    print("GUARD", self.tick, (self.x, self.y), a, ea, self.sim_path(pp), self.mass, file=sys.stderr)
                if ea is None or ea[0] < self.reserve() - 10:
                    a = None
            if a and a["type"] == "scan" and not self.final and not self.at_base:
                ec = self.exit_cost(pos, self.mass, fuel, ticks, pen, self.ore)
                if ec is None or self.fuel - 4 - ec[0] < 30:
                    a = None
            if a:
                return a

        if self.final:
            if (self.items['recall'] > 0 and not self.at_base and self.y >= 60 and self.tick <= 2150
                    and self.rem_val >= 2000 and self.calls < 330 and self.recalls < 3):
                self.recalls += 1
                return {"type": "use", "item": "recall"}
            return self.final_step(fuel, ticks, pen)

        # trip mode, nothing to mine from here
        room = self.cap - self.mass
        if room < 12 and not self.at_base:
            a = self.go_home(fuel, ticks, pen)
            if a:
                return a
        while True:
            tgt = self.explore_target()
            if tgt is None:
                break
            d, fu, tk, prev, g = self.dijk(pos, self.mass, fuel, ticks, pen, self.ore, goal=tgt)
            if g < 0:
                # blocked by keel: go scan above it
                row = self.keel_scan_spot(fuel, ticks, pen, pos)
                tx = self.trunks[self.ti]
                key = (self.ti, row)
                if row is None or self.keel_tries.get(key, 0) >= 2:
                    self.ti += 1
                    continue
                spot = row * W + tx
                if pos == spot:
                    self.keel_tries[key] = self.keel_tries.get(key, 0) + 1
                    if pos in self.scanned_at and self.keel_tries[key] >= 2:
                        self.ti += 1
                        continue
                    self.scanned_at.add(pos)
                    return {"type": "scan"}
                d, fu, tk, prev, g = self.dijk(pos, self.mass, fuel, ticks, pen, self.ore, goal=spot)
                if g < 0:
                    self.ti += 1
                    continue
            path = self.path_of(prev, g)
            if self.at_base and self.fuel >= self.fcap - 5:
                ea = self.exit_after(path)
                if ea is None or ea[0] < 40:
                    self.ti += 1      # trunk too deep for this tank
                    continue
            a = self.exec_seq(path)
            pp = self.path_prefix(a, path)
            if pp:
                ea = self.exit_after(pp)
                if ea is None or ea[0] < 40:
                    if self.at_base:
                        self.ti += 1
                        continue
                    h = self.go_home(fuel, ticks, pen)
                    if h:
                        return h
                return a
            if a:
                ec = self.exit_cost(pos, self.mass, fuel, ticks, pen, self.ore)
                if a["type"] == "scan" and (ec is None or self.fuel - 4 - ec[0] < 30) and not self.at_base:
                    h = self.go_home(fuel, ticks, pen)
                    if h:
                        return h
                return a
            break
        # nothing left to explore
        if not self.at_base:
            a = self.go_home(fuel, ticks, pen)
            if a:
                return a
        # at base with nothing to do: start final if properly affordable, else widen the search
        shield_need = sum(SHIELD_PRICE[self.shield:3])
        extra = [c for c in (16, 29, 3) if c not in self.trunks]
        if self.cr >= self.need_min() or (self.cr >= shield_need and (not extra or self.tick > 2350)):
            self.final = True
            a = self.base_action()
            if a:
                return a
            return self.final_step(fuel, ticks, pen)
        if extra and self.tick < 2700:
            self.trunks.append(extra[0])
            return {"type": "scan"} if (self.y * W + self.x) not in self.scanned_at and not self.scanned_at.add(self.y * W + self.x) else {"type": "moves", "seq": "R" if self.x < 19 else "L"}
        # nothing affordable and nowhere to look: idle cheaply at base
        return {"type": "moves", "seq": "R" if self.x < 19 else "L"}

    def final_step(self, fuel, ticks, pen):
        pos = self.y * W + self.x
        if self.shield < 3:
            return self.fallback()
        # scan waypoints in the core (skip when short on time/fuel)
        while self.wps:
            wx, wy = self.wps[0]
            if self.y > wy + 2 or self.tick > 2550 or self.calls > 360:
                self.wps.pop(0)
                continue
            spot = wy * W + wx
            if pos == spot:
                self.wps.pop(0)
                if pos not in self.scanned_at:
                    self.scanned_at.add(pos)
                    return {"type": "scan"}
                continue
            d, fu, tk, prev, g = self.dijk(pos, self.mass, fuel, ticks, pen, self.ore, goal=spot, ore_block=True)
            if g < 0:
                d, fu, tk, prev, g = self.dijk(pos, self.mass, fuel, ticks, pen, self.ore, goal=spot)
            if g < 0:
                if self.T[spot] not in (0, 9) and self.ore[spot]:
                    # the spot is an ore tile we cannot take: scan from where we are if close
                    if abs(self.x - wx) + abs(self.y - wy) <= 4:
                        self.wps.pop(0)
                        if pos not in self.scanned_at:
                            self.scanned_at.add(pos)
                            return {"type": "scan"}
                        continue
                    self.wps[0] = (wx - 1 if wx > 12 else wx + 3, wy)
                    continue
                break    # probably behind an unknown keel gap: handled below
            # fuel/tick feasibility of the detour
            path = self.path_of(prev, g)
            ea = self.exit_after(path)
            if ea is None or ea[0] < self.reserve(wy) + 25 or ea[1] > 2800:
                self.wps.pop(0)
                continue
            a = self.exec_seq(path)
            if a:
                return a
            self.wps.pop(0)
        path, j = self.route(fuel, ticks, pen, goal_row=H - 1)
        if j:
            return j
        if not path:
            row = self.keel_scan_spot(fuel, ticks, pen, pos)
            if row is None:
                return self.fallback()
            for tx in (8, 24, 3, 13, 19, 29):
                spot = row * W + tx
                if spot in self.scanned_at:
                    continue
                if pos == spot:
                    self.scanned_at.add(pos)
                    return {"type": "scan"}
                path, j = self.route(fuel, ticks, pen, goal=spot)
                if j:
                    return j
                if path:
                    break
            if not path:
                if self.items['charge'] > 0:
                    return {"type": "use", "item": "charge", "dir": "D"}
                return self.fallback()
        if len(path) < 2:
            return {"type": "scan"}
        ea = self.exit_after(path)
        tight = ea is not None and (ea[0] < 10 + (H - 1 - self.y) * 0.6 or ea[1] > 2930)
        return self.exec_seq(path, allow_scan=(not tight) or self.y < 70 or self.hull < 70)


def make_policy():
    return Policy()
