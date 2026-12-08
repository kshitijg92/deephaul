"""DeepHaul controller using public map knowledge, trip planning and resource reserves."""
from heapq import heappop, heappush
import math
import numpy as np
from dh_api.constants import ARMOUR_PCT, BAND_MIX, BIT_FUEL_PCT, BIT_TICKS, KEEL_GAP_LEFT, ORE_GLYPHS, ORE_MASS, SCAN_R, TERRAIN_GLYPHS, profile
BITS = ('stock', 'comb', 'punch', 'auger')
KEYS = ('tank', 'hull', 'hold', 'shield', 'scanner')
MASS = np.array((0, *ORE_MASS))
TERRAIN = np.zeros(256, dtype=np.int8)
for _i, _c in enumerate(TERRAIN_GLYPHS):
    TERRAIN[ord(_c)] = _i
INF = 1000000000000.0

def buy(item, qty=None):
    a = {'type': 'buy', 'item': item}
    if qty is not None:
        a['qty'] = qty
    return a

def use(item, direction=None):
    a = {'type': 'use', 'item': item}
    if direction is not None:
        a['dir'] = direction
    return a

def route_search(costs, roots, offsets, up=0.0, reverse=False, limit=INF, stop=-1):
    """Dijkstra on a padded grid. Entering a tile costs its weight."""
    n = len(costs)
    dst = [INF] * n
    parent = [-1] * n
    heap = []
    for i in roots:
        dst[i] = 0.0
        heappush(heap, (0.0, i))
    while heap:
        d, i = heappop(heap)
        if dst[i] != d:
            continue
        if i == stop or d > limit:
            break
        for k, delta in enumerate(offsets):
            j = i + delta
            weight = costs[j]
            if weight >= INF:
                continue
            if reverse:
                nd = d + costs[i] + (up if k == 0 else 0.0)
            else:
                nd = d + weight + (up if k == 3 else 0.0)
            if nd < dst[j]:
                dst[j] = nd
                parent[j] = i
                heappush(heap, (nd, j))
    return (dst, parent)

def path_to(parent, end):
    route = [end]
    while parent[end] != -1:
        end = parent[end]
        route.append(end)
    route.reverse()
    return route

def path_from(parent, start):
    route = [start]
    while parent[start] != -1:
        start = parent[start]
        route.append(start)
    return route

def spread(a, r):
    p = np.pad(a, r)
    h, w = a.shape
    out = np.zeros(a.shape, dtype=float)
    for dy in range(-r, r + 1):
        d = int(math.sqrt(r * r - dy * dy))
        v = p[r + dy:r + dy + h, :]
        cs = np.pad(v.cumsum(axis=1), ((0, 0), (1, 0)))
        out += cs[:, r + d + 1:r + d + 1 + w] - cs[:, r - d:r - d + w]
    return out

def box(a, r):
    p = np.pad(a, r)
    h, w = a.shape
    cs = np.pad(p.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    s = 2 * r + 1
    return cs[s:s + h, s:s + w] - cs[:h, s:s + w] - cs[s:s + h, :w] + cs[:h, :w]

class Controller:
    """Episode-local controller. Uses only public observations and rules."""

    def reset(self, info):
        """Initialize episode-local map memory and grid indexing."""
        self.prof = profile(info['profile'])
        self.w = info['width']
        self.h = info['height']
        self.stride = self.w + 2
        self.n = self.stride * (self.h + 2)
        self.moves = (self.stride, -1, 1, -self.stride)
        self.dirs = dict(zip(self.moves, 'DLRU'))
        self.Y = np.arange(self.n) // self.stride - 1
        self.X = np.arange(self.n) % self.stride - 1
        self.rows = np.arange(self.h)[:, None]
        self.ix = (np.arange(self.h)[:, None] + 1) * self.stride + np.arange(1, self.w + 1)
        self.bases = list(range(self.stride + 13, self.stride + 21))
        self.floor = tuple(self.ix[-1].tolist())
        self.keels = self.prof.keel_rows
        self.gap_options = [(a, b) for a in KEEL_GAP_LEFT for b in KEEL_GAP_LEFT if abs(a - b) >= 8]
        self.gap_masks = np.array([[x in (a, a + 1, b, b + 1) for x in range(self.w)] for a, b in self.gap_options])
        self.gap_priors = np.array([1 / sum((abs(a - c) >= 8 for c in KEEL_GAP_LEFT)) for a, b in self.gap_options])
        self.ore_seen = np.zeros((self.h, self.w), dtype=np.int8)
        self.dead_ends = {}
        self.known_gap = {}
        self.macro = info['action_set'] != 'primitive'
        self.returning = False
        self.finishing = False
        self.last = None
        self.last_start = -1
        self.last_scan = -1
        self.trips = 0
        self.vent = False
        self.vent_likely = False
        self.saw_dense = False
        self.departed = False
        self.trip_level = 0
        self.phase = ''
        self.scan_count = 0
        self.maxdepth = 0
        self.high_bank = 0
        self.map_size = 0
        self.visits = np.zeros(self.n)
        self.stall = 0
        self.goal = -1
        self.risk_override = False
        self.blast_rows = set()
        self.lode_sales = []
        self.tripmax = 0
        self.fiscal = False
        self.fiscal_session = False
        self.save_recall = False
        self.floor_p = None
        self.floor_est = {}
        self.nscan = 0
        self.camp = -1
        self.near_stall = 0
        self.need_shield = 0
        self.early_farewell = False
        self.bonus_zone = False
        self.low_start = False
        self.loaded_departure = False
        self.expedition_final = False

    def decode(self, obs):
        """Read status and accumulate terrain, ore, and trip evidence from observations."""
        self.s = s = obs['status']
        self.x, self.y = s['pos']
        self.cur = (self.y + 1) * self.stride + self.x + 1
        self.maxdepth = max(self.maxdepth, self.y)
        self.tank, self.hull, self.hold, self.shield, self.scanner = [s['tiers'][x] for x in KEYS]
        self.mass, self.cap = (s['cargo_mass'], s['cargo_cap'])
        self.space = self.cap - self.mass
        self.hp, self.fuel, self.cash = (s['hull'], s['fuel'], s['credits'])
        self.fcap, self.hcap = (s['fuel_cap'], s['hull_cap'])
        self.bit = BITS.index(s['bits']['active'])
        self.items = s['items']
        self.time = s['tick_budget'] - s['tick']
        self.calls = s['call_cap'] - s['calls_used']
        self.cargo = np.array([s['cargo'][g] for g in ORE_GLYPHS])
        self.sold = np.array([s['sold_surface'][g] for g in ORE_GLYPHS])
        self.prices = np.array([0.0, *[sum(s['prices'][g]) * 0.5 for g in ORE_GLYPHS]])
        self.market = np.array([0.0, *np.maximum(0.4, 1 - 0.02 * (self.sold + 0.4 * self.cargo))])
        self.cargoval = float((self.cargo * self.prices[1:] * self.market[1:]).sum())
        self.t = TERRAIN[np.frombuffer(''.join(obs['known_terrain']).encode('ascii'), np.uint8)].reshape(self.h, self.w)
        self.o = np.zeros_like(self.t)
        for x, y, g in obs['ores']:
            self.o[y, x] = ORE_GLYPHS.index(g) + 1
        self.ore_seen = np.maximum(self.ore_seen, self.o)
        self.floor_p = None
        self.floor_est = {}
        self.tripmax = max(self.tripmax, self.y)
        self.saw_dense = bool(self.ore_seen[82:].any())
        core_seen = int(np.count_nonzero(self.t[84:116]))
        lode_seen = int(np.count_nonzero(self.t[46:70]))
        lode_ore = int(np.count_nonzero(self.ore_seen[46:70]))
        seam_seen = int(np.count_nonzero(self.t[78:82]))
        self.vent = not self.saw_dense and (bool(self.ore_seen[78:82].any()) or core_seen >= 290)
        self.vent_likely = not self.saw_dense and (self.vent or core_seen >= 105 or (lode_seen >= 330 and lode_ore <= lode_seen * 0.065))
        self.seam_seen = seam_seen
        self.core_seen = core_seen
        self.ore = np.pad(self.o, 1).ravel()
        self.massmap = MASS[self.ore]
        self.tile = np.pad(self.t, 1, constant_values=9).ravel()
        self.t[0, self.t[0] == 0] = 1
        self.t[-1, :] = 11
        self.unknown = self.t == 0
        self.tile[self.ix[0]] = self.t[0]
        self.tile[self.ix[-1]] = self.t[-1]
        self.isopen = (self.tile == 1) | (self.tile == 10) | (self.tile == 11)
        self.lift = self.mass // 80
        self.uptime = self.mass // 400
        self.base = s['at_base']
        if self.base and self.bit == 3 and (self.hold >= 2) and (self.shield < 3):
            self.high_bank = max(self.high_bank, self.cash)
        discovered = int((~self.unknown).sum())
        receipt = obs.get('last_receipt') or {}
        if self.last and self.last['type'] == 'sell':
            for ev in receipt.get('events', ()):
                if ev.get('e') == 'sell' and ev.get('market') == 'surface' and (self.tripmax >= 40):
                    self.lode_sales.append(ev.get('credits', 0))
            self.tripmax = 0
        low_a = s['prices']['a'][1] <= 57
        low_partner = s['prices']['q'][1] <= 61 or (s['prices']['t'][1] <= 32 and s['prices']['c'][0] >= 25)
        self.strict = low_a and low_partner
        if self.strict and (not self.fiscal) and (self.shield < 3) and (self.maxdepth >= 49) and self.lode_sales:
            quota = self.cash >= 1160 and self.time < 1830 or (self.high_bank >= 1240 and self.time < 1780)
            weak_lode = self.lode_sales[-1] < 710 and (self.prices[4] <= 61 or (self.prices[5] <= 54 and self.prices[4] < 90))
            if quota or (weak_lode and self.time < 2200):
                self.fiscal = True
        if not self.fiscal and self.shield < 3 and (self.maxdepth >= 48):
            weak_run = len(self.lode_sales) >= 2 and sum(self.lode_sales[-2:]) < 1340
            detected = self.prices[4] <= 74 and self.prices[5] <= 54 and bool(self.lode_sales)
            poor_verified = s['prices']['q'][1] <= 58 and s['prices']['a'][1] <= 90
            strong_nyx = np.count_nonzero(self.ore_seen[46:70] == 6) >= 2
            lean_late = self.cash >= 1080 and self.time < 1290 and self.lode_sales and (self.lode_sales[-1] < 540)
            if self.time < 1940 and self.high_bank < 1500 and (not strong_nyx) and (poor_verified and (weak_run or (detected and self.time < 2130)) or lean_late):
                self.fiscal = True
        if self.last and self.last['type'] == 'moves':
            consumed = any((e.get('e') in ('dig', 'pickup', 'cave', 'gas') for e in receipt.get('events', [])))
            if discovered > self.map_size or consumed:
                self.stall = 0
                self.visits *= 0.56
            else:
                self.stall += 1
                self.visits *= 0.9
            self.visits[self.cur] += 1.0
        self.map_size = discovered
        if self.base and self.departed:
            self.departed = False
            self.trips += 1
            self.returning = False
            self.trip_level = 0
            self.camp = -1
            self.early_farewell = False
            self.bonus_zone = False
            self.expedition_final = False
            self.goal = -1
            self.stall = 0
            self.visits.fill(0.0)
        if not self.base and self.y > 0:
            self.departed = True
            self.trip_level = max(self.trip_level, self.y)
        receipt = obs.get('last_receipt') or {}
        if self.last and self.last['type'] == 'moves':
            if self.last_start == self.cur and (not receipt.get('executed', 0)):
                if receipt.get('interrupted') in ('blocked', 'heat_lock', 'hold_full') or receipt.get('error') == 'blocked':
                    j = self.cur + self.moves['DLRU'.index(self.last['seq'][0])]
                    self.dead_ends[self.cur, j] = (self.mass, self.shield, int(self.tile[j]))
        self.prepare_costs(obs)

    def prepare_costs(self, obs):
        """Build public fuel and tick estimates and update tile-level hazard odds."""
        t, s = (self.t, self.s)
        fuel = np.ones(12)
        upper = fuel.copy()
        ft = fuel.copy()
        for i, g in enumerate(':=#%^&', start=2):
            lo, hi = s['burn'][g]
            pct = BIT_FUEL_PCT[self.bit][i - 2]
            upper[i] = (hi * pct + 99) // 100
            fuel[i] = sum(((k * pct + 99) // 100 for k in range(lo, hi + 1))) / (hi - lo + 1)
            ft[i] = BIT_TICKS[self.bit][i - 2]
        upper[8], fuel[8], ft[8] = (upper[2], fuel[2], ft[2])
        bu = fuel[t]
        bup = upper[t]
        bt = ft[t]
        gap_extra = np.zeros_like(bt)
        self.can_enter = t != 9
        for (_, lo, hi), mix in zip(self.prof.bands, BAND_MIX):
            unknown = self.unknown[lo:hi + 1]
            bu[lo:hi + 1][unknown] = sum((fuel[c] * p for c, p in mix)) / 1000
            bup[lo:hi + 1][unknown] = max((upper[c] for c, p in mix))
            bt[lo:hi + 1][unknown] = sum((ft[c] * p for c, p in mix)) / 1000
        for band in self.keels:
            sl = slice(band[0], band[-1] + 1)
            a = t[sl]
            gaps = (a == 4).any(axis=0)
            rock = (a == 9).any(axis=0)
            good = ~(self.gap_masks[:, rock].any(axis=1) | (~self.gap_masks[:, gaps]).any(axis=1))
            if good.any():
                p = self.gap_priors[good] @ self.gap_masks[good] / self.gap_priors[good].sum()
            else:
                p = self.gap_masks.mean(axis=0)
            can = p > 0.001
            self.can_enter[sl] = (a != 9) & ((a != 0) | can[None, :])
            for arr, value in ((bu, fuel[4]), (bup, upper[4]), (bt, ft[4])):
                arr[sl][a == 0] = value
            gap_extra[sl] = np.where(a == 0, np.minimum(14.0, -4.2 * np.log(np.maximum(0.01, p))), 0.0)
        lvl = np.maximum(0, np.minimum(3, 1 + (self.rows - 70) // 4)) * (self.rows <= 81)
        heat = np.maximum(0, lvl - self.shield)
        self.can_enter &= (heat < 2) & ((self.o == 0) | (heat == 0))
        self.heat = np.pad(np.broadcast_to(heat, t.shape), 1).ravel()
        hazard = np.broadcast_to(np.maximum(0.0, (0.0033 + 0.0187 * self.rows / 119.0) * 1.2), t.shape).copy()
        hazard[:4] = 0.0
        hazard[70:82] = 0.0
        hazard[-1] = 0.0
        for a, b, prior in ((18, 45, 0.29), (46, 69, 0.54)):
            cl = np.zeros_like(self.ore_seen, dtype=float)
            cl[a:b + 1] = self.ore_seen[a:b + 1] > 0
            close = box(cl, 2)
            ring = np.minimum(1.0, close / 2.4)
            hazard = np.maximum(hazard, ring * prior)
            hazard[a:b + 1][self.unknown[a:b + 1]] = np.maximum(hazard[a:b + 1][self.unknown[a:b + 1]], 0.055 if a == 46 else 0.025)
        tn = np.zeros_like(t, dtype=float)
        tp = tn.copy()
        for row, counts in obs['scan_tot'].items():
            tn[int(row)] = counts
        for x, y, p, n in obs['hz']:
            tp[y, x] = p
        scan_fp = (0.02, 0.012, 0.006, 0.003, 0.001)[self.scanner]
        scan_fn = (0.05, 0.03, 0.02, 0.01, 0.005)[self.scanner]
        odds = hazard / np.maximum(1e-05, 1 - hazard)
        odds *= np.exp(np.clip(tp * math.log((1 - scan_fn) / scan_fp) + (tn - tp) * math.log(scan_fn / (1 - scan_fp)), -50, 50))
        hazard = odds / (1.0 + odds)
        hazard[(t == 1) | (t >= 8) | (self.o > 0)] = 0.0
        self.hazard = np.pad(hazard, 1).ravel()
        self.scanp = np.pad(tp, 1).ravel()
        self.scan_n = np.pad(tn, 1).ravel()
        self.f = np.pad(bu, 1).ravel()
        self.fhi = np.pad(bup, 1).ravel()
        self.dt = np.pad(bt, 1).ravel()
        self.fguard = self.f + np.where((self.tile >= 2) & (self.tile <= 8), (self.fhi - self.f) * 0.72, 0.0)
        if self.shield >= 3:
            for (_, lo, hi), mix in zip(self.prof.bands, BAND_MIX):
                arr = self.fguard.reshape(self.h + 2, self.stride)[lo + 1:hi + 2, 1:-1]
                uq = self.unknown[lo:hi + 1]
                mean = sum((fuel[c0] * p0 for c0, p0 in mix)) / 1000
                hiq = sum((upper[c0] * p0 for c0, p0 in mix)) / 1000
                arr[uq] += 0.73 * max(0.0, hiq - mean) + 0.18
        self.extra = np.pad(gap_extra, 1).ravel()
        self.allowed = np.pad(self.can_enter, 1).ravel()
        self.riskwt = 55.0 + (30.0 if self.hull == 0 else 0.0) + max(0.0, 100 - self.hp) * 1.4
        if self.hp <= self.safe_hp():
            self.riskwt += 350.0

    def safe_hp(self):
        dm = self.s['damage_seen']
        armour = ARMOUR_PCT[self.hull]
        gas0 = dm['gas'] or 45
        gas = (gas0 + 1) // 2 if self.shield >= 4 else gas0
        cave = dm['cave'] or 30
        return max((gas * armour + 99) // 100, (cave * armour + 99) // 100 + 3 * ((8 * armour + 99) // 100))

    def costs(self, fuel_w, time_w, ore_penalty=0.0, *, mode='normal', maxy=119):
        """Convert the local world model into a padded routing-cost array."""
        c = self.f * fuel_w + self.dt * time_w + self.hazard * self.riskwt + self.extra
        c += self.heat * self.dt * 20.0
        if ore_penalty:
            c += (self.ore > 0) * ore_penalty
            if self.phase == 'core':
                c += (self.ore > 1) * min(16.0, ore_penalty * 1.8)
        mask = self.allowed & (self.massmap <= self.space) & (self.Y <= maxy)
        if mode == 'known':
            mask &= self.tile != 0
        if mode == 'road':
            mask &= self.isopen | (self.tile == 8)
        c[~mask] = INF
        c[self.cur] = 1.0
        for (i, j), state in list(self.dead_ends.items()):
            if i == self.cur and state == (self.mass, self.shield, self.tile[j]):
                c[j] = INF
        return c.tolist()

    def home_route(self):
        """Find a fuel-efficient avenue to base, favoring the existing open tunnels."""
        c = self.costs(1.0, 0.055, mode='road')
        d, p = route_search(c, self.bases, self.moves, self.lift + 0.055 * self.uptime, True)
        self.home_dists = d
        if d[self.cur] >= INF:
            c = self.costs(1.0, 0.1, mode='known')
            d, p = route_search(c, self.bases, self.moves, self.lift + 0.1 * self.uptime, True, stop=self.cur)
        seq = path_from(p, self.cur)
        if len(seq) <= 1 and (not self.base):
            return (seq, self.y * (self.lift + 1) + 20, self.y + 20)
        fuel, tick, _ = self.metrics(seq)
        return (seq, fuel, tick)

    def metrics(self, route):
        a = np.asarray(route[1:], dtype=int)
        if a.size == 0:
            return (0.0, 0.0, 0)
        ups = np.diff(route) == -self.stride
        mass = self.mass + np.cumsum(self.massmap[a]) - self.massmap[a]
        fuel = float((self.f[a] + ups * (mass // 80)).sum())
        ticks = float((self.dt[a] + ups * (mass // 400)).sum())
        return (fuel, ticks, int(self.massmap[a].sum()))

    def descent(self, ystop, ore_penalty, fuel_w):
        c = self.costs(fuel_w, 1.0, ore_penalty, maxy=ystop)
        d, p = route_search(c, [self.cur], self.moves, fuel_w * self.lift + self.uptime)
        end = min(self.ix[ystop].tolist(), key=d.__getitem__)
        return path_to(p, end) if d[end] < INF else []

    def old_depot_route(self):
        burn_w = 0.56 if self.fuel > 125 else 1.2
        c = self.costs(burn_w, 1.0, 4.5 if self.y < 99 else 1.6, maxy=self.h - 1)
        d, p = route_search(c, [self.cur], self.moves, burn_w * self.lift + self.uptime)
        end = min(self.floor, key=d.__getitem__)
        if d[end] >= INF:
            return ([], INF, INF)
        route = path_to(p, end)
        f, t, _ = self.metrics(route)
        unknown = sum((1 for node in route if self.tile[node] == 0))
        return (route, f + unknown * 0.38, t + unknown * 0.62)

    def route_bounds(self, route):
        f, t, m = self.metrics(route)
        a = np.asarray(route[1:], dtype=int)
        if a.size:
            f += float((self.fguard[a] - self.f[a]).sum())
            unknown = self.tile[a] == 0
            t += 0.68 * float(unknown.sum())
            f += 0.29 * float(unknown.sum())
            guess = np.count_nonzero(unknown & (self.extra[a] > 1.0))
            if guess:
                f += 6.0 + 2 * guess
                t += 10.0 + 3 * guess
        return (f, t)

    def depot_route(self):
        """Plan toward any depot tile, reweighting routes if a reserve is tight."""
        r0, f0, t0 = self.old_depot_route()
        fuel = self.fuel + 150 * self.items['fuel_cell']
        if not r0:
            return (r0, f0, t0)
        if fuel >= f0 + (37 if self.vent else 27 if self.y >= 83 else 39) and (not self.finishing or self.time > t0 + 46):
            return (r0, f0, t0)
        if (self.finishing or self.y >= 88) and (self.time < t0 + 95 or fuel < f0 + 23):
            sel = self.reserve_routes(r0, f0, t0)
            if sel:
                return sel
        bw = 6.2 if fuel < f0 + 34 else 1.02
        c = self.costs(bw, 0.83 if bw > 2 else 1.0, 1.1, maxy=self.h - 1)
        c = (np.array(c) + (self.fguard - self.f) * bw * 0.88).tolist()
        d, p = route_search(c, self.floor, self.moves, bw * self.lift + 0.83 * self.uptime, True)
        if d[self.cur] < INF:
            r1 = path_from(p, self.cur)
            f1, t1 = self.route_bounds(r1)
            if f1 < f0 + 13 and t1 < self.time - 7 or (t1 < t0 and self.time < t0 + 26):
                self.floor_p = p
                self.floor_est[self.cur] = (f1, t1)
                return (r1, f1, t1)
        return (r0, f0, t0)

    def reserve_routes(self, r0, f0, t0):
        """Compare faster and cheaper routes against both remaining budgets."""
        fuel = self.fuel + 150 * self.items['fuel_cell']
        f0, t0 = self.route_bounds(r0)

        def rank(r, f, t):
            eligible = not (f > fuel or t > self.time)
            soft_f = max(0.0, f + 5 - fuel) / (3.7 if self.y >= 97 else 8.0)
            soft_t = max(0.0, t + 5 - self.time) / 12.0
            risk = self.hazard[np.asarray(r[1:], dtype=int)].sum()
            return (not eligible, soft_f + soft_t, 0.24 * t + 0.21 * f + (26 if self.hp > self.safe_hp() + 5 else 115) * risk)
        best = (rank(r0, f0, t0), r0, f0, t0, None)
        w0 = self.riskwt
        if self.hp > self.safe_hp() + 25:
            self.riskwt *= 0.39
        for w in (0.04, 0.78, 6.5):
            c = self.costs(w, 1.0, 0.0 if w == 0.04 else 0.4, maxy=self.h - 1)
            if w > 3:
                c = (np.array(c) + w * (self.fguard - self.f) * 0.63).tolist()
            d, p = route_search(c, self.floor, self.moves, w * self.lift + self.uptime, True, stop=self.cur)
            if d[self.cur] >= INF:
                continue
            route = path_from(p, self.cur)
            f, t = self.route_bounds(route)
            rv = rank(route, f, t)
            if rv < best[0]:
                best = (rv, route, f, t, p)
        self.riskwt = w0
        _, r, f, t, p = best
        if p is not None:
            self.floor_p = p
            self.floor_est[self.cur] = (f, t)
        return (r, f, t)

    def floor_from(self, j):
        if j not in self.floor_est:
            if self.floor_p is None:
                burn_w = 1.18
                c = self.costs(burn_w, 1.0, 1.3, maxy=self.h - 1)
                d, p = route_search(c, self.floor, self.moves, burn_w * self.lift + self.uptime, True)
                self.floor_p = p
            if self.floor_p is None or (self.floor_p[j] < 0 and self.Y[j] != 119):
                self.floor_est[j] = (INF, INF)
            else:
                self.floor_est[j] = self.route_bounds(path_from(self.floor_p, j))
        return self.floor_est[j]

    def jettison(self, target=65):
        drop = {}
        remaining = self.mass
        for i in sorted(range(6), key=lambda i: self.market[i + 1] * self.prices[i + 1] / ORE_MASS[i] if i else INF):
            need = self.cap - target - remaining
            if need >= 0:
                break
            q = min(int(self.cargo[i]), math.ceil(-need / ORE_MASS[i]))
            if q:
                drop[ORE_GLYPHS[i]] = q
                remaining -= q * ORE_MASS[i]
        return {'type': 'jettison', 'items': drop} if drop else None

    def core_opportunity(self):
        """Estimate the visible and unobserved Halvine left in each seam."""
        hknown = int(np.count_nonzero(self.o[78:116] == 1))
        latent = 0.0
        for y0, y1, mean in ((78, 81, 3.25), (84, 95, 10.9), (102, 115, 14.8)):
            if y0 >= 84 and self.vent or (y0 == 78 and self.saw_dense):
                continue
            H = self.ore_seen[y0:y1 + 1] == 1
            n = int(H.sum())
            unknown = self.unknown[y0:y1 + 1].astype(float)
            N = self.ore_seen[y0:y1 + 1] == 6
            if n:
                ring = box(H.astype(float), 3 if y0 != 78 else 2)
                exposed = float((np.minimum(1.0, ring * 0.32) * unknown).sum())
                roof = max(0.0, mean + 3.5 - n)
                if y0 == 78:
                    roof = max(0.0, 4.6 - n)
                latent += min(roof, 0.37 * exposed)
            elif y0 == 84 and (box(N.astype(float), 2).max() >= 4 or N.sum() >= 6):
                latent += 0.22
            else:
                m = float(unknown.sum())
                if y0 >= 84:
                    importance = 0.75 if self.saw_dense else 0.2 if self.vent_likely else 0.76
                    if y0 >= 102 and self.saw_dense:
                        importance = 1.0
                    if y0 == 84:
                        importance *= 0.72
                    packing = (box(unknown, 2) / box(np.ones_like(unknown), 2)) ** 2
                    value = float((packing * unknown).sum())
                    latent += min(mean * importance, max(0.13 * m, 0.55 * value))
                elif not self.saw_dense:
                    latent += min(mean, 0.26 * m) * (0.94 if self.vent_likely else 0.21)
        return (hknown, latent)

    def preserve_load(self, fd, td):
        """Compare another surface trip with selling the current load at the depot."""
        if self.shield < 3 or self.y < 77 or self.cargo[0] == 0:
            return False
        avail = self.fuel + 150 * self.items['fuel_cell']
        if avail < fd + (19 if self.y >= 101 else 32) or (self.hp <= self.safe_hp() + 3 and (not self.items['repair_kit'])):
            return False
        known, latent = self.core_opportunity()
        rem = known + 0.85 * latent
        current = int(self.cargo[0])
        freeH = max(0, (self.cap - 65 * current) // 65)
        fresh = float((self.cargo * self.prices[1:]).sum())
        premium = max(0.0, fresh - self.cargoval)
        time_above = self.time - (max(94, self.y * 1.35) + td + 80)
        if time_above < 75:
            return True
        per = self.prices[1]
        bestnew = min(rem, max(0.0, time_above - 40) / 7.5)
        if not self.saw_dense and (not self.vent):
            bestnew = min(rem, max(0.0, time_above - 58) / 8.5)
        h_fresh = min(rem, freeH)
        more = (bestnew - h_fresh) * per
        if bestnew > 10:
            more -= (bestnew - 10) * per * min(0.55, 0.02 * (self.sold[0] + current))
        extras = 460.0 if self.time > 945 and (not self.vent) else 210.0
        if self.vent and known == 0 and (rem < 1.25):
            extras = 190.0
        return more + extras < premium + 268 or (known == 0 and latent < 0.8 and (more + extras < premium + 420))

    def leave_ten(self, fd, td):
        return False
        if self.time < max(590, td + 245) or self.calls < 79 or self.fuel + 150 * self.items['fuel_cell'] < fd + 16:
            return False
        slots = 10 if self.cash + self.cargoval >= 1900 else self.cap // 65
        n, latent = self.core_opportunity()
        if not (slots - 1 <= n <= slots + 1 and latent < 2.75 and (self.sold[0] >= 4)):
            return False
        bonus = max(0, int(self.cargo[0]) + n - slots)
        return bonus >= 3 and int(self.cargo[0]) <= bonus + 1 and (self.prices[1] > 620)

    def vent_done(self):
        if not self.vent or np.any(self.o[78:82] == 1):
            return False
        observed = self.ore_seen[78:82] == 1
        n = int(observed.sum())
        if n:
            nearby = box(observed.astype(float), 2) > 0
            return n >= 3 or (self.seam_seen >= 66 and (not (nearby & self.unknown[78:82]).any()))
        return self.seam_seen >= 121 or self.y >= 92

    def core_complete(self):
        v = self.ore_seen
        H1 = np.where((v == 1) & (self.rows >= 84) & (self.rows <= 95), 1.0, 0.0)
        H2 = np.where((v == 1) & (self.rows >= 102) & (self.rows <= 115), 1.0, 0.0)
        N1 = np.where((v == 6) & (self.rows >= 84) & (self.rows <= 95), 1.0, 0.0)
        unknown = self.unknown
        hleft = int(np.count_nonzero(self.o == 1))
        left_upper = 0.0
        if H1.sum() >= 4:
            left_upper = (unknown[84:96] * np.minimum(1.0, box(H1, 3)[84:96] * 0.29)).sum()
        elif N1.sum() >= 5:
            left_upper = 0.0
        elif self.core_seen < 961:
            left_upper = 13.0
        left_lower = 0.0
        if H2.sum() >= 7:
            left_lower = (unknown[102:116] * np.minimum(1.0, box(H2, 3)[102:116] * 0.33)).sum()
        else:
            left_lower = max(5.0, int(unknown[102:116].sum()) * 0.09)
        return hleft + 0.25 * (left_lower + left_upper) <= 2.85

    def limit_quality(self):
        if self.returning or self.space >= 54 or self.fuel < max(20, getattr(self, 'return_fuel', 0) + 18):
            return False
        options = (self.ore >= 4) & (abs(self.X - self.x) + abs(self.Y - self.y) < 10) & (self.prices[self.ore] > 71)
        return bool(options.any())

    def quality_swap(self):
        v0 = self.prices * self.market
        perkg = v0 / np.maximum(1, MASS)
        options = (self.ore > 0) & (self.massmap > self.space)
        dist = abs(self.X - self.x) + abs(self.Y - self.y)
        options &= dist <= (12 if self.space < 20 else 7)
        rating = np.where(options, v0[self.ore] / np.maximum(1.0, self.massmap) / (1.0 + 0.035 * dist), 0.0)
        for j in np.argsort(rating)[-5:][::-1]:
            if rating[j] <= 1.65:
                break
            m = int(self.massmap[j]) - self.space
            lost = 0.0
            drop = {}
            for k in np.argsort(perkg[1:]) + 1:
                if not self.cargo[k - 1]:
                    continue
                q = min(int(self.cargo[k - 1]), math.ceil(m / MASS[k]))
                m -= q * MASS[k]
                lost += q * v0[k]
                drop[ORE_GLYPHS[k - 1]] = q
                if m <= 0:
                    break
            if m <= 0 and lost * 1.84 + 28 + dist[j] * 1.8 < v0[self.ore[j]] and drop and ('h' not in drop):
                return {'type': 'jettison', 'items': drop}
        return None

    def move(self, route, reserve=0, protect=False):
        """Clip a movement batch to fuel, capacity, heat, and a possible return trip."""
        seq = []
        start = self.cur
        fuel, mass, tick = (float(self.fuel), self.mass, self.time)
        heat_used = 0.0
        back = getattr(self, 'return_fuel', 0.0)
        total_extra = 150 * self.items['fuel_cell']
        risk_used = 0.0
        for j in route[1:65 if self.macro else 2]:
            d = self.dirs[j - start]
            up = int(d == 'U')
            f = self.f[j] + up * (mass // 80)
            t = self.dt[j] + up * (mass // 400)
            if fuel < self.fhi[j] + up * (mass // 80) or mass + self.massmap[j] > self.cap or tick < t or (fuel - f < reserve):
                break
            new_mass = mass + self.massmap[j]
            if protect and (not self.items['recall'] or self.save_recall) and (not self.finishing):
                old_lift, new_lift = (mass // 80, new_mass // 80)
                ups = max(0.0, (back + self.Y[start]) / (2 + old_lift))
                base = self.home_dists[j]
                baseups = max(0.0, (base + self.Y[j]) / (2 + self.lift))
                back = min(back + (new_lift - old_lift) * ups + 1 + (new_lift if d == 'D' else 0), base + (new_lift - self.lift) * baseups)
                margin = 12 + (5 if self.Y[j] > 17 else 0)
                if fuel - self.fhi[j] - up * old_lift + total_extra < back + margin:
                    break
            heat = self.heat[j] * t * ((self.s['heat_rate_seen'] or 9) * ARMOUR_PCT[self.hull] / 100 + 0.7)
            if heat > 0 and heat_used + heat >= self.hp - 5:
                break
            p = self.hazard[j]
            if seq and p > 0.16 and (self.hp < self.safe_hp() * 2):
                break
            seq.append(d)
            heat_used += heat
            risk_used += p
            fuel -= f
            tick -= t
            mass += self.massmap[j]
            start = j
            if self.tile[j] == 0 or (risk_used > 0.38 and self.hp < self.safe_hp() * 2):
                break
        if seq:
            return {'type': 'moves', 'seq': ''.join(seq)}
        return None

    def keeping_cargo(self):
        """Keep a final load through a service stop when fresh depot prices win."""
        if self.shield < 3 or self.cargo[0] < 1 or self.cash < 100:
            return False
        if self.sold[0] < 6 and (not self.vent):
            return False
        r, f, t = self.old_depot_route()
        if not r or self.time < t + 23:
            return False
        bounded, _ = self.route_bounds(r)
        missing = max(0.0, min(self.fcap, bounded + 92) - self.fuel)
        rehab = max(0, min(119, self.hcap) - self.hp) * 2
        extra = max(0.0, bounded + 55 - self.fcap - 150 * self.items['fuel_cell'])
        credit = math.ceil(missing / 5) + rehab + math.ceil(extra / 150) * 110
        if self.cash < credit + 28:
            return False
        n0, h0 = self.core_opportunity()
        spare = self.space // 65
        if n0 + h0 <= spare + 1.5:
            return True
        if self.time < t + 310 and (n0 <= spare + 2 or self.time < t + 155):
            return True
        return False

    def base_actions(self):
        """Sell cargo and fund the next expedition or final descent."""
        s = self.s
        if self.mass:
            if self.loaded_departure or self.keeping_cargo():
                self.loaded_departure = True
                self.finishing = True
            else:
                return {'type': 'sell'}
        refuel = math.ceil((self.fcap - self.fuel) / 5)
        repair = (self.hcap - self.hp) * 2
        if 0 in (1, 2):
            if self.s['tick'] <= 1 and self.bit == 0 and (self.cash >= 210):
                return buy('auger')
        if self.hold == 0 and self.cash >= 360 + min(55, refuel + repair):
            return buy('hold')
        if self.hold == 1 and self.cash >= 240 + min(refuel + repair, 80) + 18:
            return buy('hold')
        if self.hold >= 2 and 'auger' not in s['bits']['owned'] and (self.cash >= 210 + min(max(0, math.ceil((254 - self.fuel) / 5)) + repair, 105)):
            return buy('auger')
        minshield = sum(self.prof.tier_price[3][self.shield + 1:4]) if self.shield < 3 else 0
        early = self.time > 1275
        shield_reserve = (330 if not self.items['recall'] else 140) if early else 115
        shield_reserve += 95 if self.fcap < 390 else 0
        if self.time < 1220:
            shield_reserve = min(shield_reserve, 110 if self.time > 750 else 15)
        if self.shield < 3 and self.maxdepth >= 50 and (self.time < 1320):
            if self.fcap + 150 * self.items['fuel_cell'] >= 520:
                shield_reserve = min(shield_reserve, 28 if self.time > 790 else 5)
            elif self.time < 1080:
                shield_reserve = min(shield_reserve, 56 if self.time > 725 else 15)
        if minshield and (self.cash >= minshield + refuel + max(0, 86 - self.hp) * 2 + shield_reserve or (self.shield > 0 and self.cash >= minshield)):
            return buy('shield')
        if self.shield < 3 and self.hold >= 2 and (self.bit == 3):
            upkeep = refuel + min(repair, max(0, (95 - self.hp) * 2))
            if self.fiscal and self.tank < 2 and (self.time > (1150 if self.strict else 820)) and (self.cash < (945 if self.strict else 1175)):
                p = 160 if self.tank == 0 else 200
                if self.cash >= p + upkeep + (185 if self.strict else 155):
                    return buy('tank')
            worthwhile = not self.fiscal or (not self.strict and self.fcap < 485 and (self.cash < 1040))
            if worthwhile and self.items['recall'] == 0 and (self.cash >= 220 + upkeep) and (self.time > 620):
                return buy('recall')
            for k, level, price, reserve in (('tank', self.tank, 160, 240), ('hull', self.hull, 120, 240), ('scanner', self.scanner, 260, 280), ('tank', self.tank, 200, 550), ('scanner', self.scanner, 160, 570)):
                cap = 2 if k == 'tank' and price == 200 or (k == 'scanner' and price == 160) else 1
                if level < cap and self.cash >= price + upkeep + reserve - (150 if self.items['recall'] else 0) and (self.high_bank < 1150 or (level == 0 and k == 'hull' and (self.hp < 74))) and (not self.fiscal or (not self.strict and (k == 'tank' or (k == 'hull' and self.hp < 93)))):
                    return buy(k)
        mundane = False
        near_final = False
        fd0, td0 = (INF, INF)
        if self.loaded_departure and self.shield >= 3 and (self.maxdepth >= 77):
            r0, fd0, td0 = self.old_depot_route()
            actual = int(np.count_nonzero(self.o == 1))
            if self.vent:
                more = actual
                near_final = more < 2 and self.seam_seen >= 104 or self.time < 740
            else:
                decisive = self.maxdepth >= 101 and self.core_complete()
                more = actual + (0 if decisive else 6 if self.core_seen >= 670 else 10)
                near_final = decisive or self.time < max(510, td0 + 320)
            mundane = self.fcap >= fd0 + (98 if near_final else 280)
            if self.time < 590 and self.fcap + 150 * self.items['fuel_cell'] >= fd0 + 78:
                near_final = True
                mundane = True
        vent_departure = self.shield >= 3 and self.maxdepth >= 77 and self.vent_done()
        if vent_departure:
            r, ff, tt = self.old_depot_route()
            lean_tank = self.fcap + 150 * self.items['fuel_cell'] >= ff + 94
            lean_hull = self.hp >= 98
        else:
            lean_tank = lean_hull = False
        if self.loaded_departure:
            near_final = True
            mundane = self.fcap + 150 * self.items['fuel_cell'] >= fd0 + 78
        if self.shield >= 3:
            after = self.cash - refuel - repair
            reserve = 110 if self.items['fuel_cell'] else 220
            recall = 220 if self.items['recall'] == 0 and early and (not self.vent) else 0
            if self.tank < 1 and after >= 160 + reserve + recall and (not mundane) and (not lean_tank):
                return buy('tank')
            if self.tank < 2 and after >= 200 + reserve + recall + 180 and (not mundane) and (not lean_tank):
                return buy('tank')
            if self.scanner == 0 and after >= 260 + reserve + recall + 190 and (self.time > 690) and (not near_final or self.hp < 95) and (not (vent_departure and lean_tank)):
                return buy('scanner')
            if self.hull < 1 and after >= 120 + reserve + recall + 175 and (not near_final or self.hp < 84) and (not lean_hull):
                return buy('hull')
            if self.hull < 2 and after >= 160 + reserve + recall + 340 and (not near_final or self.hp < 105) and (not lean_hull):
                return buy('hull')
            hold_help = True
            if self.hold == 2 and after >= 330 + reserve + recall + 290 and (self.time > 735) and (not self.vent) and hold_help:
                return buy('hold')
            if self.tank == 2 and after >= 280 + reserve + recall + 350 and (self.time > 740) and (not mundane) and (not lean_tank):
                return buy('tank')
            if self.hold == 3 and after >= 650 + reserve + recall + 380 and (self.time > 700) and (not self.vent) and hold_help:
                return buy('hold')
            if 0 < self.scanner < 3 and after >= 260 + reserve + recall + 520 and (self.time > 670) and (not self.vent) and (not near_final or self.hp < 104):
                return buy('scanner')
            if self.hull == 2 and after >= 220 + reserve + recall + 680 and (self.time > 700) and (not lean_hull) and (self.maxdepth < 105 or self.hp < 143 or self.time > 1110):
                return buy('hull')
        if self.fuel < self.fcap and self.cash >= refuel and (self.fuel < self.fcap - 15 or self.hold >= 2):
            if near_final:
                goal = min(self.fcap, int(fd0 + (108 if self.time > td0 + 210 else 68)))
                if self.fuel < goal - 4:
                    return buy('refuel', goal - self.fuel)
            else:
                return buy('refuel')
        repair_hp = (min(155, self.hcap) if near_final else self.hcap) if self.shield >= 3 else max(95, self.hcap - 8)
        needed_hp = max(0, repair_hp - self.hp)
        if needed_hp >= 9 and self.cash >= needed_hp * 2 + (35 if self.shield < 3 else 0) and (self.hp < 90 or self.cash >= needed_hp * 2 + 50):
            return buy('repair', needed_hp)
        if self.shield >= 3:
            if self.loaded_departure and self.cash >= 110 and (self.items['fuel_cell'] < 3) and (self.fuel + 150 * self.items['fuel_cell'] < fd0 + 86):
                return buy('fuel_cell')
            if self.vent and self.cash >= 110 and (self.items['fuel_cell'] < 3) and (self.maxdepth < 108):
                route, fd, td = self.depot_route()
                if self.fuel + 150 * self.items['fuel_cell'] < fd + 115:
                    return buy('fuel_cell')
            if not self.vent and self.time < 780 and (self.cash >= 110) and (self.items['fuel_cell'] < 2):
                r, f_need, _ = self.old_depot_route()
                if r:
                    bound, _ = self.route_bounds(r)
                    if self.fuel + 150 * self.items['fuel_cell'] < bound + 58:
                        return buy('fuel_cell')
            if self.hp < 81 and self.cash >= 160 and (self.items['repair_kit'] == 0) and (self.fuel >= self.fcap - 5):
                return buy('repair_kit')
            if not self.finishing and self.items['recall'] == 0 and (self.time > 855) and (not self.vent) and (self.cash >= 330) and (not near_final or self.hp < 88) and (not vent_departure):
                return buy('recall')
            if not self.finishing and self.items['recall'] == 0 and (self.time > 1250) and (self.cash >= 330) and self.vent and (not near_final or self.hp < 88) and (not vent_departure):
                return buy('recall')
            opened = max(0, self.maxdepth - 8)
            f_need = 125 + 1.27 * opened + max(0, 70 - opened) * 2.4 + max(0, 82 - max(70, opened)) * 5.9 + max(0, 119 - max(82, opened)) * 4.7
            if self.time > 1100 and (not self.vent):
                f_need += 53
            if self.bit == 2:
                f_need = max(f_need * 1.55, 900 if self.time > 650 else 720)
            want_cells = max(0, min(3, math.ceil((f_need - self.fcap) / 150)))
            if self.cash >= 110 and self.items['fuel_cell'] < want_cells:
                return buy('fuel_cell')
            if self.cash >= 200 and self.items['repair_kit'] == 0 and (self.hp < (115 if near_final or vent_departure else 163)):
                return buy('repair_kit')
        if self.fuel < min(self.fcap, 95) and self.cash:
            return buy('refuel', min(self.fcap - self.fuel, self.cash * 5))
        if self.hp < 42 and self.cash:
            amount = min(self.hcap - self.hp, self.cash // 2)
            if amount:
                return buy('repair', amount)
        return None

    def survey_path(self, route, urgent=False):
        """Survey the next tunnel when unexamined hazards threaten the rig."""
        critical = self.shield >= 3 and self.hp <= self.safe_hp() + 4
        if self.fuel < 8 or self.time < 16 or (self.last_scan == self.cur and (not critical or self.nscan >= 2)) or (len(route) < 2):
            return None
        if critical and self.fuel + 150 * self.items['fuel_cell'] > getattr(self, 'down_fuel', 0) + 9:
            rr = SCAN_R[self.scanner]
            for node in route[1:18]:
                if (self.X[node] - self.x) ** 2 + (self.Y[node] - self.y) ** 2 > rr * rr:
                    break
                if self.Y[node] >= 45 and (not self.isopen[node]) and (not self.ore[node]) and (self.hazard[node] > 0.009) and (self.scan_n[node] < 2):
                    return {'type': 'scan'}
        rr = SCAN_R[self.scanner]
        demand = 0.0
        for node in route[1:26]:
            if (self.X[node] - self.x) ** 2 + (self.Y[node] - self.y) ** 2 > rr * rr:
                break
            if self.isopen[node] or self.ore[node] or self.Y[node] < 18:
                continue
            if self.scanp[node] > 0:
                continue
            demand += self.hazard[node]
        if demand > (0.1 if self.hp <= self.safe_hp() + 8 else 0.27 if self.hp < 100 else 0.46) and (not urgent or self.hp < self.safe_hp() + 15):
            return {'type': 'scan'}
        return None

    def gap_survey(self, route):
        return None
        rr = SCAN_R[self.scanner]
        for band in self.keels:
            y = band[0]
            dy = y - self.y
            if not 2 <= dy <= rr - 1:
                continue
            crossing = next((j for j in route if self.Y[j] == y), None)
            if crossing is None or self.tile[crossing] != 0:
                continue
            r = int(math.sqrt(rr * rr - dy * dy))
            if abs(self.X[crossing] - self.x) > r:
                continue
            seg = slice(max(0, self.x - r), min(self.w, self.x + r + 1))
            candidates = (self.tile[self.ix[y, seg]] == 0) & (self.extra[self.ix[y, seg]] > 0.0)
            if candidates.sum() >= 3:
                return {'type': 'scan'}
        return None

    def seam_survey(self):
        if self.saw_dense or self.seam_seen >= 126 or (not 70 <= self.y <= 99) or (self.prices[1] < 300):
            return None
        if self.ore_seen[78:82].any() and (self.ore_seen[78:82] == 1).sum() >= 2:
            known = (self.ore_seen == 1) & (self.rows >= 78) & (self.rows <= 81)
            weight = np.where((self.rows >= 78) & (self.rows <= 81), (box(known, 3) > 0) * 1.0, 0.0)
        else:
            weight = ((self.rows >= 78) & (self.rows <= 81)) * 1.0
        gains = spread(self.unknown * weight, SCAN_R[self.scanner])
        gains += 0.16 * spread(self.unknown * ((self.rows >= 84) & (self.rows <= 93)), SCAN_R[self.scanner])
        c = self.costs(0.66, 1.0, 1.5, maxy=94)
        d, p = route_search(c, [self.cur], self.moves, 0.66 * self.lift + self.uptime, limit=130)
        dist = np.asarray(d)
        evals = np.zeros(self.n)
        evals[self.ix] = gains
        evals[self.Y < 73] = 0.0
        evals[self.Y > 86] = 0.0
        evals /= (dist + 26.0) ** 0.87
        if self.last_scan == self.cur:
            evals[self.cur] = 0.0
        top = np.argsort(evals)[-18:][::-1]
        threshold = 0.67 if self.vent_likely else 1.25
        for j in top:
            if evals[j] < threshold:
                break
            ny, nx = (self.Y[j], self.X[j])
            if gains[ny, nx] < 11.5:
                continue
            route = path_to(p, int(j))
            f, t, _ = self.metrics(route)
            ff, tt = self.floor_from(int(j))
            avail = self.fuel + 150 * self.items['fuel_cell']
            if f + ff + 17 > avail or t + tt + 38 > self.time:
                continue
            if int(j) == self.cur:
                if self.fuel >= 7:
                    return {'type': 'scan'}
            a = self.move(route)
            if a:
                return a
        return None

    def explore_weights(self):
        y = self.rows
        if self.phase == 'boot':
            return np.select([y < 3, y <= 17, y <= 45, y <= 69], [0.0, 0.33, 0.68, 2.0], default=0.0)
        if self.phase == 'economy':
            return np.select([y < 3, y <= 17, y <= 45, y <= 69], [0.0, 0.54, 1.0, 1.05], default=0.0)
        if self.phase == 'farewell':
            return np.select([y < 3, y <= 17, y <= 45, y <= 69, y <= 82], [0.0, 0.06, 0.4, 0.62, 0.06], default=0.06)
        if self.phase == 'shallow':
            return np.select([y < 3, y <= 17, y <= 34, y <= 45], [0.0, 1.0, 0.77, 0.36], default=0.0)
        if self.phase == 'shelf':
            return np.select([y < 3, y <= 17, y <= 45, y <= 67], [0.0, 0.38, 1.2, 1.0], default=0.0)
        if self.phase == 'lode':
            return np.select([y < 3, y <= 17, y <= 45, y <= 69], [0.0, 0.14, 0.37, 2.2], default=0.0)
        if self.phase == 'vent':
            return np.select([y < 4, y < 18, y < 46, y < 70, y < 78, y <= 81], [0.0, 0.1, 0.26, 1.4, 0.0, 8.5], default=0.0)
        return np.select([y < 70, y < 78, y <= 81, y < 84, y <= 95, y < 102, y <= 115], [0.015, 0.0, 5.3 if self.vent_likely else 0.25 if self.saw_dense else 2.15, 0.25, 4.7, 0.3, 5.6], default=0.25)

    def pick_work(self, maxy, fr, tr, finish_slack):
        """Rank ore and survey waypoints, subject to fuel, hold, and timing limits."""
        fuel_total = self.fuel + 150 * self.items['fuel_cell']
        bw = 0.32 if fuel_total > 170 else 0.62
        c = self.costs(bw, 1.0, 0.12 if self.phase != 'core' else 1.25, maxy=maxy)
        ds, prev = route_search(c, [self.cur], self.moves, bw * self.lift + self.uptime, limit=550)
        dist = np.asarray(ds)
        exploring = self.space >= 12 and self.time > max(88, self.y + 30)
        ore = self.ore
        fit = (ore > 0) & (self.massmap <= self.space) & (dist < INF) & (self.Y <= maxy)
        p = self.prices.copy()
        if self.phase == 'core':
            relaxed = False
            p[2:6] *= 1.0 if relaxed else 0.2 if self.y < 114 else 0.63
            p[6] *= 1.0 if relaxed else 0.57 if self.cargo[0] < 4 and self.y < 112 else 0.84
            if self.y < 78:
                p[1] *= 1.12
        else:
            if self.phase != 'farewell':
                p *= self.market
            if self.phase == 'vent':
                p[1] *= 1.3
        val = p[ore]
        density = box(self.o.astype(float) > 0, 2)
        local = np.pad(density, 1).ravel()
        value = val * (1.0 + np.minimum(0.65, np.maximum(0.0, local - 1) * 0.11))
        if self.phase in ('boot', 'lode'):
            value[self.Y < 18] *= 0.42
            value[(self.Y >= 18) & (self.Y < 43)] *= 0.73
            value[(ore == 2) | (ore == 3)] *= 0.79
        if self.phase == 'core' and self.y < 78:
            value[self.Y < 78] *= 0.36
        if self.phase == 'shallow':
            value *= np.maximum(0.65, 1.0 - np.maximum(0.0, self.Y - 14) * 0.022)
        if self.phase == 'core':
            value *= np.where(self.Y >= self.y, 1.0, np.maximum(0.6, 1.0 - (self.y - self.Y) * 0.014))
        if self.bonus_zone and self.phase == 'farewell':
            value[self.Y >= 70] *= 0.33
        if not self.items['recall'] and (not self.finishing):
            value *= 1.0 / (1.0 + np.maximum(0.0, self.Y - self.y) * (0.01 if self.space < 160 else 0.005))
        ore_score = np.where(fit, value / (dist + 13.0) ** 0.88, 0.0)
        if self.phase == 'core' and self.vent:
            ore_score[self.Y >= 82] = 0.0
        if self.finishing:
            ore_score *= np.where(self.Y <= self.y - 2, max(0.0, min(1.0, (finish_slack - 18.0) / 100.0)), 1.0)
        es = np.zeros(self.n)
        if exploring:
            weights = self.explore_weights()
            unk = self.unknown.astype(float) * weights
            if self.phase == 'shallow':
                unk[3:17, 14:19] *= 0.76
            if self.phase == 'core':
                for lo, hi in ((84, 95), (102, 115)):
                    if (self.ore_seen[lo:hi + 1] == 1).sum() >= 8:
                        unk[lo:hi + 1] *= 0.29
                unk *= min(1.35, max(0.68, self.prices[1] / 1000))
            disk = spread(unk, SCAN_R[self.scanner])
            es[self.ix] = disk
            es *= 0.97 if self.phase == 'shallow' else 1.45 if self.phase == 'core' else 1.05
            if self.phase == 'core' and self.space < 65:
                es *= 0.13 if self.cargo[0] < 3 else 0.04
            if self.phase == 'farewell':
                es *= 0.25
            if self.vent and self.y >= 65:
                es[self.Y >= 84] *= 0.12
            if self.phase == 'shallow' and self.space < 28:
                es *= 0.57
            if self.phase == 'lode' and self.space < 45:
                es *= 0.34
            if self.finishing:
                es *= max(0.0, min(1.0, (finish_slack - 45.0) / 130.0))
            es = np.where(dist < INF, es / (dist + 33.0) ** 1.2, 0.0)
            es[self.Y > maxy] = 0.0
            es[self.Y < 0] = 0.0
            if self.fuel < 10 or self.time < 35 or (not self.items['recall'] and (not self.finishing) and (self.fuel < fr + 14)):
                es[:] = 0.0
            if self.last_scan == self.cur:
                es[self.cur] = 0.0
        if self.stall > 2:
            es /= 1.0 + self.visits * (0.42 + min(0.9, self.stall * 0.065))
            ore_score /= 1.0 + self.visits * 0.18
        if self.goal >= 0:
            es[self.goal] *= 1.1
            ore_score[self.goal] *= 1.1
        count = 37 if self.strict and self.fiscal else 24
        candidates = [(float(ore_score[i]), int(i), False) for i in np.argsort(ore_score)[-count:] if ore_score[i] > 0]
        candidates += [(float(es[i]), int(i), True) for i in np.argsort(es)[-count:] if es[i] > 0.06]
        candidates.sort(reverse=True)
        for score, target, is_scan in candidates:
            path = path_to(prev, target)
            f, t, m = self.metrics(path)
            yd = int(self.Y[target]) - self.y
            if m > self.space:
                if len(path) < 3 or is_scan:
                    continue
            if not self.finishing and (not self.items['recall'] or self.save_recall):
                new_lift = min(self.cap, self.mass + m) // 80
                approx_f = max(0.0, fr + yd * (1 + new_lift) + (new_lift - self.lift) * self.y)
                if f + approx_f + 6 > fuel_total and (yd >= 0 or f + max(0.0, fr - abs(yd) * (1 + self.lift)) + 6 > fuel_total):
                    continue
                if t + max(0.0, tr + yd) + 18 > self.time:
                    continue
            elif not self.finishing and f > fuel_total - 8:
                continue
            if self.finishing and t + max(0.0, -yd) * 2.3 > finish_slack + max(0.0, yd) * 2.5:
                continue
            if self.shield >= 3 and (self.y >= 65 or self.phase == 'farewell'):
                potential = self.prices[1] * int(np.count_nonzero(self.ore[path] == 1))
                if self.finishing or self.cargoval + potential < 350 or self.cash + self.cargoval + potential < 300:
                    if self.floor_p is not None or self.phase == 'farewell' or (self.vent and fuel_total < self.down_fuel + 68) or (self.hp <= self.safe_hp() + 4):
                        g, tt = self.floor_from(target)
                        if f + g + (14 if self.y >= 99 else 20) > fuel_total or t + tt + 24 > self.time:
                            continue
                    elif f + max(0.0, -yd) * 3.2 > fuel_total - self.down_fuel - 23 + max(0.0, yd) * 2.1:
                        continue
            self.goal = target
            v = self.survey_path(path, self.calls < 60)
            if v:
                return v
            if is_scan and target == self.cur and (self.fuel >= 4):
                return {'type': 'scan'}
            a = self.move(path, protect=True)
            if a:
                return a
        return None

    def emergency(self, route):
        if self.items['fuel_cell'] and self.fuel <= self.fcap - 1:
            return use('fuel_cell')
        if self.items['recall'] and self.y > 0:
            self.finishing = False
            return use('recall')
        if self.mass:
            a = self.jettison(min(self.cap, self.space + 65))
            if a:
                return a
        if len(route) > 1:
            a = self.move(route)
            if a:
                return a
        for k in self.moves:
            j = self.cur + k
            if self.allowed[j] and self.hazard[j] < 0.4:
                a = self.move([self.cur, j])
                if a:
                    return a
        return {'type': 'end_run'}

    def decide(self):
        """Dispatch the appropriate mining, banking, resupply, or arrival action."""
        if self.base:
            action = self.base_actions()
            if action:
                return action
            self.risk_override = self.hp <= self.safe_hp() and self.cash < 95
        fuel_total = self.fuel + 150 * self.items['fuel_cell']
        if self.y > 0 and self.items['repair_kit'] and (self.hcap - self.hp >= 65) and (self.hp < max(100, self.safe_hp() + 16)):
            return use('repair_kit')
        if self.items['fuel_cell'] and self.fuel <= max(18, min(64, self.fcap - 150)) and (self.y > 0):
            return use('fuel_cell')
        road, fr, tr = self.home_route()
        self.return_fuel = fr
        to_depot, fd, td = ([], INF, INF)
        self.save_recall = False
        if self.shield < 3:
            self.phase = 'shallow' if self.hold < 2 else 'lode' if self.bit == 3 and (self.items['recall'] or self.fcap >= 510) else 'shelf'
            if 0 in (1, 2) and self.hold < 2 and (self.bit == 3):
                self.phase = 'boot'
            maxy = {'shallow': 42, 'shelf': 52, 'lode': 69, 'boot': 60}[self.phase]
            if self.fiscal and self.hold >= 2 and (self.bit == 3):
                if self.base:
                    need = max(0, 1230 + 110 - self.cash)
                    available = self.prices[self.o[:53]] * self.market[self.o[:53]]
                    self.fiscal_session = self.cash > 960 and available[available >= 23].sum() > need * 1.45 + 120 or (self.strict and self.cash > 1030 and (self.high_bank >= 1190 or self.time < 1350))
                if self.fiscal_session:
                    self.phase = 'economy'
                    maxy = 69
                self.save_recall = bool(self.items['recall'] and self.fcap >= 390 and (fr + 21 < fuel_total) and (self.fcap >= 510 or self.fiscal_session) and (self.cargoval < 810))
        else:
            self.phase = 'vent' if self.vent and self.y <= 81 else 'core'
            if self.phase == 'vent' and self.y < 63 and self.items['recall'] and (self.time > 840) and (self.maxdepth >= 82):
                self.phase = 'lode'
            maxy = 69 if self.phase == 'lode' else 118
            to_depot, fd, td = self.depot_route()
        self.down_fuel = fd
        if self.early_farewell and self.y < 69 and (self.shield >= 3):
            self.phase = 'farewell'
            maxy = 73
        if self.bonus_zone and self.y <= 71 and (self.shield >= 3) and (self.space >= 25) and (self.time > td + 135):
            self.phase = 'farewell'
            maxy = 73
        if self.shield >= 3:
            time_back = (24 if self.items['recall'] else tr) + 60
            nexttrip = self.y + 40 + max(0, 36 - max(0, self.y - 69)) * 6
            cannot_back = self.time < max(td + 115, time_back + nexttrip + 170)
            if self.calls < 59 or self.time < td + (145 if self.y < 68 else 90):
                self.finishing = True
                self.returning = False
            elif not self.returning and self.y >= 66 and (cannot_back or (not self.items['recall'] and fuel_total < fr + 30)):
                self.finishing = True
            if self.vent and self.y >= 82 and (self.cargoval < 350 or self.time < td + 560):
                if self.seam_seen >= 116 or self.time < td + 140 or self.y > 90:
                    self.finishing = True
                    self.returning = False
        if self.loaded_departure and self.shield >= 3 and (self.y < 76):
            self.finishing = True
            a = self.survey_path(to_depot, True) or self.move(to_depot)
            return a or self.emergency(to_depot)
        if self.shield >= 3 and self.vent_done() and (self.maxdepth >= 77):
            urgent = self.time < td + 365 or fuel_total < fd + 112 or self.y >= 73
            if urgent or self.base or self.finishing:
                if self.y >= 72 and self.items['recall'] and (self.time > max(430, td + 110)) and (fuel_total < fd + 21 or (self.hp <= self.safe_hp() + 3 and (not self.items['repair_kit']))) and (self.cash + self.cargoval >= 210):
                    self.finishing = False
                    self.returning = True
                    return use('recall')
                self.finishing = True
                self.returning = False
                survey = self.survey_path(to_depot, True)
                a = survey or self.move(to_depot)
                if a:
                    return a
                return self.emergency(to_depot)
        if self.leave_ten(fd, td):
            self.returning = True
            return use('recall')
        if self.shield >= 3 and self.y >= 58 and self.items['recall'] and (self.time > max(425, td + 90)):
            if self.hp <= self.safe_hp() + 4 and (not self.items['repair_kit']) and (self.cargoval >= 280) or (fuel_total < fd + 26 and self.cargoval >= 480):
                self.finishing = False
                self.returning = True
                return use('recall')
        if self.vent and self.shield >= 3 and (self.y >= 76) and (not self.items['recall']) and (self.cargoval >= 120) and (fuel_total < fd + 66):
            self.finishing = True
            self.returning = False
        if not self.base and (not self.finishing):
            if self.fiscal and self.shield < 3:
                ref = max(0, self.fcap - self.fuel + (fr if self.save_recall or not self.items['recall'] else 0)) / 5
                goal = 1230 + (240 if self.time > 1500 else 125 if self.time > 990 else 38) + ref + max(0, 89 - self.hp) * 2
                if self.strict and self.time < 1420 and (self.fcap >= 510):
                    goal -= 76 if self.time > 990 else 22
                if self.cash + self.cargoval * 0.96 >= goal and self.cargoval >= 120:
                    self.returning = True
                if self.save_recall and 365 <= self.mass < 400 and (self.cargoval >= 220) and (self.y >= 40):
                    self.returning = True
            if self.shield < 3 and self.time < 900 and (self.cargoval >= 100) and (self.cash + self.cargoval > 1305):
                self.returning = True
            if self.space < 12 or (self.hp <= self.safe_hp() and (not self.items['repair_kit']) and (not self.risk_override)) or (not self.items['recall'] and fuel_total < fr + 20) or (self.fuel < 10 and (not self.items['fuel_cell'])):
                if self.shield >= 3 and self.y >= 65 and (self.cargoval < 350) and (fuel_total >= fd + 7):
                    self.finishing = True
                    self.returning = False
                else:
                    self.returning = True
            if self.phase == 'core' and self.space < 65 and (self.cargo[0] >= 4):
                visit_again = self.items['recall'] and self.time > max(td + 190, 615) and (self.calls > 72)
                if visit_again and False:
                    fresh = float((self.cargo * self.prices[1:]).sum())
                    hleft = int(np.count_nonzero(self.o == 1))
                    premium = fresh - self.cargoval
                    if (hleft + 0.8) * self.prices[1] + (330 if self.time > 920 else 0) < premium + 230:
                        visit_again = False
                if visit_again:
                    self.returning = True
                else:
                    self.finishing = True
        if self.returning and (not self.base) and self.preserve_load(fd, td):
            self.returning = False
            self.finishing = True
        if self.returning and (not self.base):
            if self.items['recall'] and (tr >= 45 and (not self.save_recall) or fr + 4 > self.fuel or (self.hp <= self.safe_hp() and self.y >= 16)):
                if self.heat[self.cur] == 0 and self.time >= 20:
                    return use('recall')
            a = self.move(road)
            return a if a else self.emergency(road)
        slack = self.time - td - 42 if self.shield >= 3 else 10000
        if self.finishing and (slack < 50 or fuel_total < fd + 28 or self.calls < 46 or (self.vent and self.y > 91)):
            a = self.survey_path(to_depot, True) or self.move(to_depot)
            return a or self.emergency(to_depot)
        if self.strict and self.fiscal and (self.phase in ('lode', 'economy')) and (self.y >= 31) and self.limit_quality():
            a = self.quality_swap()
            if a:
                return a
        if self.phase == 'boot' and self.space < 62 and (self.y >= 30) and (self.fuel > fr + 32):
            a = self.quality_swap()
            if a:
                return a
        if self.phase == 'lode' and self.trip_level < 41 and (not self.finishing) and (self.items['recall'] or self.fcap >= 510) or (self.phase == 'boot' and self.trip_level < 36):
            aim = 43 if self.phase == 'lode' else 42 if self.fcap >= 390 else 38
            descent = self.descent(aim, 7.0 if self.phase == 'boot' else 4.8, 0.51)
            v = self.gap_survey(descent) or self.survey_path(descent)
            if v:
                return v
            a = self.move(descent, protect=True)
            if a:
                return a
        if self.shield >= 3 and self.phase == 'core' and (self.trip_level < 72):
            if self.space < 65 and self.cargo[0] < 4:
                a = self.jettison(115)
                if a:
                    return a
            approach = to_depot
            v = self.gap_survey(approach) or self.survey_path(approach, self.calls < 68)
            if v:
                return v
            a = self.move(approach)
            if a:
                return a
        if self.shield >= 3 and self.vent_likely and (not self.cargo[0]) and (slack > 63):
            a = self.seam_survey()
            if a:
                return a
        if self.shield >= 3 and 72 <= self.y <= 95 and (not self.saw_dense) and (self.seam_seen < 105):
            fresh = self.unknown[78:82] & ((np.arange(self.w)[None, :] - self.x) ** 2 + (np.arange(78, 82)[:, None] - self.y) ** 2 <= SCAN_R[self.scanner] ** 2)
            if fresh.sum() >= (14 if self.vent_likely else 23) and self.fuel >= 12 and (self.last_scan != self.cur) and (self.time > td + 48):
                return {'type': 'scan'}
        if self.shield >= 3 and self.space < 65 and (self.cargo[0] < max(4, self.cap // 65 - 1)):
            if ((self.o == 1) & (abs(self.rows - self.y) < 14)).any():
                a = self.jettison(65)
                if a:
                    return a
        if self.hp <= self.safe_hp() and self.items['repair_kit'] and (self.hcap > self.hp):
            return use('repair_kit')
        act = self.pick_work(maxy, fr, tr, slack)
        if not act and self.bonus_zone and (self.phase == 'farewell'):
            self.bonus_zone = False
        if act:
            return act
        if self.shield >= 3 and (self.finishing or self.mass == 0 or self.time < td + tr + 180 or (self.y >= 66 and (self.cargoval < 350 or self.vent))):
            self.finishing = True
            a = self.survey_path(to_depot, True) or self.move(to_depot)
            return a or self.emergency(to_depot)
        if self.shield < 3 and self.y < 13 and (self.fuel > 116) and (not self.mass):
            deeper = self.descent(min(51, max(17, self.maxdepth + 5)), 3.0, 0.66)
            a = self.survey_path(deeper) or self.move(deeper, protect=True)
            if a:
                return a
        if not self.base and self.y > 0:
            if self.preserve_load(fd, td):
                self.returning = False
                self.finishing = True
                a = self.survey_path(to_depot, True) or self.move(to_depot)
                return a or self.emergency(to_depot)
            self.returning = True
            if self.items['recall'] and (tr >= 45 and (not self.save_recall) or fr + 4 > self.fuel):
                return use('recall')
            a = self.move(road)
            if a:
                return a
        if self.fuel >= 4 and self.last_scan != self.cur and (self.fuel > fr + 8):
            return {'type': 'scan'}
        return self.emergency(road)

    def act(self, obs):
        self.decode(obs)
        a = self.decide()
        self.last = a
        self.last_start = self.cur
        if a['type'] == 'scan':
            self.nscan = 1 if self.last_scan != self.cur else self.nscan + 1
            self.last_scan = self.cur
            self.scan_count += 1
        return a

def make_policy():
    return Controller()
