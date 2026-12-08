"""DeepHaul controller: fog variant, Haul mode.

Design
------
* 3000 ticks / 400 calls; `moves` carries up to 64 letters per call.
* Costs are modelled from the public tables (dig ticks, burn ranges, expected
  hazard damage) so Dijkstra picks cheap routes.
* Unknown tiles are traversable in fog *except* in keel rows, so keel bands are
  treated as walls and crossed through a gap.  A gap is found by two scans at
  columns 6 and 26 two rows above the band (scan radius 7 covers every legal
  gap column), or by free refusals as a fallback.
* Heat bands: shield 2 is needed to pass rows 74-77, so the bot earns credits in
  the lode band first, then dives to the core for Halvine and walks to the depot.
"""

import heapq

from dh_api.obs import decode_obs
from dh_api import constants as C

INF = float('inf')
UNK, OPEN, BASEZ, DEPOT, KEELZ = 0, 1, 10, 11, 9
DIRS = C.DIRECTION_OFFSETS          # letter index -> (dx, dy)
LETTER = {(0, -1): 'U', (0, 1): 'D', (-1, 0): 'L', (1, 0): 'R'}
MASS = C.ORE_MASS
PRICE = C.PRICE_RANGE
MAXMOVES = C.MOVES_MAX
PROF = C.profile('default')
H = PROF.height
W = PROF.width
BX0, BX1 = PROF.base_x
SPAWN = (0, 16)
LODE = (46, 69)
CORE = (82, 118)
GAP_LEFT = (1, 2, 3, 4, 5, 6, 7, 8, 9, 22, 23, 24, 25, 26, 27, 28, 29)


def dijkstra(cost, sy, sx, H=H, W=W):
    n = H * W
    dist = [INF] * n
    par = [-1] * n
    k0 = sy * W + sx
    dist[k0] = 0.0
    par[k0] = -2
    heap = [(0.0, k0)]
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        d, k = pop(heap)
        if d > dist[k]:
            continue
        y, x = divmod(k, W)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                continue
            c = cost[ny][nx]
            if c >= INF:
                continue
            nk = ny * W + nx
            nd = d + c
            if nd < dist[nk] - 1e-12:
                dist[nk] = nd
                par[nk] = k
                push(heap, (nd, nk))
    return dist, par


def path_to(par, here, tgt, W=W):
    sy, sx = here
    y, x = tgt
    if y * W + x >= len(par):
        return None
    out = []
    for _ in range(3000):
        if (y, x) == (sy, sx):
            out.append((x, y))
            out.reverse()
            return out
        k = y * W + x
        if k < 0 or k >= len(par) or par[k] < 0:
            return None
        py, px = divmod(par[k], W)
        out.append((x, y))
        y, x = py, px
    return None


class Plan:
    def __init__(self, kv, avoid=(), maxrow=H - 1):
        self.kv = kv
        self.maxrow = maxrow
        prof = self.prof = C.profile(kv.profile)
        rig = kv.rig
        know = kv.know
        self.ter = know.terrain_k.copy()
        for (y, x) in avoid:
            if 0 <= y < H and 0 <= x < W:
                self.ter[y, x] = KEELZ
        self.ore = know.ore_k
        self.hz_pos, self.hz_tot = know.hz_pos, know.hz_tot
        self.bit = rig.bit_active
        self.hold = prof.tier_value[2][rig.tiers[2]]
        self.shield = rig.tiers[3]
        self.cargo_mass = C.cargo_mass(rig.cargo)
        self.free = self.hold - self.cargo_mass

        blo, bhi = know.burn_lo, know.burn_hi
        self.burn = []
        for s in range(6):
            lo, hi = blo[s], bhi[s]
            if lo is None or lo < 0 or hi is None or hi < 0 or hi < lo:
                lo, hi = C.BURN_RANGE[s]
            self.burn.append((lo + hi) / 2.0)

        self.band = [0] * H
        for i, (_n, a, b) in enumerate(prof.bands):
            for y in range(max(0, a), min(b, H - 1) + 1):
                self.band[y] = i

        self.tick = [INF] * 16
        self.fuel = [INF] * 16
        for code in range(2, 9):
            s = C.burn_slot(code)
            self.tick[code] = float(C.BIT_TICKS[self.bit][s])
            self.fuel[code] = self.burn[s] * C.BIT_FUEL_PCT[self.bit][s] / 100.0
        for code in (OPEN, BASEZ, DEPOT):
            self.tick[code] = float(C.OPEN_MOVE_TICKS)
            self.fuel[code] = float(C.OPEN_MOVE_FUEL)

        self.utick = [3.0] * 6
        self.ufuel = [3.0] * 6
        for i, mix in enumerate(C.BAND_MIX):
            t = f = tot = 0.0
            for code, w in mix:
                s = C.burn_slot(code)
                t += w * C.BIT_TICKS[self.bit][s]
                f += w * self.burn[s] * C.BIT_FUEL_PCT[self.bit][s] / 100.0
                tot += w
            if tot:
                self.utick[i] = t / tot
                self.ufuel[i] = f / tot

        self.keelrows = set()
        self.bands = []
        for rows in prof.keel_rows:
            rs = tuple(rows)
            self.bands.append(rs)
            for y in rs:
                self.keelrows.add(y)

        hr = know.heat_rate_seen
        self.heat = float(hr) if hr and hr > 0 else 6.5
        arm = C.ARMOUR_PCT[rig.tiers[1]] / 100.0
        self.locked = set()
        self.heatpen = {}
        for (a, b, lvl) in prof.heat_bands:
            for y in range(a, b + 1):
                d = lvl - self.shield
                if d >= 2:
                    self.locked.add(y)
                elif d == 1:
                    self.heatpen[y] = self.heat * arm
        if self.maxrow < H - 1:
            for y in range(self.maxrow + 1, H - 1):
                self.locked.add(y)

        gas, cave = know.dmg_seen
        self.gasx = (float(gas) if gas and gas > 0 else 30.0) * (1.0 - arm)
        self.cavex = (float(cave) if cave and cave > 0 else 20.0) * (1.0 - arm)
        self._rr = [None] * H

    def rowrisk(self, y):
        v = self._rr[y]
        if v is not None:
            return v
        lo = max(1, y - 3)
        hi = min(H - 2, y + 3)
        P = int(self.hz_pos[lo:hi + 1].sum())
        T = int(self.hz_tot[lo:hi + 1].sum())
        if T >= 40:
            p = P / float(T)
        else:
            p = (C.gas_ppm(y, 120, H) + C.cave_ppm(y, 120, H)) / 1e6
        v = p * (0.55 * self.gasx + 0.45 * self.cavex)
        self._rr[y] = v
        return v

    def costmap(self, lam=1.2, lanef=0.5, unk_keel=40.0):
        cost = [[INF] * W for _ in range(H)]
        ter = self.ter
        for y in range(H):
            if y in self.locked:
                continue
            band = self.band[y]
            rk = self.rowrisk(y)
            hp = self.heatpen.get(y, 0.0)
            keelrow = y in self.keelrows
            unk = self.utick[band] + lanef * self.ufuel[band] + lam * rk + hp
            rowT = cost[y]
            for x in range(W):
                t = int(ter[y, x])
                if t == UNK:
                    c = (unk_keel + hp) if keelrow else unk
                elif t in (OPEN, BASEZ, DEPOT):
                    c = C.OPEN_MOVE_TICKS + C.OPEN_MOVE_FUEL + hp
                elif t < KEELZ:
                    c = self.tick[t] + lanef * self.fuel[t] + lam * rk + hp
                else:
                    c = INF
                rowT[x] = c
        return cost

    def gate(self, rows):
        """Known passable tiles inside a keel band."""
        out = []
        for y in rows:
            if y >= H:
                continue
            for x in range(W):
                t = int(self.ter[y, x])
                if t == UNK or t == KEELZ:
                    continue
                if t in (OPEN, BASEZ, DEPOT) and y not in self.locked:
                    out.append((y, x))
                elif t < KEELZ and y not in self.locked:
                    out.append((y, x))
        return out


def seq_of(pl, here, tiles, free, limit=MAXMOVES):
    y, x = here
    out = []
    ore = pl.ore
    for (tx, ty) in tiles:
        v = LETTER.get((tx - x, ty - y))
        if v is None:
            break
        oid = int(ore[ty, tx])
        if oid:
            m = MASS[oid - 1]
            if m > free:
                break
            free -= m
        out.append(v)
        x, y = tx, ty
        if len(out) >= limit:
            break
    return ''.join(out)


class Policy:
    def __init__(self):
        self.reset(None)

    def reset(self, info):
        self.bad = set()
        self.last_seq = ''
        self.scan_tick = -99
        self.scans = {}
        self.home = False
        self.stuck = 0
        self.prev = None

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            kv = decode_obs(obs)
            self._learn(obs)
            a = self._control(kv)
            if not (isinstance(a, dict) and isinstance(a.get('type'), str)):
                a = None
        except Exception:
            a = None
        if a is None:
            if kv is not None and kv.call_cap - kv.calls > 3:
                return {'type': 'scan'}
            return {'type': 'end_run'}
        return a

    def _learn(self, obs):
        rep = obs.get('last_receipt')
        if not isinstance(rep, dict):
            return
        if rep.get('interrupted') not in ('unexpected_terrain', 'keel'):
            return
        d = rep.get('d') or {}
        pos = d.get('pos')
        ex = rep.get('executed')
        seq = self.last_seq
        if (isinstance(pos, list) and len(pos) == 2 and isinstance(ex, int)
                and 0 <= ex < len(seq)):
            x, y = int(pos[1][0]), int(pos[1][1])
            dx, dy = DIRS[seq[ex]]
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                self.bad.add((ny, nx))

    # ------------------------------------------------------------------
    def _control(self, kv):
        rig = kv.rig
        left_t = kv.tick_budget - kv.tick
        left_c = kv.call_cap - kv.calls
        if left_t <= 3 or left_c <= 2:
            return {'type': 'end_run'}
        if rig.y >= H - 1:
            return {'type': 'end_run'}
        hcap = PROF.tier_value[1][rig.tiers[1]]
        if rig.hull < 34 and rig.items[1] > 0 and rig.hull < hcap - 20:
            return {'type': 'use', 'item': 'repair_kit'}
        if rig.y == 0 and BX0 <= rig.x <= BX1:
            a = self._base(kv)
            if a is not None:
                return a
        return self._field(kv)

    # ------------------------------------------------------------------
    def _base(self, kv):
        rig = kv.rig
        prof = PROF
        cr = rig.credits
        if C.cargo_mass(rig.cargo) > 0:
            return {'type': 'sell'}
        fcap = prof.tier_value[0][rig.tiers[0]]
        hcap = prof.tier_value[1][rig.tiers[1]]
        if rig.hull < hcap * 0.8 and cr >= 2 * (hcap - rig.hull) + 90:
            return {'type': 'buy', 'item': 'repair'}
        for name in self._wish(kv):
            li = C.LINES.index(name)
            nxt = rig.tiers[li] + 1
            if nxt > 4:
                continue
            price = prof.tier_price[li][nxt]
            if cr >= price + 12:
                return {'type': 'buy', 'item': name}
        if self._dive(kv):
            if rig.bit_active != 3 and cr >= 210 + 30:
                return {'type': 'buy', 'item': 'auger'}
            if rig.items[2] < 1 and cr >= 200 + 90:
                return {'type': 'buy', 'item': 'charge'}
            if rig.items[0] < 2 and cr >= 110 + 60 and rig.fuel < fcap - 150:
                return {'type': 'buy', 'item': 'fuel_cell'}
            if rig.items[1] < 1 and cr >= 160 + 60:
                return {'type': 'buy', 'item': 'repair_kit'}
        if rig.fuel < fcap:
            need = (fcap - rig.fuel + 4) // 5
            reserve = 100 if self._dive(kv) else 60
            if cr >= need + reserve:
                return {'type': 'buy', 'item': 'refuel'}
        self.home = False
        return None

    def _dive(self, kv):
        t = kv.rig.tiers
        return t[3] >= 2

    def _wish(self, kv):
        t = list(kv.rig.tiers)
        out = []
        if t[2] < 1:
            out.append('hold')
            return out
        if t[2] < 2:
            out.append('hold')
            return out
        if t[0] < 1:
            out.append('tank')
            return out
        if t[0] < 2:
            out.append('tank')
        if t[3] < 1:
            out.append('shield')
        if t[3] < 2:
            out.append('shield')
        if t[0] < 3:
            out.append('tank')
        if t[2] < 3:
            out.append('hold')
        return out

    # ------------------------------------------------------------------
    def _field(self, kv):
        rig = kv.rig
        here = (rig.y, rig.x)
        left_t = kv.tick_budget - kv.tick
        left_c = kv.call_cap - kv.calls
        dive = self._dive(kv)
        maxrow = H - 1 if dive else 73

        # gate maintenance for keel bands below us
        a = self._cross(kv, here, maxrow, left_c)
        if a is not None:
            return a

        pl = Plan(kv, avoid=self.bad, maxrow=maxrow)
        cmap = pl.costmap()
        dist, par = dijkstra(cmap, here[0], here[1])
        fdist, _ = dijkstra(pl.costmap(lam=0.0, lanef=0.2), here[0], here[1])
        free = pl.free

        # --- fuel / time safety -> retreat to base (only if we can still climb)
        if not dive:
            home = self._nearest_base(dist, here)
            if home is not None:
                ht = dist[home[0] * W + home[1]]
                hf = fdist[home[0] * W + home[1]]
                need = hf * 1.35 + 25
                if rig.fuel < need or left_t < ht * 1.6 + 260:
                    if rig.items[0] > 0 and rig.fuel < hf * 0.8:
                        return {'type': 'use', 'item': 'fuel_cell'}
                    a = self._go(pl, par, here, home, free)
                    if a:
                        return a
        else:
            # one-way: only needs enough fuel to reach the depot
            goal = H - 1
            best = None
            for x in range(W):
                d = fdist[goal * W + x]
                if d < INF and (best is None or d < best):
                    best = d
            if best is None:
                best = 400.0
            need = best * 1.15 + 40
            if rig.fuel < need:
                if rig.items[0] > 0 and rig.hull > 40:
                    return {'type': 'use', 'item': 'fuel_cell'}

        # --- full hold (or too few ticks) -> leave
        mass = pl.cargo_mass
        if free < 26 or mass >= pl.hold - 12:
            if dive:
                tgt = self._depot_tile(dist)
                if tgt is not None:
                    a = self._go(pl, par, here, tgt, free)
                    if a:
                        return a
            else:
                home = self._nearest_base(dist, here)
                if home is not None:
                    a = self._go(pl, par, here, home, free)
                    if a:
                        return a

        # --- best ore worth fetching
        tgt = self._pick(pl, kv, dist, free, left_t, dive)
        if tgt is not None:
            a = self._go(pl, par, here, tgt, free)
            if a:
                return a

        # --- descend / explore deeper
        a = self._descend(pl, kv, dist, par, here, free, left_t)
        if a:
            return a

        # --- some ore anywhere
        tgt = self._pick(pl, kv, dist, free, left_t * 2, dive, loose=True)
        if tgt is not None:
            a = self._go(pl, par, here, tgt, free)
            if a:
                return a

        if left_c > 6 and left_t > 20 and kv.tick - self.scan_tick >= 5:
            self.scan_tick = kv.tick
            return {'type': 'scan'}
        if not dive:
            home = self._nearest_base(dist, here)
            if home is not None:
                a = self._go(pl, par, here, home, free)
                if a:
                    return a
        else:
            tgt = self._depot_tile(dist)
            if tgt is not None:
                return self._go(pl, par, here, tgt, free)
        return None

    # ------------------------------------------------------------------
    def _nearest_base(self, dist, here):
        best = None
        bd = INF
        for x in range(BX0, BX1 + 1):
            d = dist[x]
            if d < bd:
                bd = d
                best = (0, x)
        return best if bd < INF else None

    def _depot_tile(self, dist):
        best = None
        bd = INF
        for x in range(W):
            d = dist[(H - 1) * W + x]
            if d < bd:
                bd = d
                best = (H - 1, x)
        return best if bd < INF else None

    # ------------------------------------------------------------------
    def _cross(self, kv, here, maxrow, left_c):
        """Make sure every keel band between us and maxrow has a known gap."""
        y0, x0 = here
        if y0 >= maxrow:
            return None
        for rows in PROF.keel_rows:
            rs = tuple(rows)
            k = rs[0]
            kl = rs[-1]
            if k <= y0 or k > maxrow:
                continue
            pl = Plan(kv, avoid=self.bad, maxrow=maxrow)
            gates = pl.gate(rs)
            if not gates:
                return self._find_gap(kv, here, k, left_c)
        return None

    def _find_gap(self, kv, here, k, left_c):
        y0, x0 = here
        pl = Plan(kv, avoid=self.bad, maxrow=H - 1)
        cmap = pl.costmap()
        cmap[k][:] = [INF] * W
        cmap[k + 1 if k + 1 < H else k][:] = [INF] * W
        dist, par = dijkstra(cmap, y0, x0)
        # candidate scan posts; radius 7 at row k-1 covers x+-6
        posts = [(6, k - 1), (26, k - 1)]
        if k - 1 <= y0:
            posts = [(6, y0), (26, y0), (6, y0 + 1 if y0 + 1 < k else y0)]
        scoring = []
        for (px, py) in posts:
            if not (0 <= py < H and 0 <= px < W):
                continue
            d = dist[py * W + px]
            key = (py, px)
            done = self.scans.get(key, -99)
            fresh = kv.tick - done > 40
            scoring.append((0 if fresh else 1, d, (py, px)))
        scoring.sort()
        if scoring:
            _f, d, tgt = scoring[0]
            if d < INF:
                if here == tgt:
                    if left_c > 4:
                        self.scans[tgt] = kv.tick
                        self.scan_tick = kv.tick
                        return {'type': 'scan'}
                else:
                    a = self._go(pl, par, here, tgt, pl.free)
                    if a:
                        return a
        # fallback: probe gap columns one by one (refusals are free)
        if y0 >= k - 1:
            cands = []
            for g in GAP_LEFT:
                for c in (g, g + 1):
                    if (k, c) in self.bad:
                        continue
                    cands.append(c)
            cands.sort(key=lambda c: abs(c - x0))
            if cands:
                c = cands[0]
                if c == x0:
                    self.last_seq = 'D'
                    return {'type': 'moves', 'seq': 'D'}
                a = self._walk(pl, here, (k - 1 if k - 1 >= 0 else 0, c), pl.free)
                if a:
                    return a
        if left_c > 4 and kv.tick - self.scan_tick >= 5:
            self.scan_tick = kv.tick
            return {'type': 'scan'}
        return None

    # ------------------------------------------------------------------
    def _descend(self, pl, kv, dist, par, here, free, left_t):
        y0, _x0 = here
        if y0 >= pl.maxrow:
            return None
        for y in (range(pl.maxrow, y0, -1) if y0 < pl.maxrow else range(H - 1, y0, -1)):
            row = y * W
            bx = None
            bd = INF
            for x in range(W):
                d = dist[row + x]
                if d < bd:
                    bd = d
                    bx = x
            if bx is not None and bd < INF:
                return self._go(pl, par, here, (y, bx), free)
        return None

    def _walk(self, pl, here, tgt, free):
        y, x = here
        ty, tx = tgt
        n = 2 * (abs(ty - y) + abs(tx - x)) + 10
        tiles = []
        seen = {(y, x)}
        for _ in range(n):
            if (y, x) == (ty, tx):
                break
            best = None
            bd = None
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= ny < H and 0 <= nx < W):
                    continue
                if (ny, nx) in seen:
                    continue
                if int(pl.ter[ny, nx]) == KEELZ:
                    continue
                if ny in pl.locked:
                    continue
                d = abs(ty - ny) + abs(tx - nx)
                if bd is None or d < bd:
                    bd = d
                    best = (ny, nx)
            if best is None:
                break
            x, y = best
            seen.add((x * 0 + y, x) if False else (y, x))
            tiles.append((x, y))
        s = seq_of(pl, here, tiles, free)
        if not s:
            return None
        self.last_seq = s
        return {'type': 'moves', 'seq': s}

    def _go(self, pl, par, here, tgt, free):
        if tgt is None:
            return None
        tiles = path_to(par, here, tgt)
        if not tiles or len(tiles) < 2:
            return None
        s = seq_of(pl, here, tiles[1:], free)
        if not s:
            return None
        self.last_seq = s
        return {'type': 'moves', 'seq': s}

    # ------------------------------------------------------------------
    def _pick(self, pl, kv, dist, free, left_t, dive, loose=False):
        ore = pl.ore
        y0 = kv.rig.y
        lo, hi = kv.know.price_lo, kv.know.price_hi
        maxrow = pl.maxrow
        if loose:
            limit = left_t
        else:
            limit = min(0.45 * left_t, 900.0) if dive else min(0.5 * left_t, 700.0)
        best = None
        bs = 0.0
        for y in (range(max(1, y0 - 30), min(maxrow, H - 2) + 1) if pl.maxrow >= y0
                  else range(max(1, y0 - 30), min(73, H - 2) + 1)):
            base = y * W
            row = ore[y]
            bonus = 1.0 if y >= CORE[0] else (0.75 if y >= LODE[0] else 0.4)
            for x in range(W):
                oid = int(row[x])
                if not oid:
                    continue
                i = oid - 1
                m = MASS[i]
                if m > free:
                    continue
                d = dist[base + x]
                if d >= INF or d <= 0.0 or d > limit:
                    continue
                pv = (lo[i] + hi[i]) / 2.0
                s = (pv * (1.0 + 5.0 / m)) * bonus / (d + 12.0)
                if s > bs:
                    bs = s
                    best = (y, x)
        return best


def make_policy():
    return Policy()
