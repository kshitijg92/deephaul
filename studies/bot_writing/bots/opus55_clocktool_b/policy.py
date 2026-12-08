import heapq
import math

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
BASE_X = (12, 19)
DEPOT = 119
KEEL = {30: 0, 31: 0, 57: 1, 98: 2, 99: 2}
KEEL_BANDS = ((30, 31), (57,), (98, 99))
GAP_COLS = set()
for g in C.KEEL_GAP_LEFT:
    GAP_COLS.add(g)
    GAP_COLS.add(g + 1)
BANDS = (('crust', 1, 17), ('shelf', 18, 45), ('lode', 46, 69), ('vent', 70, 81), ('core', 82, 118))
BAND_MIX = C.BAND_MIX
HEAT = [0] * H
for lo, hi, lv in ((70, 73, 1), (74, 77, 2), (78, 81, 3)):
    for y in range(lo, hi + 1):
        HEAT[y] = lv
ROW_BAND = [None] * H
for bi, (_, lo, hi) in enumerate(BANDS):
    for y in range(lo, hi + 1):
        ROW_BAND[y] = bi
MASS = (0,) + tuple(C.ORE_MASS)
INF = float('inf')
DIRS = (('D', 0, 1), ('L', -1, 0), ('R', 1, 0), ('U', 0, -1))
SHIELD_PRICES = (350, 700, 180)


def burn_slot(t):
    return 0 if t == 8 else t - 2


class Policy:
    def reset(self, info):
        self.info = info
        self.mode = 'trip'
        self.scanned = []
        self.last_err = 0
        self.dive_bought = False
        self.trips = 0
        self.fail_targets = {}
        self.auger_try = True

    # ------------------------------------------------------------------ costs
    def build_costs(self, kv):
        know = kv.know
        rig = kv.rig
        terr = know.terrain_k
        ore = know.ore_k
        bit = rig.bit_active
        shield = rig.tiers[3]
        mass = C.cargo_mass(rig.cargo)
        cap = C.profile('default').tier_value[2][rig.tiers[2]]
        free = cap - mass
        # per-terrain dig (fuel_mid, fuel_hi, ticks)
        tc = {}
        for t in range(2, 9):
            s = burn_slot(t)
            lo, hi = know.burn_lo[s], know.burn_hi[s]
            tc[t] = ((C.dig_fuel(lo, t, bit) + C.dig_fuel(hi, t, bit)) / 2.0,
                     C.dig_fuel(hi, t, bit), C.dig_ticks(t, bit))
        band_unknown = []
        for bi, mix in enumerate(BAND_MIX):
            fm = fh = tk = 0.0
            for t, w in mix:
                fm += tc[t][0] * w / 1000.0
                fh = max(fh, tc[t][1])
                tk += tc[t][2] * w / 1000.0
            band_unknown.append((fm, fh, tk))
        # gaps known?
        known_cols = [set(), set(), set()]
        for y, b in KEEL.items():
            row = terr[y]
            for x in range(W):
                if row[x] not in (0, 9):
                    known_cols[b].add(x)
        fmid = np.zeros((H, W))
        fhi = np.zeros((H, W))
        tk = np.zeros((H, W))
        block = np.zeros((H, W), dtype=bool)
        for y in range(H):
            hl = HEAT[y] - shield
            bi = ROW_BAND[y]
            for x in range(W):
                t = int(terr[y, x])
                if t == 0:
                    if y == 0 or y == DEPOT:
                        c = (1, 1, 1)
                    elif y in KEEL:
                        kc = known_cols[KEEL[y]]
                        if x not in kc and (len(kc) >= 4 or x not in GAP_COLS
                                            or any(abs(x - k) < 7 for k in kc)):
                            block[y, x] = True
                            continue
                        c = tc[4]
                    else:
                        c = band_unknown[bi]
                elif t in (1, 10, 11):
                    c = (1, 1, 1)
                elif t == 9:
                    block[y, x] = True
                    continue
                else:
                    c = tc[t]
                o = int(ore[y, x]) if t != 0 else 0
                if o and (MASS[o] > free or hl > 0):
                    block[y, x] = True
                    continue
                if hl >= 2:
                    block[y, x] = True
                    continue
                fmid[y, x] = c[0]
                fhi[y, x] = c[1]
                tk[y, x] = c[2]
        pen = np.zeros((H, W))
        pen += (know.hz_pos > 0) * 400.0
        # heat deficit penalty (damage) applied on departure; approximate as entry penalty
        for y in range(H):
            if HEAT[y] - shield == 1:
                pen[y] += 200.0
        self.fmid, self.fhi, self.tk, self.block, self.pen = fmid, fhi, tk, block, pen
        self.lift_f = mass // 80
        self.lift_t = mass // 400

    def edge(self, y, x, up):
        f = self.fmid[y, x]
        fh = self.fhi[y, x]
        t = self.tk[y, x]
        if up:
            f += self.lift_f
            fh += self.lift_f
            t += self.lift_t
        return f, fh, t

    def dijkstra_from(self, sx, sy):
        # forward from rig; cost = fuel_mid*FW + ticks*TW + penalty
        FW, TW = self.FW, self.TW
        n = H * W
        dist = [INF] * n
        fh = [0.0] * n
        tks = [0.0] * n
        par = [-1] * n
        pdir = [''] * n
        s = sy * W + sx
        dist[s] = 0.0
        pq = [(0.0, s)]
        block, pen = self.block, self.pen
        fmid, fhi, tk = self.fmid, self.fhi, self.tk
        lf, lt = self.lift_f, self.lift_t
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            uy, ux = divmod(u, W)
            for dn, dx, dy in DIRS:
                nx, ny = ux + dx, uy + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H or block[ny, nx]:
                    continue
                f = fmid[ny, nx]
                ffh = fhi[ny, nx]
                t = tk[ny, nx]
                if dy < 0:
                    f += lf; ffh += lf; t += lt
                nd = d + f * FW + t * TW + pen[ny, nx]
                v = ny * W + nx
                if nd < dist[v]:
                    dist[v] = nd
                    fh[v] = fh[u] + ffh
                    tks[v] = tks[u] + t
                    par[v] = u
                    pdir[v] = dn
                    heapq.heappush(pq, (nd, v))
        return dist, fh, tks, par, pdir

    def dijkstra_to(self, goals):
        # reverse: cost of travelling from v to the goal set
        FW, TW = self.FW, self.TW
        n = H * W
        dist = [INF] * n
        fh = [0.0] * n
        tks = [0.0] * n
        pq = []
        for g in goals:
            dist[g] = 0.0
            pq.append((0.0, g))
        heapq.heapify(pq)
        block, pen = self.block, self.pen
        fmid, fhi, tk = self.fmid, self.fhi, self.tk
        lf, lt = self.lift_f, self.lift_t
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            uy, ux = divmod(u, W)
            if block[uy, ux] and d > 0:
                continue
            f0 = fmid[uy, ux]; fh0 = fhi[uy, ux]; t0 = tk[uy, ux]; p0 = pen[uy, ux]
            for dn, dx, dy in DIRS:
                vx, vy = ux + dx, uy + dy  # v is predecessor; moving v->u
                if vx < 0 or vx >= W or vy < 0 or vy >= H or block[vy, vx]:
                    continue
                f, ffh, t = f0, fh0, t0
                if uy < vy:  # moving up
                    f += lf; ffh += lf; t += lt
                nd = d + f * FW + t * TW + p0
                v = vy * W + vx
                if nd < dist[v]:
                    dist[v] = nd
                    fh[v] = fh[u] + ffh
                    tks[v] = tks[u] + t
                    heapq.heappush(pq, (nd, v))
        return dist, fh, tks

    @staticmethod
    def path_to(par, pdir, v):
        s = []
        while par[v] != -1:
            s.append(pdir[v])
            v = par[v]
        return ''.join(reversed(s))

    # ------------------------------------------------------------------ values
    def ore_value(self, kv, o, depot, extra_sold=0):
        lo, hi = kv.know.price_lo[o - 1], kv.know.price_hi[o - 1]
        p = (lo + hi) / 2.0
        if depot:
            sold = C.cargo_mass  # unused
            n = kv.rig.cargo[o - 1] + extra_sold
            return p * max(40, 100 - 2 * n) / 100.0
        n = kv.sold_surface[o - 1] + kv.rig.cargo[o - 1] + extra_sold
        return p * max(40, 100 - 2 * n) / 100.0

    # ------------------------------------------------------------------ main
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            import traceback
            traceback.print_exc()
            return {"type": "scan"}

    def _act(self, obs):
        kv = decode_obs(obs)
        rig = kv.rig
        rec = obs.get('last_receipt') or {}
        if rec.get('error') or (rec.get('ok') is False):
            self.last_err += 1
        else:
            self.last_err = 0
        prof = C.profile('default')
        x, y = rig.x, rig.y
        at_base = y == 0 and BASE_X[0] <= x <= BASE_X[1]
        fuel_cap = prof.tier_value[0][rig.tiers[0]]
        hull_cap = prof.tier_value[1][rig.tiers[1]]
        hold_cap = prof.tier_value[2][rig.tiers[2]]
        mass = C.cargo_mass(rig.cargo)
        ticks_left = kv.tick_budget - kv.tick
        calls_left = kv.call_cap - kv.calls
        cells = rig.items[0]
        kits = rig.items[1]

        # ---------------- base logistics
        if at_base and self.mode == 'trip':
            if mass > 0:
                return {"type": "sell"}
            if rig.fuel < fuel_cap and rig.credits > 0:
                q = min(fuel_cap - rig.fuel, rig.credits * 5)
                return {"type": "buy", "item": "refuel", "qty": q}
            if rig.hull < hull_cap and rig.credits >= 2:
                q = min(hull_cap - rig.hull, rig.credits // 2)
                return {"type": "buy", "item": "repair", "qty": q}
            # decide on dive
            need_min = self.dive_need(rig)
            late = kv.tick > self.DIVE_TICK or kv.calls > self.DIVE_CALLS
            hard = kv.tick > self.HARD_TICK or kv.calls > self.HARD_CALLS
            if getattr(self, 'retreat', False) and rig.tiers[3] >= 2:
                self.retreat = False
                self.mode = 'dive'
            elif rig.credits >= need_min + self.DIVE_EXTRA or (late and rig.credits >= need_min) or hard:
                self.mode = 'dive'
            else:
                if self.BUY_AUGER and not (rig.bits_owned & 8) and rig.credits >= 210 + self.AUGER_KEEP:
                    return {"type": "buy", "item": "auger"}
                if rig.tiers[2] == 0 and rig.credits >= 360 + self.HOLD_KEEP:
                    return {"type": "buy", "item": "hold"}
                if rig.tiers[2] == 1 and rig.credits >= 240 + self.HOLD_KEEP and self.HOLD2:
                    return {"type": "buy", "item": "hold"}
                self.trips += 1
        if at_base and self.mode == 'dive' and not self.dive_bought:
            a = self.dive_purchase(kv)
            if a is not None:
                return a
            self.dive_bought = True

        # ---------------- emergency items
        if cells and rig.fuel + 150 <= fuel_cap and rig.fuel < self.CELL_AT:
            return {"type": "use", "item": "fuel_cell"}
        if kits and rig.hull + 50 <= hull_cap and rig.hull < 50:
            return {"type": "use", "item": "repair_kit"}

        if (self.mode == 'dive' and rig.hull < self.DIVE_RETREAT_HULL and not kits and 0 < y < 66
                and ticks_left > 900 and rig.credits >= 60):
            self.mode = 'trip'
            self.dive_bought = False
            self.retreat = True
        # ---------------- planning
        self.FW, self.TW = self.FW0, self.TW0
        self.build_costs(kv)
        dist, fh, tks, par, pdir = self.dijkstra_from(x, y)
        if self.mode == 'trip':
            goals = [0 * W + bx for bx in range(BASE_X[0], BASE_X[1] + 1)]
        else:
            goals = [DEPOT * W + gx for gx in range(W)]
        # goal tiles themselves need to be enterable
        rdist, rfh, rtks = self.dijkstra_to(goals)
        here = y * W + x
        avail_fuel = rig.fuel + (cells * 150 if self.mode == 'dive' else 0)
        margin_f = self.FMARGIN + (y // 5 if self.mode == 'trip' else 0)
        margin_t = self.TMARGIN
        if self.mode == 'trip':
            # reserve ticks for the dive
            tick_limit = (self.DIVE_TICK if rig.credits >= self.dive_need(rig) else self.HARD_TICK) - kv.tick + 50
        else:
            tick_limit = ticks_left - margin_t
        free = hold_cap - mass
        depot = self.mode == 'dive'

        # can we even get home?
        home_f = rfh[here] + (self.lift_f * y if not depot else 0)
        # candidate ores
        terr = kv.know.terrain_k
        ore = kv.know.ore_k
        best = None
        ys, xs = np.nonzero((ore > 0) & (terr > 0))
        base_cost = rdist[here]
        for oy, ox in zip(ys.tolist(), xs.tolist()):
            o = int(ore[oy, ox])
            if MASS[o] > free:
                continue
            v = oy * W + ox
            if dist[v] == INF or rdist[v] == INF:
                continue
            if self.fail_targets.get(v, 0) >= 3:
                continue
            lift_extra = 0 if depot else (MASS[o] // 80 + 1) * oy
            need_f = fh[v] + rfh[v] + lift_extra + margin_f
            if need_f > avail_fuel:
                continue
            if tks[v] + rtks[v] > tick_limit:
                continue
            val = self.ore_value(kv, o, depot)
            if depot and o != 1 and (val < self.DIVE_MINVAL or free - MASS[o] < 65):
                continue
            if depot and oy < self.DIVE_MIN_ROW:
                continue
            detour = dist[v] + rdist[v] - base_cost
            score = val / (max(detour, 0) + self.SCORE_K)
            if self.mode == 'dive' and kv.calls > kv.call_cap - 40:
                continue
            if best is None or score > best[0]:
                best = (score, v)
        target = None
        action_kind = None
        if best is not None and best[0] > self.MIN_SCORE:
            target = best[1]
            action_kind = 'ore'
        else:
            # explore: unscanned scan points
            bestE = None
            for tier, sp in enumerate((self.scan_points(), self.scan_points2())):
                for (px, py) in sp:
                    if tier == 0 and any(abs(px - sx) + abs(py - sy) <= 4 for sx, sy in self.scanned):
                        continue
                    if tier == 1 and any((px - sx) ** 2 + (py - sy) ** 2 <= 30 for sx, sy in self.scanned):
                        continue
                    if depot and py < y:
                        continue
                    if not depot and py > 69:
                        continue
                    v = py * W + px
                    if dist[v] == INF or rdist[v] == INF:
                        continue
                    need_f = fh[v] + rfh[v] + (0 if depot else py // 2) + margin_f + 4
                    if need_f > avail_fuel:
                        continue
                    if tks[v] + rtks[v] + 3 > tick_limit:
                        continue
                    c = dist[v] + rdist[v] - base_cost
                    if bestE is None or c < bestE[0]:
                        bestE = (c, v)
                if bestE is not None:
                    break
            if bestE is not None:
                target = bestE[1]
                action_kind = 'explore'
        if target == here and action_kind == 'explore' and rig.fuel >= 4:
            self.scanned.append((x, y))
            return {"type": "scan"}
        gas_seen = kv.know.dmg_seen[0]
        hull_home = max(self.HULL_HOME, gas_seen + 10 if gas_seen > 0 else 0)
        if target is None or (self.mode == 'trip' and (free < 12 or rig.hull < hull_home)):
            action_kind = 'home'
            if self.mode == 'trip' and at_base:
                # nothing to do from base: dive
                if rig.credits >= self.dive_need(rig) or kv.tick > self.HARD_TICK - self.HARD_SLACK:
                    self.mode = 'dive'
                    return self._act(obs)
                return {"type": "scan"} if rig.fuel >= 4 else {"type": "moves", "seq": "D"}
            # go to best goal
            bestG = None
            for g in goals:
                if dist[g] < INF and (bestG is None or dist[g] < dist[bestG]):
                    bestG = g
            target = bestG
            if target is None:
                return self.fallback(kv)
        seq = self.path_to(par, pdir, target)
        if not seq:
            return self.fallback(kv)
        # chunk: stop after a few unknown tiles
        out = []
        cx, cy = x, y
        unk = 0
        for d in seq:
            dx, dy = {'U': (0, -1), 'D': (0, 1), 'L': (-1, 0), 'R': (1, 0)}[d]
            cx, cy = cx + dx, cy + dy
            out.append(d)
            if terr[cy, cx] == 0:
                unk += 1
                if unk >= self.UNK_CHUNK:
                    break
            if len(out) >= 64:
                break
        # scan opportunistically when entering unscanned territory
        if (rec.get('interrupted') == 'hazard_damage' and rig.fuel >= 30 and y >= 4
                and kv.calls < kv.call_cap - 30
                and not any((sx - x) ** 2 + (sy - y) ** 2 <= self.DMG_SCAN_R2 for sx, sy in self.scanned)):
            self.scanned.append((x, y))
            return {"type": "scan"}
        if rig.fuel >= 30 and (self.mode == 'trip' or avail_fuel > rfh[here] + 60) and self.should_scan(x, y, kv):
            self.scanned.append((x, y))
            return {"type": "scan"}
        if action_kind == 'ore':
            self.fail_targets[target] = self.fail_targets.get(target, 0) + (1 if self.last_err else 0)
        if self.last_err >= 3:
            out = out[:1]
        return {"type": "moves", "seq": ''.join(out)}

    def fallback(self, kv):
        from dh_api.local_preview import plan_path
        tgt = (16, 0) if self.mode == 'trip' else (16, DEPOT)
        est = plan_path(kv, tgt, objective="fuel", avoid_flagged=True)
        if est and est["seq"]:
            return {"type": "moves", "seq": est["seq"][:4]}
        return {"type": "moves", "seq": "D" if self.mode == 'dive' else "U"}

    def should_scan(self, x, y, kv):
        if self.mode == 'dive':
            if y < 60:
                return False
            rad = 36
        else:
            if y < 18:
                return False
            rad = self.TRIP_SCAN_R2
        if kv.calls > kv.call_cap - 30:
            return False
        for sx, sy in self.scanned:
            if (sx - x) ** 2 + (sy - y) ** 2 <= rad:
                return False
        return True

    def _unused(self, x, y, kv):
        if y < 60:
            return False
        if kv.calls > kv.call_cap - 30:
            return False
        for sx, sy in self.scanned:
            if (sx - x) ** 2 + (sy - y) ** 2 <= 36:
                return False
        return True

    def scan_points(self):
        pts = []
        for py in self.SCAN_ROWS:
            for px in self.SCAN_XS:
                pts.append((px, py))
        return pts

    def scan_points2(self):
        pts = []
        for py in range(4, 70, 5):
            for px in (2, 8, 13, 19, 24, 29):
                pts.append((px, py))
        for py in range(84, 118, 6):
            for px in (3, 9, 16, 22, 28):
                pts.append((px, py))
        return pts

    def dive_need(self, rig):
        need = 0
        for t in range(rig.tiers[3], 3):
            need += SHIELD_PRICES[t]
        return need + (110 if rig.bits_owned & 8 else 220)

    def dive_purchase(self, kv):
        rig = kv.rig
        cr = rig.credits
        if rig.tiers[3] < 3 and cr >= SHIELD_PRICES[rig.tiers[3]]:
            return {"type": "buy", "item": "shield"}
        if rig.tiers[3] < 2:
            return None
        if rig.items[0] < 1 and cr >= 110:
            return {"type": "buy", "item": "fuel_cell", "qty": 1}
        if not (rig.bits_owned & 8) and cr >= 210 + 110 and self.DIVE_AUGER:
            return {"type": "buy", "item": "auger"}
        if rig.tiers[2] == 0 and cr >= 360:
            return {"type": "buy", "item": "hold"}
        if rig.items[1] < 1 and cr >= 160:
            return {"type": "buy", "item": "repair_kit", "qty": 1}
        if rig.items[0] < 2 and cr >= 110:
            return {"type": "buy", "item": "fuel_cell", "qty": 1}
        if rig.tiers[2] == 1 and cr >= 240:
            return {"type": "buy", "item": "hold"}
        if rig.items[0] < 3 and cr >= 110:
            return {"type": "buy", "item": "fuel_cell", "qty": 1}
        if rig.items[1] < 2 and cr >= 160:
            return {"type": "buy", "item": "repair_kit", "qty": 1}
        if rig.tiers[2] == 2 and cr >= 330 and self.HOLD3:
            return {"type": "buy", "item": "hold"}
        if rig.tiers[2] == 3 and cr >= 650 + self.HOLD4_KEEP:
            return {"type": "buy", "item": "hold"}
        return None

    # tunables
    TRIP_SCAN_R2 = 25
    HULL_HOME = 40
    DMG_SCAN_R2 = 4
    DIVE_RETREAT_HULL = 45
    DIVE_MINVAL = 120
    DIVE_MIN_ROW = 70
    FW0 = 1.0
    TW0 = 0.3
    FMARGIN = 25
    TMARGIN = 60
    SCORE_K = 25.0
    MIN_SCORE = 0.5
    UNK_CHUNK = 3
    CELL_AT = 80
    DIVE_TICK = 2150
    DIVE_CALLS = 280
    DIVE_EXTRA = 3000
    HARD_TICK = 2400
    HARD_SLACK = 50
    HARD_CALLS = 320
    HOLD_KEEP = 30
    HOLD2 = True
    HOLD3 = True
    HOLD4_KEEP = 0
    BUY_AUGER = True
    AUGER_KEEP = 0
    DIVE_AUGER = True
    SCAN_ROWS = (6, 16, 26, 38, 48, 56, 64, 88, 108)
    SCAN_XS = (6, 16, 25)


def make_policy():
    return Policy()
