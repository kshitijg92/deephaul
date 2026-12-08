import heapq
import math

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
PROF = C.profile("default")
BASE_X = (12, 19)
KEEL_ROWS = {30: 0, 31: 0, 57: 1, 98: 2, 99: 2}
GAP_COLS = set()
for g in C.KEEL_GAP_LEFT:
    GAP_COLS.add(g)
    GAP_COLS.add(g + 1)
SHIELD_COST = 350 + 700 + 180
HOLD = PROF.tier_value[2]
TANK = PROF.tier_value[0]
ORE_MASS = (0,) + C.ORE_MASS


def band_of(y):
    for i, (_, a, b) in enumerate(PROF.bands):
        if a <= y <= b:
            return i
    return -1


def heat_level(y):
    return C.heat_level(y, PROF)


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "earn"
        self.scans = []
        self.banned = set()
        self.last_action = None
        self.base_visit_tick = -1
        self.deadline = 2050
        self.wf, self.wt = 0.6, 1.0
        self.trim_p = 0.015
        self.k_base = 160.0

    # ------------------------------------------------------------------ costs
    def build_costs(self, kv):
        rig, know = kv.rig, kv.know
        bit = rig.bit_active
        shield = rig.tiers[3]
        terr = np.array(know.terrain_k, dtype=np.int64)
        ore = np.array(know.ore_k, dtype=np.int64)
        ore = np.where(terr != 0, ore, 0)
        ticks = np.zeros((H, W))
        fmid = np.zeros((H, W))
        fhi = np.zeros((H, W))
        blocked = np.zeros((H, W), dtype=bool)

        def dig(t):
            slot = C.burn_slot(t)
            lo, hi = know.burn_lo[slot], know.burn_hi[slot]
            return (C.dig_ticks(t, bit), C.dig_fuel((lo + hi + 1) // 2, t, bit), C.dig_fuel(hi, t, bit))

        dcost = {t: dig(t) for t in range(2, 9)}
        dcost[1] = (1, 1, 1)
        dcost[10] = (1, 1, 1)
        dcost[11] = (1, 1, 1)
        for t, (a, b, c) in dcost.items():
            m = terr == t
            ticks[m] = a
            fmid[m] = b
            fhi[m] = c
        blocked |= terr == 9
        # unknown
        unk = terr == 0
        for bi, (_, a, b) in enumerate(PROF.bands):
            ts = PROF.band_terrains[bi]
            tk = max(dcost[t][0] for t in ts)
            fm = sum(dcost[t][1] for t in ts) / len(ts)
            fh = max(dcost[t][2] for t in ts)
            sl = slice(a, b + 1)
            m = unk[sl]
            ticks[sl][m] = tk
            fmid[sl][m] = fm
            fhi[sl][m] = fh
        for ky in KEEL_ROWS:
            for x in range(W):
                if terr[ky, x] == 0:
                    if x in GAP_COLS:
                        ticks[ky, x], fmid[ky, x], fhi[ky, x] = dcost[4]
                    else:
                        blocked[ky, x] = True
        # row 0 only base
        blocked[0, :] = True
        blocked[0, BASE_X[0]:BASE_X[1] + 1] = False
        # depot row is fine
        ticks[H - 1, :] = 1
        fmid[H - 1, :] = 1
        fhi[H - 1, :] = 1
        blocked[H - 1, :] = False
        # heat
        heatpen = np.zeros((H, W))
        for y in range(H):
            lv = heat_level(y)
            if lv - shield >= 2:
                blocked[y, :] = True
            elif lv - shield == 1:
                heatpen[y, :] = 60.0
            if lv > shield:
                blocked[y, :] |= ore[y, :] > 0
        # hazard risk
        ys = np.arange(H)[:, None]
        p0 = ((3300 + 18700 * ys / (H - 1)) * 1.2 / 1e6) * np.ones((1, W))
        # rings near lode/shelf ore
        lode_ore = np.zeros((H, W), dtype=bool)
        lode_ore[46:70] = ore[46:70] > 0
        shelf_ore = np.zeros((H, W), dtype=bool)
        shelf_ore[18:46] = ore[18:46] > 0

        def dil(mask, r):
            out = mask.copy()
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    sh = np.zeros_like(mask)
                    ys0 = slice(max(0, dy), H + min(0, dy))
                    ys1 = slice(max(0, -dy), H + min(0, -dy))
                    xs0 = slice(max(0, dx), W + min(0, dx))
                    xs1 = slice(max(0, -dx), W + min(0, -dx))
                    sh[ys0, xs0] = mask[ys1, xs1]
                    out |= sh
            return out

        p0[46:70, :] = np.maximum(p0[46:70, :], 0.06)
        ring = dil(lode_ore, 2)
        p0 = np.where(ring, np.maximum(p0, 0.3), p0)
        sring = dil(shelf_ore, 2)
        p0 = np.where(sring, np.maximum(p0, 0.15), p0)
        pos = np.array(know.hz_pos, dtype=np.float64)
        tot = np.array(know.hz_tot, dtype=np.float64)
        neg = tot - pos
        lh = (0.95 ** pos) * (0.05 ** neg)
        ln = (0.02 ** pos) * (0.98 ** neg)
        p = p0 * lh / (p0 * lh + (1 - p0) * ln + 1e-300)
        solid = (terr != 1) & (terr != 10) & (terr != 11) & (terr != 9)
        p = np.where(solid & (ore == 0), p, 0.0)
        p[:4, :] = 0
        p[70:82, :] = 0
        p[H - 1, :] = 0
        hull = rig.hull
        gas = know.dmg_seen[0] if know.dmg_seen[0] >= 0 else 60
        cave = (know.dmg_seen[1] + 16) if know.dmg_seen[1] >= 0 else 45
        mx = max(gas, cave)
        self.max_hit = mx
        if self.phase == "final":
            K = 250.0 if hull >= 70 else (500.0 if hull >= 45 else 1200.0)
        elif hull > mx + 15:
            K = self.k_base + 2.0 * (0.6 * gas + 0.4 * cave)
        elif hull > mx:
            K = 500.0
        else:
            K = 1500.0
        cost = self.wf * fmid + self.wt * ticks + p * K + heatpen
        cost[unk] += 0.5
        mass = C.cargo_mass(rig.cargo)
        free = HOLD[rig.tiers[2]] - mass
        om = np.array(ORE_MASS)[ore]
        blocked |= (ore > 0) & (om > free)
        self.terr, self.ore, self.blocked = terr, ore, blocked
        self.cost, self.ticks_a, self.fhi = cost, ticks, fhi
        self.risk = p

    def dijkstra(self, sources, reverse, mass):
        """Forward: dist[c] = cost to reach c from source.
        Reverse: dist[c] = cost to go from c to any source."""
        N = W * H
        cost = self.cost.ravel().tolist()
        tk = self.ticks_a.ravel().tolist()
        fh = self.fhi.ravel().tolist()
        bl = self.blocked.ravel().tolist()
        lift = mass // 80
        INF = float("inf")
        dist = [INF] * N
        dfu = [0.0] * N
        dtk = [0.0] * N
        prev = [-1] * N
        pq = []
        srcset = set(sources)
        for s in sources:
            dist[s] = 0.0
            pq.append((0.0, s))
        heapq.heapify(pq)
        while pq:
            d, c = heapq.heappop(pq)
            if d > dist[c]:
                continue
            y, x = divmod(c, W)
            for dx, dy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                n = ny * W + nx
                if reverse:
                    # move n -> c, entering c
                    if bl[c] and c not in srcset:
                        continue
                    if bl[n]:
                        continue
                    up = 1 if dy == 1 else 0  # n is below c
                    nd = d + cost[c] + up * lift
                    if nd < dist[n]:
                        dist[n] = nd
                        dfu[n] = dfu[c] + fh[c] + up * lift
                        dtk[n] = dtk[c] + tk[c]
                        prev[n] = c
                        heapq.heappush(pq, (nd, n))
                else:
                    if bl[n]:
                        continue
                    up = 1 if dy == -1 else 0
                    nd = d + cost[n] + up * lift
                    if nd < dist[n]:
                        dist[n] = nd
                        dfu[n] = dfu[c] + fh[n] + up * lift
                        dtk[n] = dtk[c] + tk[n]
                        prev[n] = c
                        heapq.heappush(pq, (nd, n))
        return dist, dfu, dtk, prev

    def path_to(self, prev, start, goal):
        cells = []
        c = goal
        while c != start and c != -1:
            cells.append(c)
            c = prev[c]
        if c == -1:
            return None
        cells.reverse()
        seq = []
        cur = start
        for n in cells:
            cy, cx = divmod(cur, W)
            ny, nx = divmod(n, W)
            if nx == cx + 1:
                seq.append("R")
            elif nx == cx - 1:
                seq.append("L")
            elif ny == cy + 1:
                seq.append("D")
            else:
                seq.append("U")
            cur = n
        return "".join(seq)

    def path_back(self, prev, start):
        seq = []
        c = start
        while prev[c] != -1:
            n = prev[c]
            cy, cx = divmod(c, W)
            ny, nx = divmod(n, W)
            if nx == cx + 1:
                seq.append("R")
            elif nx == cx - 1:
                seq.append("L")
            elif ny == cy + 1:
                seq.append("D")
            else:
                seq.append("U")
            c = n
            if len(seq) >= 64:
                break
        return "".join(seq)

    # ------------------------------------------------------------- helpers
    def trim(self, kv, seq):
        """Stop before entering a risky never-scanned tile far from any scan."""
        x, y = kv.rig.x, kv.rig.y
        tot = kv.know.hz_tot
        for i, ch in enumerate(seq):
            if ch == "L":
                x -= 1
            elif ch == "R":
                x += 1
            elif ch == "U":
                y -= 1
            else:
                y += 1
            if self.risk[y, x] > self.trim_p and tot[y, x] == 0:
                if i > 0:
                    return seq[:i]
                return seq[:1]
        return seq

    def value(self, kv, oid, depot):
        lo, hi = kv.know.price_lo[oid - 1], kv.know.price_hi[oid - 1]
        mid = (lo + hi) / 2.0
        if depot:
            return mid
        return mid * max(40, 100 - 2 * kv.sold_surface[oid - 1]) / 100.0

    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            a = {"type": "scan"}
        self.last_action = a
        return a

    def _act(self, obs):
        kv = decode_obs(obs)
        rig = kv.rig
        rep = obs.get("last_receipt") or {}
        if rep.get("error") and self.last_action is not None:
            self.banned.add(repr(self.last_action))
        at_base = rig.y == 0 and BASE_X[0] <= rig.x <= BASE_X[1]
        if at_base:
            a = self.base_action(kv)
            if a is not None:
                return a
        else:
            self.banned = set()
        return self.field_action(kv)

    def ok(self, a):
        return repr(a) not in self.banned

    def base_action(self, kv):
        rig = kv.rig
        mass = C.cargo_mass(rig.cargo)
        cands = []
        if mass > 0:
            cands.append({"type": "sell"})
        hull_cap = PROF.tier_value[1][rig.tiers[1]]
        if rig.hull < hull_cap and rig.credits >= 2:
            q = min(hull_cap - rig.hull, rig.credits // 2)
            cands.append({"type": "buy", "item": "repair", "qty": q})
        for a in cands:
            if self.ok(a):
                return a
        tank_cap = TANK[rig.tiers[0]]
        # phase decision
        auger = bool(rig.bits_owned & 8)
        shield = rig.tiers[3]
        shield_left = sum(PROF.tier_price[3][t] for t in range(shield + 1, 4))
        reserve = 70
        kit = (0 if auger else 210) + (160 if rig.tiers[0] < 1 else 0) + (110 if rig.items[0] < 1 else 0)
        if self.phase == "earn":
            need = shield_left + kit + reserve + (360 if rig.tiers[2] < 1 else 0)
            minkit = (0 if auger else 210) + (110 if rig.items[0] < 1 and rig.tiers[0] < 1 else 0)
            if (rig.credits >= need or (kv.tick >= self.deadline and rig.credits >= shield_left + kit + reserve)
                    or (kv.tick >= self.deadline + 150 and rig.credits >= shield_left + minkit + 40)):
                self.phase = "final"
                self.final_tick = kv.tick
                self.final_cr = rig.credits
        buys = []
        cr = rig.credits
        ht = rig.tiers[2]
        if self.phase == "earn":
            if not auger and cr >= 210 + reserve:
                buys.append({"type": "buy", "item": "auger"})
            elif rig.tiers[0] < 1 and cr >= 160 + reserve:
                buys.append({"type": "buy", "item": "tank"})
            elif ht < 1 and cr >= 360 + reserve:
                buys.append({"type": "buy", "item": "hold"})
        else:
            if shield < 3:
                buys.append({"type": "buy", "item": "shield"})
            elif not auger and cr >= 210 + reserve:
                buys.append({"type": "buy", "item": "auger"})
            elif rig.tiers[0] < 1 and cr >= 160 + reserve + 110:
                buys.append({"type": "buy", "item": "tank"})
            elif rig.items[0] < 1 and cr >= 110 + 40:
                buys.append({"type": "buy", "item": "fuel_cell", "qty": 1})
            elif ht < 1 and cr >= 360 + reserve:
                buys.append({"type": "buy", "item": "hold"})
            elif ht < 2 and cr >= 240 + reserve:
                buys.append({"type": "buy", "item": "hold"})
            elif rig.items[0] < 2 and cr >= 110 + reserve + 100:
                buys.append({"type": "buy", "item": "fuel_cell", "qty": 1})
            elif rig.items[1] < 1 and cr >= 160 + reserve + 200:
                buys.append({"type": "buy", "item": "repair_kit", "qty": 1})
            elif ht < 3 and cr >= 330 + reserve + 300:
                buys.append({"type": "buy", "item": "hold"})
        for a in buys:
            if self.ok(a):
                return a
        tank_cap = TANK[rig.tiers[0]]
        if rig.fuel < tank_cap and rig.credits >= 1:
            q = min(tank_cap - rig.fuel, rig.credits * 5)
            a = {"type": "buy", "item": "refuel", "qty": q}
            if self.ok(a):
                return a
        return None

    def field_action(self, kv):
        rig = kv.rig
        self.build_costs(kv)
        mass = C.cargo_mass(rig.cargo)
        cap = HOLD[rig.tiers[2]]
        free = cap - mass
        start = rig.y * W + rig.x
        final = self.phase == "final"
        fuel_avail = rig.fuel + 150 * rig.items[0]

        # emergency consumables
        hull_cap = PROF.tier_value[1][rig.tiers[1]]
        if rig.hull <= 45 and rig.items[1] > 0 and hull_cap - rig.hull >= 40:
            return {"type": "use", "item": "repair_kit"}
        if rig.fuel < 40 and rig.items[0] > 0:
            return {"type": "use", "item": "fuel_cell"}

        if final and free < 65 and rig.y >= 70:
            hv = np.argwhere((self.ore == 1))
            if len(hv) > 0:
                junk = {g: n for g, n, oid in zip(C.ORE_GLYPHS, rig.cargo, range(1, 7))
                        if n > 0 and oid not in (1, 6)}
                if junk and sum(n * ORE_MASS[C.ORE_GLYPHS.index(g) + 1] for g, n in junk.items()) + free >= 65:
                    a = {"type": "jettison", "items": junk}
                    if self.ok(a):
                        return a
        fd, ffu, ftk, fprev = self.dijkstra([start], False, mass)
        if final:
            home = [(H - 1) * W + x for x in range(W)]
        else:
            home = [x for x in range(BASE_X[0], BASE_X[1] + 1)]
        bd, bfu, btk, bprev = self.dijkstra(home, True, mass + 40)
        ticks_left = kv.tick_budget - kv.tick
        tick_limit = ticks_left - 40 if final else min(ticks_left - 60, self.deadline + 250 - kv.tick)
        margin_fu = 25

        def feasible(c):
            if fd[c] == float("inf") or bd[c] == float("inf"):
                return False
            if ffu[c] + bfu[c] + margin_fu > fuel_avail:
                return False
            if ftk[c] + btk[c] > tick_limit:
                return False
            return True

        go_home = False
        if bd[start] == float("inf"):
            # unreachable home: try a charge on keel below
            if rig.items[2] > 0 and rig.y + 1 in KEEL_ROWS:
                return {"type": "use", "item": "charge", "dir": "D"}
        # hull danger: go home when low (earn) ; final: keep going
        if not final and rig.hull < 60:
            go_home = True

        # scanning
        if not go_home and rig.y >= 3 and fuel_avail > bfu[start] + 30 and rig.fuel > 10 and ticks_left > btk[start] + 40:
            near_ore = False
            rr = 6
            if rig.hull < 60 or 44 <= rig.y <= 69:
                rr = 4
            if any(abs(sx - rig.x) <= rr and abs(sy - rig.y) <= rr for sx, sy in self.scans) is False:
                self.scans.append((rig.x, rig.y))
                return {"type": "scan"}

        best, bestscore = None, -1e9
        if not go_home and free >= 12:
            ys, xs = np.nonzero(self.ore)
            for y, x in zip(ys.tolist(), xs.tolist()):
                oid = int(self.ore[y, x])
                if ORE_MASS[oid] > free:
                    continue
                if not final and y >= 70:
                    continue
                c = y * W + x
                if not feasible(c):
                    continue
                v = self.value(kv, oid, final)
                if not final and v / ORE_MASS[oid] < 2.0:
                    continue
                sc = v / (fd[c] + bd[c] - bd[start] + 15.0)
                if sc > bestscore:
                    bestscore, best = sc, c
        if best is not None and not final and bestscore < 0.4:
            best = None  # not worth it; explore instead
        if best is None and not go_home:
            # exploration
            if final:
                rows = list(range(86, 117, 7))
            else:
                rows = list(range(10, 69, 7))
            bestx = None
            for y in rows:
                for x in (3, 9, 16, 23, 28):
                    if any(abs(sx - x) <= 4 and abs(sy - y) <= 4 for sx, sy in self.scans):
                        continue
                    c = y * W + x
                    if not feasible(c):
                        continue
                    sc = fd[c] - (2.0 * y if not final else 0.5 * y)
                    if bestx is None or sc < bestx[0]:
                        bestx = (sc, c)
            if bestx is not None:
                best = bestx[1]
                if best == start:
                    self.scans.append((rig.x, rig.y))
                    return {"type": "scan"}
        if best is not None:
            seq = self.path_to(fprev, start, best)
            if seq:
                return {"type": "moves", "seq": self.trim(kv, seq[:64])}
        # go home
        if bd[start] < float("inf"):
            seq = self.path_back(bprev, start)
            if seq:
                return {"type": "moves", "seq": self.trim(kv, seq[:64])}
        # nothing: try plain down
        if rig.y + 1 < H and not self.blocked[rig.y + 1, rig.x]:
            return {"type": "moves", "seq": "D"}
        if rig.items[2] > 0:
            return {"type": "use", "item": "charge", "dir": "D"}
        return {"type": "scan"}


def make_policy():
    return Policy()
