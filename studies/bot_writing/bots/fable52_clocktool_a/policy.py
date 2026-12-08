import heapq
import math

import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
N = W * H
PROF = C.profile('default')
INF = float('inf')
BASE = [x for x in range(12, 20)]
GAPCOLS = set(range(1, 11)) | set(range(22, 31))
KEEL_ROWS = {30, 31, 57, 98, 99}
HEAT = [C.heat_level(y, PROF) for y in range(H)]
ORE_MASS = C.ORE_MASS
G = C.ORE_GLYPHS
BAND_IDX = [0] * H
for _i, (_n, _a, _b) in enumerate(PROF.bands):
    for _y in range(_a, _b + 1):
        BAND_IDX[_y] = _i
DIRS = (('D', W), ('L', -1), ('R', 1), ('U', -W))
_DISK = {}
DEBUG = False
PX = ''
TA = 1.0
TH = 1.2
TK = 3.0
SC = 2
RC = 1200.0
MG = 14
KR = 700.0
NC = 2


def disk(r):
    if r not in _DISK:
        _DISK[r] = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r * r]
    return _DISK[r]


class Policy:
    def reset(self, info):
        self.info = info
        self.tabu = {}
        self.scanned_at = set()
        self.last_action = None
        self.last_pos = None
        self.last_state = None
        self.nobuy = set()
        self.ncall = 0
        self.vent_map = False
        self.repeat = 0
        self.desperate = False
        self.seen = None

    # ------------------------------------------------------------------
    def act(self, obs):
        try:
            a = self._act(obs)
        except Exception:
            if DEBUG:
                import traceback
                traceback.print_exc()
            a = None
        if not a:
            try:
                st = obs['status']
                if st['pos'][1] < H - 1:
                    a = {"type": "moves", "seq": "D"}
                else:
                    a = {"type": "scan"}
            except Exception:
                a = {"type": "scan"}
        self.last_action = a
        return a

    # ------------------------------------------------------------------
    def build(self, kv):
        rig = kv.rig
        know = kv.know
        terr = know.terrain_k
        self.terr = terr.ravel().tolist()
        ore_arr = np.where(terr != 0, know.ore_k, 0)
        self.ore = ore_arr.ravel().tolist()
        self.tot = know.hz_tot.ravel().tolist()
        self.posr = know.hz_pos.ravel().tolist()
        bit = rig.bit_active
        tk = [INF] * 12
        fu = [0] * 12
        for c in (1, 10, 11):
            tk[c] = 1
            fu[c] = 1
        for c in range(2, 9):
            s = C.burn_slot(c)
            tk[c] = C.BIT_TICKS[bit][s]
            fu[c] = C.dig_fuel(know.burn_hi[s], c, bit)
        self.tk, self.fu = tk, fu
        shield = rig.tiers[3]
        unk = []
        for y in range(H):
            if y == 0 or y == H - 1:
                unk.append((1, 1))
            elif y in KEEL_ROWS:
                unk.append((tk[4] + 4, fu[4]))
            else:
                mix = C.BAND_MIX[BAND_IDX[y]]
                unk.append((sum(w * tk[c] for c, w in mix) / 1000.0, sum(w * fu[c] for c, w in mix) / 1000.0 + 0.3))
        ET = [INF] * N
        EF = [0.0] * N
        EP = [0.0] * N
        NOEXP = [False] * N
        mass = self.mass
        cap = self.cap
        hull = rig.hull
        flag_pen = 150 if hull >= 90 else (300 if hull >= 60 else 3000)
        tabu = self.tabu
        terrl, orel, totl, posl = self.terr, self.ore, self.tot, self.posr
        for y in range(H):
            if HEAT[y] > shield:
                continue
            uk = unk[y]
            keel = y in KEEL_ROWS
            base = y * W
            for x in range(W):
                v = base + x
                t = terrl[v]
                if t == 9 or v in tabu:
                    continue
                if t == 0:
                    if keel and x not in GAPCOLS:
                        continue
                    ET[v] = uk[0]
                    EF[v] = uk[1]
                    continue
                ET[v] = tk[t]
                EF[v] = fu[t]
                if t >= 2 and t <= 8:
                    o = orel[v]
                    if o:
                        if mass + ORE_MASS[o - 1] > cap:
                            NOEXP[v] = True
                    elif y >= 4 and posl[v] > 0:
                        EP[v] = flag_pen if 2 * posl[v] >= totl[v] else flag_pen * 0.5
        self.ET, self.EF, self.EP, self.NOEXP = ET, EF, EP, NOEXP

    def dij(self, srcs, mass, rev, wf, noore=False):
        ET, EF, EP, NOEXP = self.ET, self.EF, self.EP, self.NOEXP
        if noore:
            NOEXP = [bool(o) for o in self.ore]
        dist = [INF] * N
        ft = [0.0] * N
        tt = [0.0] * N
        prev = [-1] * N
        ups = [0] * N
        lf = mass // 80
        lt = mass // 400
        heap = []
        srcset = set(srcs)
        for s in srcs:
            dist[s] = 0.0
            heap.append((0.0, s))
        heapq.heapify(heap)
        pop, push = heapq.heappop, heapq.heappush
        while heap:
            d, u = pop(heap)
            if d > dist[u]:
                continue
            if not rev and NOEXP[u] and u not in srcset:
                continue
            ux = u % W
            for dname, off in DIRS:
                v = u + off
                if v < 0 or v >= N:
                    continue
                if off == 1 and ux == W - 1:
                    continue
                if off == -1 and ux == 0:
                    continue
                if not rev:
                    et = ET[v]
                    if et == INF:
                        continue
                    up = off == -W
                    tc = et + (lt if up else 0)
                    fc = EF[v] + (lf if up else 0)
                    nd = d + tc + wf * fc + EP[v]
                else:
                    # move from v into u
                    if ET[v] == INF or NOEXP[v]:
                        continue
                    up = off == W
                    tc = ET[u] + (lt if up else 0)
                    fc = EF[u] + (lf if up else 0)
                    nd = d + tc + wf * fc + EP[u]
                if nd < dist[v]:
                    dist[v] = nd
                    ft[v] = ft[u] + fc
                    tt[v] = tt[u] + tc
                    prev[v] = u
                    ups[v] = ups[u] + (1 if up else 0)
                    push(heap, (nd, v))
        return dist, ft, tt, prev, ups

    @staticmethod
    def dirof(u, v):
        d = v - u
        return 'D' if d == W else 'U' if d == -W else 'R' if d == 1 else 'L'

    def path_fwd(self, fwd, t):
        prev = fwd[3]
        seq = []
        v = t
        while prev[v] != -1:
            u = prev[v]
            seq.append((self.dirof(u, v), v))
            v = u
        seq.reverse()
        return seq

    def path_rev(self, rv, s):
        prev = rv[3]
        seq = []
        u = s
        k = 0
        while prev[u] != -1 and k < 400:
            v = prev[u]
            seq.append((self.dirof(u, v), v))
            u = v
            k += 1
        return seq

    # ------------------------------------------------------------------
    def price(self, o):
        k = self.kv.know
        return (k.price_lo[o - 1] + k.price_hi[o - 1]) / 2.0

    def unit_value(self, o, extra=0):
        rig = self.kv.rig
        n = rig.cargo[o - 1] + extra
        if rig.tiers[3] < 3:
            n += self.kv.sold_surface[o - 1]
        return self.price(o) * max(40, 100 - 2 * n) / 100.0

    def jett_plan(self, o):
        """Return (loss, items) to make room for ore o, or None."""
        rig = self.kv.rig
        need = self.mass + ORE_MASS[o - 1] - self.cap
        if need <= 0:
            return 0.0, {}
        units = []
        for i in range(6):
            if rig.cargo[i] and i != o - 1:
                p = self.price(i + 1)
                for k in range(rig.cargo[i]):
                    val = p * max(40, 100 - 2 * (rig.cargo[i] - 1 - k)) / 100.0
                    units.append((val / ORE_MASS[i], val, i))
        units.sort()
        loss = 0.0
        items = {}
        for dens, val, i in units:
            if need <= 0:
                break
            need -= ORE_MASS[i]
            loss += val
            items[G[i]] = items.get(G[i], 0) + 1
        if need > 0:
            return None
        return loss, items

    # ------------------------------------------------------------------
    def base_logic(self, kv, obs):
        rig = kv.rig
        st = obs['status']
        cr = rig.credits
        tiers = rig.tiers
        tick = kv.tick
        if self.mass > 0 and 'sell' not in self.nobuy:
            return {"type": "sell"}
        hull_cap = st['hull_cap']
        if rig.hull < hull_cap and 'repair' not in self.nobuy:
            target = hull_cap if cr >= 900 else min(hull_cap, 75)
            q = min(target - rig.hull, (cr - 60) // 2)
            if q > 0:
                return {"type": "buy", "item": "repair", "qty": q}
        fuel_cap = st['fuel_cap']
        reserve = max(60, (fuel_cap - rig.fuel + 4) // 5) + 10
        if tick > 1800:
            reserve = (fuel_cap - rig.fuel + 4) // 5 + 1
        avail = cr - reserve
        tp = PROF.tier_price
        owned_auger = bool(rig.bits_owned & 8)
        items = rig.items
        want = []
        ph = self.price(1)
        nh = self.known_h
        if tiers[3] < 3:
            if 'a' in PX and tiers[4] < 1 and tick < 600:
                want.append(('scanner', 260))
            if 'b' in PX and tiers[4] < 1 and tiers[2] >= 2 and tick < 1000:
                want.append(('scanner', 260))
            if tick < 1100 and tiers[2] < 2:
                if tiers[2] == 1 or avail >= 600 or tick > 450:
                    want.append(('hold', tp[2][tiers[2] + 1]))
                elif tiers[3] == 0:
                    want.append(('hold', 600))
            if tiers[2] >= 2 and items[3] < 1 and tick < 1900 and (self.known_R >= KR):
                want.append(('recall', 220))
            sp = tp[3][tiers[3] + 1]
            keep = 0 if (tick > 1300 or tiers[3] == 2 or tiers[2] < 2 or 'k' in PX) else (230 if items[3] else 300)
            want.append(('shield', sp + keep))
        else:
            if not owned_auger:
                want.append(('auger', 210))
            if tiers[2] < 2:
                want.append(('hold', tp[2][tiers[2] + 1]))
            if tiers[4] < SC and tick < 1700:
                want.append(('scanner', tp[4][tiers[4] + 1]))
            if items[3] < 1 and tick < 2000:
                want.append(('recall', 220))
            if items[0] < NC:
                want.append(('fuel_cell', 110))
            rich = []
            if tiers[2] < 4 and tick < 2300:
                capn = PROF.tier_value[2][tiers[2] + 1]
                exp_h = nh + (0 if (self.vent_map or self.core_explored) else 6)
                gain = (min(exp_h, capn // 65) - min(exp_h, self.cap // 65)) * ph * 0.8
                if gain > tp[2][tiers[2] + 1] or cr > 6000:
                    rich.append(('hold', tp[2][tiers[2] + 1]))
            if tiers[0] < 2 and cr > 1500:
                rich.append(('tank', tp[0][tiers[0] + 1]))
            if items[0] < 3 and cr > 2500:
                rich.append(('fuel_cell', 110))
            if tiers[4] < 2 and cr > 3000 and tick < 2000 and not self.core_explored:
                rich.append(('scanner', tp[4][tiers[4] + 1]))
            if tiers[1] < 1 and cr > 3000:
                rich.append(('hull', tp[1][tiers[1] + 1]))
            want += rich
        for item, price in want:
            if item in self.nobuy:
                continue
            if avail >= price:
                if item in ('fuel_cell', 'recall'):
                    return {"type": "buy", "item": item, "qty": 1}
                return {"type": "buy", "item": item}
            if tiers[3] < 3 or item in ('auger', 'hold', 'recall'):
                break  # save up for it
        if rig.fuel < fuel_cap and cr >= 1 and 'refuel' not in self.nobuy:
            q = min(fuel_cap - rig.fuel, cr * 5)
            return {"type": "buy", "item": "refuel", "qty": q}
        return None

    # ------------------------------------------------------------------
    def go(self, path, rush=False):
        seq = ''
        mass = self.mass
        terr, ore, tot = self.terr, self.ore, self.tot
        for i, (d, v) in enumerate(path):
            y = v // W
            t = terr[v]
            o = ore[v]
            if o and t != 0:
                m = ORE_MASS[o - 1]
                if mass + m > self.cap:
                    if i == 0:
                        jp = self.jett_plan(o)
                        if jp and jp[1]:
                            return {"type": "jettison", "items": jp[1]}
                        self.tabu[v] = self.ncall + 30
                        return None
                    break
                mass += m
            elif (not rush) and y >= 4 and y != H - 1 and (t == 0 or (2 <= t <= 8 and tot[v] == 0)):
                if i == 0:
                    if self.cur not in self.scanned_at and self.kv.rig.fuel >= 12:
                        return {"type": "scan"}
                    seq += d
                break
            seq += d
            if len(seq) >= 64:
                break
        if not seq:
            return None
        return {"type": "moves", "seq": seq}

    def _act_field_retry(self, obs):
        self.ncall -= 1
        la = self.last_action
        self.last_action = None
        try:
            return self._act(obs)
        finally:
            self.last_action = la

    # ------------------------------------------------------------------
    def _act(self, obs):
        kv = decode_obs(obs)
        self.kv = kv
        self.ncall += 1
        rig = kv.rig
        st = obs['status']
        self.mass = st['cargo_mass']
        self.cap = st['cargo_cap']
        cur = rig.y * W + rig.x
        self.cur = cur
        rec = obs.get('last_receipt') or {}
        la = self.last_action
        state = (cur, rig.fuel, rig.credits, self.mass, kv.tick, rig.items, rig.tiers, rig.hull)
        if la is not None:
            err = rec.get('error')
            unchanged = state == self.last_state
            if la['type'] == 'moves' and (unchanged or (rec.get('executed') == 0)):
                d = la['seq'][0]
                off = dict(DIRS)[d]
                self.tabu[self.last_pos + off] = self.ncall + 40
            elif la['type'] == 'scan':
                self.scanned_at.add(self.last_pos)
            elif err and la['type'] == 'buy':
                self.nobuy.add(la['item'])
            elif err and la['type'] == 'sell':
                self.nobuy.add('sell')
            elif err and la['type'] == 'use':
                self.nobuy.add('use_' + la['item'])
            elif la['type'] == 'jettison' and unchanged:
                self.nobuy.add('jett')
            if la['type'] in ('buy', 'sell') and not err:
                self.nobuy.discard('sell')
        self.last_state = state
        self.last_pos = cur
        for k in [k for k, e in self.tabu.items() if e < self.ncall]:
            del self.tabu[k]

        terr2 = kv.know.terrain_k
        ore2 = np.where(terr2 != 0, kv.know.ore_k, 0)
        # knowledge about core veins
        up = terr2[84:96]
        lowr = terr2[102:116]
        up_unknown = float((up == 0).mean())
        low_unknown = float((lowr == 0).mean())
        core_ore = ore2[82:119]
        has_core_vein = bool(((core_ore == 1) | (core_ore == 6)).sum() >= 2)
        self.vent_map = (up_unknown < 0.12) and not bool(((ore2[84:96] == 1) | (ore2[84:96] == 6)).any())
        self.core_explored = up_unknown < 0.15 and low_unknown < 0.15
        self.known_h = int((ore2 == 1).sum())
        if self.seen is None:
            self.seen = np.zeros((H, W), dtype=np.uint8)
        self.seen = np.where(ore2 > 0, ore2, self.seen).astype(np.uint8)
        lode = self.seen[46:70].tolist()
        vis = set()
        maxc = 0
        veinish = 0
        for yy in range(24):
            row = lode[yy]
            for xx in range(W):
                t0 = row[xx]
                if not t0 or (yy, xx) in vis:
                    continue
                stack = [(yy, xx)]
                vis.add((yy, xx))
                n = 0
                while stack:
                    cy, cx = stack.pop()
                    n += 1
                    for ay in (cy - 1, cy, cy + 1):
                        if ay < 0 or ay >= 24:
                            continue
                        for ax in (cx - 1, cx, cx + 1):
                            if 0 <= ax < W and (ay, ax) not in vis and lode[ay][ax] == t0:
                                vis.add((ay, ax))
                                stack.append((ay, ax))
                if n > maxc:
                    maxc = n
                if n >= 3:
                    veinish += n
        if 'v' not in PX:
            if maxc >= 9 or has_core_vein:
                self.vent_map = False
            elif veinish >= 10 and maxc <= 7:
                self.vent_map = True

        self.build(kv)
        shield = rig.tiers[3]
        vals = []
        for y, x in np.argwhere(ore2 > 0).tolist():
            if HEAT[y] > shield:
                continue
            o = int(ore2[y, x])
            vals.append((self.price(o) / ORE_MASS[o - 1], self.price(o), ORE_MASS[o - 1]))
        vals.sort(reverse=True)
        kr = 0.0
        km = 0
        for dens, val, m in vals:
            if km + m <= self.cap:
                km += m
                kr += val
        self.known_R = kr
        final = shield >= 3
        ticks_left = kv.tick_budget - kv.tick
        calls_left = kv.call_cap - kv.calls

        if st['at_base']:
            a = self.base_logic(kv, obs)
            if a:
                return a

        mass = self.mass
        cap = self.cap
        cells = rig.items[0]
        recall = rig.items[3] > 0 and 'use_recall' not in self.nobuy
        fuel_cap = st['fuel_cap']
        fwd = self.dij([cur], mass, False, 0.7)
        home = self.dij([x for x in BASE], mass, True, 3.0, True)
        dep = self.dij([(H - 1) * W + x for x in range(W)], mass, True, 0.7) if final else None
        fuel_avail = rig.fuel + cells * 150
        MARG = MG
        lf0 = mass // 80
        hft, hups, htt = home[1], home[4], home[2]

        hd = home[0]

        def home_fuel(v, m):
            if hd[v] == INF:
                # ore tiles are excluded from the home graph: go via a neighbour
                bestn = INF
                x = v % W
                for dn, off in DIRS:
                    u = v + off
                    if u < 0 or u >= N or (off == 1 and x == W - 1) or (off == -1 and x == 0):
                        continue
                    if hd[u] < INF:
                        c = hft[u] - hups[u] * lf0 + (hups[u] + 1) * (m // 80) + self.EF[u] + 1
                        if c < bestn:
                            bestn = c
                return bestn
            return hft[v] - hups[v] * lf0 + hups[v] * (m // 80)

        dep_ok_here = bool(dep) and dep[0][cur] < INF
        T_dep = dep[2][cur] if dep_ok_here else INF
        F_dep = dep[1][cur] if dep_ok_here else INF
        fuel_short = False
        if dep_ok_here and fuel_avail < F_dep * 1.1 + 40:
            dep2 = self.dij([(H - 1) * W + x for x in range(W)], mass, True, 5.0)
            if dep2[0][cur] < INF and dep2[1][cur] < F_dep and ticks_left > dep2[2][cur] * 1.1 + 40:
                dep = dep2
                T_dep = dep[2][cur]
                F_dep = dep[1][cur]
            fuel_short = fuel_avail < F_dep * 1.1 + 40

        def cycle_time_ok(v):
            if not dep or dep[0][v] == INF:
                return False
            y = v // W
            return ticks_left >= 40 + (y + 40) + dep[2][v] * 1.15 + 160 and calls_left >= 60

        def safe(v, fuel_to, m_after):
            if rig.fuel < fuel_to and fuel_avail - fuel_to < 0:
                return False
            f = fuel_avail - fuel_to
            if f < 0:
                return False
            if dep and dep[0][v] < INF and f >= dep[1][v] * 1.05 + MARG:
                return True
            if recall and (not final or cycle_time_ok(v)):
                return True
            if not final or cycle_time_ok(v) or not dep_ok_here:
                if f >= home_fuel(v, m_after) + MARG:
                    return True
            return False

        def time_ok(v, ticks_to):
            if not final:
                return True
            if dep[0][v] == INF:
                return False
            return ticks_left - ticks_to - dep[2][v] * 1.15 >= 70

        # fuel cell use
        if cells > 0 and rig.fuel <= fuel_cap - 150 and not st['at_base'] and 'use_fuel_cell' not in self.nobuy:
            if rig.fuel < 70:
                return {"type": "use", "item": "fuel_cell"}

        # ---------------- must finish
        if final and dep_ok_here:
            dpath = self.path_rev(dep, cur)
            nuns = sum(1 for d, v in dpath if self.terr[v] == 0 or (2 <= self.terr[v] <= 8 and self.tot[v] == 0))
            est_calls = 6 + 2 * ((nuns + 5) // 6)
            must = ticks_left < T_dep * 1.15 + 75 or calls_left < est_calls + 12
            if must:
                rush = calls_left < est_calls + 4 or ticks_left < T_dep + 30 or fuel_short
                if rig.fuel < F_dep + 5 and cells > 0 and rig.fuel <= fuel_cap - 100:
                    return {"type": "use", "item": "fuel_cell"}
                a = self.go(dpath, rush)
                if a:
                    return a

        # ---------------- ore targets
        kit = final and ((bool(rig.bits_owned & 8) and (cells >= 1 or recall or rig.tiers[0] >= 2)) or kv.tick > 1500)
        thr = TK if kit else TH
        if kit and self.vent_map and 'w' in PX:
            thr = 1.5
        thr_abs = TA
        if self.desperate:
            thr = thr_abs = 0.0
        fd, fft, ftt = fwd[0], fwd[1], fwd[2]
        ore_list = np.argwhere(ore2 > 0)
        remaining = []
        cands = []
        for y, x in ore_list.tolist():
            v = y * W + x
            if fd[v] == INF:
                continue
            o = self.ore[v]
            m = ORE_MASS[o - 1]
            val = self.unit_value(o)
            remaining.append((val / m, val, m))
            loss = 0.0
            if mass + m > cap:
                if 'jett' in self.nobuy:
                    continue
                jp = self.jett_plan(o)
                if not jp:
                    continue
                loss = jp[0]
            gain = val - loss * 1.1
            if gain <= 0:
                continue
            if gain / (fd[v] + 3.0) < thr_abs:
                continue
            cands.append((gain, v))
        if cands:
            minfd = min(fd[v] for g, v in cands)
            cands = [(g / (max(0.0, fd[v] - 0.9 * minfd) + 3.0), v) for g, v in cands]
            cands = [c for c in cands if c[0] >= thr]
        cands.sort(reverse=True)

        def path_mass(path):
            m = mass
            for d, v in path:
                o = self.ore[v]
                if o:
                    m += ORE_MASS[o - 1]
            return min(m, cap)

        for score, v in cands[:25]:
            path = self.path_fwd(fwd, v)
            if not safe(v, fft[v], path_mass(path)) or not time_ok(v, ftt[v]):
                continue
            a = self.go(path)
            if a:
                return a
            break

        # remaining known value for a fresh hold
        remaining.sort(reverse=True)
        R = 0.0
        mm = 0
        for dens, val, m in remaining:
            if mm + m <= max(cap, 420):
                mm += m
                R += val

        # ---------------- exploration
        free = cap - mass
        nonh = mass - rig.cargo[0] * 65
        can_cycle = final and (recall or (home_fuel(cur, mass) + MARG <= fuel_avail)) and cycle_time_ok(cur)
        explore_ok = (not kit) or free >= 65 or nonh >= 40 or can_cycle
        if explore_ok and calls_left > 30 and not (fuel_short and not can_cycle):
            roww = np.zeros(H)
            if not kit:
                roww[3:18] = 0.05 if 'c' in PX else 0.15
                roww[18:46] = 0.05 if 'c' in PX else 0.15
                roww[46:70] = 1.0
            else:
                roww[46:70] = 0.6 if self.vent_map else 0.12
                roww[78:82] = 2.5 if self.vent_map else 0.3
                cw = 0.05 if self.vent_map else 2.5
                roww[82:119] = 0.05 if self.vent_map else 0.1
                roww[84:96] = cw
                roww[102:116] = cw
            r = C.SCAN_R[rig.tiers[4]]
            unkw = (terr2 == 0) * roww[:, None]
            pad = np.pad(unkw, r)
            S = np.zeros((H, W))
            for dx, dy in disk(r):
                S += pad[r + dy:r + dy + H, r + dx:r + dx + W]
            tta = np.array(ftt).reshape(H, W)
            da = np.array(fd).reshape(H, W)
            smin = 0.5 if self.desperate else (15 if 'e' in PX else 8)
            scmin = 0.0001 if self.desperate else (0.3 if 'e' in PX else 0.1)
            sc = np.where((da < INF) & (S >= smin), S / (da + 15.0), 0.0)
            scf = sc.ravel()
            order = np.argsort(scf)[::-1]
            if DEBUG:
                print('EXPL', self.ncall, 'max', float(scf.max()), 'S max', float(S.max()), 'reach', int((da < INF).sum()))
            for v in order.tolist():
                if scf[v] < scmin:
                    break
                if not safe(v, fft[v] + 4, mass) or not time_ok(v, ftt[v] + 3):
                    continue
                if v == cur:
                    if cur in self.scanned_at or rig.fuel < 8:
                        continue
                    return {"type": "scan"}
                path = self.path_fwd(fwd, v)
                if not safe(v, fft[v] + 4, path_mass(path)):
                    continue
                a = self.go(path)
                if a:
                    return a
                break
            # shaft extension: head for the best frontier as far as is safely returnable
            for v in order.tolist()[:60]:
                if scf[v] < scmin:
                    break
                if v == cur or not time_ok(v, ftt[v] + 3):
                    continue
                path = self.path_fwd(fwd, v)
                m = mass
                bestk = 0
                newc = 0
                newbest = 0
                for i, (d, t) in enumerate(path):
                    o = self.ore[t]
                    if o:
                        m = min(cap, m + ORE_MASS[o - 1])
                    if self.terr[t] not in (1, 10, 11):
                        newc += 1
                    if safe(t, fft[t] + 6 + 0.7 * newc, m) and time_ok(t, ftt[t] + 3):
                        bestk = i + 1
                        newbest = newc
                    else:
                        break
                if newbest >= 2:
                    a = self.go(path[:bestk])
                    if a:
                        return a
                break

        # ---------------- end of trip
        if final and dep_ok_here:
            dep_feasible = fuel_avail >= F_dep * 1.05 + MARG
            want_cycle = can_cycle and R >= RC and (free < 65 or not dep_feasible)
            if not dep_feasible and can_cycle:
                want_cycle = True
            if not want_cycle:
                if rig.fuel < F_dep + 5 and cells > 0 and rig.fuel <= fuel_cap - 100:
                    return {"type": "use", "item": "fuel_cell"}
                a = self.go(dpath, fuel_short)
                if a:
                    return a
        # go home
        if not st['at_base']:
            hf = home_fuel(cur, mass)
            walk_ok = hf + 6 <= fuel_avail
            if walk_ok and (not recall or htt[cur] < 120):
                if rig.fuel < hf + 6 and cells > 0:
                    return {"type": "use", "item": "fuel_cell"}
                a = self.go(self.path_rev(home, cur))
                if a:
                    return a
            if recall:
                return {"type": "use", "item": "recall"}
            if cells > 0 and rig.fuel <= fuel_cap - 100:
                return {"type": "use", "item": "fuel_cell"}
            # jettison to make walking home feasible
            if mass > 0 and home_fuel(cur, 0) + 6 <= fuel_avail and 'jett' not in self.nobuy:
                units = []
                for i in range(6):
                    if rig.cargo[i]:
                        units.append((self.price(i + 1) / ORE_MASS[i], i))
                units.sort()
                i = units[0][1]
                return {"type": "jettison", "items": {G[i]: 1}}
            a = self.go(self.path_rev(home, cur))
            if a:
                return a
        else:
            # at base with nothing feasible: push exploration anyway
            if final and dep_ok_here:
                a = self.go(dpath)
                if a:
                    return a
            if not self.desperate:
                self.desperate = True
                return self._act_field_retry(obs)
        return {"type": "scan"}


def make_policy():
    return Policy()
