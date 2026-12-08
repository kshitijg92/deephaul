import heapq
import os, sys
DEBUG = bool(os.environ.get('DHDEBUG'))
import numpy as np

from dh_api.obs import decode_obs
from dh_api import constants as C

W, H = 32, 120
ORE_MASS = (0, 65, 20, 12, 25, 18, 40)
ORE_G = "hctaqn"
BANDS = (('crust', 1, 17), ('shelf', 18, 45), ('lode', 46, 69), ('vent', 70, 81), ('core', 82, 118))
BAND_MIX = (((2, 700), (3, 300)), ((2, 150), (3, 550), (4, 300)), ((3, 200), (4, 550), (5, 250)),
            ((6, 1000),), ((7, 600), (5, 400)))
KEEL_ROWS = (30, 31, 57, 98, 99)
SHIELD_PRICE = (0, 350, 700, 180, 220)
TANK_PRICE = (0, 160, 200, 280, 580)
HOLD_PRICE = (0, 360, 240, 330, 650)
HULL_PRICE = (0, 120, 160, 220, 340)
MINE_RES = int(os.environ.get('DH_MR', 700))
LATE = int(os.environ.get('DH_LATE', 2250))
FM = float(os.environ.get('DH_FM', 1.3))
RISK_K = float(os.environ.get('DH_RK', 140.0))
SCAN_GAP = int(os.environ.get('DH_SG', 4))
HM_ADD = int(os.environ.get('DH_HM', 65))
HIT_W = float(os.environ.get('DH_HW', 0.5))
HOLD_T = int(os.environ.get('DH_HT', 3))
FEXP = int(os.environ.get('DH_FEXP', 1))
FW = float(os.environ.get('DH_FW', 2.0))
SCN_T = int(os.environ.get('DH_ST', 0))
SCAN_PRICE = (0, 260, 160, 180, 280)
MIN_DENS = float(os.environ.get('DH_MD', 2.25))
LODE_PRIOR = float(os.environ.get('DH_LP', 0.2))
LAMBDA = float(os.environ.get('DH_LAMBDA', 0.6))
RHO = float(os.environ.get('DH_RHO', 2.5))


def band_of(y):
    for i, (_, a, b) in enumerate(BANDS):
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
        self.phase = "mine"   # mine -> home -> final
        self.scans = []
        self.base_seq = 0
        self.last_pos = None
        self.stuck = 0
        self.fail_targets = {}
        self.explore_done = set()
        self.last_action = None
        self.hits = 0
        self._last_err = None
        self.err_count = 0

    # ------------------------------------------------------------------ costs
    def build_costs(self, kv, final=False):
        know = kv.know
        rig = kv.rig
        bit = rig.bit_active
        shield = rig.tiers[3]
        terr = know.terrain_k.astype(np.int16)
        ore = np.where(terr != 0, know.ore_k, 0).astype(np.int16)
        hold_cap = C.profile(kv.profile).tier_value[2][rig.tiers[2]]
        mass = C.cargo_mass(rig.cargo)
        free = hold_cap - mass
        # per-terrain costs
        tick_t = np.zeros(12)
        fmid_t = np.zeros(12)
        fhi_t = np.zeros(12)
        for t in (1, 10, 11):
            tick_t[t] = 1; fmid_t[t] = 1; fhi_t[t] = 1
        for t in range(2, 9):
            s = C.burn_slot(t)
            lo, hi = know.burn_lo[s], know.burn_hi[s]
            tick_t[t] = C.dig_ticks(t, bit)
            fhi_t[t] = C.dig_fuel(hi, t, bit)
            fmid_t[t] = (C.dig_fuel(lo, t, bit) + C.dig_fuel(hi, t, bit)) / 2.0
        ticks = tick_t[terr]
        fmid = fmid_t[terr]
        fhi = fhi_t[terr]
        blocked = (terr == 9)
        # unknown tiles by band
        unk = terr == 0
        for bi, (_, a, b) in enumerate(BANDS):
            mix = BAND_MIX[bi]
            et = sum(tick_t[t] * w for t, w in mix) / 1000.0
            ef = sum(fmid_t[t] * w for t, w in mix) / 1000.0
            eh = max(fhi_t[t] for t, _ in mix)
            sl = unk[a:b + 1]
            ticks[a:b + 1][sl] = et
            fmid[a:b + 1][sl] = ef
            fhi[a:b + 1][sl] = eh
        for y in (0, H - 1):
            ticks[y][unk[y]] = 1; fmid[y][unk[y]] = 1; fhi[y][unk[y]] = 1
        extra = np.zeros((H, W))
        for y in KEEL_ROWS:
            row_unk = unk[y]
            ticks[y][row_unk] = tick_t[4]
            fmid[y][row_unk] = fmid_t[4]
            fhi[y][row_unk] = fhi_t[4]
            extra[y][row_unk] = 25.0
        # heat
        for y in range(70, 82):
            if heat_level(y) - shield >= 1:
                blocked[y, :] = True
        # ore fit
        om = np.array(ORE_MASS)[ore]
        blocked |= (ore > 0) & (om > free)
        # risk
        solid = (terr >= 2) & (terr <= 7) & (ore == 0)
        risk = np.zeros((H, W))
        ys = np.arange(H)[:, None] * np.ones((1, W))
        prior = (3300 + 18700 * ys / 119.0) / 1e6 * 1.2 * (1.0 + HIT_W * min(self.hits, 4))
        hp = know.hz_pos.astype(float)
        ht = know.hz_tot.astype(float)
        scanned = ht > 0
        # ring risk near known lode/shelf ore
        lodeore = np.zeros((H, W), bool)
        lodeore[44:72] = ore[44:72] > 0
        shelfore = np.zeros((H, W), bool)
        shelfore[18:44] = ore[18:44] > 0
        def dil(m, r):
            out = m.copy()
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    sh = np.zeros_like(m)
                    ys0, ys1 = max(0, dy), H + min(0, dy)
                    xs0, xs1 = max(0, dx), W + min(0, dx)
                    sh[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                    out |= sh
            return out
        ring = dil(lodeore, 2)
        sring = dil(shelfore, 2)
        unr = prior.copy()
        unr[44:72] = np.maximum(unr[44:72], LODE_PRIOR)
        unr[18:44] = np.maximum(unr[18:44], 0.04)
        unr[sring] = np.maximum(unr[sring], 0.15)
        unr[ring] = np.maximum(unr[ring], 0.45)
        r_scan = np.where(hp > 0, np.where(hp * 2 >= ht, 0.9, 0.4), 0.05 * unr + 0.005)
        risk = np.where(scanned, r_scan, unr)
        risk = np.where(solid | (unk & (ys >= 4) & (ys < H - 1)), risk, 0.0)
        risk[:4] = 0
        # opportunity cost of filling the hold with cheap ore
        rho = 6.0 if final else RHO
        pen = np.zeros((H, W))
        for oid in range(1, 7):
            i = oid - 1
            v = (know.price_lo[i] + know.price_hi[i]) / 2.0
            if not final:
                v *= max(40, 100 - 2 * kv.sold_surface[i]) / 100.0
            pv = max(0.0, ORE_MASS[oid] * rho - v)
            pen[ore == oid] = pv
        self._pen = pen
        cost = ticks + fmid + RISK_K * risk + extra + pen
        return dict(terr=terr, ore=ore, ticks=ticks, fmid=fmid, fhi=fhi, blocked=blocked,
                    cost=cost, risk=risk, mass=mass, free=free, hold_cap=hold_cap)

    def dijkstra(self, kv, cs, start):
        mass = cs["mass"]
        lf = C.lift_fuel(mass)
        lt = C.lift_ticks(mass)
        cost = cs["cost"].tolist()
        blocked = cs["blocked"].tolist()
        ticks = cs["ticks"].tolist()
        fhi = cs["fhi"].tolist()
        INF = float("inf")
        dist = [[INF] * W for _ in range(H)]
        tk = [[0.0] * W for _ in range(H)]
        fu = [[0.0] * W for _ in range(H)]
        prev = [[None] * W for _ in range(H)]
        sx, sy = start
        dist[sy][sx] = 0.0
        pq = [(0.0, sx, sy)]
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > dist[y][x]:
                continue
            for dch, dx, dy in (("D", 0, 1), ("L", -1, 0), ("R", 1, 0), ("U", 0, -1)):
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H or blocked[ny][nx]:
                    continue
                c = cost[ny][nx]
                t = ticks[ny][nx]
                f = fhi[ny][nx]
                if dch == "U":
                    c += lf + lt
                    t += lt
                    f += lf
                nd = d + c
                if nd < dist[ny][nx]:
                    dist[ny][nx] = nd
                    tk[ny][nx] = tk[y][x] + t
                    fu[ny][nx] = fu[y][x] + f
                    prev[ny][nx] = (x, y, dch)
                    heapq.heappush(pq, (nd, nx, ny))
        return dist, tk, fu, prev

    def home_dist(self, kv, cs, mass):
        """fuel-hi and ticks-hi needed to reach a base tile from every cell."""
        lf = C.lift_fuel(mass)
        lt = C.lift_ticks(mass)
        blocked = cs["blocked"].tolist()
        ticks = cs["ticks"].tolist()
        fhi = cs["fhi"].tolist()
        risk = cs["risk"].tolist()
        INF = float("inf")
        df = [[INF] * W for _ in range(H)]
        dt = [[0.0] * W for _ in range(H)]
        dfu = [[0.0] * W for _ in range(H)]
        nxt = [[None] * W for _ in range(H)]
        pq = []
        for x in range(12, 20):
            df[0][x] = 0.0
            pq.append((0.0, x, 0))
        heapq.heapify(pq)
        while pq:
            d, x, y = heapq.heappop(pq)
            if d > df[y][x]:
                continue
            # predecessor c=(px,py) moves into (x,y)
            for dx, dy in ((0, 1), (-1, 0), (1, 0), (0, -1)):
                px, py = x + dx, y + dy
                if px < 0 or px >= W or py < 0 or py >= H or blocked[py][px]:
                    continue
                f = fhi[y][x]
                t = ticks[y][x]
                if py == y + 1:  # moving up from (px,py) to (x,y)
                    f += lf
                    t += lt
                nd = d + f + t * 0.3 + RISK_K * risk[y][x]
                if nd < df[py][px]:
                    df[py][px] = nd
                    dt[py][px] = dt[y][x] + t
                    dfu[py][px] = dfu[y][x] + f
                    ch = "D" if dy == 1 else "U" if dy == -1 else ("R" if dx == 1 else "L")
                    # (px,py) -> (x,y): direction is opposite of (dx,dy)
                    ch = {"D": "U", "U": "D", "L": "R", "R": "L"}[ch]
                    nxt[py][px] = (x, y, ch)
                    heapq.heappush(pq, (nd, px, py))
        self._home_next = nxt
        return dfu, dt

    def home_seq(self, start):
        nxt = self._home_next
        x, y = start
        out = []
        while len(out) < 64:
            n = nxt[y][x]
            if n is None:
                break
            out.append(n[2])
            x, y = n[0], n[1]
        return "".join(out)

    def final_fuel_need(self, kv):
        cs = self.build_costs(kv, final=True)
        cs["cost"] = cs["fhi"] + 0.3 * cs["ticks"] + 20 * cs["risk"]
        dist, tk, fu, prev = self.dijkstra(kv, cs, (kv.rig.x, kv.rig.y))
        best = min(range(W), key=lambda x: dist[H - 1][x])
        return fu[H - 1][best]

    def path_to(self, prev, start, tgt):
        seq = []
        x, y = tgt
        while (x, y) != start:
            p = prev[y][x]
            if p is None:
                return None
            seq.append(p[2])
            x, y = p[0], p[1]
        return "".join(reversed(seq))

    def chunk(self, kv, seq, maxunk=6, core_stop=False):
        terr = kv.know.terrain_k
        ht = kv.know.hz_tot
        x, y = kv.rig.x, kv.rig.y
        out = []
        n_unk = 0
        picked = 0
        for ch in seq[:64]:
            dx, dy = C.DIRECTION_OFFSETS[ch]
            x, y = x + dx, y + dy
            if core_stop and out and 82 <= y < H - 1 and ht[y, x] == 0 and terr[y, x] not in (1, 10, 11):
                if not any(abs(sx - x) <= 3 and abs(sy - y) <= 3 for sx, sy in self.scans):
                    break
            out.append(ch)
            if terr[y, x] != 0 and kv.know.ore_k[y, x]:
                picked += ORE_MASS[int(kv.know.ore_k[y, x])]
                if picked > 60:
                    break
            if terr[y, x] == 0 and 0 < y < H - 1:
                n_unk += 1
                if n_unk >= maxunk:
                    break
                if y in KEEL_ROWS:
                    break
        return "".join(out)

    # ------------------------------------------------------------------ value
    def ore_value(self, kv, oid, final):
        know = kv.know
        i = oid - 1
        lo, hi = know.price_lo[i], know.price_hi[i]
        p = (lo + hi) / 2.0
        if not final:
            sold = kv.sold_surface[i]
            p = p * max(40, 100 - 2 * sold) / 100.0
        return p

    def need_scan(self, kv):
        x, y = kv.rig.x, kv.rig.y
        if y < 15 or kv.calls > 360:
            return False
        for (sx, sy) in self.scans:
            if abs(sx - x) <= SCAN_GAP and abs(sy - y) <= SCAN_GAP:
                return False
        return True

    # ------------------------------------------------------------------ act
    def act(self, obs):
        try:
            return self._act(obs)
        except Exception:
            if DEBUG:
                import traceback
                traceback.print_exc()
            kv = decode_obs(obs)
            if kv.rig.y < H - 1:
                return {"type": "moves", "seq": "D"}
            return {"type": "scan"}

    def _act(self, obs):
        kv = decode_obs(obs)
        rig = kv.rig
        st = obs["status"]
        pos = (rig.x, rig.y)
        at_base = st["at_base"]
        prof = C.profile(kv.profile)
        tank_cap = prof.tier_value[0][rig.tiers[0]]
        hull_cap = prof.tier_value[1][rig.tiers[1]]
        shield = rig.tiers[3]
        rcpt = obs.get("last_receipt") or {}
        for ev in (rcpt.get("events") or []):
            if isinstance(ev, dict) and ev.get("e") in ("gas", "cave"):
                self.hits += 1
        if rcpt.get("action") == "scan" and rcpt.get("ok"):
            self.scans.append(pos)
        self._last_err = rcpt.get("error") if rcpt.get("kind") == "result" else None
        if not self._last_err and rcpt.get("kind") == "result" and rcpt.get("action") == "moves" \
                and rcpt.get("executed") == 0 and rcpt.get("interrupted"):
            self._last_err = rcpt.get("interrupted")
        if self._last_err:
            self.err_count += 1
        else:
            self.err_count = 0
        a = self._act2(kv, st, pos, at_base)
        if self._last_err and a == self.last_action:
            if a.get("type") == "moves":
                alts = [d for d in "DLRU" if d != a["seq"][:1]]
                a = {"type": "moves", "seq": alts[self.err_count % 3]}
            else:
                a = {"type": "moves", "seq": "D"} if rig.y < H - 1 else {"type": "scan"}
            if at_base:
                self.phase = "final" if rig.tiers[3] >= 2 else "mine"
        self.last_action = a
        return a

    def failed(self, item):
        la = self.last_action or {}
        return bool(self._last_err) and la.get("item") == item

    def _act2(self, kv, st, pos, at_base):

        if not at_base:
            self._idle = False
        if at_base and self.phase != "final":
            a = self.base_action(kv, st)
            if a is not None:
                return a
        if self.phase == "final":
            return self.final_action(kv, st)
        return self.mine_action(kv, st)

    # ------------------------------------------------------------------ base
    def base_action(self, kv, st):
        rig = kv.rig
        prof = C.profile(kv.profile)
        cr = rig.credits
        tiers = list(rig.tiers)
        tank_cap = prof.tier_value[0][tiers[0]]
        hull_cap = prof.tier_value[1][tiers[1]]
        if sum(rig.cargo) > 0:
            return {"type": "sell"}
        owned = st["bits"]["owned"]
        if "auger" not in owned and cr >= 210 + 30:
            return {"type": "buy", "item": "auger"}
        if st["bits"]["active"] != "auger" and "auger" in owned:
            return {"type": "switch_bit", "bit": "auger"}
        late = kv.tick > LATE or kv.calls > 300
        upkeep = (tank_cap - rig.fuel + 4) // 5 + 2 * (hull_cap - rig.hull) + 15
        if tiers[3] < 3:
            need = sum(SHIELD_PRICE[tiers[3] + 1:4])
            if cr >= need + min(upkeep, 80):
                return {"type": "buy", "item": "shield"}
        else:
            fneed = self.final_fuel_need(kv)
            cap = tank_cap + 150 * rig.items[0]
            if cap < fneed * FM + 35:
                if tiers[0] < 4:
                    nt = prof.tier_value[0][tiers[0] + 1]
                    if cr >= TANK_PRICE[tiers[0] + 1] + upkeep + (nt - tank_cap) // 5:
                        return {"type": "buy", "item": "tank"}
                if rig.items[0] < 3 and cr >= 110 + upkeep:
                    return {"type": "buy", "item": "fuel_cell", "qty": 1}
            else:
                if not late and tiers[2] < HOLD_T and cr >= HOLD_PRICE[tiers[2] + 1] + upkeep + 60:
                    return {"type": "buy", "item": "hold"}
                if tiers[2] >= min(HOLD_T, 2) and tiers[4] < SCN_T and cr >= SCAN_PRICE[tiers[4] + 1] + upkeep + 60:
                    return {"type": "buy", "item": "scanner"}
        if rig.fuel < tank_cap and cr >= 1 and not self.failed("refuel"):
            return {"type": "buy", "item": "refuel", "qty": max(1, min(tank_cap - rig.fuel, cr * 5))}
        if rig.hull < hull_cap and not self.failed("repair"):
            avail = cr - 40 if rig.hull > 35 else cr
            if avail >= 2:
                return {"type": "buy", "item": "repair", "qty": max(1, min(hull_cap - rig.hull, avail // 2))}
        if tiers[3] >= 3:
            fneed = self.final_fuel_need(kv)
            ok_fuel = rig.fuel + 150 * rig.items[0] >= fneed * FM + 35
            ready = tiers[2] >= HOLD_T
            if (ok_fuel and (ready or late)) or kv.tick > 2300:
                if tiers[1] < 1 and cr >= 120 + 60 + 150:
                    return {"type": "buy", "item": "hull"}
                if rig.hull < prof.tier_value[1][tiers[1]] and cr >= 2 and not self.failed("repair"):
                    return {"type": "buy", "item": "repair"}
                if rig.items[1] < 1 and cr >= 160 + 200:
                    return {"type": "buy", "item": "repair_kit", "qty": 1}
                if DEBUG:
                    print("FINAL t=%d cr=%d tiers=%s fuel=%d items=%s" % (kv.tick, cr, tiers, rig.fuel, rig.items), file=sys.stderr)
                self.phase = "final"
                return None
        elif kv.tick > 2300 or kv.calls > 330:
            if tiers[3] < 2 and cr >= sum(SHIELD_PRICE[tiers[3] + 1:3]):
                return {"type": "buy", "item": "shield"}
            self.phase = "final"
            return None
        self.phase = "mine"
        return None

    # ------------------------------------------------------------------ mine
    def mine_action(self, kv, st):
        rig = kv.rig
        prof = C.profile(kv.profile)
        hull_cap = prof.tier_value[1][rig.tiers[1]]
        cs = self.build_costs(kv)
        start = (rig.x, rig.y)
        dist, tk, fu, prev = self.dijkstra(kv, cs, start)
        # return cost estimate: path back to base ~ open trail
        mass = cs["mass"]
        hm = min(cs["hold_cap"], mass + HM_ADD)
        hdf, hdt = self.home_dist(kv, cs, hm)
        def ret_fuel(y, m, x=None):
            if x is None:
                x = rig.x
            return hdf[y][x] * 1.2 + 20
        def ret_ticks(y, x=None):
            if x is None:
                x = rig.x
            return hdt[y][x] * 1.2 + 10
        go_home = False
        if rig.y > 0 and rig.items[0] > 0 and rig.fuel < ret_fuel(rig.y, mass) + 10:
            return {"type": "use", "item": "fuel_cell"}
        if rig.hull < max(60, hull_cap * 0.55) and rig.credits >= 30:
            go_home = True
        if rig.fuel < ret_fuel(rig.y, mass) + 10:
            go_home = True
        if kv.tick + ret_ticks(rig.y) + 30 > 3000 - MINE_RES:
            go_home = True
        if kv.calls > 330:
            go_home = True
        self._md = MIN_DENS if (rig.y > 0 or not getattr(self, "_idle", False)) else 0.0
        if not go_home:
            # pick ore target
            ore = cs["ore"]
            best = None
            ys, xs = np.nonzero(ore)
            for x, y in zip(xs.tolist(), ys.tolist()):
                d = dist[y][x]
                if d == float("inf"):
                    continue
                oid = int(ore[y, x])
                if ORE_MASS[oid] > cs["free"]:
                    continue
                if self.fail_targets.get((x, y), 0) >= 3:
                    continue
                need = fu[y][x] + ret_fuel(y, 0, x) + 8
                if need > rig.fuel:
                    continue
                if kv.tick + tk[y][x] + ret_ticks(y, x) + 30 > 3000 - MINE_RES:
                    continue
                v = self.ore_value(kv, oid, False)
                if v < self._md * ORE_MASS[oid]:
                    continue
                score = v - LAMBDA * (d - self._pen[y, x])
                if best is None or score > best[0]:
                    best = (score, x, y)
            if DEBUG:
                print("DBG t=%d pos=%s free=%d fuel=%d best=%s nore=%d" % (kv.tick, start, cs["free"], rig.fuel, best, len(xs)), file=sys.stderr)
            if best is not None and best[0] > 0:
                if self.need_scan(kv) and kv.rig.y >= 40:
                    return {"type": "scan"}
                seq = self.path_to(prev, start, (best[1], best[2]))
                if seq:
                    return {"type": "moves", "seq": self.chunk(kv, seq)}
            if mass > 0 and cs["free"] < 25:
                go_home = True
            else:
                # explore
                if self.need_scan(kv):
                    return {"type": "scan"}
                tgt = self.explore_target(kv, dist, fu, ret_fuel, mass)
                if tgt is not None:
                    seq = self.path_to(prev, start, tgt)
                    if seq:
                        return {"type": "moves", "seq": self.chunk(kv, seq, 4)}
                go_home = True
        # go home
        if rig.y == 0 and 12 <= rig.x <= 19:
            # at base but nothing to do
            if rig.tiers[3] >= 3 or kv.tick > 2300:
                self.phase = "final"
                return self.final_action(kv, st)
            tgt = self.explore_target(kv, dist, fu, ret_fuel, mass)
            if tgt is not None:
                seq = self.path_to(prev, start, tgt)
                if seq:
                    return {"type": "moves", "seq": self.chunk(kv, seq, 4)}
            self._idle = True
            return {"type": "moves", "seq": "D"}
        seq = self.home_seq(start)
        if seq:
            return {"type": "moves", "seq": seq}
        best = None
        for x in range(12, 20):
            d = dist[0][x]
            if best is None or d < best[0]:
                best = (d, x)
        seq = self.path_to(prev, start, (best[1], 0))
        if seq:
            return {"type": "moves", "seq": seq[:64]}
        return {"type": "moves", "seq": "U"}

    def explore_target(self, kv, dist, fu, ret_fuel, mass):
        rig = kv.rig
        cands = []
        for y in (22, 28, 36, 42, 50, 55, 61, 66):
            for x in (5, 11, 21, 27):
                cands.append((x, y))
        best = None
        for (x, y) in cands:
            if (x, y) in self.explore_done:
                continue
            if any(abs(sx - x) <= 5 and abs(sy - y) <= 5 for sx, sy in self.scans):
                self.explore_done.add((x, y))
                continue
            d = dist[y][x]
            if d == float("inf"):
                continue
            if fu[y][x] + ret_fuel(y, 0, x) + 10 > rig.fuel:
                continue
            # prefer lode band
            bonus = 60 if 46 <= y <= 69 else (20 if y >= 36 else 0)
            sc = d - bonus
            if best is None or sc < best[0]:
                best = (sc, x, y)
        if best is None:
            return None
        return (best[1], best[2])

    # ------------------------------------------------------------------ final
    def final_action(self, kv, st):
        rig = kv.rig
        prof = C.profile(kv.profile)
        tank_cap = prof.tier_value[0][rig.tiers[0]]
        hull_cap = prof.tier_value[1][rig.tiers[1]]
        if rig.y == 0 and 12 <= rig.x <= 19:
            if st["bits"]["active"] != "auger" and "auger" in st["bits"]["owned"]:
                return {"type": "switch_bit", "bit": "auger"}
        if rig.hull < 45 and rig.items[1] > 0:
            return {"type": "use", "item": "repair_kit"}
        cs = self.build_costs(kv, final=True)
        start = (rig.x, rig.y)
        dist, tk, fu, prev = self.dijkstra(kv, cs, start)
        # best depot tile
        dep = None
        for x in range(W):
            d = dist[H - 1][x]
            if dep is None or d < dep[0]:
                dep = (d, x)
        dep_f = fu[H - 1][dep[1]]
        dep_t = tk[H - 1][dep[1]]
        if rig.y > 0 and rig.fuel < dep_f + 15 and rig.items[0] > 0 and rig.fuel + 150 <= tank_cap + 40:
            return {"type": "use", "item": "fuel_cell"}
        slack_t = 3000 - kv.tick - dep_t * 1.25 - 40
        slack_c = kv.call_cap - kv.calls - 25
        slack_f = rig.fuel + 150 * rig.items[0] - dep_f * 1.05 - 10
        if slack_t > 30 and slack_c > 0 and rig.y >= 60:
            ore = cs["ore"]
            best = None
            ys, xs = np.nonzero(ore)
            for x, y in zip(xs.tolist(), ys.tolist()):
                if y < 60:
                    continue
                d = dist[y][x]
                if d == float("inf"):
                    continue
                oid = int(ore[y, x])
                if ORE_MASS[oid] > cs["free"]:
                    continue
                if self.fail_targets.get((x, y), 0) >= 3:
                    continue
                # extra cost to depot from there ~ (119-y)*per row; approx by fuel to tgt
                if tk[y][x] * 2.2 + (H - 1 - y) * 7 > 3000 - kv.tick - 60:
                    continue
                if fu[y][x] * 2.0 > slack_f:
                    continue
                v = self.ore_value(kv, oid, True)
                score = v - FW * (d - self._pen[y, x])
                if best is None or score > best[0]:
                    best = (score, x, y)
            if best is not None and best[0] > 0:
                seq = self.path_to(prev, start, (best[1], best[2]))
                if seq:
                    return {"type": "moves", "seq": self.chunk(kv, seq, 6, core_stop=True)}
            # explore the core for halvine veins
            if (best is None or best[0] <= 0) and cs["free"] >= 65 and rig.y >= 79 and FEXP:
                cand = None
                for (cx, cy) in ((5, 88), (26, 88), (16, 90), (5, 108), (26, 108), (16, 110)):
                    if cy < rig.y - 2:
                        continue
                    if any(max(abs(sx - cx), abs(sy - cy)) <= 5 for sx, sy in self.scans):
                        continue
                    d = dist[cy][cx]
                    if d == float("inf"):
                        continue
                    if tk[cy][cx] * 1.5 + (H - 1 - cy) * 8 > 3000 - kv.tick - 120:
                        continue
                    if fu[cy][cx] + (H - 1 - cy) * 7 * 1.2 > rig.fuel + 150 * rig.items[0] - 25:
                        continue
                    if cand is None or d < cand[0]:
                        cand = (d, cx, cy)
                if cand is not None:
                    if (rig.x, rig.y) != (cand[1], cand[2]):
                        if self.need_scan(kv):
                            return {"type": "scan"}
                        seq = self.path_to(prev, start, (cand[1], cand[2]))
                        if seq:
                            return {"type": "moves", "seq": self.chunk(kv, seq, 6, core_stop=True)}
            # scan in core to find halvine
            if rig.y >= 79 and self.need_scan(kv) and slack_t > 40 and slack_f > 15:
                return {"type": "scan"}
        if 30 <= rig.y < 70 and self.need_scan(kv) and slack_t > 60:
            return {"type": "scan"}
        if rig.y < 70 and rig.hull < 0.75 * hull_cap and kv.rig.credits >= 40 and slack_t > 400:
            self.phase = "mine"
            return self.mine_action(kv, st)
        seq = self.path_to(prev, start, (dep[1], H - 1))
        if seq:
            maxunk = 6 if rig.y >= 78 else 64
            if slack_t < 30 or slack_c < 5:
                maxunk = 64
            return {"type": "moves", "seq": self.chunk(kv, seq, maxunk, core_stop=(slack_t > 80 and slack_c > 20))}
        return {"type": "moves", "seq": "D"}


def make_policy():
    return Policy()
