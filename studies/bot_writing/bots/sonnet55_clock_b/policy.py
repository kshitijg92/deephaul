import dataclasses, os, sys
import numpy as np
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path
from dh_api import constants as C
from dh_api.types import Knowledge

KEELS = ((30, 31), (57, 57), (98, 99))
SCAN_ROW = {0: 28, 1: 55, 2: 96}   # row to scan from, per keel band
ORE_MASS = C.ORE_MASS
BASE = (16, 0)
CAP_HOLD = C.profile('default').tier_value[2]
CAP_TANK = C.profile('default').tier_value[0]
TIER_PRICE = C.profile('default').tier_price


def price_mid(kv, i):
    return (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2.0


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = 'shop'
        self.scanned = set()
        self.bad = {}
        self.wp_i = 0
        self.last_scan_y = -99
        self.cross_tries = {0: [], 1: [], 2: []}
        self.final = False
        self.lastact = None
        self.stuck = 0
        self.lastpos = None
        self.trips = 0
        self.commit = None
        self.navfail = 0
        self.exc = 0
        self.homing = False
        self.zone_done = set()
        self.nopath = 0
        self.force = False

    # ---------- helpers
    def patched(self, kv):
        t = np.array(kv.know.terrain_k)
        for a, b in KEELS:
            for y in range(a, b + 1):
                row = t[y]
                row[row == 0] = 9
        k = kv.know
        know = Knowledge(t, k.ore_k, k.hz_pos, k.hz_tot, k.price_lo, k.price_hi, k.burn_lo, k.burn_hi,
                         k.dmg_seen, k.heat_rate_seen)
        return dataclasses.replace(kv, know=know)

    def crossing_known(self, kv, band):
        a, b = KEELS[band]
        t = kv.know.terrain_k
        for x in range(kv.width):
            if all(t[y, x] not in (0, 9) for y in range(a, b + 1)):
                return True
        return False

    def block_hz(self, kv):
        k = kv.know
        pos, tot = k.hz_pos, k.hz_tot
        mask = (pos > 0) & (pos * 2 >= tot) & (k.terrain_k != 1) & (k.terrain_k != 10) & (k.terrain_k != 11) & (k.terrain_k != 0)
        if not mask.any():
            return None
        # do not block own tile
        mask[kv.rig.y, kv.rig.x] = False
        t = np.array(k.terrain_k)
        t[mask] = 9
        know = Knowledge(t, k.ore_k, k.hz_pos, k.hz_tot, k.price_lo, k.price_hi, k.burn_lo, k.burn_hi,
                         k.dmg_seen, k.heat_rate_seen)
        return dataclasses.replace(kv, know=know)

    def path(self, kv, target, objective="fuel"):
        try:
            kb = self.block_hz(kv)
            if kb is not None:
                e = plan_path(kb, target, objective=objective, avoid_flagged=True)
                if e is not None:
                    return e
            return plan_path(kv, target, objective=objective, avoid_flagged=True)
        except Exception:
            return None

    def moves_act(self, seq, maxn=64):
        return {"type": "moves", "seq": seq[:maxn]}


    def safe_moves(self, kv, est, maxn=64):
        r = kv.rig
        seq = est['seq']
        x, y = r.x, r.y
        hz = kv.know.hz_tot
        t = kv.know.terrain_k
        n = 0
        for i, d in enumerate(seq[:maxn]):
            dx, dy = C.DIRECTION_OFFSETS[d]
            x, y = x + dx, y + dy
            if y >= 4 and hz[y, x] == 0 and t[y, x] not in (1, 10, 11):
                if i == 0:
                    if self.last_scan_pos == (r.x, r.y):
                        return self.moves_act(seq[:1])
                    self.last_scan_pos = (r.x, r.y)
                    return {"type": "scan"}
                return self.moves_act(seq[:i])
            n = i + 1
        return self.moves_act(seq[:n])

    last_scan_pos = None

    def cut_seq(self, seq, y0, stop_y):
        # cut when y reaches stop_y going down
        y = y0
        for i, d in enumerate(seq):
            y += (d == 'D') - (d == 'U')
            if y >= stop_y and d == 'D':
                return seq[:i + 1]
        return seq

    def band_below(self, y):
        """index of first keel band whose top is below-or-at y+? (not crossed)"""
        for i, (a, b) in enumerate(KEELS):
            if y < a:
                return i
        return None

    # ---------- main
    def act(self, obs):
        kv = decode_obs(obs)
        r = kv.rig
        st = obs['status']
        rec = obs.get('last_receipt')
        if rec and rec.get('error') and self.lastact is not None:
            key = self.lastkey
            if key is not None:
                self.bad[key] = self.bad.get(key, 0) + 1
        try:
            a = self._act(kv, obs)
        except Exception:
            a = {"type": "scan"} if (self.exc % 2 == 0) else self.moves_act('U' if kv.rig.y > 0 else 'D')
            self.exc += 1
        if os.environ.get('DHDBG'):
            print('   DBG', self.phase, 'commit', self.commit, 'wp', self.wp_i, 'tries', self.cross_tries, flush=True)
        self.lastact = a
        return a

    lastkey = None

    def _act(self, kv, obs):
        r = kv.rig
        self.lastkey = None
        at_base = r.y == 0 and 12 <= r.x <= 19
        if r.y == 0 and not at_base:
            if r.x > 19:
                return self.moves_act('L' * (r.x - 19))
            return self.moves_act('R' * (12 - r.x))
        if at_base:
            self.homing = False
            a = self.shop(kv)
            if a:
                return a
            self.phase = 'final' if self.final else 'mine'
            self.commit = None
        if self.homing and r.y > 0:
            return self.go_home(self.patched(kv))
        if self.phase == 'final':
            return self.do_final(kv)
        return self.do_mine(kv)

    # ---------- shopping
    def shop(self, kv):
        r = kv.rig
        tiers = r.tiers
        hold_cap = CAP_HOLD[tiers[2]]
        tank_cap = CAP_TANK[tiers[0]]
        credits = r.credits
        if sum(r.cargo) > 0:
            return {"type": "sell"}
        hull_cap = C.profile('default').tier_value[1][tiers[1]]
        if r.hull < hull_cap - 2:
            miss = hull_cap - r.hull
            fuel_res = (tank_cap - r.fuel) // 5 + 12
            can = min(miss, max(0, (credits - fuel_res) // 2))
            if can >= 1 and (can >= miss or can >= 10):
                if can >= miss:
                    return {"type": "buy", "item": "repair"}
                return {"type": "buy", "item": "repair", "qty": can}
        # upgrades
        order = [('tank', 1), ('hold', 1), ('hull', 1), ('shield', 1), ('shield', 2), ('shield', 3), ('hold', 2)]
        li = {'tank': 0, 'hull': 1, 'hold': 2, 'shield': 3, 'scanner': 4}
        reserve = (tank_cap - r.fuel) // 5 + 15
        if not (r.bits_owned & 8):
            if credits - reserve >= 210:
                return {"type": "buy", "item": "auger"}
        for line, tgt in order:
            if tiers[li[line]] < tgt:
                price = TIER_PRICE[li[line]][tiers[li[line]] + 1]
                if line == 'hold' and tgt == 2 and tiers[3] < 3:
                    continue
                extra = 0
                if line == 'hull':
                    vals = C.profile('default').tier_value[1]
                    extra = 2 * (vals[tiers[1] + 1] - vals[tiers[1]])
                if credits - reserve - extra >= price:
                    return {"type": "buy", "item": line}
                break
        if kv.tick > 2200 or kv.calls > 300:
            self.force = True
        if tiers[3] >= 3 and not self.final:
            have = r.items[0]
            supply = tank_cap + 150 * have
            if supply < 550:
                n = -(-(550 - supply) // 150)
                n = min(n, 3 - have)
                if credits - reserve >= 110 * n:
                    return {"type": "buy", "item": "fuel_cell", "qty": n}
            else:
                self.final = True
            if self.force:
                self.final = True
        if self.final:
            if tiers[2] < 3 and credits - reserve - 100 >= TIER_PRICE[2][tiers[2] + 1]:
                return {"type": "buy", "item": "hold"}
        if r.fuel < tank_cap - 5 and credits >= 1:
            miss = tank_cap - r.fuel
            if credits >= miss // 5 + 1:
                return {"type": "buy", "item": "refuel"}
            return {"type": "buy", "item": "refuel", "qty": max(1, credits * 5 - 4)}
        return None

    # ---------- mining
    def ore_candidates(self, kv, ymax, minprice):
        t = kv.know.terrain_k
        o = kv.know.ore_k
        ys, xs = np.nonzero((o > 0) & (t != 0))
        out = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            if y > ymax or y < 1:
                continue
            i = int(o[y, x]) - 1
            if price_mid(kv, i) < minprice or price_mid(kv, i) / ORE_MASS[i] < 2.5:
                continue
            if self.bad.get((x, y), 0) >= 2:
                continue
            out.append((x, y, i))
        return out

    def hypothetical(self, kv, ore_i):
        r = kv.rig
        cargo = list(r.cargo)
        cargo[ore_i] += 1
        return dataclasses.replace(kv, rig=dataclasses.replace(r, cargo=tuple(cargo)))

    def go_home(self, kv):
        r = kv.rig
        if r.y == 0 and 12 <= r.x <= 19:
            return {"type": "scan"}
        self.homing = True
        est = self.path(kv, BASE)
        if est and est['seq']:
            return self.moves_act(est['seq'])
        # fallback up
        return self.moves_act("U")

    def do_mine(self, kv):
        r = kv.rig
        pk = self.patched(kv)
        hold_cap = CAP_HOLD[r.tiers[2]]
        mass = C.cargo_mass(r.cargo)
        hull_cap = C.profile('default').tier_value[1][r.tiers[1]]
        home = self.path(pk, BASE)
        R = home['est_fuel']['hi'] if home else 999
        # go home conditions
        if r.hull < min(0.6 * hull_cap, 50) and r.y > 0 and r.credits >= 30:
            return self.go_home(pk)
        if kv.tick > 2300 and r.y > 0 and not self.final:
            pass
        # fuel safety
        if r.y > 0 and r.fuel < 1.15 * R + 45:
            return self.go_home(pk)
        best = None
        cands = self.ore_candidates(kv, 68, 30)
        if self.commit is not None:
            cx, cy, ci = self.commit
            if kv.know.ore_k[cy, cx] == 0 or (r.x, r.y) == (cx, cy) or self.bad.get((cx, cy), 0) >= 2:
                self.commit = None
            else:
                cands = [(cx, cy, ci)]
        dbg = os.environ.get('DHDBG')
        why = {}
        for (x, y, i) in cands:
            if mass + ORE_MASS[i] > hold_cap:
                why['full'] = why.get('full', 0) + 1
                continue
            est = self.path(pk, (x, y))
            if est is None:
                why['nopath'] = why.get('nopath', 0) + 1
                continue
            if est['mass_after'] > hold_cap:
                why['massafter'] = why.get('massafter', 0) + 1
                continue
            fA = est['est_fuel']['hi']
            extra = est['mass_after'] - mass
            cargo = list(r.cargo)
            cargo[1] += -(-extra // 20)
            kh = dataclasses.replace(pk, rig=dataclasses.replace(r, cargo=tuple(cargo)))
            h2 = self.path(kh, BASE)
            R2 = h2['est_fuel']['hi'] if h2 else R
            if r.fuel < fA + 1.15 * (R2 + len(est['seq']) * (1 + est['mass_after'] // 80)) + 40:
                why['fuel'] = why.get('fuel', 0) + 1
                continue
            ticks = est['est_ticks']['hi']
            penalty = 3 * est['flagged_tiles']
            score = price_mid(kv, i) / (fA + ticks / 2.0 + 10 + penalty * 10)
            if best is None or score > best[0]:
                best = (score, x, y, est, i)
        if dbg:
            print('   MINE', len(cands), why, 'best', best and best[1:3], 'fuel', r.fuel, 'R', R, flush=True)
        if best is not None:
            _, x, y, est, i = best
            self.commit = (x, y, i)
            self.lastkey = (x, y)
            if est['seq']:
                return self.safe_moves(kv, est)
        # nothing to mine: if cargo valuable enough or exploration exhausted -> go home
        if mass >= 0.7 * hold_cap or (mass > 0 and self.wp_i >= len(self.waypoints())):
            return self.go_home(pk)
        if r.y > 0 and r.fuel < 1.15 * R + 70:
            return self.go_home(pk)
        # explore: next waypoint
        wps = self.waypoints()
        while self.wp_i < len(wps):
            wx, wy = wps[self.wp_i]
            a = self.nav_to(kv, pk, wx, wy)
            if a == 'arrived':
                self.wp_i += 1
                self.scanned.add((wx, wy))
                return {"type": "scan"}
            if a is None:
                self.wp_i += 1
                continue
            return a
        if r.y > 0:
            return self.go_home(pk)
        self.final = True
        self.force = True
        self.phase = 'final'
        return self.do_final(kv)

    def waypoints(self):
        return [(16, 50), (8, 50), (25, 50), (16, 62), (8, 62), (24, 62), (4, 48), (28, 48), (4, 61), (28, 61), (12, 53), (21, 53), (6, 54), (27, 54), (16, 40), (10, 38), (23, 38), (3, 40), (29, 40)]

    def nav_to(self, kv, pk, tx, ty, chunk_scan=True):
        """move toward (tx,ty), handling keel crossing scans. returns action or 'arrived'."""
        r = kv.rig
        if (r.x, r.y) == (tx, ty):
            return 'arrived'
        # crossing handling
        for band in range(3):
            a, b = KEELS[band]
            if r.y < a and ty > b:
                if not self.crossing_known(kv, band):
                    return self.explore_crossing(kv, pk, band)
        est = self.path(pk, (tx, ty))
        if est is None or not est['seq']:
            return None
        home = self.path(pk, BASE)
        R = home['est_fuel']['hi'] if home else 999
        mass = C.cargo_mass(r.cargo)
        need = est['est_fuel']['mid'] * 1.25 + R + len(est['seq']) * (1 + mass // 80) + 20
        if r.y > 0 and r.fuel < need:
            self.navfail += 1
            if self.navfail >= 3:
                self.navfail = 0
                self.wp_i += 1
            return self.go_home(pk)
        return self.safe_moves(kv, est)

    def explore_crossing(self, kv, pk, band):
        r = kv.rig
        sy = SCAN_ROW[band]
        tried = self.cross_tries[band]
        cand = [25, 5, 28, 3]
        for cx in cand:
            if cx not in tried:
                break
        else:
            cx = 16
        if r.y >= sy - 1 and abs(r.x - cx) <= 1 or (r.y, r.x) in tried:
            pass
        if (r.x, r.y) == (cx, sy) or (abs(r.x - cx) <= 1 and r.y == sy):
            tried.append(cx)
            return {"type": "scan"}
        est = self.path(pk, (cx, sy))
        if est is None or not est['seq']:
            if C.cargo_mass(r.cargo) > 0 and self.final:
                return self.jet(kv)
            tried.append(cx)
            return {"type": "scan"}
        return self.safe_moves(kv, est)

    # ---------- final
    def do_final(self, kv):
        r = kv.rig
        pk = self.patched(kv)
        hold_cap = CAP_HOLD[r.tiers[2]]
        mass = C.cargo_mass(r.cargo)
        cap = CAP_TANK[r.tiers[0]]
        if r.items[0] > 0 and r.fuel < 130 and cap - r.fuel >= 150 and r.y > 0:
            return {"type": "use", "item": "fuel_cell"}
        hull_cap = C.profile('default').tier_value[1][r.tiers[1]]
        if r.items[1] > 0 and r.hull < 0.45 * hull_cap and r.y > 0 and hull_cap - r.hull >= 40:
            return {"type": "use", "item": "repair_kit"}
        if r.hull < 0.55 * hull_cap and 0 < r.y < 66 and r.credits >= 40 and r.items[1] == 0:
            return self.go_home(pk)
        # crossing check
        for band in range(3):
            a, b = KEELS[band]
            if r.y < a:
                if not self.crossing_known(kv, band):
                    return self.explore_crossing(kv, pk, band)
        # scan periodically
        # core Halvine search: scan the far side once per zone
        a = self.core_search(kv, pk)
        if a is not None:
            return a
        # opportunistic ore
        best = None
        for (x, y, i) in self.ore_candidates(kv, 117, 150):
            if y < r.y - 1:
                continue
            if mass + ORE_MASS[i] > hold_cap:
                continue
            est = self.path(pk, (x, y))
            if est is None or est['mass_after'] > hold_cap:
                continue
            fA = est['est_fuel']['hi']
            if fA > 130 or fA > r.fuel - 60:
                continue
            tgt = self.path(pk, (x, 119))
            score = price_mid(kv, i) / (fA + 10)
            if best is None or score > best[0]:
                best = (score, x, y, est)
        if best is not None:
            _, x, y, est = best
            self.lastkey = (x, y)
            if est['seq']:
                return self.final_move(kv, est)
        target = (r.x, 119)
        est = self.path(pk, target)
        if est is None or not est['seq']:
            if mass > 0:
                return self.jet(kv)
            self.nopath += 1
            if self.nopath % 3 == 1:
                return {"type": "scan"}
            seq = 'D' if self.nopath % 3 == 2 else ('L' if (self.nopath // 3) % 2 else 'R')
            return self.moves_act(seq)
        self.nopath = 0
        return self.final_move(kv, est)

    def core_search(self, kv, pk):
        r = kv.rig
        zones = [(82, 94, 89, 'U'), (101, 112, 108, 'L')]
        for lo, hi, sy, name in zones:
            if name in self.zone_done or not (lo <= r.y <= hi):
                continue
            hs = [c for c in self.ore_candidates(kv, 117, 150) if c[2] == 0 and c[1] >= r.y - 2]
            if hs:
                self.zone_done.add(name)
                return None
            if r.fuel + 150 * r.items[0] < 220 or kv.tick > 2750:
                self.zone_done.add(name)
                return None
            col = 7 if r.x >= 16 else 24
            ty = max(r.y, sy)
            if abs(r.x - col) <= 2:
                self.zone_done.add(name)
                self.last_scan_pos = (r.x, r.y)
                return {"type": "scan"}
            est = self.path(pk, (col, ty))
            if est is None or not est['seq'] or est['est_fuel']['mid'] > r.fuel + 150 * r.items[0] - 150:
                self.zone_done.add(name)
                return None
            return self.safe_moves(kv, est)
        return None

    def jet(self, kv):
        r = kv.rig
        best = None
        for i in range(6):
            if r.cargo[i] > 0:
                d = price_mid(kv, i) / ORE_MASS[i]
                if best is None or d < best[0]:
                    best = (d, i)
        return {"type": "jettison", "items": {C.ORE_GLYPHS[best[1]]: r.cargo[best[1]]}}

    def final_move(self, kv, est):
        r = kv.rig
        seq = est['seq']
        # fuel check
        hi = est['est_fuel']['hi']
        cap = CAP_TANK[r.tiers[0]]
        if r.items[0] > 0 and r.fuel < 100 and cap - r.fuel >= 100:
            return {"type": "use", "item": "fuel_cell"}
        if hi > r.fuel - 10 and len(seq) > 1:
            L = max(1, int(len(seq) * max(0, r.fuel - 15) / max(1, hi)))
            est = dict(est)
            est['seq'] = seq[:L]
        return self.safe_moves(kv, est)


def make_policy():
    return Policy()
