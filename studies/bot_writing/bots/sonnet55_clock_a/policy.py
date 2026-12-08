import math
import numpy as np
from dh_api.obs import decode_obs
from dh_api import constants as C
from dh_api.local_preview import plan_path

W, H = 32, 120
BASE = (16, 0)
KEEL_ROWS = ((30, 31), (57,), (98, 99))
ORE_MASS = (0, 65, 20, 12, 25, 18, 40)
# shield tier 3 total price
SHIELD_PRICE = (0, 350, 700, 180, 220)
OREIDX = "hctaqn"


def ore_mid(kv, i):  # i = 1..6
    lo, hi = kv.know.price_lo[i - 1], kv.know.price_hi[i - 1]
    return (lo + hi) / 2.0


class Policy:
    def reset(self, info):
        self.info = info
        self.phase = "mine"
        self.scans = []          # (x,y) positions scanned
        self.scanset = set()
        self.sweep_n = {}
        self.badst = set()
        self.dtarget = None
        self.dcount = 0
        self.lowfuel = False
        self.idle = 0
        self.min_ratio = 0.9
        self.home_steps = 0
        self.sweep_t = None
        self.fail = {}
        self.last_pos = None
        self.stuck = 0
        self.target_shield = 3
        self.dive = False
        self.bought_auger = False
        self.noscan_until = 0
        self.ban = set()
        self.sold_any = False
        self.trips = 0
        self.last_action_sig = None
        self.same = 0

    # ---------------------------------------------------------------- helpers
    def nav(self, kv, target, maxn=6, avoid=True):
        est = plan_path(kv, target, "fuel", avoid)
        if est is None and avoid:
            est = plan_path(kv, target, "fuel", False)
        if est is None or not est["seq"]:
            return None, est
        seq = est["seq"]
        # chunking: stop after maxn tiles that are non-open
        t = kv.know.terrain_k
        tot = kv.know.hz_tot
        x, y = kv.rig.x, kv.rig.y
        n = 0
        digs = 0
        for ch in seq:
            dx, dy = C.DIRECTION_OFFSETS[ch]
            x += dx
            y += dy
            if t[y, x] not in (1, 10, 11):
                if y >= 4 and tot[y, x] == 0 and t[y, x] != 9 and not self.lowfuel:
                    if n == 0 and kv.rig.fuel > 30 and (kv.rig.x, kv.rig.y) not in self.scanset:
                        self.scanset.add((kv.rig.x, kv.rig.y))
                        self.scans.append((kv.rig.x, kv.rig.y))
                        return {"type": "scan"}, est
                    if n > 0:
                        break
                digs += 1
                if digs > maxn:
                    break
            n += 1
            if n >= 60:
                break
        if n == 0:
            n = 1
        return {"type": "moves", "seq": seq[:n]}, est

    def keel_state(self, kv, row):
        t = kv.know.terrain_k[row]
        return int((t != 0).sum()), bool(np.any((t != 0) & (t != 9)))

    def scanned_near(self, x, y, r=5):
        for sx, sy in self.scans:
            if abs(sx - x) <= r and abs(sy - y) <= r:
                return True
        return False

    def base_return_cost(self, kv):
        if kv.rig.y == 0:
            self.home_steps = 0
            return 0
        est = plan_path(kv, BASE, "fuel", False)
        if est is None:
            return 999
        f = est["est_fuel"]
        self.home_steps = est["steps"]
        return f["mid"] + 0.3 * (f["hi"] - f["mid"])

    # ---------------------------------------------------------------- ore choice
    def ore_candidates(self, kv, min_ratio, allow_h=True, maxeval=6, hmin=0, only_h=False):
        k = kv.know
        rig = kv.rig
        ys, xs = np.nonzero((k.ore_k > 0) & (k.terrain_k != 0))
        cap = C.profile(kv.profile).tier_value[2][rig.tiers[2]]
        mass = C.cargo_mass(rig.cargo)
        cands = []
        for x, y in zip(xs.tolist(), ys.tolist()):
            o = int(k.ore_k[y, x])
            if (x, y) in self.ban or (only_h and o != 1):
                continue
            if mass + ORE_MASS[o] > cap:
                continue
            if y < 3:
                continue
            # sealed ore in heat rows needs shield
            lvl = C.heat_level(y, C.profile(kv.profile))
            if lvl > 0 and rig.tiers[3] < lvl:
                continue
            val = ore_mid(kv, o) * 0.9
            if not only_h and val < 30:
                continue
            d = abs(x - rig.x) + abs(y - rig.y)
            cands.append((d / max(val, 1.0), x, y, o, val))
        cands.sort()
        best = None
        for _, x, y, o, val in cands[:maxeval]:
            est = plan_path(kv, (x, y), "fuel", True)
            if est is None:
                continue
            fz = est["est_fuel"]["mid"]
            cost = fz + 0.15 * est["est_ticks"]["hi"] + 6
            # return trip cost adds
            ratio = val / cost
            if ratio < min_ratio:
                continue
            if best is None or ratio > best[0]:
                best = (ratio, x, y, o, est)
        return best

    # ---------------------------------------------------------------- main
    def act(self, obs):
        try:
            return self._act_wrapped(obs)
        except Exception:
            return {"type": "moves", "seq": "D" if self.dive else "U"}

    def _act_wrapped(self, obs):
        kv = decode_obs(obs)
        a = self._act(kv)
        sig = (kv.rig.x, kv.rig.y, kv.tick, str(a))
        if sig == self.last_action_sig:
            self.same += 1
        else:
            self.same = 0
        self.last_action_sig = sig
        if self.same >= 2:
            # repeating a refused action; try a scan or something else
            self.same = 0
            return {"type": "moves", "seq": "D"}
        return a

    def _act(self, kv):
        rig = kv.rig
        prof = C.profile(kv.profile)
        x, y = rig.x, rig.y
        at_base = y == 0 and 12 <= x <= 19
        cap = prof.tier_value[2][rig.tiers[2]]
        fuel_cap = prof.tier_value[0][rig.tiers[0]]
        hull_cap = prof.tier_value[1][rig.tiers[1]]
        mass = C.cargo_mass(rig.cargo)
        shield = rig.tiers[3]

        # ban ores we've stood next to repeatedly? (handled by same-count)
        if self.last_pos == (x, y):
            self.stuck += 1
        else:
            self.stuck = 0
        self.last_pos = (x, y)

        if at_base:
            return self.at_base(kv, cap, fuel_cap, hull_cap)
        if y == 0 and not self.dive:
            return {"type": "moves", "seq": ("L" if x > 16 else "R") * min(abs(x - 16), 8)}

        if self.dive:
            return self.do_dive(kv, cap)

        return self.do_mine(kv, cap)

    # ---------------------------------------------------------------- base
    def at_base(self, kv, cap, fuel_cap, hull_cap):
        rig = kv.rig
        mass = C.cargo_mass(rig.cargo)
        credits = rig.credits
        # 1. sell
        if mass > 0 and not self.dive:
            return {"type": "sell"}
        # 2. auger
        if "auger" not in kv_bits(kv) and credits >= 210 and rig.tiers[3] < 3 and not self.bought_auger:
            self.bought_auger = True
            return {"type": "buy", "item": "auger"}
        if (rig.tiers[2] < 1 and not self.dive and kv.tick < 1300 and rig.tiers[3] == 0
                and credits >= 360 + 150 and mass == 0):
            return {"type": "buy", "item": "hold"}
        # shield
        need_shield = 0
        for t in range(rig.tiers[3] + 1, 4):
            need_shield += SHIELD_PRICE[t]
        goal = self.goal(kv)
        if rig.tiers[3] < 3 and (rig.tiers[3] > 0 or credits >= goal):
            return {"type": "buy", "item": "shield"}
        if rig.tiers[3] >= 3 or self.dive_ok_fallback(kv):
            self.dive = True
        # repair
        if rig.hull < hull_cap:
            return {"type": "buy", "item": "repair"}
        if rig.fuel < fuel_cap - 4:
            return {"type": "buy", "item": "refuel"}
        if self.dive:
            hold = rig.tiers[2]
            hp = (0, 360, 240)
            if hold < 2 and kv.tick < 1900 and kv.calls < 260 and rig.credits - hp[hold + 1] >= 330 + 60:
                return {"type": "buy", "item": "hold"}
            if hold < 1 and kv.tick < 2100 and rig.credits - 360 >= 220 + 60:
                return {"type": "buy", "item": "hold"}
            ncell = 3
            if rig.items[0] < ncell and rig.credits >= 110:
                return {"type": "buy", "item": "fuel_cell", "qty": min(ncell - rig.items[0], rig.credits // 110)}
            if rig.items[1] < 1 and rig.credits >= 160:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            if rig.items[1] < 2 and rig.credits >= 160 + 40:
                return {"type": "buy", "item": "repair_kit", "qty": 1}
            return self.do_dive(kv, cap)
        return self.do_mine(kv, cap)

    def goal(self, kv):
        # credits needed at base to buy shield 3 + dive supplies
        t = kv.tick
        rig = kv.rig
        shield_left = sum(SHIELD_PRICE[i] for i in range(rig.tiers[3] + 1, 4))
        g = shield_left + 330 + 60 + 30
        hold_left = (0, 600, 240, 0)[rig.tiers[2]] if rig.tiers[2] < 2 else 0
        if t < 1100:
            g += hold_left + 160
        elif t < 1500:
            g += hold_left + 160
        elif t < 1800:
            g += 100
        elif t < 2150:
            g -= 110
        elif t < 2300:
            g -= 220
        else:
            g -= 330
        return g

    def dive_ok_fallback(self, kv):
        rig = kv.rig
        late = kv.calls > 280 or kv.tick > 2100
        return late and rig.tiers[3] >= 2

    # ---------------------------------------------------------------- mining
    def do_mine(self, kv, cap):
        rig = kv.rig
        x, y = rig.x, rig.y
        mass = C.cargo_mass(rig.cargo)
        ret = self.base_return_cost(kv)
        late = kv.calls > 330 or kv.tick > 2500
        # value in hold
        value = sum(rig.cargo[i] * ore_mid(kv, i + 1) for i in range(6))
        hull_cap = C.profile(kv.profile).tier_value[1][rig.tiers[1]]
        need_total = 1230 - sum(0 for _ in range(1))
        have_total = rig.credits + value * 0.85
        goal = self.goal(kv)
        goal_met = have_total >= goal
        fuel_margin = ret * 1.25 + 25
        want_return = (rig.fuel < fuel_margin + 20 or mass >= cap - 10 or goal_met
                       or rig.hull < 55 or late)
        if y > 0 and want_return and (mass > 0 or rig.hull < 55 or rig.fuel < fuel_margin + 20 or goal_met):
            return self.go_home(kv)
        if y > 0 and late and mass == 0:
            return self.go_home(kv)

        # keel handling: above keel row
        a = self.keel_logic(kv, ret)
        if a:
            return a

        best = self.ore_candidates(kv, min_ratio=self.min_ratio)
        if best:
            ratio, ox, oy, o, est = best
            # fuel check: path + return from ore
            ret_after = (self.home_steps + 0.5 * est["steps"]) * (1 + est["mass_after"] // 80) + 8
            if rig.fuel - est["est_fuel"]["hi"] > max(ret_after, ret) + 20:
                act, _ = self.nav(kv, (ox, oy), maxn=5)
                if act:
                    return act
            else:
                self.ban.add((ox, oy))
        # explore
        if y > 0 and rig.fuel < ret * 1.3 + 70:
            return self.go_home(kv)
        return self.explore(kv, ret)

    def estimate_return_from(self, kv, y):
        # rough: tunnel mostly open => ~1.3 per row + extra
        return int(y * 1.4) + 10

    def go_home(self, kv):
        act, est = self.nav(kv, BASE, maxn=6)
        if act is None:
            return {"type": "end_run"} if False else {"type": "scan"}
        return act

    def keel_logic(self, kv, ret):
        rig = kv.rig
        x, y = rig.x, rig.y
        for band in KEEL_ROWS:
            k0 = band[0]
            if y < k0 and k0 - y <= 6 and self.deepest_wanted(kv) > k0:
                known, gap = self.keel_state(kv, k0)
                # does the gap exist within known tiles?
                if known >= 30:
                    return None
                if gap and self.gap_reachable(kv, k0):
                    return None
                # need scanning: go to x=5 or 26 at row k0-1 (or k0-2)
                ty = k0 - 1
                for tx in ((26, 5) if x >= 16 else (5, 26)):
                    if not self.scanned_near(tx, ty, 2):
                        if abs(x - tx) <= 1 and y >= ty - 1:
                            self.scans.append((x, y))
                            return {"type": "scan"}
                        act, est = self.nav(kv, (tx, ty), maxn=6)
                        if act:
                            return act
                return None
        return None

    def straight(self, kv, tx):
        """move horizontally toward column tx along current row, scanning before digging unseen tiles"""
        rig = kv.rig
        x, y = rig.x, rig.y
        step = 1 if tx > x else -1
        ch = "R" if step > 0 else "L"
        t = kv.know.terrain_k
        tot = kv.know.hz_tot
        n = 0
        digs = 0
        cx = x
        while cx != tx and n < 6:
            cx += step
            if t[y, cx] not in (1, 10, 11):
                if t[y, cx] == 9:
                    break
                if tot[y, cx] == 0:
                    if n == 0 and (x, y) not in self.scanset:
                        self.scanset.add((x, y))
                        self.scans.append((x, y))
                        return {"type": "scan"}
                    if n > 0:
                        break
                digs += 1
                if digs > 5:
                    break
            n += 1
        if n == 0:
            return None
        return {"type": "moves", "seq": ch * n}

    def sweep(self, kv, x, y, budget_ok):
        # moving toward a sweep target (persist regardless of band)
        if self.sweep_t is not None:
            tx, ty, bi = self.sweep_t
            if x == tx or not budget_ok or abs(y - ty) > 0:
                self.sweep_t = None
                if budget_ok and x == tx and not self.scanned_near(x, y, 3):
                    self.scans.append((x, y))
                    return {"type": "scan"}
                return None
            act = self.straight(kv, tx)
            if act:
                return act
            self.sweep_t = None
            return None
        bands = ((77, 81), (88, 95), (106, 113))
        for bi, (lo, hi) in enumerate(bands):
            if lo <= y <= hi:
                break
        else:
            return None
        if not budget_ok:
            return None
        n = self.sweep_n.get(bi, 0)
        # first scan at band entry
        if not self.scanned_near(x, y, 3) and not self.scanned_near(x, y - 3, 3):
            self.scans.append((x, y))
            return {"type": "scan"}
        maxn = 2
        if n < maxn:
            cols = [c for c in (6, 16, 26) if not self.scanned_near(c, y, 5)]
            if not cols:
                return None
            tx = min(cols, key=lambda c: abs(c - x))
            if abs(tx - x) < 5:
                return None
            self.sweep_n[bi] = n + 1
            self.sweep_t = (tx, y, bi)
            return self.straight(kv, tx)
        return None

    def gap_reachable(self, kv, k0):
        t = kv.know.terrain_k[k0]
        return bool(np.any((t != 0) & (t != 9)))

    def deepest_wanted(self, kv):
        return 119 if self.dive else 66

    def explore(self, kv, ret):
        rig = kv.rig
        x, y = rig.x, rig.y
        # scan if not scanned nearby, and below row 3
        if y >= 4 and not self.scanned_near(x, y, 5) and rig.fuel > ret + 40:
            self.scans.append((x, y))
            return {"type": "scan"}
        cands = []
        for sy in (49, 54, 61, 66, 36, 26, 14):
            for sx in (4, 10, 16, 22, 28):
                if self.scanned_near(sx, sy, 6) or (sx, sy) in self.badst:
                    continue
                pen = 0 if sy >= 46 else 40
                cands.append((abs(sx - x) + 1.2 * abs(sy - y) + pen, sx, sy))
        cands.sort()
        tried = 0
        for _, sx, sy in cands[:4]:
            act, est = self.nav(kv, (sx, sy), maxn=5)
            if act is None or est is None:
                self.badst.add((sx, sy))
                continue
            f = est["est_fuel"]
            ret_after = (self.home_steps + 0.5 * est["steps"]) * (1 + est["mass_after"] // 80) + 8
            if rig.fuel - f["mid"] * 1.2 > max(ret_after, ret) + 20:
                return act
            tried += 1
            if tried >= 2:
                break
        # nothing affordable: go home
        if y > 0:
            return self.go_home(kv)
        # at base with nothing to explore: reset memory and retry
        self.scans.append((16, 66))
        return {"type": "scan"}

    # ---------------------------------------------------------------- dive
    def do_dive(self, kv, cap):
        rig = kv.rig
        x, y = rig.x, rig.y
        # hull emergency
        if rig.hull <= 60 and rig.items[1] > 0 and y > 0 and rig.hull <= hull_cap_of(kv) - 30:
            return {"type": "use", "item": "repair_kit"}
        mass0 = C.cargo_mass(rig.cargo)
        if y >= 70 and mass0 + 65 > cap and any(rig.cargo[i] for i in range(1, 6)) and kv.tick < 2500:
            return {"type": "jettison", "items": {OREIDX[i]: rig.cargo[i] for i in range(1, 6) if rig.cargo[i]}}
        est = plan_path(kv, (16, 119), "fuel", False)
        need = est["est_fuel"]["hi"] if est else 400
        if rig.fuel <= 145 and rig.items[0] > 0:
            return {"type": "use", "item": "fuel_cell"}
        a = self.keel_logic(kv, 0)
        if a:
            return a
        # Halvine on the way
        mass = C.cargo_mass(rig.cargo)
        eff_fuel = rig.fuel + 150 * rig.items[0]
        rem0 = (est["est_fuel"]["mid"] + 0.5 * (est["est_fuel"]["hi"] - est["est_fuel"]["mid"])) if est else 300
        risky = rig.hull <= 55 and rig.items[1] == 0
        if y >= 60 and mass + 65 <= cap and kv.tick < 2500 and not risky:
            tgt = self.dtarget
            if tgt is not None:
                ox, oy = tgt
                still = kv.know.ore_k[oy, ox] == 1 and (ox, oy) not in self.ban
                self.dcount += 1
                if not still or self.dcount > 14:
                    if self.dcount > 14:
                        self.ban.add((ox, oy))
                    self.dtarget = None
                    tgt = None
                else:
                    e2 = plan_path(kv, (ox, oy), "fuel", True) or plan_path(kv, (ox, oy), "fuel", False)
                    if e2 is None or eff_fuel - e2["est_fuel"]["hi"] <= rem0 * 1.25 + 60:
                        self.ban.add((ox, oy))
                        self.dtarget = None
                        tgt = None
                    else:
                        act, _ = self.nav(kv, (ox, oy), maxn=5)
                        if act:
                            return act
                        self.dtarget = None
            if self.dtarget is None:
                best = self.ore_candidates(kv, min_ratio=3.0, maxeval=5, only_h=True)
                if best:
                    ratio, ox, oy, o, e2 = best
                    if eff_fuel - e2["est_fuel"]["hi"] > rem0 * 1.25 + 60 and abs(ox - x) + abs(oy - y) < 30:
                        act, _ = self.nav(kv, (ox, oy), maxn=5)
                        if act:
                            self.dtarget = (ox, oy)
                            self.dcount = 0
                            return act
                    else:
                        self.ban.add((ox, oy))
        rem = rem0
        budget_ok = (mass + 65 <= cap) and not risky and eff_fuel > rem * 1.2 + 110 and kv.tick < 2350
        a = self.sweep(kv, x, y, budget_ok)
        if a:
            return a
        if (y >= 70 and mass + 65 <= cap and not self.scanned_near(x, y, 5) and rig.fuel > 60 and y < 112
                and not self.lowfuel):
            self.scans.append((x, y))
            return {"type": "scan"}
        # extra scan in non-core isn't needed
        self.lowfuel = eff_fuel < rem0 * 1.3 + 40
        act, est = self.nav(kv, (16, 119), maxn=6, avoid=True)
        if act:
            return act
        act, est = self.nav(kv, (16, 119), maxn=6, avoid=False)
        if act:
            return act
        return {"type": "scan"}


def hull_cap_of(kv):
    return C.profile(kv.profile).tier_value[1][kv.rig.tiers[1]]


def kv_bits(kv):
    return [b for i, b in enumerate(C.BITS) if kv.rig.bits_owned & (1 << i)]


def make_policy():
    return Policy()
