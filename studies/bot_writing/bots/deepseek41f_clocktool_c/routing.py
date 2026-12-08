"""Grid routing / world model helpers for DeepHaul (public knowledge only)."""
import heapq

import numpy as np

from dh_api import constants as C
from dh_api.types import KnowledgeView

LINES = C.LINES
ORE_MASS = list(C.ORE_MASS)
INF = 1e18
OFF = {d: (dx, dy) for d, (dx, dy) in C.DIRECTION_OFFSETS.items()}
SLOT = {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 0}
LIFT_F = C.UP_FUEL_KG
LIFT_T = C.UP_TICKS_KG

# default hazard prior for solid tiles with no reading
P_BASE = 1.0 / 90.0
P_RING = 0.55
P_CLEAN = 0.05
P_DIRTY = 0.95


class World:
    """Snapshot of the rig's knowledge with a digging cost model."""

    def __init__(self, kv: KnowledgeView, burns=None, bit=None):
        prof = C.profile(kv.profile)
        self.prof = prof
        self.kv = kv
        self.w = kv.width
        self.h = kv.height
        know = kv.know
        self.terrain = know.terrain_k
        self.ore = know.ore_k
        self.rig = kv.rig
        self.bit = (kv.rig.bit_active if bit is None else bit) & 3
        self.tiers = kv.rig.tiers
        self.mass = C.cargo_mass(kv.rig.cargo)
        self.hold = prof.tier_value[2][self.tiers[2]]
        self.tank_cap = prof.tier_value[0][self.tiers[0]]
        self.hull_cap = prof.tier_value[1][self.tiers[1]]
        self.burn_lo = list(know.burn_lo)
        self.burn_hi = list(know.burn_hi)
        if burns:
            for slot, val in burns.items():
                if 0 <= slot < 6 and self.burn_lo[slot] <= val <= self.burn_hi[slot]:
                    self.burn_lo[slot] = self.burn_hi[slot] = val
        self.shield = self.tiers[3]
        self.keel_set = set()
        self.keel_rows = []
        for band in prof.keel_rows:
            b = tuple(y for y in band if 0 <= y < self.h)
            self.keel_rows.append(b)
            self.keel_set.update(b)
        self.locked = np.zeros(self.h, dtype=bool)
        self.heat = np.zeros(self.h, dtype=int)
        for y in range(self.h):
            lvl = C.heat_level(y, prof)
            self.heat[y] = lvl
            if y and lvl - self.shield >= 2:
                self.locked[y] = True
        self.build(bit=self.bit)

    # ------------------------------------------------------------------
    def build(self, bit):
        self.bit = bit
        prof = self.prof
        h, w = self.h, self.w
        pct = C.BIT_FUEL_PCT[bit]
        # band row ranges
        band_of = np.full(h, 2, dtype=int)   # default shelf-ish
        for (_, first, last), terrains in zip(prof.bands, prof.band_terrains):
            band_of[first:min(last + 1, h)] = terrains[0]
        ticks = np.ones((h, w), dtype=np.float32)
        flo = np.ones((h, w), dtype=np.float32)
        fhi = np.ones((h, w), dtype=np.float32)
        terr = self.terrain
        # per terrain code
        band_ticks = {}
        band_lo = {}
        band_hi = {}
        for (_, first, last), terrains in zip(prof.bands, prof.band_terrains):
            band_ticks[terrains[0]] = max(C.BIT_TICKS[bit][SLOT[t]] for t in terrains)
            band_lo[terrains[0]] = min((self.burn_lo[SLOT[t]] * pct[SLOT[t]] + 99) // 100
                                       for t in terrains)
            band_hi[terrains[0]] = max((self.burn_hi[SLOT[t]] * pct[SLOT[t]] + 99) // 100
                                       for t in terrains)
        u_ticks = np.zeros(h, dtype=np.float32)
        u_lo = np.zeros(h, dtype=np.float32)
        u_hi = np.zeros(h, dtype=np.float32)
        for key in band_ticks:
            mask = band_of == key
            u_ticks[mask] = band_ticks[key]
            u_lo[mask] = band_lo[key]
            u_hi[mask] = band_hi[key]
        ticks[:, :] = u_ticks[:, None]
        flo[:, :] = u_lo[:, None]
        fhi[:, :] = u_hi[:, None]
        for y in (0, self.h - 2, self.h - 1):
            ticks[y, :] = 1
            flo[y, :] = 1
            fhi[y, :] = 1
        # known terrain overrides
        block = np.zeros((h, w), dtype=bool)
        for code in range(2, 12):
            m = terr == code
            if not m.any():
                continue
            if code in SLOT:
                s = SLOT[code]
                tt = C.BIT_TICKS[bit][s]
                lo = (self.burn_lo[s] * pct[s] + 99) // 100
                hi = (self.burn_hi[s] * pct[s] + 99) // 100
                ticks[m] = tt
                flo[m] = lo
                fhi[m] = hi
            elif code == 1 or code >= 10:
                ticks[m] = 1
                flo[m] = 1
                fhi[m] = 1
            elif code == 9:
                block[m] = True
        # unknown inside keel rows: presumed keel
        for y in self.keel_set:
            m = terr[y] == 0
            block[y, m] = True
        self.tick_g = ticks
        self.flo_g = flo
        self.fhi_g = fhi
        self.block = block
        self.ore_g = np.where(block, 0, self.ore).astype(np.int16)
        # hazard belief
        self.bel = self._belief(block)
        # keel gaps known
        self.gaps = []
        for band in prof.keel_rows:
            cols = []
            ok_all = True
            for x in range(w):
                good = True
                for y in band:
                    if y >= h:
                        continue
                    t = int(terr[y, x])
                    if t == 0 or t == 9:
                        good = False
                        break
                if good:
                    cols.append(x)
            self.gaps.append(cols)

    def _belief(self, block):
        h, w = self.h, self.w
        know = self.kv.know
        pos = know.hz_pos
        tot = know.hz_tot
        sc = min(int(self.tiers[4]), 4)
        fn = C.FN_PERMILLE[sc] / 1000.0
        fp = C.FP_PERMILLE[sc] / 1000.0
        # prior grid
        prior = np.full((h, w), P_BASE, dtype=np.float32)
        # ring halo around known ore
        halo = np.zeros((h, w), dtype=bool)
        ore = self.ore
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dy == 0 and dx == 0:
                    continue
                ys0 = slice(max(0, dy), h + min(0, dy))
                xs0 = slice(max(0, dx), w + min(0, dx))
                ys1 = slice(max(0, -dy), h + min(0, -dy))
                xs1 = slice(max(0, -dx), w + min(0, -dx))
                halo[ys0, xs0] |= ore[ys1, xs1] > 0
        halo &= ore == 0
        prior[halo] = P_RING
        prior[:C.HAZARD_MIN_ROW, :] = 0.0
        prior[self.h - 1, :] = 0.0
        for y in (70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81):
            if y < h:
                prior[y, :] = 0.0
        # posterior with readings
        bel = prior.copy()
        ys, xs = (pos > 0).nonzero()
        for y, x in zip(ys.tolist(), xs.tolist()):
            p, n = int(pos[y, x]), int(tot[y, x])
            if n <= 0:
                continue
            q = float(prior[y, x])
            if q <= 0.0:
                continue
            q = min(max(q, 1e-4), 1 - 1e-4)
            for _ in range(p):
                q = q * (1 - fn) / (q * (1 - fn) + (1 - q) * fp)
            for _ in range(n - p):
                q = q * fn / (q * fn + (1 - q) * (1 - fp))
            bel[y, x] = q
        bel[block] = 0.0
        return bel


def route(world, goal, mass=None, tick_w=4.0, fuel_w=1.3, hz_cost=300.0,
          hz_block=0.45, bonus=None, use_block=None, max_nodes=30000,
          allow_unknown=True):
    """A* to a goal; returns a direction string or None.

    goal: ('cell', x, y) or ('row', y, xlo, xhi)
    """
    w = world
    sx, sy = w.rig.x, w.rig.y
    if mass is None:
        mass = w.mass
    lift_f = mass // LIFT_F
    lift_t = mass // LIFT_T
    tick_g, flo_g, fhi_g = w.tick_g, w.flo_g, w.fhi_g
    block = w.block if use_block is None else (w.block | use_block)
    bel = w.bel
    W, H = w.w, w.h
    kind = goal[0]
    if kind == "cell":
        gx, gy = goal[1], goal[2]
        xlo = xhi = gx
        def done(x, y):
            return x == gx and y == gy
        def heur(x, y):
            return float(abs(x - gx) + abs(y - gy))
    else:
        gy = goal[1]
        xlo, xhi = goal[2], goal[3]
        def done(x, y):
            return y == gy and xlo <= x <= xhi
        def heur(x, y):
            return float(abs(y - gy) + max(0, xlo - x, x - xhi))
    scale = max(0.5, tick_w * 0.8 + fuel_w)
    start = (sx, sy)
    best = {start: 0.0}
    parent = {}
    pq = [(heur(sx, sy) * scale, 0.0, sx, sy)]
    expanded = 0
    while pq:
        f, g, x, y = heapq.heappop(pq)
        if best.get((x, y), INF) < g - 1e-9:
            continue
        if done(x, y):
            seq = []
            cur = (x, y)
            while cur != start:
                prev, d = parent[cur]
                seq.append(d)
                cur = prev
            seq.reverse()
            return "".join(seq)
        expanded += 1
        if expanded > max_nodes:
            break
        for d, (dx, dy) in OFF.items():
            nx, ny = x + dx, y + dy
            if nx < 0 or nx >= W or ny < 0 or ny >= H:
                continue
            if block[ny, nx]:
                continue
            q = float(bel[ny, nx])
            if q > hz_block:
                continue
            cost = float(fhi_g[ny, nx]) * fuel_w + float(tick_g[ny, nx]) * tick_w
            if d == "U":
                cost += lift_f * fuel_w + lift_t * tick_w
            cost += q * hz_cost
            if bonus is not None:
                b = bonus.get((nx, ny))
                if b:
                    cost -= b
            if cost < 0.4:
                cost = 0.4
            ng = g + cost
            if ng < best.get((nx, ny), INF) - 1e-9:
                best[(nx, ny)] = ng
                parent[(nx, ny)] = ((x, y), d)
                heapq.heappush(pq, (ng + heur(nx, ny) * scale, ng, nx, ny))
    return None


def walk(world, seq, mass=None, hz_block=0.45, use_block=None):
    """Simulate seq; returns (endx, endy, ticks, fuel, mass, ore_gain) or None."""
    w = world
    x, y = w.rig.x, w.rig.y
    if mass is None:
        mass = w.mass
    lift_f = mass // LIFT_F
    lift_t = mass // LIFT_T
    hold = w.hold
    ticks = fuel = 0
    gain = 0
    block = w.block if use_block is None else (w.block | use_block)
    for d in seq:
        dx, dy = OFF[d]
        nx, ny = x + dx, y + dy
        if nx < 0 or nx >= w.w or ny < 0 or ny >= w.h or block[ny, nx]:
            return None
        t = float(w.tick_g[ny, nx])
        f = float(w.fhi_g[ny, nx])
        if d == "U":
            t += lift_t
            f += lift_f
        ticks += t
        fuel += f
        x, y = nx, ny
        o = int(w.ore_g[y, x])
        if o:
            m = ORE_MASS[o - 1]
            if mass + m <= hold:
                mass += m
                gain += 1
    return x, y, ticks, fuel, mass, gain


def cost_to(world, goal, mass=None, **kw):
    seq = route(world, goal, mass=mass, **kw)
    if seq is None:
        return None
    r = walk(world, seq, mass=mass)
    if r is None:
        return None
    return seq, r
