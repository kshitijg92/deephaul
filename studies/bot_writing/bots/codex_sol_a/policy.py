"""DeepHaul Haul controller.

Planning uses public fog memory and weighted routes. Separate funding,
deep-mining, and one-way descent phases price the cost of getting home,
and leave valuable late cargo for the depot's fresh market.
"""
from heapq import heappop, heappush
from math import sqrt

import numpy as np
from dh_api import constants as C

W, H = 32, 120
N = W * H
BASE = tuple(range(12,20))
DEPOT = tuple(range((H-1)*W,N))
MASS = np.array((0, *C.ORE_MASS))
BYTE = np.zeros(256, np.uint8)
for _i, _c in enumerate(C.TERRAIN_GLYPHS.encode()):
    BYTE[_c] = _i
YY, XX = np.indices((H, W))
Y = YY.ravel()
X = XX.ravel()
NEIGH = tuple(tuple((j,d) for j,d,ok in (
    (i+W,'D',i+W<N),(i-1,'L',i%W>0),(i+1,'R',i%W<W-1),(i-W,'U',i>=W)) if ok) for i in range(N))
REVERSE = {'U':'D','D':'U','L':'R','R':'L'}
HEAT = np.array([C.heat_level(y,C.profile('default')) for y in Y])
BANDS = ((1,17),(18,45),(46,69),(70,81),(82,118))
KEELS = C.profile('default').keel_rows
GAP_PAIRS = tuple((a,b,(3<<a)|(3<<b),1/sum(abs(a-z)>=8 for z in C.KEEL_GAP_LEFT))
                  for a in C.KEEL_GAP_LEFT for b in C.KEEL_GAP_LEFT if abs(a-b)>=8)
PROF = C.profile('default')
MAX = 1e9


def disk(a, radius):
    """Circular sum over a public grid, using batched row prefix sums."""
    prefix = np.pad(a, ((0,0),(1,0))).cumsum(axis=1)
    result = np.zeros_like(a, dtype=float)
    xs = np.arange(W)
    for dy in range(-radius,radius+1):
        width = int(sqrt(radius*radius-dy*dy))
        vals = prefix[:,np.minimum(W,xs+width+1)] - prefix[:,np.maximum(0,xs-width)]
        if dy < 0:
            result[-dy:] += vals[:dy]
        elif dy > 0:
            result[:-dy] += vals[dy:]
        else:
            result += vals
    return result.ravel()


BOX = {r: (
    np.maximum(0,np.arange(H)-r),np.minimum(H,np.arange(H)+r+1),
    np.maximum(0,np.arange(W)-r),np.minimum(W,np.arange(W)+r+1)
) for r in (1,2,3,4,5)}


def disk_small(a, radius):
    yl,yh,xl,xh = BOX[radius]
    p = np.pad(a.reshape(H,W),((1,0),(1,0))).cumsum(0).cumsum(1)
    return (p[yh[:,None],xh]-p[yl[:,None],xh]-p[yh[:,None],xl]+p[yl[:,None],xl]).ravel()


def field(cost, sources, up=0., reverse=False, cap=MAX):
    """Shortest distances, with an extra cost for lifting cargo."""
    dist = [MAX]*N
    prev = [-1]*N
    dirs = ['']*N
    queue = []
    for i in sources:
        dist[i] = 0.
        heappush(queue,(0., i))
    cost = cost.tolist() if isinstance(cost,np.ndarray) else cost
    push, pop = heappush, heappop
    while queue:
        z,i = pop(queue)
        if z != dist[i]:
            continue
        if z > cap:
            break
        base = z + cost[i] if reverse else z
        # Reverse paths may end on a blocked starting tile, but not go through it.
        if base >= MAX:
            continue
        for j,d in NEIGH[i]:
            step = REVERSE[d] if reverse else d
            nz = base + (0. if reverse else cost[j]) + (up if step=='U' else 0.)
            if nz < dist[j] and cost[j] < MAX:
                prev[j], dirs[j], dist[j] = i, step, nz
                push(queue,(nz,j))
    return dist, prev, dirs


def route(f, start, end=None):
    dist, prev, dirs = f
    if end is not None:
        if start == end:
            return []
        if dist[end] >= MAX:
            return None
        path = []
        for _ in range(N):
            old = prev[end]
            if old < 0:
                return None
            path.append((dirs[end],end))
            end = old
            if end == start:
                return path[::-1]
        return None
    if dist[start] >= MAX:
        return None
    path = []
    for _ in range(N):
        j = prev[start]
        if j < 0:
            return path
        path.append((dirs[start],j))
        start = j
    return None


class Policy:
    CAPITAL = True
    ECON = True
    CORE_RISK = True
    UNIFIED_FUND = True
    PROFIT_ROUNDS = True
    OPTIONAL_PROBE = True
    SORT_LOADS = True
    def reset(self, info):
        self.primitive = info.get('action_set') == 'primitive'
        self.orig = np.zeros(N, dtype=np.int8)
        self.phase = 'bootstrap'
        self.leaving = False
        self.final = False
        self.scanned = set()
        self.rescanned = set()
        self.last_target = -1
        self.stuck = 0
        self.prev_pos = -1
        self.sales = 0
        self.lode_hits = 0
        self.probably_vent = False
        self.exhausted_core = False
        self.profit_trips = 0
        self.net_profit_last = 0
        self.goal_cash = 0
        self.fund_style = 'normal'
        self.depart_money = 400
        self.funding_lode = False
        self.prev_scan_total = np.zeros(N,dtype=np.int32)
        self.prev_scan_pos = np.zeros(N,dtype=np.int32)
        self.evidence = np.zeros(N)
        self.fuel_saving = False
        self.crossing = False
        self.light_probe = False
        self.probed = False
        self.last_action = None
        self.max_y = 0

    def read(self, obs):
        s = self.s = obs['status']
        self.t = s['tick']
        self.left = s['tick_budget']-self.t
        self.calls_left = s['call_cap']-s['calls_used']
        self.p = s['pos'][1]*W+s['pos'][0]
        self.x, self.y = s['pos']
        self.max_y = max(self.y,self.max_y)
        self.money, self.fuel, self.hp, self.mass = (s[k] for k in ('credits','fuel','hull','cargo_mass'))
        self.cap = s['cargo_cap']
        self.bits = s['bits']['active']
        self.tier, self.items = s['tiers'], s['items']
        self.shield, self.scanner = self.tier['shield'], self.tier['scanner']
        self.recall = self.items['recall']
        self.kits, self.cells = self.items['repair_kit'], self.items['fuel_cell']
        self.totfuel = self.fuel + 150*self.cells
        self.g = BYTE[np.frombuffer(''.join(obs['known_terrain']).encode(),dtype=np.uint8)]
        self.o = np.zeros(N, dtype=np.int8)
        for x,y,g in obs['ores']:
            self.o[y*W+x] = C.ORE_GLYPHS.index(g)+1
        self.orig[self.o!=0] = self.o[self.o!=0]
        self.price = np.array((0,*(sum(s['prices'][i])/2 for i in C.ORE_GLYPHS)))
        self.market = np.array((0,*(self.price[j+1]*s['surface_market_pct'][i]/100 for j,i in enumerate(C.ORE_GLYPHS))))
        self.value = sum(sum(self.price[i+1] * max(.4,1-.02*(s['sold_surface'][g]+j))
                             for j in range(s['cargo'][g])) for i,g in enumerate(C.ORE_GLYPHS))
        self.depot_value = sum(sum(self.price[i+1] * max(.4,1-.02*j)
                                   for j in range(s['cargo'][g])) for i,g in enumerate(C.ORE_GLYPHS))
        self.h_payload = s['cargo']['h']
        self.is_vent = bool(np.any((HEAT>0)&(self.orig==1)))
        self.core_empty = not np.any((Y>=82)&(self.orig!=0))
        ld = (Y>=46)&(Y<=69)
        seen_lode = np.sum((self.g!=0)&ld)
        self.lode_hits = int(np.sum((self.orig!=0)&ld))
        core_seen = np.sum((self.g!=0)&(Y>=83)&(Y<=115))
        self.probably_vent = self.is_vent or (self.core_empty and (
            (seen_lode>=355 and self.lode_hits < 5+.062*seen_lode) or core_seen>400))
        self.possible_vent = self.probably_vent or (self.core_empty and seen_lode>=220 and
                                                   self.lode_hits < 7+.065*seen_lode)
        self.exhausted_core = core_seen>960 and not np.any((Y>=82)&((self.o==1)|(self.o==6)))
        self.core_model()
        if self.last_action and self.last_action['type']=='sell' and self.mass==0:
            self.sales += 1
            if self.phase=='profit':
                self.profit_trips += 1
                self.net_profit_last = self.money-self.depart_money-(220 if not self.recall else 0)
        self.scan_n = np.zeros((H,W),dtype=np.uint16)
        for k,row in obs['scan_tot'].items():
            self.scan_n[int(k)]=row
        self.scan_n = self.scan_n.ravel()
        self.pos_n = np.zeros(N,dtype=np.uint16)
        for x,y,a,_ in obs['hz']:
            self.pos_n[y*W+x]=a
        new_tot = self.scan_n.astype(np.int32)
        new_pos = self.pos_n.astype(np.int32)
        reset = new_tot < self.prev_scan_total
        self.evidence[reset] = 0.
        dt = np.maximum(0,new_tot-self.prev_scan_total)
        dp = np.minimum(dt,np.maximum(0,new_pos-self.prev_scan_pos))
        fneg = C.FN_PERMILLE[self.scanner]/1000
        fpos = C.FP_PERMILLE[self.scanner]/1000
        self.evidence += np.log((1-fneg)/fpos)*dp + np.log(fneg/(1-fpos))*(dt-dp)
        self.prev_scan_total, self.prev_scan_pos = new_tot,new_pos
        last = obs['last_receipt'] or {}
        if self.last_action and self.last_action.get('type')=='moves':
            if self.p == self.prev_pos or not last.get('executed', 1):
                self.stuck += 1
            else:
                self.stuck = 0
        self.prev_pos = self.p
        self.make_costs()

    def core_model(self):
        """Which lucrative blobs can still be hidden, based only on explored tiles."""
        orig, ore, terrain = self.orig, self.o, self.g
        unknown = terrain==0
        h = orig==1
        n = orig==6
        self.h_found = int(np.count_nonzero(h & (Y>=78)))
        self.h_left = int(np.count_nonzero((ore==1)&(Y>=78)))
        self.h_hidden = 0.
        self.n_core = int(np.count_nonzero((Y>=82)&(ore==6)))
        self.core_hint = np.zeros(N)
        self.vent_hint = np.zeros(N)
        self.zone_model = []
        for idx,(lo,hi,expected) in enumerate(((78,81,3),(84,95,11),(102,115,14.5))):
            reg = (Y>=lo)&(Y<=hi)
            uh = reg&h
            un = reg&n
            fh = np.count_nonzero(uh)
            fn = np.count_nonzero(un)
            found_n_blob = idx==1 and fn>=5 and np.max(disk_small(un.astype(np.int16),3))>=5
            if fh or found_n_blob:
                v = uh if fh else un
                near = disk_small(v.astype(np.int16),3)>0
                mask = reg&unknown&near
                count = np.count_nonzero(mask)
                if fh:
                    uncertainty = min(7.,count*(.25 if fh<5 else .16),max(.15,expected-fh+1.5))
                    self.h_hidden += uncertainty if self.SORT_LOADS else min(2.6,count*.15,max(.1,expected-fh+1))
                wt = min(1.3, .35+count*.04)
                weights = mask*wt
            else:
                cov = disk_small((reg&unknown).astype(np.int16),3)
                maxcov = cov[reg].max()
                preserve = maxcov>= (9 if idx==0 else 12)
                p_h = (.75 if self.probably_vent else .08) if idx==0 else .72 if idx==1 else 1.
                if preserve and (idx==0 or not self.probably_vent):
                    self.h_hidden += expected*p_h*min(1., maxcov/25)
                weights = reg*unknown*np.clip((cov-4)/26,0,1.2)*(1.25 if idx==2 else 1.)
                if not preserve:
                    weights *= .22
            self.zone_model.append((int(fh),int(fn),int(np.count_nonzero(weights))))
            if idx==0:
                self.vent_hint += weights
            else:
                self.core_hint += weights
        self.core_hint += self.vent_hint*(1.15 if self.probably_vent else .13)
        if self.h_found and self.h_hidden<1.2 and self.h_left==0 and self.n_core<2:
            self.exhausted_core = True

    def make_costs(self):
        g,o = self.g,self.o
        bit = C.BITS.index(self.bits)
        fs, fmax, ts = [0,1], [0,1], [0,1]
        for k,ch in enumerate(':=#%^&'):
            lo,hi = self.s['burn'][ch]
            fa = [C.dig_fuel(i,k+2,bit) for i in range(lo,hi+1)]
            fs.append(sum(fa)/len(fa))
            fmax.append(fa[-1])
            ts.append(C.BIT_TICKS[bit][k])
        for arr in fs,fmax,ts:
            arr.extend((arr[2],10000,1,1))
        self.fuel_cost = np.array(fs)[g]
        self.fuel_hi = np.array(fmax)[g]
        self.fuel_conservative = self.fuel_hi.astype(float)
        self.tick_cost = np.array(ts)[g]
        u = g==0
        for (a,b),mix in zip(BANDS,C.BAND_MIX):
            q = u & (Y>=a) & (Y<=b)
            self.fuel_cost[q] = sum(fs[k]*w for k,w in mix)/1000
            self.tick_cost[q] = round(sum(ts[k]*w for k,w in mix)/1000)
            self.fuel_hi[q] = max(fmax[k] for k,w in mix)
            self.fuel_conservative[q] = sum(fmax[k]*w for k,w in mix)/1000
        self.fuel_cost[u&((Y==0)|(Y==119))] = 1
        self.tick_cost[u&((Y==0)|(Y==119))] = 1
        self.fuel_hi[u&((Y==0)|(Y==119))] = 1
        self.fuel_conservative[u&((Y==0)|(Y==119))] = 1
        blocked = g==9
        gapextra = np.zeros(N)
        for rows in KEELS:
            yes = no = 0
            for y in rows:
                for x in range(W):
                    k = g[y*W+x]
                    if k==9:
                        no |= 1<<x
                    elif 2<=k<=7:
                        yes |= 1<<x
            possible = [(m,w) for _,_,m,w in GAP_PAIRS if m&yes == yes and not m&no]
            z = sum(w for _,w in possible)
            for y in rows:
                for x in range(W):
                    j = y*W+x
                    if not u[j]:
                        continue
                    prob = sum(w for m,w in possible if m&(1<<x))/z if z else 0.
                    if not prob:
                        blocked[j] = True
                    else:
                        gapextra[j] = 1. + 4.5*(1-prob)
                        self.fuel_cost[j], self.tick_cost[j], self.fuel_hi[j] = fs[4],ts[4],fmax[4]
                        self.fuel_conservative[j] = fmax[4]
        self.terrain_blocked = blocked.copy()
        self.gapextra = gapextra
        known_sol = ((g>=2)&(g<=7)) | u
        rho = (.0033+.0187*Y/119)*1.2
        intact = (self.orig!=0)
        local = disk_small(intact.astype(np.int16),2)
        # Probability of hazards jumps near clusters of ore on these two bands.
        q = (Y>=16)&(Y<=47)&(local>=2)
        rho[q] = np.minimum(.24,.075+.035*local[q])
        q = (Y>=44)&(Y<=71)&(local>=2)
        rho[q] = np.minimum(.52,.16+.063*local[q])
        if self.CORE_RISK:
            near_h = disk_small((self.orig==1).astype(np.int16),2)
            near_n = disk_small((self.orig==6).astype(np.int16),2)
            q = (Y>=82) & ((near_h>=1)|(near_n>=2))
            rho[q] = np.minimum(.56, .27+.068*near_h[q]+.049*near_n[q])
        rho[(~known_sol)|(o>0)|(Y<4)|((Y>=70)&(Y<=81))|(Y>=119)] = 0
        rho[blocked] = 0
        self.prior = rho
        odds = rho / (1-rho)
        odds *= np.exp(np.clip(self.evidence,-100,100))
        self.hz = odds/(1+odds)
        gas_seen = self.s['damage_seen']['gas'] or 45
        cave_seen = self.s['damage_seen']['cave'] or 30
        ht = self.tier['hull']
        self.gasmax = C.armour(C.gas_after_shield(gas_seen,self.shield),ht)
        self.cavemax = C.armour(cave_seen,ht)
        self.fallhp = C.armour(8,ht)
        self.danger = max(self.gasmax, self.cavemax + 3*self.fallhp)
        mult = 105 if self.hp > self.danger+20 else 210 if self.hp > self.danger else 430
        if self.shield==4:
            mult *= .75
        self.risk_cost = self.hz*mult
        if self.hp<=self.danger+8 and not self.kits:
            self.risk_cost += self.hz * (2100 if self.hp<=max(self.gasmax,self.cavemax) else 450)
        loaded = MASS[o] > self.cap-self.mass
        lock = (HEAT >= self.shield+2) | ((o>0)&(HEAT>self.shield))
        self.rules_blocked = lock|blocked
        self.block = self.rules_blocked|loaded
        self.block[self.p] = False
        self.lift = self.mass//80
        self._finish = None
        self._return = None
        self._forward = None
        self._eco = None
        self.fuel_saving = False

    def move_cost(self, purpose='seek'):
        a = self.tick_cost.astype(float)+.75*self.fuel_cost+self.risk_cost+self.gapextra
        a += (self.g==0)*1.8
        if purpose=='fuel':
            a = self.fuel_cost+.18*self.tick_cost+.45*self.risk_cost+self.gapextra + (self.g==0)*1.2
        if purpose=='fast':
            a = self.tick_cost.astype(float)+.32*self.fuel_cost+self.risk_cost+self.gapextra+(self.g==0)*1.1
        if purpose=='urgent':
            a = self.tick_cost.astype(float)+.09*self.fuel_cost+.22*self.risk_cost+self.gapextra+(self.g==0)*.35
        if purpose=='economy':
            a = self.fuel_cost+.05*self.tick_cost+.32*self.risk_cost+self.gapextra+(self.g==0)*.28
        a[self.block] = MAX
        if self.shield<3:
            a[(HEAT==self.shield+1)&(~self.block)] += 4*self.tick_cost[(HEAT==self.shield+1)&(~self.block)]
        return a

    def return_field(self):
        if self._return is None:
            a = self.move_cost('fuel')
            # Prefer prepared tunnels for the return with a full hold.
            a[self.o>0] = np.minimum(MAX,a[self.o>0]+14)
            self._return = field(a, BASE, up=self.lift+.2*(self.mass//400),reverse=True)
        return self._return

    def finish_field(self, eco=False):
        cache = self._eco if eco else self._finish
        if cache is None:
            a = self.move_cost('fuel' if eco else 'fast')
            # A forecast also applies before the heat shield has been bought.
            bad = self.terrain_blocked | ((MASS[self.o]>self.cap-self.mass)&(self.g!=0))
            real_heat = self.shield<3 and self.phase=='finish'
            if not real_heat and self.shield<3:
                hot = HEAT>0
                a[hot] = (self.fuel_cost+.18*self.tick_cost if eco else self.tick_cost+.32*self.fuel_cost)[hot] + (self.g==0)[hot]*1.1
                a[bad] = MAX
            # Avoid filling the hold with low-grade a little more than a cost tie.
            a[(self.o>0)&(a<MAX)] += 2.5
            a[self.p] = min(a[self.p], 20)
            lift = self.lift+.18*(self.mass//400) if eco else .32*self.lift+self.mass//400
            cache = field(a, DEPOT, up=lift, reverse=True)
            if eco:
                self._eco = cache
            else:
                self._finish = cache
        return cache

    def stats(self, path, conservative=False):
        if path is None:
            return (MAX,MAX,0)
        m, fu, ti, ups = self.mass,0.,0,0
        for d,j in path:
            if d=='U':
                fu += m//80
                ti += m//400
                ups += 1
            fu += self.fuel_conservative[j] if conservative else self.fuel_cost[j]
            ti += self.tick_cost[j]
            m += MASS[self.o[j]]
        return fu, ti, ups

    def finish_est(self, p=None, eco=False, conservative=False):
        if p is None:
            p = self.p
        path = route(self.finish_field(eco), p)
        return self.stats(path,conservative)

    def fuel_target(self):
        f,_,_ = self.finish_est(eco=True,conservative=True)
        fmid,_,_ = self.finish_est(eco=True)
        if f>10000:
            return 580
        unknown_buffer = 26 if self.max_y<100 else 12
        return int(max(fmid+23,f) + unknown_buffer)

    def fuel_plan(self, need, cash=None, prefer_tank=False):
        """Find the least expensive incremental loadout reaching a departure reserve."""
        if cash is None:
            cash = self.money
        best = None
        t = self.tier['tank']
        for new_tank in range(t, 5):
            cap = PROF.tier_value[0][new_tank]
            capcost = sum(PROF.tier_price[0][t+1:new_tank+1])
            if capcost>cash:
                continue
            for cells in range(self.cells, 4):
                c = capcost+110*(cells-self.cells)
                refill = max(0, need-cells*150-self.fuel)
                if c + (refill+4)//5 > cash or refill + self.fuel > cap:
                    continue
                c += (refill+4)//5
                score = c
                if prefer_tank:
                    score -= 57*(new_tank-t) + (25 if new_tank==2 and t<2 else 0)
                result = (score, c, new_tank, cells, refill)
                if best is None or result < best:
                    best = result
        return best

    def use_fuel_plan(self, plan):
        if plan is None:
            return None
        _,_,t,c,r = plan
        if t>self.tier['tank']:
            return self.buy('tank')
        if c>self.cells:
            return self.buy('fuel_cell',c-self.cells)
        if r:
            return self.buy('refuel',r)
        return None

    def buy(self, item, qty=None):
        a = {'type':'buy','item':item}
        if qty is not None:
            a['qty'] = int(qty)
        return a

    def use(self,item):
        return {'type':'use','item':item}

    def sell(self):
        return {'type':'sell'}

    def service(self,minimum=0):
        if self.hp < self.s['hull_cap'] and self.money>=2 and self.hp < self.s['hull_cap']-2:
            qty = min(self.s['hull_cap']-self.hp, max(0,self.money-minimum)//2)
            if qty > 0:
                act = self.buy('repair')
                if qty < self.s['hull_cap']-self.hp:
                    act['qty'] = qty
                return act
        if self.fuel < self.s['fuel_cap'] and self.money>=1:
            qty = min(self.s['fuel_cap']-self.fuel, max(0,self.money-minimum)*5)
            if qty > 0:
                act = self.buy('refuel')
                if qty < self.s['fuel_cap']-self.fuel:
                    act['qty'] = qty
                return act
        return None

    def base(self):
        """Prepare the next trip, reserving both shielding and departure fuel."""
        self.leaving = False
        if self.mass:
            return self.sell()
        t,m = self.tier,self.money
        if self.bits == 'stock' and self.money >= 210:
            return self.buy('auger')
        hold_cost = sum(PROF.tier_price[2][t['hold']+1:3])
        hold_refill = max(22,(self.s['fuel_cap']-self.fuel+4)//5)
        if self.CAPITAL and t['hold']<2 and self.bits=='auger' and self.left>750:
            known_shallow = float(np.sum(self.market[self.o[(Y>=3)&(Y<=29)]]))
            if t['hold']==0 and m>=390 and (known_shallow>=130 or m>=480):
                return self.buy('hold')
            if (self.max_y>=42 or self.t>190 and self.sales>=2 or
                self.sales>=1 and (t['hold']>=1 and m>=30 or known_shallow<100 and m>=260)):
                self.funding_lode = True
            if (t['hold']<2 and m>=hold_cost+hold_refill+(0 if not self.funding_lode or
                t['tank']>=1 or self.recall else 110) and (t['hold']==1 or m>650) and
                (m<920 or self.left>1300 and self.lode_hits<50)):
                return self.buy('hold')
        elif t['hold']<2 and m>=hold_cost+hold_refill and self.left>650:
            return self.buy('hold')
        target = self.fuel_target()
        _,down,_ = self.finish_est()
        high_unknown = np.count_nonzero((self.g==0)&(Y>=82)&(Y<=116))
        lode_bank = float(np.sum(self.market[self.o[(Y>=46)&(Y<=69)]]))
        available_n = np.sum((self.o==6)&(Y>=78))
        in_budget = self.left>down+450 and self.calls_left>110
        profitable = in_budget and lode_bank>=400 and self.profit_trips<4
        opaque_lode = np.count_nonzero((Y>=46)&(Y<=69)&(self.g==0))
        if self.PROFIT_ROUNDS:
            profitable = profitable or (self.left>down+530 and self.calls_left>125 and opaque_lode>=155 and
                not self.probably_vent and self.profit_trips<=2 and self.lode_hits<108 and
                self.net_profit_last>=-80 and self.t>850)
            if self.profit_trips>=1 and 0<self.net_profit_last<110 and lode_bank<680:
                profitable = False
        holding_harvest = self.h_found>0 and self.h_left+self.h_hidden<=self.cap//65+1.4
        urgent = self.left < down + (250 if self.shield<3 else 135 if self.max_y<82 else 115) or self.calls_left<58
        if self.bits=='punch' and self.final and self.fuel_plan(target) is None and 'auger' in self.s['bits']['owned']:
            return {'type':'switch_bit','bit':'auger'}
        shield_cost = sum(PROF.tier_price[3][t['shield']+1:4])
        prep_hp = min(self.s['hull_cap'], 99 if t['hull'] else 89)
        if urgent and self.hp>=max(67, self.danger+11) and lode_bank<350:
            prep_hp = min(prep_hp,self.hp)
        repair = max(0,prep_hp-self.hp)*2
        nonfinal = not (urgent or self.final)
        want_recall = 220 if not self.recall else 0
        available = m-shield_cost-repair
        finish_plan = self.fuel_plan(target, available)
        relax = False
        if (self.left < down+500 and not finish_plan and self.t>1000):
            fuel_mid = self.finish_est(eco=True)[0]
            weak_target = max(int(fuel_mid+34),target-62)
            weak_plan = self.fuel_plan(weak_target,available)
            if weak_plan:
                finish_plan = weak_plan
                target = weak_target
                relax = True
        # Buying a heat shield is only useful if we can also buy the fuel to use it.
        mining_fuel = max(target+65, 505 if self.max_y<82 else 380 if self.bits=='auger' else 470)
        if self.probably_vent and self.max_y>=77:
            mining_fuel = max(target+15, 365)
        mining_plan = self.fuel_plan(mining_fuel, available-want_recall-35, True)
        # A promising early vent or core probe can retreat and sell a first load.
        r90 = []
        estimate = route(self.finish_field(True),self.p)
        for edge in estimate or ():
            r90.append(edge)
            if Y[edge[1]]>=90:
                break
        first_upper = self.stats(r90,True)[0]+57 if r90 else 405
        probe_fuel = int(max(345,min(430,first_upper))) if self.OPTIONAL_PROBE else max(385,int(target*.79))
        if self.max_y<81 and not self.probably_vent:
            # Allow a quick probe on an economical prepared road, but insist on
            # a fuel cell if the conservative approach alone costs most of a tank.
            probe_fuel = int(max(probe_fuel,min(470,first_upper+28)) if first_upper>363 else probe_fuel)
        probe_plan = self.fuel_plan(probe_fuel,available-want_recall-(15 if self.OPTIONAL_PROBE else 30), True)
        core_ready = mining_plan or (probe_plan if self.left>down+600 else None)
        if not core_ready and self.shield>=3 and self.recall and self.hp>=prep_hp:
            core_ready = self.totfuel>=probe_fuel
        upper_bank = float(np.sum(self.market[self.o[(Y>=4)&(Y<=45)]]))
        take_safe_finish = (urgent or (self.left<down+555 and
                            (lode_bank<900 or np.sum(self.o[(Y>=46)&(Y<=69)]==6)<4))
                           or (self.left<down+860 and lode_bank<410 and self.max_y>=54)
                           or (lode_bank<165 and self.max_y>=66 and (
                               self.left < down+850 or upper_bank<245 or self.probably_vent)))
        if self.shield<3 and ((nonfinal and core_ready) or (finish_plan and take_safe_finish)):
            if take_safe_finish and not core_ready:
                self.final = True
            self.crossing = True
            return self.buy('shield')
        if self.crossing and self.shield<3 and m>=shield_cost:
            return self.buy('shield')
        if self.shield>=3 and (core_ready or finish_plan):
            if urgent or relax or not core_ready or (holding_harvest and not profitable and available_n<4):
                self.final = True
            self.light_probe = (self.OPTIONAL_PROBE and self.final and not self.probed and
                self.left>down+790 and self.max_y<83 and not self.probably_vent)
            self.phase = 'finish' if self.final else ('profit' if holding_harvest and profitable else
                'vent' if self.probably_vent else 'core')
            if self.hp<prep_hp:
                return self.buy('repair',prep_hp-self.hp)
            if not self.final and not self.recall:
                return self.buy('recall')
            avail = self.money
            plan = self.fuel_plan(mining_fuel,avail-25,True) if not self.final else None
            if not self.final and plan is None:
                plan = self.fuel_plan(probe_fuel,avail,True)
            if plan is None:
                plan = self.fuel_plan(target,avail,not self.final)
            if self.final and self.max_y<101 and self.totfuel<target+54 and avail>=127:
                for extra in (49,34):
                    generous = self.fuel_plan(target+extra,avail-9,False)
                    if generous:
                        plan = generous
                        break
            act = self.use_fuel_plan(plan)
            if act:
                return act
            # Prioritize reusable gear on repeat expeditions, always retaining the fuel reserve.
            protect = 45 if self.final else 220
            # Once a road is open, the high-speed bit pays chiefly for uncharted rock and ore.
            h_left = self.h_left + self.h_hidden
            nxt = PROF.tier_price[2][t['hold']+1] if t['hold']<4 else 0
            if (t['hold']>=2 and t['hold']<4 and m>=nxt+protect and
                h_left>self.cap//65+.75 and self.price[1]*(min(2,h_left-self.cap//65))>nxt*.74 and
                (self.max_y>=78 or m>=1050) and not self.probably_vent):
                return self.buy('hold')
            if t['shield']<4 and m>=220+protect and self.hp<180 and (
                self.max_y>=78 or m>=540):
                return self.buy('shield')
            if t['hull']<1 and m>=180+protect and (not self.final or self.max_y<90):
                return self.buy('hull')
            if t['hull']<2 and m>=240+protect and (self.max_y>=78 or m>=520) and (
                not self.final or self.hp<100 and target>200):
                return self.buy('hull')
            if not self.final and self.phase!='profit':
                if t['scanner']<2 and m>=PROF.tier_price[4][t['scanner']+1]+protect and (
                    self.max_y>=78 or m>=720) and (self.h_hidden>2.8 or self.probably_vent and not self.h_found):
                    return self.buy('scanner')
                if t['tank']<2 and m>=200+protect and self.max_y>=78 and (mining_fuel>400 or self.bits=='punch'):
                    return self.buy('tank')
                if t['scanner']<3 and m>=PROF.tier_price[4][t['scanner']+1]+protect and self.max_y>=90 and self.h_hidden>5:
                    return self.buy('scanner')
                if t['tank']<3 and m>=330+protect and self.max_y>=84 and (target>455 or self.bits=='punch'):
                    return self.buy('tank')
            if self.kits<1 and m>=160+protect and self.hp<138 and (self.max_y<99 or self.shield<4) and not self.probably_vent:
                return self.buy('repair_kit')
            if self.fuel < self.s['fuel_cap']-5 and m>=(self.s['fuel_cap']-self.fuel+4)//5 and (
                not self.final or self.totfuel < target+55):
                return self.buy('refuel')
            if self.hp < self.s['hull_cap']-4 and m>=2*(self.s['hull_cap']-self.hp):
                return self.buy('repair')
            return None
        if t['shield']>=2 and urgent and self.hp>=98 and self.totfuel>=target:
            self.phase = 'finish'
            self.final = True
            return None
        # Funding trips, with an inexpensive early game and a fully financed return.
        self.phase = 'fund' if t['hold']>=2 or self.funding_lode and self.bits=='auger' else 'bootstrap'
        # Once close, raise just the remaining crossing budget without burning it on an uplink.
        unrestricted = self.fuel_plan(target,10000)
        budget = shield_cost + repair + (unrestricted[1] if unrestricted else 220)
        missing = max(0, budget-m)
        if (self.phase=='fund' and not self.recall and self.shield<3 and
            (m>=780 and missing<365 and (self.left<down+1150 or lode_bank<530))):
            self.fund_style = 'bridge'
            extra_to_probe = min(245,max(50,220+probe_fuel//5-self.fuel//5))
            self.goal_cash = budget+28 + (extra_to_probe//2 if self.left>down+1050 and not self.probably_vent else 0)
        elif self.phase=='fund' and t['hold']<2:
            self.fund_style = 'small'
            self.goal_cash = hold_cost + hold_refill + (115 if t['tank']==0 and not self.recall else 30)
        elif self.phase=='fund':
            self.fund_style = 'normal'
            self.goal_cash = budget + 255
        if t['hold']==0 and 430<=m<620 and self.sales>=2 and self.left>1200:
            return self.buy('hold')
        if (self.phase=='bootstrap' and t['tank']==0 and self.bits=='auger' and 250<=m<570
                and self.t>130 and self.sales>=2 and np.sum(self.market[self.o[Y<=17]])<125):
            return self.buy('tank')
        if self.hp<65 and m>=2 and (self.hp < 50 or self.fuel>=140):
            amt = min(self.s['hull_cap']-self.hp, (m-min(24,max(0,145-self.fuel)//5))//2)
            if amt>0:
                return self.buy('repair',amt)
        if self.fuel < self.s['fuel_cap']-6 and m>=1:
            amt = min(self.s['fuel_cap']-self.fuel,m*5)
            if self.hp<80 and m>=20 and self.fuel+amt>170:
                amt = min(amt, max(0, m-2*(80-self.hp))*5)
            if amt>0:
                return self.buy('refuel',amt)
        hp_goal = self.s['hull_cap']
        if self.fund_style=='bridge' and self.shield<3 and m>=780:
            hp_goal = min(hp_goal,max(81,self.danger+19))
        if self.hp < hp_goal-4 and m>=2:
            return self.buy('repair',min(hp_goal-self.hp, m//2))
        if self.phase=='fund' and self.fund_style!='bridge':
            if t['tank']==0 and m>=208 and not urgent and (m<950 or not finish_plan):
                return self.buy('tank')
            if t['hull']==0 and m>=425 and not urgent and (self.hp<82 or m>=780 and lode_bank>1350):
                return self.buy('hull')
            if not self.recall and m>=270 and not urgent and t['hold']>=2 and m<budget-36:
                # Distinguish a known rich, tight cluster from scattered bits at market floor.
                lode_y = (Y>=46)&(Y<=69)
                local_loading = disk((self.market[self.o]*lode_y).reshape(H,W),5).max()
                if (local_loading>= (305 if m<750 else 465) and
                    lode_bank>max(660, .56*(shield_cost+470-m))) or (
                    m>=530 and m<880 and self.lode_hits<20 and self.left>down+710):
                    return self.buy('recall')
            if t['scanner']==0 and m>=620 and m<805 and self.left>down+900 and self.lode_hits<13:
                return self.buy('scanner')
        return None

    def scan_ok(self):
        if self.p in self.scanned or self.fuel<5 or self.left<8:
            return False
        return HEAT[self.p]<=self.shield

    def scan(self):
        self.scanned.add(self.p)
        return {'type':'scan'}

    def secondary_scan(self, path):
        if self.p in self.rescanned or self.scan_ok() or self.fuel<=12 or self.left<30:
            return None
        if HEAT[self.p]>self.shield or self.fuel_saving:
            return None
        # A second reading is useful at an ore ring when several doubtful digs
        # would otherwise be made on the strength of one scan.
        likelihood = 0.
        for d,k in path[:7]:
            if (X[k]-self.x)**2+(Y[k]-self.y)**2>C.SCAN_R[self.scanner]**2:
                break
            if self.prior[k]>.17 and self.scan_n[k]==1:
                likelihood += min(.24,self.hz[k])
        appetite = .12 if self.hp<=self.danger+38 else .34
        if likelihood>=appetite:
            self.rescanned.add(self.p)
            return self.scan()
        return None

    def heal(self):
        if (self.kits and self.hp<self.s['hull_cap'] and HEAT[self.p]<=self.shield
                and (self.hp <= self.danger+13 or self.hp<=self.s['hull_cap']-66)):
            return self.use('repair_kit')
        return None

    def jettison(self):
        cargo = self.s['cargo']
        opts = [(self.price[i+1]/C.ORE_MASS[i],i,g) for i,g in enumerate(C.ORE_GLYPHS) if cargo[g]>0]
        if not opts:
            return None
        _,i,g = min(opts)
        return {'type':'jettison','items':{g:1}}

    def emit(self, path, purpose='seek'):
        if not path:
            return None
        fuel, mass, ticks = self.fuel,self.mass,self.left
        if self.CORE_RISK and self.y>=44 and self.hp<130 and purpose!='return':
            recheck = self.secondary_scan(path)
            if recheck:
                return recheck
        seq = ''
        maxlen = 1 if self.primitive else 24 if purpose in ('return','finish','transit') else 13
        if not self.primitive and purpose in ('return','finish','transit'):
            for d,k in path[:36]:
                if self.g[k] not in (1,10,11):
                    break
            else:
                maxlen = 40
        if self.stuck:
            maxlen = 1
        for k,(d,j) in enumerate(path[:maxlen]):
            if self.g[j] == 0 and k:
                break
            if self.rules_blocked[j] or mass+MASS[self.o[j]]>self.cap:
                break
            fu = self.fuel_hi[j] + (mass//80 if d=='U' else 0)
            dt = self.tick_cost[j] + (mass//400 if d=='U' else 0)
            if fuel<fu or ticks<dt:
                break
            is_solid = self.g[j] in (0,2,3,4,5,6,7,8) and self.o[j]==0
            begin = 21 if self.phase in ('bootstrap','fund') and self.tier['hull']<2 else 26
            proactive = (Y[j]>=begin and (Y[j]<=69 or Y[j]>=82) and is_solid and
                         (purpose!='return' or self.hp<=self.danger+14) and
                         (Y[j]<82 or (self.hp < self.danger+50 or self.phase in ('core','finish'))))
            if ((self.hz[j] > .15 or proactive and (not self.fuel_saving or self.hp<=self.danger+22)) and
                self.scan_n[j]==0 and self.scan_ok() and self.fuel>=fu+8):
                if seq:
                    break
                return self.scan()
            if seq and self.hz[j]>.16 and self.hp<=self.danger+17:
                break
            if self.phase in ('bootstrap','fund') and self.hp<=self.danger and k and self.hz[j]>.025:
                break
            seq += d
            fuel -= fu
            ticks -= dt
            mass += MASS[self.o[j]]
        if seq:
            return {'type':'moves','seq':seq}
        if self.cells and self.fuel<=self.s['fuel_cap']-min(150,self.s['fuel_cap']) and HEAT[self.p]<=self.shield:
            return self.use('fuel_cell')
        return None

    def jettison_for_return(self, path):
        fu, _, ups = self.stats(path, True)
        if not ups or fu<=self.totfuel-3:
            return None
        # Keep the most valuable feasible subset while lightening the rig enough to lift.
        reduce = min(self.mass//80, int(np.ceil((fu+4-self.totfuel)/ups)))
        target = max(0,80*(self.mass//80-reduce+1)-1)
        need = self.mass-target
        if need<=0:
            return None
        plans = {0:(0.,())}
        for g,kg,c in zip(C.ORE_GLYPHS,C.ORE_MASS,self.market[1:]):
            for _ in range(self.s['cargo'][g]):
                for removed,(price,seq) in tuple(plans.items()):
                    new = removed+kg
                    if new not in plans or price+c<plans[new][0]:
                        plans[new] = (price+c,seq+(g,))
        options = [(v,seq) for k,(v,seq) in plans.items() if k>=need]
        if not options:
            return None
        _, gs = min(options)
        return {'type':'jettison','items':{g:gs.count(g) for g in set(gs)}}

    def return_home(self):
        self.leaving = True
        path = route(self.return_field(),self.p)
        fu, ti, _ = self.stats(path)
        if self.recall and HEAT[self.p]<=self.shield and (
            fu+8>self.totfuel or self.left<ti+26 or
            (self.shield>=3 and ti>40) or
            (self.shield<3 and ti>45 and (self.value>=430 or (self.value>=150 and self.left<870)))):
            return self.use('recall')
        if self.mass>=80 and path and self.totfuel < self.stats(path,True)[0]+3:
            a = self.jettison_for_return(path)
            if a:
                return a
        a = self.emit(path,'return')
        if a:
            return a
        if self.recall and HEAT[self.p]<=self.shield:
            return self.use('recall')
        if self.cells and self.fuel<self.s['fuel_cap']:
            return self.use('fuel_cell')
        if self.mass:
            return self.jettison()
        return None

    def feasible(self, path, is_final=False):
        if not path:
            return path is not None
        dest = path[-1][1]
        fu, ti, _ = self.stats(path)
        if fu > self.totfuel-6 or ti > self.left-15:
            return False
        if is_final:
            df,dt,_ = self.finish_est(dest,eco=True,conservative=True)
            return self.left > ti+dt+36 and self.totfuel > fu+df+26
        if self.recall:
            if self.shield<3 and self.phase=='fund':
                return self.left > ti+90
            if self.phase in ('core','vent'):
                base_time = self.finish_est(16)[1]
                return self.left > ti + min(635,base_time) + 65
            return True
        if self.shield>=3 and self.phase in ('core','finish','vent'):
            return self.feasible(path, True)
        rf = route(self.return_field(),dest)
        if rf is None:
            return False
        if self.ECON:
            # Evaluate the return on the terrain that this outbound route will create.
            cut = {j for _,j in path}
            m = self.mass + sum(MASS[self.o[j]] for j in cut)
            f2 = t2 = 0.
            for d,k in rf:
                if d=='U':
                    f2 += m//80
                    t2 += m//400
                if k in cut:
                    f2 += 1
                    t2 += 1
                else:
                    f2 += self.fuel_cost[k]
                    t2 += self.tick_cost[k]
                    m += MASS[self.o[k]]
        else:
            f2, t2, ups = self.stats(rf)
            mass_after = self.mass + sum(MASS[self.o[j]] for _,j in path)
            f2 += ups*max(0, mass_after//80-self.lift)
        return fu+f2+13+.15*Y[dest] < self.totfuel and ti+t2+24 < self.left

    def seek(self, low, high, priorities, explore=1., is_final=False, landing=None):
        """Rank known ore and scan sites by value, distance, and remaining resources."""
        if low>high:
            return None
        active = (Y>=low)&(Y<=high)
        if self.shield<3:
            active &= (HEAT<=self.shield)
        if self._forward is None:
            a = self.move_cost()
            if self.phase in ('core','finish','vent'):
                if self.exhausted_core or self.phase=='vent':
                    lowgrade = (self.o>0)&(self.o<4)
                else:
                    lowgrade = (self.o>0)&(self.o!=1)&(self.o!=6)
                a[lowgrade] = np.minimum(MAX,a[lowgrade]+(11 if self.y<79 else 7))
            self._forward = field(a, (self.p,), up=.65*self.lift+self.mass//400,
                                  cap=min(925.,self.left))
        f = self._forward
        dist = np.array(f[0])
        value = (self.price if is_final else self.market)*np.array(priorities)
        o = self.o
        v = value[o]
        nearby = disk_small((v>0).astype(np.int16),1)-1
        ore_lead = v * (1+.15*np.clip(nearby,0,5)) / (22+dist)**.85
        if self.phase in ('bootstrap','fund','vent','profit'):
            cluster = disk(v.reshape(H,W),2) - v
            ore_lead += np.minimum(cluster,v*5)*(.105 if self.UNIFIED_FUND and self.phase=='fund' else .074)/(23+dist)**.84
        if self.last_target>=0:
            ore_lead[self.last_target] *= 1.10
        candidates = np.flatnonzero(active&(v>0)&(~self.block)&(dist<MAX)&(dist<min(760,self.left-33)))
        if landing is not None:
            ore_lead *= landing
        starts = []
        if len(candidates):
            order = candidates[np.argsort(-ore_lead[candidates])[:32]]
            for j in order:
                starts.append((float(ore_lead[j]),int(j),False))
        if explore>0:
            unknown = (self.g==0)&active&(~self.terrain_blocked)
            if low>=78:
                model = self.vent_hint if high<=81 else self.core_hint
                depthweight = .12 + model
            elif self.UNIFIED_FUND and self.phase=='fund' and low<38 and high>=65 and self.fund_style!='bridge':
                depthweight = np.where(Y>=44,1.36,.54)
                depthweight *= np.where(Y>=78,1.45,1.)
            else:
                depthweight = np.ones(N)
            potential = disk((unknown*depthweight).reshape(H,W), C.SCAN_R[self.scanner])
            threshold = (6 if low>=78 else 10) if self.scanner<2 else (10 if low>=78 else 14)
            scan_lead = explore * (potential**.68) / (28+dist)**.94
            if self.last_target>=0:
                scan_lead[self.last_target] *= 1.12
            scan_candidates = np.flatnonzero((potential>=threshold)&(Y>=max(1,low-5))&
                    (Y<=min(118,high+2))&(dist<MAX)&(dist<min(780,self.left-32))&(HEAT<=self.shield))
            if len(scan_candidates):
                order = scan_candidates[np.argsort(-scan_lead[scan_candidates])[:65]]
                for j in order:
                    if int(j) not in self.scanned:
                        starts.append((float(scan_lead[j]),int(j),True))
        for score,j,do_scan in sorted(starts,reverse=True):
            path = route(f,self.p,j)
            if path is None:
                continue
            m = self.mass + sum(MASS[o[k]] for _,k in path)
            if m>self.cap:
                continue
            if not self.feasible(path,is_final):
                continue
            # Don't take low value cargo on a long crossing merely to get some ore.
            if not do_scan and self.phase in ('core','finish') and score<.08:
                continue
            if not path:
                if do_scan and self.scan_ok() and (self.recall or self.phase=='finish' or self.fuel>=13):
                    return self.scan()
                continue
            a = self.emit(path)
            if a:
                self.last_target = j
                return a
        return None

    def drop_for_halvine(self):
        gap = 65-(self.cap-self.mass)
        if self.y<77 or gap<=0 or self.h_payload>=self.cap//65:
            return None
        close = (np.abs(Y-self.y)+np.abs(X-self.x)<=9)&(self.o==1)&(Y>=78)
        if not np.any(close):
            return None
        if self.left<65 or self.totfuel<35:
            return None
        plans = {0:(0.,())}
        for g,kg,c in zip(C.ORE_GLYPHS[1:],C.ORE_MASS[1:],self.price[2:]):
            for _ in range(self.s['cargo'][g]):
                for removed,(price,seq) in tuple(plans.items()):
                    new = removed+kg
                    if new not in plans or price+c<plans[new][0]:
                        plans[new] = (price+c,seq+(g,))
        options = [(v,seq) for k,(v,seq) in plans.items() if k>=gap]
        if not options:
            return None
        lost,gs = min(options)
        if lost>.81*self.price[1]:
            return None
        return {'type':'jettison','items':{g:gs.count(g) for g in set(gs)}}

    def finish(self):
        """Take detours only when there is still a viable path to the Floor Depot."""
        self.final = True
        self.phase = 'finish'
        self._finish = self._eco = None
        path = route(self.finish_field(),self.p)
        need,dt,_ = self.stats(path)
        if (self.light_probe and self.h_payload>=1 and self.y>=78 and not self.probed and
            self.hp>self.danger+9 and self.value>=270 and self.h_left+self.h_hidden>=4):
            back = route(self.return_field(),self.p)
            fb,tb,_ = self.stats(back,True)
            bt = self.finish_est(16)[1]
            if (fb+14<self.totfuel or self.recall) and self.left>min(165,tb)+bt+420:
                self.light_probe = False
                self.probed = True
                self.final = False
                self.phase = 'core'
                return self.return_home()
        if self.totfuel<need+48 or self.totfuel<self.stats(path,True)[0]+13:
            eco = route(self.finish_field(True),self.p)
            ef,et,_ = self.stats(eco)
            if et+5<=self.left and ef<=need:
                path = eco
                need,dt = ef,et
        if self.left<dt+22 or self.totfuel<need+12:
            alternative = 'urgent' if self.left<dt+22 else 'economy'
            a = self.move_cost(alternative)
            lift = .09*self.lift+self.mass//400 if alternative=='urgent' else self.lift+.05*(self.mass//400)
            f = field(a,DEPOT,up=lift,reverse=True)
            newpath = route(f,self.p)
            fneed,tneed,_ = self.stats(newpath)
            current_severity = max(0,dt+5-self.left)*.6+max(0,need+4-self.totfuel)
            alternative_severity = max(0,tneed+5-self.left)*.6+max(0,fneed+4-self.totfuel)
            if alternative_severity<current_severity or (alternative_severity==current_severity==0 and
                (tneed<dt-8 if alternative=='urgent' else fneed<need-4)):
                path,need,dt = newpath,fneed,tneed
        self.fuel_saving = (self.totfuel < need+29)
        if self.recall and self.left>self.finish_est(16)[1]+95 and HEAT[self.p]<=self.shield and (
            need>self.totfuel+1 or self.hp<=max(self.gasmax,self.cavemax) and not self.kits and self.money+self.value>120):
            return self.return_home()
        if self.kits and self.hp<=self.danger+19:
            a = self.heal()
            if a:
                return a
        if self.cells and self.fuel<self.s['fuel_cap']-149 and self.fuel<max(35,need+10):
            return self.use('fuel_cell')
        unexplored_barrier = self.y < 98 and np.sum(self.g[98*W:100*W]!=0)<28
        extra_quality = (15 if unexplored_barrier and self.totfuel<210 else 0)
        if self.left>dt+56 and self.totfuel>need+22+extra_quality and self.calls_left>27:
            if self.possible_vent and not self.is_vent and 72<=self.y<=81 and self.shield>=3 and self.scan_ok() and self.totfuel>need+39:
                seam = (Y>=78)&(Y<=81)&(self.g==0)
                if disk(seam.reshape(H,W),C.SCAN_R[self.scanner])[self.p]>=22:
                    return self.scan()
            a = self.drop_for_halvine()
            if a:
                return a
            if self.probably_vent and self.y<82:
                a = self.seek(78,81,(0,1,0,0,0,0,0),3.6,True)
                if not a:
                    a = self.seek(max(45,self.y-9),81,(0,1,.12,.16,.65,.53,.8),.48,True)
            elif not self.probably_vent:
                close_fill = self.SORT_LOADS and (self.h_left+self.h_hidden<1.8 or self.cap-self.mass<65)
                pr = (0,1,.02,.04,.56,.37,.82) if close_fill else (0,1,0,0,.035,.025,.63)
                a = self.seek(max(78,self.y-10 if close_fill else self.y-14),117,pr,
                              (2.08 if self.mass<=self.cap-65 else .0),True)
            else:
                a = None
            if a:
                return a
        if self.left>dt+68 and self.totfuel>need+32 and self.y<75 and (
            self.exhausted_core or self.probably_vent or self.h_left+self.h_hidden<self.cap//65-2):
            a = self.seek(max(44,self.y-5),69,(0,1,.10,.12,.67,.48,.86),.24,True)
            if a:
                return a
        a = self.emit(path,'finish')
        if a:
            return a
        if self.kits and self.hp<self.s['hull_cap'] and HEAT[self.p]<=self.shield:
            return self.use('repair_kit')
        if self.cells and self.fuel<self.s['fuel_cap'] and HEAT[self.p]<=self.shield:
            return self.use('fuel_cell')
        if self.mass:
            return self.jettison()
        return None

    def decide(self):
        if self.s['at_base']:
            a = self.base()
            if a:
                return a
            self.depart_money = self.money
        if self.phase=='finish' or (self.final and self.shield>=3):
            return self.finish()
        a = self.heal()
        if a:
            return a
        if self.cells and self.fuel<35 and HEAT[self.p]<=self.shield:
            return self.use('fuel_cell')
        if self.leaving:
            return self.return_home()
        if (self.possible_vent and not self.is_vent and 72<=self.y<=81 and self.shield>=3 and self.scan_ok()):
            seam = (Y>=78)&(Y<=81)&(self.g==0)
            if disk(seam.reshape(H,W),C.SCAN_R[self.scanner])[self.p]>=22 and self.fuel>=35:
                return self.scan()
        if self.phase=='bootstrap':
            hold_cost=sum(PROF.tier_price[2][self.tier['hold']+1:3])
            target = hold_cost + (210 if self.bits=='stock' and self.tier['hold']>=2 else 0) + 27
            rich_crust = self.t < 175 or (self.t<450 and np.sum(self.market[self.o[Y<=17]]) > 115)
            if (self.mass>=self.cap-11 or (self.mass>self.cap-21 and self.value>=125)
                or (self.value>20 and self.value+self.money>=target)
                or (self.hp<44 and self.mass and not self.kits)):
                return self.return_home()
            if self.bits=='stock':
                a = self.seek(3,23,(0,0,.96,1,0,0,0),1.24) if rich_crust else None
                if not a:
                    a = self.seek(4,45,(0,0,.97,1,0,0,0),1.44)
            else:
                a = self.seek(3,17,(0,0,.90,1,0,0,0),1.12) if rich_crust else None
                if not a and self.mass<84 and (self.fuel>=204 or self.recall or self.y>=32):
                    a = self.seek(46,64,(0,1,.07,.13,1,.77,1),1.58 if self.tier['tank'] else 1.3)
                if not a:
                    a = self.seek(3,33,(0,0,.92,1,0,0,0),1.18)
            if a:
                return a
            if self.mass>0:
                return self.return_home()
            a = self.seek(18,45,(0,0,1,1,0,0,0),1.45)
            if a:
                return a
            a = self.seek(44,69,(0,1,.8,.7,.8,.7,1),1.5)
            return a or self.return_home()
        if self.phase=='fund':
            ecopath = route(self.finish_field(True),16)
            fuel_need = self.stats(ecopath,True)[0] + 47
            min_cash = 1230 + 110 + (110 if fuel_need>self.s['fuel_cap']+135 else 0)
            recommended = min_cash + (220 if not self.recall else 110) + (50 if self.fuel<200 else 0)
            base_time = self.stats(route(self.finish_field(),16))[1]
            selling = self.money+self.value
            equipped = selling >= recommended
            targeted = (self.goal_cash and selling>=self.goal_cash and self.value>48 and
                        (self.fund_style!='normal' or self.value>310))
            if (self.mass>self.cap-11 or targeted or (equipped and self.value>340)
                or (self.mass and selling>=min_cash and self.left<base_time+315)
                or (self.mass and self.hp < max(40,self.danger-1) and not self.kits)):
                return self.return_home()
            high = 81 if self.shield>=3 else 69
            if self.fund_style=='bridge':
                a = self.seek(3,high,(0,1,.84,1,1,.84,1),.8)
                if a:
                    return a
                if self.mass:
                    return self.return_home()
            if self.fund_style=='small' and self.mass>=self.cap-23:
                a = self.seek(3,high,(0,1,.48,.6,1,.95,1),.45)
                if a:
                    return a
                if self.mass:
                    return self.return_home()
            if self.mass>self.cap-25:
                a = self.seek(40,high,(0,.85,.39,.6,1,.9,.76),.25)
            elif self.hp<=self.danger+4 and not self.kits and self.y<29:
                a = self.seek(3,45,(0,0,.86,1,0,0,0),.85)
            else:
                if self.UNIFIED_FUND and self.fund_style=='normal':
                    a = self.seek(16,high,(0,1,.43,.59,1.,.81,1.07),1.95)
                else:
                    a = self.seek(44,high,(0,1,.16,.18,1.,.77,1.07),2.15)
            if a:
                return a
            if self.mass and self.value>430 and self.mass>130 and self.y>44:
                return self.return_home()
            a = self.seek(13,high,(0,1,.84,1,.95,.68,.9),1.18)
            if a:
                return a
            if self.mass and self.value>95:
                return self.return_home()
            return self.seek(3,high,(0,1,.85,1,.95,.72,.94),.97) or self.return_home()
        # Equipped phase. Keep the last load for the depot's fresh market.
        if self.phase=='profit':
            base_t = self.finish_est(16)[1]
            if self.left>base_t+137 and self.mass<self.cap-14:
                a = self.seek(43,69,(0,0,.19,.26,1,.82,1.12),1.04 if self.PROFIT_ROUNDS else .87)
                if a:
                    return a
            if self.value>=200 and self.left>base_t+85:
                return self.return_home()
            self.final = True
            return self.finish()
        base_t = self.finish_est(16)[1]
        if self.left < min(750,base_t+138) or self.calls_left < 54:
            if self.recall and self.mass and self.left > base_t+82 and self.depot_value>470 and (
                self.h_payload==0 or self.h_left+self.h_hidden>=max(4,self.h_payload-2)):
                return self.return_home()
            return self.finish()
        if self.recall and not self.kits and self.hp<=max(self.gasmax,self.cavemax)+7:
            if self.mass or (self.money>=100 and self.y>=45):
                return self.return_home()
        true_h_slots = max(0,(self.cap-self.mass)//65) if self.SORT_LOADS else self.cap//65-self.h_payload
        if self.h_payload and self.y>=78 and self.totfuel>=self.fuel_target() and (
            self.h_left+self.h_hidden<=max(.4,true_h_slots)+.65 or
            (self.left<base_t+220 and self.h_payload>=max(2,self.cap//65-2))):
            self.final = True
            return self.finish()
        a = self.drop_for_halvine()
        if a:
            return a
        if self.mass>self.cap-39 or (self.probably_vent and self.mass>self.cap-24):
            return self.return_home()
        if self.SORT_LOADS and self.recall and 82<=self.y<=98 and self.value>=730 and self.mass>.47*self.cap and (
            self.left>base_t+555 and self.totfuel>80 and self.h_hidden>=3.8 and
            np.sum((Y>=82)&(Y<=97)&(self.o==1))<2 and np.sum((Y>=82)&(Y<=97)&(self.o==6))<4):
            return self.return_home()
        if self.probably_vent:
            self.phase = 'vent'
        if self.phase=='vent':
            a = self.seek(78,81,(0,1,0,0,0,0,0),4.2)
            if a:
                return a
            a = self.seek(44,81,(0,1,.22,.27,.9,.78,1),1.65)
            if a:
                return a
        elif self.exhausted_core and self.y<72:
            a = self.seek(44,69,(0,0,.20,.25,.9,.78,1),1.0)
            if a:
                return a
            else:
                return self.finish()
        else:
            a = self.seek(78,117,(0,1,0,0,.02,.014,.63),2.7)
            if a:
                return a
            if self.y>=80 and not self.recall:
                return self.finish()
        if self.mass>0:
            return self.return_home()
        if self.y<70:
            a = self.seek(44,69,(0,1,.11,.16,.85,.7,1),1.15)
            if a:
                return a
        if self.recall and self.y>70 and self.left>min(650,base_t)+330:
            return self.return_home() if self.totfuel<95 or self.hp<=self.danger else self.finish()
        return self.finish()

    def action_ticks(self, action):
        kind = action['type']
        if kind=='buy':
            return 2 if action['item'] in ('repair','refuel') else action.get('qty',1)
        if kind=='use':
            return C.USE_TICKS[C.ITEMS.index(action['item'])]
        if kind=='scan':
            return C.SCAN_TICKS
        if kind=='sell':
            return C.SELL_TICKS
        if kind=='switch_bit':
            return C.SWITCH_TICKS
        return 1

    def last_step(self):
        cost = self.move_cost()
        opts = [(cost[j]+.1*(119-Y[j]),d,j) for j,d in NEIGH[self.p]
                if cost[j]<MAX and self.fuel>=self.fuel_hi[j]+(self.lift if d=='U' else 0)
                and self.tick_cost[j]+(self.mass//400 if d=='U' else 0)<=self.left]
        return {'type':'moves','seq':min(opts)[1]} if opts else {'type':'end_run'}

    def act(self, obs):
        self.read(obs)
        action = self.decide()
        if not action and self.shield>=3 and not self.s['at_base']:
            action = self.finish()
        if not action and self.s['at_base'] and not self.final:
            action = self.seek(3,69,(0,1,1,1,1,1,1),1.0)
            if not action and self.shield>=3:
                action = self.finish()
        if not action:
            # Recovery from a capacity block or narrow resource margin.
            if self.cells and self.fuel<self.s['fuel_cap'] and HEAT[self.p]<=self.shield:
                action = self.use('fuel_cell')
            elif self.recall and not self.s['at_base'] and HEAT[self.p]<=self.shield:
                action = self.use('recall')
            elif self.mass:
                action = self.jettison()
            elif self.scan_ok():
                action = self.scan()
            else:
                action = self.last_step()
        if action['type']!='moves' and self.action_ticks(action)>self.left:
            action = self.last_step()
        self.last_action = action
        return action


def make_policy():
    return Policy()
