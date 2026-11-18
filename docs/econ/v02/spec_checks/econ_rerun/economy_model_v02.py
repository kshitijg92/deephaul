"""Extension of the local v0 trip model, not an engine or an optimality bound.

Retains expected ore sources, terrain mixtures, discovery geometry and greedy
trip choice. Adds owned bit sets and base switches, armour, persistent entrances,
partial-load candidates, walk/recall, exact purchase/item/service ticks and cap
refill costs. Expected fresh-ground costs are rounded once per aggregate leg;
expected hazard damage is rounded before charging repair. These are proxy trips,
not legal seed replays. Final cargo still uses the inherited global core pool.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import ceil, comb
import contextlib
import io
import numpy as np
import econ_model_v01 as old
from v02_constants import *

Source, world_sources, DEEP_POOL = old.Source, old.world_sources, old.DEEP_POOL
MASS, PRIOR_P, PRIOR_B, PRIOR_X = old.MASS, old.PRIOR_P, old.PRIOR_B, old.PRIOR_X
KR, DETOUR, path_len, band_of, sale, draw_rules = old.KR, old.DETOUR, old.path_len, old.band_of, old.sale, old.draw_rules
DISC_SCAN, DISC_BLIND = {}, {}
LINES = ('hold', 'tank', 'scanner', 'hull', 'shield')
PAID_BITS = ('frazil', 'seam', 'metered')


def init_discovery():
    # Reuse the original Monte Carlo geometry exactly, without its D1 labels.
    with contextlib.redirect_stdout(io.StringIO()):
        old.fog_discovery(np.random.default_rng(20261117))
    DISC_SCAN.update(old.DISC_SCAN)
    DISC_BLIND.update(old.DISC_BLIND)


def rules(seed):
    return draw_rules(np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, 0]))))


@lru_cache(maxsize=1024)
def terrain_costs(burn_tuple):
    burns = dict(zip(TERRAINS, burn_tuple))
    costs = {}
    prefixes = {}
    for bit in BITS:
        cs = {band: (sum(p * bit_fuel(bit, t, burns[t]) for t, p in mix.items()),
                     sum(p * bit_ticks(bit, t) for t, p in mix.items()))
              for band, mix in BAND_MIX.items()}
        costs[bit] = cs
        fs, ts = [0.], [0.]
        for y in range(1, FLOOR):
            # Keel gap rows are rock, not free; lateral detours are additional.
            f, t = (bit_fuel(bit, 'rock', burns['rock']), bit_ticks(bit, 'rock')) if y in KR else cs[band_of(y)]
            fs.append(fs[-1] + f)
            ts.append(ts[-1] + t)
        prefixes[bit] = (fs, ts)
    return costs, prefixes


@dataclass(frozen=True)
class Plan:
    hold: int = 0
    tank: int = 0
    scanner: int = 0
    hull: int = 0
    shield: int = 2
    mask: int = 0
    recall: bool = False
    reverse: bool = False


class Sim:
    def __init__(self, prices, burn, extra, *, fog=True, scan=True, belief='true', sources=None, info='normal'):
        self.p, self.burn, self.x = prices, burn, extra
        self.fog, self.scan, self.belief_mode, self.info = fog, scan, belief, info
        self.t = dict.fromkeys(UPGRADES, 0)
        self.owned, self.bit = {'stock'}, 'stock'
        self.credits, self.fuel, self.hp = START_CREDITS, START_FUEL, START_HULL
        self.tick = self.shaft = self.spent = self.trips = self.scans = self.switches = 0
        self.receipts = self.operating = 0
        self.sold, self.known = dict.fromkeys(ORES, 0), set()
        self.src = sources() if sources else world_sources()
        self.log, self.purchases = [], []
        self.fail = None
        self.costs, self.prefix = terrain_costs(tuple(burn[t] for t in TERRAINS))
        self.recall_allowed = False

    def v(self, line):
        return UPGRADES[line][self.t[line]][0]

    def hit(self, raw, gas=False):
        return damage(raw, self.t['hull'], gas=gas, shield_tier=self.t['shield'])

    def b(self, ore):
        if self.belief_mode == 'true' or ore in self.known:
            return self.p[ore]
        if self.belief_mode == 'assay' and self.scan:
            lo, hi = ORES[ore][2]
            a, z = assay_interval(self.p[ore], lo, hi, SCANNER[self.t['scanner']][4])
            return (a+z)/2
        return PRIOR_P[ore]

    def switch(self, bit, at_base=True):
        if not at_base or bit not in self.owned or bit == self.bit:
            return False
        self.tick += BIT_SWITCH_TICKS
        self.bit = bit
        self.switches += 1
        return True

    def buy_bit(self, bit, at_base=True):
        price = BITS[bit][0]
        if not at_base or bit in self.owned or self.credits < price:
            return False
        self.credits -= price
        self.spent += price
        self.tick += BIT_BUY_TICKS
        self.bit = bit
        self.owned.add(bit)
        self.purchases.append((f'bit:{bit}', self.tick, price))
        return True

    def buy(self, line, tier):
        if tier <= self.t[line]:
            return False
        c = sum(UPGRADES[line][k][1] for k in range(self.t[line]+1, tier+1))
        if self.credits < c:
            return False
        for k in range(self.t[line]+1, tier+1):
            self.tick += 1
            self.purchases.append((f'{line}{k}', self.tick, UPGRADES[line][k][1]))
        self.credits -= c
        self.spent += c
        self.t[line] = tier
        return True

    def discovery(self, s):
        if self.info == 'clair' or not s.vein or s.opened:
            return 0., 0, 0.
        tier = self.t['scanner']
        ring_scan = int(self.scan and self.info != 'nohaz' and s.y >= 18)
        if not self.fog:
            return 0., ring_scan, 0.
        if not self.scan:
            return DISC_BLIND[tier], 0, 0.
        scans, stub = DISC_SCAN[tier]
        return 0., ceil(scans) + ring_scan, stub

    def ring(self, s):
        if self.info != 'normal' or not s.vein or s.opened or s.y < 18:
            return 0, 0.
        q = ring_permille(self.x['gas_mult'], self.x['cave_mult']) / 1000
        q *= .5 if s.y < 46 else 1
        q *= SCANNER[self.t['scanner']][2] / 1000 if self.scan else 1
        hit = .6*self.hit(self.x['gas_dmg'], True) + .4*self.hit(self.x['cave_dmg'])
        k = max(1, ceil(.6*self.v('hull')/hit))
        abort = sum(comb(6,j)*q**j*(1-q)**(6-j) for j in range(k,7))
        return ceil(6*q*hit), abort

    def fresh_path(self, y, bit):
        ex = min(self.shaft, y)
        fs, ts = self.prefix[bit]
        f, t = path_len(ex)+fs[y]-fs[ex], path_len(ex)+ts[y]-ts[ex]
        for a,z in KEEL_BANDS:
            if ex < z < y:
                ff, tt = self.costs[bit][band_of(a-1)]
                f += DETOUR*ff
                t += DETOUR*tt
        return f,t

    def service(self, fuel, hp):
        # Full at departure; changing a cap never supplies these units for free.
        add_f, add_h = max(0,self.v('tank')-self.fuel), max(0,self.v('hull')-self.hp)
        return ceil(add_f/REFUEL_FU_PER_CR)+add_h*REPAIR_CR_PER_HP, 2*int(add_f>0)+2*int(add_h>0)

    def fills(self, s):
        # Partial loads around lift discontinuities, plus full-cap greedy load.
        caps = sorted({self.v('hold'), *[c for c in (79,119,159,199,239,319,399) if c < self.v('hold')]})
        seen = set()
        order = sorted(s.left,key=lambda o:-self.b(o)/MASS[o])
        for cap in caps:
            m, cargo = 0, {}
            for o in order:
                k = min(s.left[o], (cap-m)//MASS[o])
                if k:
                    cargo[o]=k
                    m+=k*MASS[o]
            key = tuple(cargo.items())
            if m and key not in seen:
                seen.add(key)
                yield cargo,m

    def best_trip(self, horizon, forced=None):
        best = None
        service_cr, service_t = self.service(0,0)
        for s in self.src:
            if forced and s.name != forced["source"]: continue
            if not any(s.left.values()): continue
            blind, scans, stub = self.discovery(s)
            hp, abort = self.ring(s)
            for bit in sorted(self.owned):
                if forced and bit != forced["bit"]: continue
                f0,t0 = self.fresh_path(s.y,bit)
                f,t = self.costs[bit][band_of(s.y)]
                lat = s.lateral+blind+stub
                f0 += lat*f if not s.opened else s.lateral
                t0 += lat*t if not s.opened else s.lateral
                f0 += scans*SCAN_FUEL
                t0 += scans*SCAN_TICKS
                switch_t = BIT_SWITCH_TICKS if bit != self.bit else 0
                fills = [(forced["cargo"], sum(MASS[o]*n for o,n in forced["cargo"].items()))] if forced else self.fills(s)
                for cargo,m in fills:
                    n = sum(cargo.values())
                    ff = f0+n*(1+s.overhead)*f
                    tt = t0+n*(1+s.overhead)*t
                    gross = sum(sale(self.b(o),k,self.sold[o]) for o,k in cargo.items())
                    for recall in ((False,True) if self.recall_allowed else (False,)):
                        if forced and recall != forced["recall"]: continue
                        fuel = ceil((ff + (0 if recall else s.lateral+path_len(s.y)+s.y*lift_fuel(m)))*(1+.5*abort))
                        ticks = ceil((tt + (20 if recall else s.lateral+path_len(s.y)+s.y*lift_ticks(m)))*(1+.5*abort))
                        cells = max(0,ceil((fuel-self.v('tank'))/FUEL_CELL_FU))
                        kits = max(0,ceil((hp+1-self.v('hull'))/KIT_HP))
                        if cells>3 or kits>3: continue
                        item_cr = cells*CONSUMABLES['fuel_cell'][0]+kits*CONSUMABLES['repair_kit'][0]+int(recall)*CONSUMABLES['recall'][0]
                        ticks += service_t+switch_t+2+2*cells+4*kits+int(recall)
                        if self.tick+ticks>horizon or item_cr+service_cr>self.credits: continue
                        # Compare operating cost including replacement of consumed resources;
                        # cash accounting below only charges actual services/items, once.
                        net = gross-ceil(max(0,fuel-cells*FUEL_CELL_FU)/REFUEL_FU_PER_CR)-item_cr-max(0,hp-kits*KIT_HP)*REPAIR_CR_PER_HP
                        rate = net/ticks
                        cand = (rate,s,cargo,m,fuel,ticks,hp,scans,cells,kits,recall,bit,item_cr,service_cr)
                        if best is None or rate>best[0]: best=cand
        return best

    def do_trip(self, b):
        _,s,cargo,m,fuel,ticks,hp,scans,cells,kits,recall,bit,item_cr,service_cr=b
        self.credits -= item_cr+service_cr
        self.operating += item_cr+service_cr
        self.fuel = self.v('tank')+cells*FUEL_CELL_FU-fuel
        self.hp = min(self.v('hull'),self.v('hull')+kits*KIT_HP-hp)
        assert self.fuel>=0 and self.hp>0 and self.credits>=0
        if bit != self.bit: self.switches+=1
        self.bit=bit
        for o,k in cargo.items():
            s.left[o]-=k
            g=sale(self.p[o],k,self.sold[o])
            self.sold[o]+=k
            self.credits+=g
            self.receipts+=g
            if self.belief_mode!='prior': self.known.add(o)
        self.tick+=ticks
        self.shaft=max(self.shaft,s.y)
        s.opened=True
        self.trips+=1
        self.scans+=scans
        self.log.append(dict(tick=self.tick,source=s.name,bit=bit,cargo=cargo,recall=recall,credits=self.credits))

    def final_descent(self, deep_fill=True, shield=None, budget=HAUL_TICKS, bit=None, cargo_override=None):
        bit=bit or self.bit
        sh=self.t['shield'] if shield is None else shield
        f,t=self.fresh_path(FLOOR-1,bit)
        f+=1; t+=1  # depot step
        haz=0.
        if self.info=='normal':
            fn=SCANNER[self.t['scanner']][2]/1000 if self.scan else 1
            for y in range(self.shaft+1,FLOOR):
                if band_of(y)=='vent': continue
                haz+=(gas_ppm(y,self.x['gas_mult'])*self.hit(self.x['gas_dmg'],True)+cave_ppm(y,self.x['cave_mult'])*self.hit(self.x['cave_dmg']))/1e6*fn
            if self.scan:
                scans=ceil((FLOOR-1-self.shaft)/SCANNER[self.t['scanner']][1])
                f+=scans*SCAN_FUEL; t+=scans*SCAN_TICKS
        heat=4*bit_ticks(bit,'vent')*self.hit(self.x['heat_rate']) if sh==2 else 0
        cargo={}; m=0
        if cargo_override is not None:
            cargo = dict(cargo_override)
            df,dt=self.costs[bit]["core"]
            f+=4*sum(cargo.values())*df; t+=4*sum(cargo.values())*dt
        elif deep_fill:
            df,dt=self.costs[bit]['core']
            for o in sorted(DEEP_POOL,key=lambda o:-self.b(o)/MASS[o]):
                for _ in range(DEEP_POOL[o]):
                    if m+MASS[o]>self.v('hold') or self.tick+t+4*dt>budget-24: break
                    cargo[o]=cargo.get(o,0)+1; m+=MASS[o]
                    f+=4*df; t+=4*dt
        return ceil(f),ceil(t),heat,ceil(haz),cargo

    def depot_value(self,cargo):
        return sum(sale(self.p[o],n) for o,n in cargo.items())


def heat_kits(cap, row_ticks, rate, reserve=0):
    """Exact four-row gate with heat-before-kit-effect. Return minimum <=3 kits."""
    states={(0,cap)}
    for row in range(4):
        new=set()
        for used,hp in states:
            choices=[(used,hp)]
            for _ in range(3-used):
                k,h=choices[-1]
                if h-3*rate<=0: break
                choices.append((k+1,min(cap,h-3*rate+KIT_HP)))
            for k,h in choices:
                h-=row_ticks*rate
                if h>0: new.add((k,h))
        states=new
    return min((k for k,h in states if h>reserve),default=99)


def finish(S, budget, *, deep=True, commit=False, cargo_override=None):
    # Same fixed target shield is bought at the end unless S3/4 was bought early.
    g=sum(UPGRADES['shield'][k][1] for k in range(S.t['shield']+1,3))
    gt=max(0,2-S.t['shield'])
    service_cr,service_t=S.service(0,0)
    best=None
    for bit in sorted(S.owned):
        for fill in ((True,) if cargo_override is not None else ((True,False) if deep else (False,))):
            f,t,heat,haz,cargo=S.final_descent(fill,shield=max(2,S.t['shield']),budget=budget,bit=bit,cargo_override=cargo_override)
            cells=max(0,ceil((f-S.v('tank'))/FUEL_CELL_FU))
            rate=S.hit(S.x['heat_rate'])
            kits=heat_kits(S.v('hull'),bit_ticks(bit,'vent'),rate,haz+10) if max(2,S.t['shield'])==2 else max(0,ceil((haz+11-S.v('hull'))/KIT_HP))
            cost=g+service_cr+cells*CONSUMABLES['fuel_cell'][0]+kits*CONSUMABLES['repair_kit'][0]
            ticks=t+gt+service_t+2*cells+4*kits+(BIT_SWITCH_TICKS if bit!=S.bit else 0)
            if cells>3 or kits>3 or cost>S.credits or S.tick+ticks>budget: continue
            h=S.credits-cost+S.depot_value(cargo)
            cand=(h,-ticks,bit,cost,ticks,cells,kits,cargo)
            if best is None or cand[:2]>best[:2]: best=cand
    if best is None: return None
    if commit:
        h,_,bit,cost,ticks,cells,kits,cargo=best
        before=S.tick
        if g: S.buy('shield',2)
        S.tick=before+ticks
        S.credits-=cost-g
        S.operating+=cost-g
        S.credits+=S.depot_value(cargo)
        S.receipts+=S.depot_value(cargo)
        if bit!=S.bit: S.switches+=1
        S.bit=bit
        S.log.append(dict(tick=S.tick,final=True,bit=bit,cells=cells,kits=kits,cargo=cargo,haul=h))
    return best


def run(P,B,X,plan=Plan(),*,fog=True,scan=True,belief='true',sprint=False,sources=None,info='normal',tick_budget=None):
    budget=tick_budget or (SPRINT_TICKS if sprint else HAUL_TICKS)
    S=Sim(P,B,X,fog=fog,scan=scan,belief=belief,sources=sources,info=info)
    S.recall_allowed=plan.recall
    targets=[(l,getattr(plan,l)) for l in LINES if getattr(plan,l)>0 and (l!='shield' or plan.shield>2) and (l!='scanner' or scan)]
    if plan.reverse: targets=sorted(targets,key=lambda v:('tank','scanner','hull','hold','shield').index(v[0]))
    pending=[('bit',b) for i,b in enumerate(PAID_BITS) if plan.mask&(1<<i)]+targets
    while True:
        for l,v in pending:
            if l=='bit':
                if v in S.owned: continue
                c=BITS[v][0]
            else:
                if S.t[l]>=v: continue
                c=sum(UPGRADES[l][k][1] for k in range(S.t[l]+1,v+1))
            reserve=50 if S.tick<budget*.45 else GATE_KIT+220
            if S.credits<c+reserve: break
            S.buy_bit(v) if l=='bit' else S.buy(l,v)
        if sprint and finish(S,budget,deep=False): break
        final_ticks=min(S.final_descent(False,shield=2,bit=b)[1] for b in S.owned)
        b=S.best_trip(budget-final_ticks-32)
        if b is None or b[0]<=0: break
        S.do_trip(b)
    result=finish(S,budget,deep=not sprint,commit=True)
    if result is None: S.fail='unfunded_or_out_of_time'
    h=0 if result is None else result[0]
    assert abs(S.credits-(START_CREDITS+S.receipts-S.spent-S.operating))<1e-6
    return S,S.tick,h,plan


def best_run(P,B,X,*,plan=None,candidates=None,search_rounds=2,**kw):
    if plan is not None: return run(P,B,X,plan,**kw)
    cache={}
    sprint=kw.get('sprint',False)
    def key(r): return (-r[1],r[2]) if sprint and r[2]>0 else ((-1e9,0) if sprint else (r[2],-r[1]))
    def evaluate(p):
        if p not in cache: cache[p]=run(P,B,X,p,**kw)
        return cache[p]
    # Every tier and every owned-bit subset is reachable. Coordinate search is
    # deliberately labelled heuristic: it is not an exhaustive strategy solver.
    starts=[Plan(hold=h,tank=t,mask=m) for h in (0,2,3) for t in (0,1,3) for m in (0,1,2,4)]
    starts += [Plan(hold=2,scanner=3,mask=4),Plan(hold=2,tank=3,scanner=3,mask=2)]
    starts+=list(candidates or [])
    best=max((evaluate(p) for p in starts),key=key)
    for _ in range(search_rounds):
        previous=best[3]
        for attr,vals in [('mask',range(8)),('hold',range(5)),('tank',range(5)),('scanner',range(5) if kw.get('scan',True) else [0]),('hull',range(5)),('shield',range(2,5)),('recall',[False,True]),('reverse',[False,True])]:
            d=vars(best[3]).copy()
            trials=[]
            for v in vals:
                trials.append(evaluate(Plan(**(d|{attr:v}))))
            best=max([best]+trials,key=key)
        if previous==best[3]: break
    return best


if not DISC_SCAN: init_discovery()
