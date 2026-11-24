"""Common-world route options, finite-particle lookahead and risk integration."""
from copy import copy
from dataclasses import dataclass, replace
from frp_belief import ConditionalPanel, DiagnosticBelief
from heapq import heappop, heappush
from functools import lru_cache
import json
from math import ceil

import numpy as np

from dh_api import public_rules as R
from dh_api.constants import REFUEL_FU_PER_CREDIT, REPAIR_CREDITS_PER_HP
from dh_api.local_preview import plan_path
from frp_model import Model, OFFSETS, rig_state, safe_prefix, sale, sealed_grid
from frp_sampler import SCATTER, SPECS, VENT_PRIOR
from trip_kernel import complete, propose


def band_rows(name, spec=SPECS[0]):
    """Rows of a named vein band of the published (dense) spec."""
    return next(row[1] for row in spec if row[0]==name)


def province_bands(vent_prob):
    """Public vein and scatter rows of each province, weighted by its probability.

    Yields (weight, spec, scatter rates); provinces of zero weight are skipped.
    """
    for vent,weight in ((0,1-vent_prob),(1,vent_prob)):
        if weight>0:
            yield weight,SPECS[vent],SCATTER[vent]


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":")).encode()


def choose_continuation(payoffs):
    """Rows are executable shared policies; columns are equally weighted worlds."""
    return int(np.argmax(np.mean(payoffs,axis=1)))


def survival_dp(hull, kits, capacity, steps, margins=None, guard=None):
    """Integrate integer damage, retaining additional travel costs on fall branches.

    Each resource key records the fuel, ticks and calls spent recovering from
    previous cave-ins. Without a displaced rig this reduces to the hull/kit DP.
    """
    start=np.zeros((kits+1,capacity+1))
    start[kits,hull]=1.
    states={(0,0,0):start}
    for gas,cave,gdamage,cdamage,heat,kit_heat,*displaced in steps:
        if guard:
            guard()
        after={}
        for used,dist in states.items():
            ready=dist.copy()
            threshold=max(gdamage,cdamage)+heat
            h=np.arange(1,min(capacity,threshold+kit_heat+1))
            for n in range(1,kits+1):
                ready[n,h]-=dist[n,h]
                ok=h[h>kit_heat]
                np.add.at(ready[n-1],np.minimum(capacity,ok-kit_heat+R.KIT_HP),dist[n,ok])
            for chance,loss,extra in ((1-gas-cave,heat,()),(gas,heat+gdamage,()),
                                      (cave,heat+cdamage,displaced)):
                if not chance or loss>=capacity:
                    continue
                key=tuple(a+b for a,b in zip(used,extra)) if extra else used
                if margins and any(v>limit for v,limit in zip(key,margins)):
                    continue
                if key not in after:
                    after[key]=np.zeros_like(dist)
                after[key][:,1:capacity-loss+1]+=chance*ready[:,1+loss:]
        states=after
    return float(sum(a.sum() for a in states.values()))


def routes(view, cost):
    """One public weighted graph for all sites; store predecessor directions."""
    p,r = R.profile(view.profile),view.rig
    h,w = cost.shape
    costs = np.pad(cost.astype(float),1,constant_values=np.inf).ravel().tolist()
    width = w+2
    src = (r.y+1)*width+r.x+1
    dist,prev = [float("inf")]*len(costs),[""]*len(costs)
    dist[src] = 0.
    queue = [(0.,src)]
    lift = R.lift_fuel(R.cargo_mass(r.cargo))
    edges = ((width,"D",0),(-1,"L",0),(1,"R",0),(-width,"U",lift))
    while queue:
        d,i = heappop(queue)
        if d!=dist[i]:
            continue
        for di,c,extra in edges:
            j = i+di
            v = d+costs[j]+extra
            if v<dist[j]:
                prev[j],dist[j] = c,v
                heappush(queue,(v,j))
    def path(x,y):
        i = (y+1)*width+x+1
        if dist[i]==float("inf"):
            return ""
        out = []
        while i!=src:
            c = prev[i]
            dx,dy = OFFSETS[c]
            i -= dx+dy*width
            out.append(c)
        return "".join(reversed(out))
    return np.asarray(dist).reshape(h+2,w+2)[1:-1,1:-1],path


@dataclass
class Option:
    kind: str
    action: dict
    seq: str = ""
    target: tuple = ()
    sense: bool = False
    rank: float = 0.
    tape: tuple = ()


def site_options(view, worlds, cfg, action_set):
    p,r,k = R.profile(view.profile),view.rig,view.know
    y,x = np.indices(k.terrain_k.shape)
    t = k.terrain_k
    burns = (np.array(k.burn_lo)+k.burn_hi)//2
    fu = np.array([1,1,*[R.dig_fuel(int(b),i+2,r.bit_active) for i,b in enumerate(burns)],
                   R.dig_fuel(int(burns[0]),8,r.bit_active),1,1,1])
    cost = np.mean([fu[w.terrain] for w in worlds],axis=0)
    risk = np.mean([w.hazard!=0 for w in worlds],axis=0)
    cost = cost+risk*p.item_price[1]/R.KIT_HP*R.GAS_DMG_RANGE[1]
    for rows in p.keel_rows:
        gap = np.mean([w.terrain[list(rows)]!=9 for w in worlds],axis=0)
        cost[list(rows)] += np.where(gap>0,1/np.maximum(gap,.001)-1,1e4)
    for lo,hi,lv in p.heat_bands:
        if lv>r.tiers[3]+1:
            cost[lo:hi+1] = np.inf
    cost[t==9] = np.inf
    cost[sealed_grid(k.ore_k,r.tiers[3],p)] = np.inf
    mass,hold = R.cargo_mass(r.cargo),p.tier_value[2][r.tiers[2]]
    masses = np.array((0,*R.ORE_MASS))
    cost[masses[k.ore_k]+mass>hold] = np.inf
    dist,path = routes(view,cost)
    expected = np.mean([np.array((0,*w.price))[w.ore] for w in worlds],axis=0)
    projected = np.pad(expected,1)
    nearby = np.mean([projected[i:i+view.height,j:j+view.width] for i,j in
                      ((0,1),(2,1),(1,0),(1,2))],axis=0)
    back_x = int(np.clip(r.x,*p.base_x))
    home = path(back_x,0)
    at_base = r.y==0 and p.base_x[0]<=r.x<=p.base_x[1]
    back = len(home) if not at_base else 0
    reserve_fu = y*(1+R.lift_fuel(hold)) + np.maximum(0,p.base_x[0]-x)+np.maximum(0,x-p.base_x[1])
    total_fuel = r.fuel+r.items[0]*R.CELL_FU
    affordable = (dist+reserve_fu <= total_fuel) | (r.items[3]>0)
    distance = np.abs(y-r.y)+np.abs(x-r.x)
    site = (expected + nearby)/(1+dist+np.maximum(0,back+y)/(1+hold/np.mean(R.ORE_MASS)))
    site[(distance==0)|~affordable|(y>=p.depot_row)] = 0
    options = []
    def add(kind,seq,target,rank,sense=False):
        batch = safe_prefix(view,seq,action_set)
        if batch:
            options.append(Option(kind,{"type":"moves","seq":batch},seq,target,sense,float(rank)))
    for _ in range(4):
        iy,ix = np.unravel_index(site.argmax(),site.shape)
        if site[iy,ix]<=0:
            break
        target = (int(ix),int(iy))
        add("mine" if t[iy,ix] else "frontier",path(*target),target,site[iy,ix])
        site[max(0,iy-2):iy+3,max(0,ix-2):ix+3] = 0
    if not at_base and home:
        add("return",home,(back_x,0),0.)
        if r.items[3]:
            options.append(Option("recall",{"type":"use","item":"recall"}))
    depot_x = int(np.argmin(dist[-1]))
    descent = path(depot_x,p.depot_row)
    if descent:
        add("arrival",descent,(depot_x,p.depot_row),0.)
    for _,_,level in p.heat_bands:
        if level!=r.tiers[3]+1 or k.heat_rate_seen>=0:
            continue
        hot_mask = np.array([R.heat_level(yy,p)==level for yy in range(p.height)])[:,None]
        target_cost = np.where(hot_mask,dist,np.inf)
        iy,ix = np.unravel_index(target_cost.argmin(),target_cost.shape)
        if np.isfinite(target_cost[iy,ix]):
            add("heat_probe",path(int(ix),int(iy)),(int(ix),int(iy)),0.,True)
    if cfg.get("scan_policy","voi")=="voi" and r.fuel>=R.SCAN_FUEL and view.tick+R.SCAN_TICKS<view.tick_budget:
        rad = R.SCAN_R[r.tiers[4]]
        uncertainty = expected*(t==0)+risk*(1-risk)*p.item_price[1]/(1+k.hz_tot)
        padded = np.pad(uncertainty,rad)
        cumulative = np.pad(np.cumsum(padded,axis=1),((0,0),(1,0)))
        gain = np.zeros_like(expected)
        area = 0
        for dy in range(-rad,rad+1):
            dx = int(np.sqrt(rad*rad-dy*dy))
            row = cumulative[rad+dy:rad+dy+p.height]
            gain += row[:,rad+dx+1:rad+dx+1+p.width]-row[:,rad-dx:rad-dx+p.width]
            area += 2*dx+1
        gain /= area
        options.append(Option("scan",{"type":"scan"},target=(r.x,r.y),sense=True,
                              rank=float(gain[r.y,r.x]/R.SCAN_TICKS)))
        score = np.where(affordable & (distance>0),gain/(R.SCAN_TICKS+dist),0)
        cy,cx = np.unravel_index(score.argmax(),score.shape)
        seq = safe_prefix(view,path(int(cx),int(cy)),action_set)
        if seq:
            ys,xs = route_cells(r.x,r.y,seq)
            cy,cx = int(ys[-1]),int(xs[-1])
            add("move_scan",seq,(cx,cy),gain[cy,cx]/(R.SCAN_TICKS+dist[cy,cx]),True)
    for d,(dx,dy) in OFFSETS.items():
        nx,ny = r.x+dx,r.y+dy
        if 0<=nx<p.width and 0<=ny<p.height:
            tile = int(t[ny,nx])
            if 2<=tile<=8 and k.burn_lo[R.burn_slot(tile)]!=k.burn_hi[R.burn_slot(tile)]:
                add("burn_probe",d,(nx,ny),0.,True)
                break
    return options,home,descent,at_base,back,expected


@lru_cache(maxsize=512)
def route_cells(x,y,seq):
    xs,ys = [],[]
    for c in seq:
        dx,dy = OFFSETS[c]
        x,y=x+dx,y+dy
        xs.append(x)
        ys.append(y)
    return np.asarray(ys,dtype=int),np.asarray(xs,dtype=int)


def service_options(view,at_base):
    p,r = R.profile(view.profile),view.rig
    options = []
    def add(kind,a,sense=False):
        options.append(Option(kind,a,sense=sense))
    if at_base:
        if any(r.cargo):
            add("sell",{"type":"sell"})
            for i,n in enumerate(r.cargo):
                if n and view.know.price_lo[i]!=view.know.price_hi[i]:
                    add("price_probe",{"type":"sell","items":{R.ORE_GLYPHS[i]:1}},True)
                    break
        for i,name in enumerate(R.LINES):
            t = r.tiers[i]+1
            if t<len(p.tier_price[i]) and p.tier_price[i][t]<=r.credits:
                add(name,{"type":"buy","item":name})
        for i,name in enumerate(R.BITS):
            if i==r.bit_active:
                continue
            if r.bits_owned & (1<<i):
                add(name,{"type":"switch_bit","bit":name})
            elif 0<=p.bit_price[i]<=r.credits:
                add(name,{"type":"buy","item":name})
        for i,name in enumerate(R.ITEMS):
            if r.items[i]<p.item_max[i] and p.item_price[i]<=r.credits:
                add(name,{"type":"buy","item":name})
        missing = min(5*r.credits,p.tier_value[0][r.tiers[0]]-r.fuel)
        if missing:
            add("refuel",{"type":"buy","item":"refuel","qty":missing})
        missing = min(r.credits//2,p.tier_value[1][r.tiers[1]]-r.hull)
        if missing:
            add("repair",{"type":"buy","item":"repair","qty":missing})
    if r.items[0] and r.fuel<p.tier_value[0][r.tiers[0]]:
        add("use_cell",{"type":"use","item":"fuel_cell"})
    if r.items[1] and r.hull<p.tier_value[1][r.tiers[1]]:
        add("use_kit",{"type":"use","item":"repair_kit"})
    return options


def route_summary(view,world,seq):
    r = view.rig
    ys,xs = route_cells(r.x,r.y,seq)
    t = world.terrain[ys,xs]
    solid = (t>=2)&(t<=8)
    rates = (1,1,*[R.dig_fuel(b,i+2,r.bit_active) for i,b in enumerate(world.burn)],
             R.dig_fuel(world.burn[0],8,r.bit_active),1,1,1)
    upward = seq.count("U")
    fu = int(np.array(rates)[t].sum()) + upward*R.lift_fuel(R.cargo_mass(r.cargo))
    ticks = int(np.array([1,1,*R.BIT_TICKS[r.bit_active],R.BIT_TICKS[r.bit_active][0],1,1,1])[t].sum())
    ore = world.ore[ys,xs]
    cargo = np.bincount(ore,minlength=7)[1:]
    return fu,ticks,cargo,bool(np.any(t==9))


def route_survival(view,seq,belief,rule_sample=None,geometry_sample=None,margins=None,guard=None):
    if not seq:
        return 1.
    from frp_belief import probabilities, hazard_evidence
    d,r = belief.data,view.rig
    p = R.profile(view.profile)
    ys,xs = route_cells(r.x,r.y,seq)
    pg = np.zeros(len(ys))
    pc = pg.copy()
    samples = ([(geometry_sample,1.)] if geometry_sample is not None else
               zip(belief.particles,belief.weights))
    if isinstance(belief,DiagnosticBelief):
        hz = belief.hazard[ys,xs]
        pg,pc = hz==1,hz==2
        samples = ()
    for q,w in samples:
        geom = q.geometry
        gas,cave = probabilities(geom.terrain,geom.ore,geom.ring,q.multipliers)
        g,c = gas[ys,xs],cave[ys,xs]
        tot = g+c
        _,post = hazard_evidence(g,c,d.lh[ys,xs],d.lc[ys,xs],d.exposure[ys,xs])
        ratio = np.divide(g,tot,out=np.zeros_like(g),where=tot>0)
        pg += w*np.where(d.changed[ys,xs],0,ratio*post)
        pc += w*np.where(d.changed[ys,xs],0,(1-ratio)*post)
    gas,cave = view.know.dmg_seen
    gas = gas if gas>=0 else sum(R.GAS_DMG_RANGE)//2
    cave = cave if cave>=0 else sum(R.CAVE_DMG_RANGE)//2
    if rule_sample is not None:
        gas,cave = rule_sample.gas_dmg,rule_sample.cave_dmg
    ha = r.tiers[1]
    heat_rate = rule_sample.heat_rate if rule_sample is not None else view.know.heat_rate_seen
    heat_rate = R.armour(heat_rate if heat_rate>=0 else sum(R.HEAT_RATE_RANGE)//2,ha)
    steps = []
    seen = set()
    previous_y=r.y
    terrain=rule_sample.terrain if rule_sample is not None else view.know.terrain_k
    mass=R.cargo_mass(r.cargo)
    capacity=p.tier_value[2][r.tiers[2]]
    for index,(y,x,g,c) in enumerate(zip(ys,xs,pg,pc)):
        tile = int(terrain[y,x])
        if (y,x) in seen:
            tile,g,c=1,0.,0.
        dig_ticks=R.dig_ticks(tile,r.bit_active) if 2<=tile<=8 else 1
        if seq[index]=="U":
            dig_ticks+=R.lift_ticks(mass)
        if rule_sample is not None and (y,x) not in seen:
            ore=int(rule_sample.ore[y,x])
            if ore:
                mass=min(capacity,mass+R.ORE_MASS[ore-1])
        seen.add((y,x))
        hot = heat_rate if R.heat_level(y,p)>r.tiers[3] else 0
        fall = distance = 0
        for fy in range(y+1,min(p.depot_row,y+1+R.FALL_MAX)):
            if terrain[fy,x]!=1 and (fy,x) not in seen or R.heat_level(fy,p)>r.tiers[3]+1:
                break
            distance+=1
            fall += R.armour(R.FALL_DMG,ha) + heat_rate*(R.heat_level(fy,p)>r.tiers[3])
            # Rejoin upwards before resuming the original suffix.
            fall += (1+R.lift_ticks(mass))*heat_rate*(R.heat_level(fy-1,p)>r.tiers[3])
        if g or c or hot:
            extra=()
            if margins and c:
                fuel=distance*(1+R.lift_fuel(mass))
                rejoin_ticks=distance*(2+R.lift_ticks(mass))
                # Re-dig only rubble the remaining route actually visits.
                for ry in range(y-1,max(0,y-1-R.RUBBLE_MAX),-1):
                    if terrain[ry,x]!=1 and (ry,x) not in seen:
                        break
                    if np.any((ys[index+1:]==ry)&(xs[index+1:]==x)):
                        fuel+=R.dig_fuel(view.know.burn_hi[0],8,r.bit_active)-1
                        rejoin_ticks+=R.dig_ticks(8,r.bit_active)-1
                extra=(fuel,rejoin_ticks,int(distance>0))
            steps.append((g,c,R.armour(R.gas_after_shield(gas,r.tiers[3]),ha),
                          R.armour(cave,ha)+fall,dig_ticks*hot,R.USE_TICKS[1]*heat_rate*(R.heat_level(previous_y,p)>r.tiers[3]),*extra))
        previous_y=y
    return survival_dp(r.hull,r.items[1],p.tier_value[1][ha],steps,margins,guard)


def _strategies(view,worlds,config,action_set,belief):
    opts,home,descent,base,back,expected = site_options(view,worlds,config,action_set)
    p,r,k = R.profile(view.profile),view.rig,view.know
    opts.extend(service_options(view,base))
    mass,hold = R.cargo_mass(r.cargo),p.tier_value[2][r.tiers[2]]
    cap,hcap = p.tier_value[0][r.tiers[0]],p.tier_value[1][r.tiers[1]]
    gate = R.mandatory_shield_tier(p)
    shield_cost = sum(p.tier_price[3][r.tiers[3]+1:gate+1])
    gate_heat = sum((hi-lo+1)*R.dig_ticks(6,r.bit_active) for lo,hi,lv in p.heat_bands if lv>gate)
    heat = k.heat_rate_seen if k.heat_rate_seen>=0 else sum(R.HEAT_RATE_RANGE)//2
    extra_shield = p.tier_price[3][gate+1] if gate+1<len(p.tier_price[3]) else 0
    shield_insurance = extra_shield if gate_heat*R.armour(heat,r.tiers[1])>=r.hull else 0
    if r.tiers[3]>gate:
        shield_insurance = 0
    depth = p.depot_row-r.y
    remaining = view.tick_budget-view.tick
    descent_ticks = max(depth,len(descent))*np.mean(R.BIT_TICKS[r.bit_active])
    left = view.call_cap-view.calls
    price = np.mean([w.price for w in worlds],axis=0)
    cargo_value = float(np.dot(price,r.cargo))
    median_burn = np.mean([w.burn for w in worlds],axis=0)
    # Feasibility reserve is computed on today's corridors, equipment and rule supports.
    deep_fu = int(depth*np.mean([R.dig_fuel(int(b),i+2,r.bit_active) for i,b in enumerate(median_burn)]))
    descent_fu = int(np.mean([route_summary(view,w,descent)[0] for w in worlds])) if descent else deep_fu
    cells = max(0,ceil((descent_fu-r.fuel)/R.CELL_FU)-r.items[0])
    funding = shield_cost+shield_insurance+p.item_price[0]*cells
    can_finish = bool(descent and r.tiers[3]>=gate and cells==0 and not shield_insurance)
    best_mine = max((o.rank for o in opts if o.kind in ("frontier","mine")),default=0.)
    # Screen by incremental trip return, including how many remaining trips can use an investment.
    earn_rate = max(.1,best_mine)
    trips_left = min(config["max_trips"],max(0,remaining-descent_ticks)/max(1,2*back+hold/15))
    fund_ready = r.credits+cargo_value>=funding and remaining>=descent_ticks
    # The candidate generators below rank the public programs for expensive paired scoring.
    for o in opts:
        kind = o.kind
        if kind in ("mine","frontier"):
            room = (hold-mass)/hold
            fu,ticks,counts,blocked = route_summary(view,worlds[0],o.seq)
            dest_y = o.target[1]
            ret = (1+R.lift_fuel(hold))*(dest_y+max(0,p.base_x[0]-o.target[0],o.target[0]-p.base_x[1]))
            possible = fu+ret<=r.fuel+r.items[0]*R.CELL_FU or r.items[3]
            o.rank = (o.rank*(.15+.85*room) if possible else -1000)
            if remaining<ticks+dest_y+descent_ticks or left<=config["call_reserve"]+len(o.seq)//R.MOVES_MAX:
                o.rank -= 100
        elif kind in ("return","recall"):
            lift = R.lift_fuel(mass)
            travel = back*(1+lift)
            rate = (cargo_value/hold)*mass/(back+hold/np.mean(R.ORE_MASS))
            o.rank = rate*mass/hold + (10 if r.fuel<=travel+max(k.burn_hi) or mass+min(R.ORE_MASS)>hold else 0)
            if r.hull<max(R.GAS_DMG_RANGE) and not r.items[1]:
                o.rank += cargo_value/max(1,back*p.item_price[1]/R.KIT_HP)
            if not any(r.cargo):
                o.rank -= .1
            if kind=="recall":
                o.rank += (back-R.USE_TICKS[3])*earn_rate/p.item_price[3]-1
            if not base and r.y==0:
                o.rank += 1
        elif kind=="arrival":
            o.rank = (1+best_mine if can_finish else -2) + (10 if remaining<2*descent_ticks and can_finish else 0)
            if not base and can_finish:
                o.rank += cargo_value/max(1,back)
        elif kind in ("scan","move_scan"):
            continue
        elif kind in ("burn_probe","heat_probe","price_probe"):
            o.rank = max(0,(funding-r.credits)/max(1,funding))/(1+len(o.seq))
        elif kind=="sell":
            o.rank = cargo_value/(R.SELL_TICKS+1)
        elif kind=="refuel":
            o.rank = (cap-r.fuel)/max(1,cap)*(3+best_mine)
            if r.fuel<min(descent_fu,cap) and can_finish:
                o.rank += 2
        elif kind=="repair":
            o.rank = (hcap-r.hull)/hcap*(4+best_mine)
        elif kind=="shield":
            service = ceil((cap-r.fuel)/5)+2*(hcap-r.hull)
            price_next = p.tier_price[3][r.tiers[3]+1]
            early = r.credits-price_next>=service and r.tiers[3]<gate
            residual = max(0,funding-r.credits-cargo_value)
            future = max(0,remaining-descent_ticks)*earn_rate
            o.rank = (best_mine+5 if fund_ready and r.tiers[3]<gate+(shield_insurance>0)
                      else best_mine+future/(future+residual+1) if early else -1)
        elif kind=="auger":
            fuel_gain = float(np.mean(median_burn)-np.mean(np.ceil(median_burn/2)))
            o.rank = fuel_gain*depth/(p.bit_price[3]/5) if r.bit_active!=3 else -1
        elif kind=="tank":
            price_t = p.tier_price[0][r.tiers[0]+1]
            o.rank = (p.tier_value[0][r.tiers[0]+1]-cap)/price_t*earn_rate if deep_fu>cap else -1
        elif kind=="hold":
            o.rank = ((p.tier_value[2][r.tiers[2]+1]-hold)*cargo_value*trips_left
                      /max(1,hold*p.tier_price[2][r.tiers[2]+1])-1)
        elif kind=="fuel_cell":
            o.rank = best_mine+3 if fund_ready and cells and r.tiers[3]>=gate else -.5
        elif kind=="repair_kit":
            o.rank = best_mine+1 if fund_ready and not r.items[1] and r.tiers[3]>=gate else -.5
        elif kind=="hull":
            o.rank = (hcap-r.hull)/hcap*earn_rate-1
        elif kind=="use_kit":
            o.rank = best_mine+4 if hcap-r.hull>=min(R.KIT_HP,r.hull) else -.5
        elif kind=="use_cell":
            o.rank = best_mine+5 if r.fuel<max(k.burn_hi)+back*(1+R.lift_fuel(mass)) else -.5
        else:
            o.rank = -1
    opts.sort(key=lambda o:(-o.rank,canonical(o.action)))
    return opts,home,descent


def kernel_options(worlds,view,action_set,config,ticket,guard):
    rs = rig_state(view,action_set)
    opts = []
    r=view.rig
    work=config["kernel_work"]
    if r.fuel < max(view.know.burn_hi) or R.cargo_mass(r.cargo)+min(R.ORE_MASS)>R.profile(view.profile).tier_value[2][r.tiers[2]]:
        work=1
    for i,w in enumerate(worlds):
        guard()
        plans = complete(w,rs,objective="haul",beam=config["beam"],max_trips=config["max_trips"],
                         max_plans=config["max_plans"],work_units=work,seed=ticket+i)
        for plan in plans[:1]:
            actions = tuple(a for trip in plan.trips for a in trip.actions)
            if not actions:
                continue
            a = actions[0]
            if a["type"]=="moves":
                seq = safe_prefix(view,a["seq"],action_set)
                if not seq:
                    continue
                a = {"type":"moves","seq":seq}
            opts.append(Option("kernel",a,rank=plan.haul,tape=actions))
    if worlds and not opts:
        guard()
        trips=propose(worlds[0],rs,objective="haul",max_plans=config["max_plans"],
                      route_alts=2,work_units=4*work,seed=ticket)
        for trip in trips:
            first=trip.actions[0]
            if first["type"]=="moves":
                seq=safe_prefix(view,first["seq"],action_set)
                if seq:
                    opts.append(Option("trip",{"type":"moves","seq":seq},first["seq"],
                                       rank=trip.est_credits/max(1,trip.est_tick-view.tick+1)))
                    break
    return opts


def execute_tape(model,actions):
    for a in actions:
        if model.outcome!="running":
            break
        result = model.step(a)
        if result.interrupted or result.error:
            break
    return model.rig.credits if model.outcome=="arrived" else 0


def paired_order(scores,arrivals,calls,options):
    return sorted(range(len(scores)),key=lambda i:(-np.mean(scores[i]),-np.mean(arrivals[i]),
                  np.mean(calls[i]),canonical(options[i].action)))


def simulate_option(scenario,rs,option):
    model = Model(scenario,rs)
    result = model.step(option.action)
    if (option.kind=="heat_probe" and option.seq and not result.interrupted and model.outcome=="running"):
        suffix=option.seq[result.executed:]
        for direction in suffix:
            # Hot-row entry is a single primitive; damage stops the program.
            before=model.rig.hull
            result=model.step({"type":"moves","seq":direction})
            if result.interrupted or model.rig.hull<before or model.outcome!="running":
                break
    if option.kind=="burn_probe" and model.outcome=="running" and not result.interrupted:
        model.step({"type":"moves","seq":reverse(option.action["seq"])})
    if option.kind=="move_scan" and model.outcome=="running" and not result.interrupted:
        model.step({"type":"scan"})
    return model


def decide(view,belief,rng,cfg,action_set,guard,incumbent,backbone=None,plan=None):
    ticket = int(rng.integers(2**31))
    worlds = belief.draw(rng,cfg["particles"])
    opts,home,descent = _strategies(view,worlds,cfg,action_set,belief)
    if home and view.rig.y and len(home)<=R.MOVES_MAX and view.rig.fuel>=len(home):
        # Repair a return proposal with the same public shortest-path oracle as the runner.
        public = plan_path(view,(int(np.clip(view.rig.x,*R.profile(view.profile).base_x)),0),"fuel",True)
        if public and public["seq"] and public["est_fuel"]["hi"] <= view.rig.fuel:
            seq = safe_prefix(view,public["seq"],action_set)
            if seq:
                opts.append(Option("return",{"type":"moves","seq":seq},public["seq"]))
    proposals = kernel_options(worlds,view,action_set,cfg,ticket,guard)
    if backbone is not None:
        options=plan.options + proposals + opts
        if plan.admit:
            options=[o for o in options if o in plan.options or plan.admit(o)]
        else:
            options=plan.options
        programs=[backbone,*options]
    else:
        programs=proposals+opts
    pool = []
    seen = set()
    for o in programs:
        if cfg.get("scan_policy","voi")!="voi" and (o.action["type"]=="scan" or o.kind=="move_scan"):
            continue
        key = (canonical(o.action),o.kind=="move_scan")
        if key not in seen:
            pool.append(o)
            seen.add(key)
        if len(pool)==cfg["max_options"]:
            break
    if not pool:
        return None
    # Rank competing programs on common synthetic outcomes. Intermediate trip values
    # only screen candidates; an unfinished tape contributes zero terminal credits.
    rs = rig_state(view,action_set)
    for o in pool:
        if o.kind in ("mine","frontier") and o.seq:
            ys,xs = route_cells(view.rig.x,view.rig.y,o.seq)
            values = [np.array((0,*w.price))[w.ore[ys,xs]].sum() for w in worlds]
            o.rank += float(np.mean(values))/(1+len(o.seq))**2
        if o.kind=="arrival":
            o.rank *= route_survival(view,o.seq,belief)
    pool.sort(key=lambda o:(-o.rank,canonical(o.action)))
    opts = pool[:cfg["finalists"]]
    if backbone is not None:
        opts=[backbone,*[o for o in opts if o is not backbone][:cfg["finalists"]-1]]
        if len(opts)==1:
            return backbone
    ordinary = next((o for o in pool if not o.sense),None)
    if ordinary and all(o.sense for o in opts):
        opts[-1] = ordinary
    # Cached tapes are coordinate-free action programs, with no outer-world decisions.
    library = list(dict((canonical(o.tape),o.tape) for o in proposals if o.tape).values())[:2]
    if descent:
        library.append(tuple({"type":"moves","seq":descent[i:i+R.MOVES_MAX]}
                             for i in range(0,len(descent),R.MOVES_MAX)))
    circuits = roads(view,worlds,home,cfg)
    if backbone is not None and plan.road is not None:
        circuits = [plan.road,*circuits[:1]]
    return evaluate(view,belief,opts,library,rs,ticket,rng,cfg,guard,circuits,incumbent,backbone)


def evaluate(view,belief,opts,library,rs,ticket,rng,cfg,guard,circuits,incumbent,backbone=None):
    n = cfg["outer"]
    geometry=[]
    outer = belief.draw(rng,2*n,origins=geometry)
    noise = rng.random((2*n,view.height,view.width))
    scores,arrivals,calls = ([[] for _ in opts] for _ in range(3))
    cache = {}
    panel = ConditionalPanel(belief)
    selected = {}
    risk_cache = {}
    fixed_road=""
    if library and all(a["type"]=="moves" for a in library[-1]):
        candidate="".join(a["seq"] for a in library[-1])
        if view.rig.y+candidate.count("D")-candidate.count("U")==view.height-1:
            fixed_road=candidate
    fixed_options={"arrival","shield","repair_kit","hull","repair","use_kit","fuel_cell","use_cell","refuel"}
    def one(index,i):
        guard()
        opt = opts[index]
        m = simulate_option(outer[i],rs,opt)
        credit = 0
        arrived = m.outcome=="arrived"
        effort = m.calls
        fixed=bool(fixed_road and opt.kind in fixed_options)
        if m.outcome=="running" and not fixed:
            branch = panel.conditional(m,opt,noise[i],ticket,cache)
            post = replace(rs,rig=m.rig,tick=m.tick,calls=m.calls,sold_surface=m.sold,burn_hi=m.burn_hi)
            if branch:
                # Rejoin at the public post-option position, including recall or a fall.
                x,y=m.rig.x,m.rig.y
                if m.at_base():
                    rejoin="R"*max(0,circuits[0].base[0]-x)+"L"*max(0,x-circuits[0].base[0]) if circuits else ""
                elif m.visits:
                    walked=[]
                    px,py=view.rig.x,view.rig.y
                    for vy,vx in m.visits:
                        walked.extend(("R" if vx>=px else "L")*abs(vx-px))
                        walked.extend(("D" if vy>=py else "U")*abs(vy-py))
                        px,py=vx,vy
                    rejoin=simplify(x,y,reverse("".join(walked))+(circuits[0].home if circuits else ""))
                else:
                    rejoin=circuits[0].home if circuits else ""
                def run(scenario,j):
                    if j<len(library):
                        local=Model(scenario,post)
                        tape=library[j]
                        if tape and tape[0]["type"]=="moves" and opt.action["type"]=="moves":
                            prefix=opt.action["seq"][:len(m.visits)]
                            if tape[0]["seq"].startswith(prefix):
                                left=tape[0]["seq"][len(prefix):]
                                tape=(({"type":"moves","seq":left},) if left else ())+tape[1:]
                        elif tape and tape[0]==opt.action:
                            tape=tape[1:]
                        value=execute_tape(local,tape)
                    else:
                        ctrl=Corridor(scenario,post)
                        road=circuits[j-len(library)]
                        dx=road.base[0]-circuits[0].base[0]
                        to_base=rejoin+("R" if dx>0 else "L")*abs(dx)
                        value=ctrl.play(road,to_base,cfg)
                        local=ctrl.model
                    return value,local.outcome=="arrived",local.calls
                key=id(branch)
                if key not in selected:
                    ranks=[]
                    for j in range(len(library)+len(circuits)):
                        guard()
                        returns=np.asarray([run(w,j) for w in branch]).mean(axis=0)
                        ranks.append((-returns[0],-returns[1],returns[2],j))
                    selected[key]=min(ranks)[-1] if ranks else None
                j=selected[key]
                if j is not None:
                    live=replace(outer[i],terrain=m.terrain,ore=m.ore,hazard=m.hazard)
                    credit,arrived,effort=run(live,j)
        # Integrate the fixed departure against purchase / no-purchase alternatives.
        # This replaces the corresponding sampled return on the same route.
        if fixed:
            credit,arrived=0.,0.
            neutral=replace(outer[i],hazard=np.zeros_like(outer[i].hazard),heat_rate=0)
            run=Corridor(neutral,rs)
            if opt.kind!="arrival":
                run.model.step(opt.action)
            before=run.model.rig
            if run.model.outcome=="running" and run.traverse(fixed_road) and run.model.outcome=="arrived":
                key=(i,before.hull,before.tiers,before.items[1],before.bit_active,fixed_road)
                if key not in risk_cache:
                    margins=(run.model.rig.fuel+run.model.rig.items[0]*R.CELL_FU,
                             rs.tick_budget-run.model.tick,rs.call_cap-run.model.calls)
                    risk_cache[key]=route_survival(replace(view,rig=before),fixed_road,belief,outer[i],geometry[i],margins,guard)
                arrived=risk_cache[key]
                credit=arrived*run.model.rig.credits
            effort=run.model.calls
        scores[index].append(m.rig.credits if m.outcome=="arrived" and not fixed else credit)
        arrivals[index].append(arrived)
        calls[index].append(effort)
    for j in range(len(opts)):
        guard()
        for i in range(n):
            one(j,i)
        best=paired_order(scores[:j+1],arrivals[:j+1],calls[:j+1],opts[:j+1])[0]
        incumbent.append(opts[best])
    order = paired_order(scores,arrivals,calls,opts)
    if len(order)>=2:
        a,b = order[:2]
        diff = np.subtract(scores[a],scores[b])
        if diff.std(ddof=1)/np.sqrt(n)>diff.mean():
            for j in (a,b):
                guard()
                for i in range(n,2*n):
                    one(j,i)
            order = paired_order(scores,arrivals,calls,opts)
    if backbone is not None and not any(arrivals[order[0]]):
        return backbone
    return opts[order[0]]


_BACK = str.maketrans("DLRU","URLD")


def reverse(seq):
    return seq.translate(_BACK)[::-1]


@dataclass
class Road:
    home: str
    farm: str
    finish: str
    base: tuple
    site: tuple
    fuel_budget: int | None = None


def simplify(x,y,seq):
    coords = [(x,y)]
    indices = {(x,y):0}
    result = []
    for d in seq:
        dx,dy=OFFSETS[d]
        x,y=x+dx,y+dy
        i = indices.get((x,y))
        if i is not None:
            for cell in coords[i+1:]:
                del indices[cell]
            del result[i:]
            del coords[i+1:]
        else:
            result.append(d)
            indices[x,y] = len(coords)
            coords.append((x,y))
    return "".join(result)


def roads(view,worlds,home,cfg):
    """Propose physical financing circuits and final legs; evaluation shares each circuit."""
    p,r = R.profile(view.profile),view.rig
    b = (int(np.clip(r.x,*p.base_x)),0)
    if not home and (r.x,r.y)!=b:
        return []
    lib = []
    for w in worlds[:2]:
        auger = R.BITS.index("auger")
        bit = auger if r.bits_owned&(1<<auger) or r.credits>=p.bit_price[auger]>=0 else r.bit_active
        cost = np.array([1,1,*[R.dig_fuel(v,j+2,bit) for j,v in enumerate(w.burn)],
                         R.dig_fuel(w.burn[0],8,bit),1,1,1],float)[w.terrain]
        cost[w.terrain==9]=np.inf
        cost[sealed_grid(w.ore,r.tiers[3],p)]=np.inf
        # Proposal-only paths can use the sampled map, including its hypothetical hazards.
        cost += (w.hazard!=0)*p.item_price[1]/R.KIT_HP*w.gas_dmg
        frombase = replace(view,rig=replace(r,x=b[0],y=0))
        dist,path = routes(frombase,cost)
        depot_x = int(np.argmin(dist[-1]))
        finish = path(depot_x,p.depot_row)
        if not finish:
            continue
        value = np.array((0,*w.price))[w.ore]
        pad = np.pad(value,2)
        cluster = sum(pad[dy:dy+p.height,dx:dx+p.width] for dy in range(5) for dx in range(5))
        rank = cluster/(1+dist+np.arange(p.height)[:,None])
        rank[0] = 0
        for lo,_,lv in p.heat_bands:
            if lv>r.tiers[3]:
                rank[lo:]=0
                break
        y,x = map(int,np.unravel_index(rank.argmax(),rank.shape))
        farm = path(x,y)
        site = (x,y)
        # Extend the access road through visible or proposed adjacent ore.
        taken = set(zip(*route_cells(*b,farm)))|{(0,b[0])}
        for _ in range(3*max(n[3][1] for spec in SPECS for n in spec)):
            choices = []
            for d,(dx,dy) in OFFSETS.items():
                nx,ny=x+dx,y+dy
                if not (0<=nx<p.width and 0<ny<p.depot_row) or (ny,nx) in taken:
                    continue
                if not np.isfinite(cost[ny,nx]) or R.heat_level(ny,p)>r.tiers[3]:
                    continue
                score = (value[ny,nx]+cluster[ny,nx]/25)/(1+cost[ny,nx])
                choices.append((-score,d,nx,ny))
            if not choices:
                break
            _,d,x,y=min(choices)
            farm+=d
            taken.add((y,x))
        lib.append(Road(home,farm,finish,b,site))
    return lib


class Corridor:
    """Fast forward-only physical execution on one loop-erased survey road.

    The handler retraces its excavations for sales. It abandons the tape on a
    geometry-changing cave, an unadmitted step, or a failed service. Public
    capacities and upper fuel tests determine turnarounds.
    """
    def __init__(self,scenario,rs):
        self.model = Model(scenario,rs)
        self.p = self.model.profile
        self.slow_left = min(rs.tick_budget-rs.tick,4*self.p.height)

    def transact(self,kind,item=None,**fields):
        a = {"type":kind,**fields}
        if item:
            a["item"]=item
        return self.model.step(a).error is None and self.model.outcome=="running"

    def prepare(self,final):
        m,p=self.model,self.p
        if any(m.rig.cargo) and not self.transact("sell"):
            return False
        if final:
            lv = min(len(p.tier_price[3])-1,R.mandatory_shield_tier(p)+1)
            while m.rig.tiers[3]<lv:
                if not self.transact("buy","shield"):
                    return False
        if p.bit_price[3]>=0 and m.rig.bit_active!=3 and (m.rig.credits>=p.bit_price[3] or m.rig.bits_owned&8):
            if not (self.transact("switch_bit",bit="auger") if m.rig.bits_owned&8 else self.transact("buy","auger")):
                return False
        if m.rig.fuel<m.cap(0) and not self.transact("buy","refuel"):
            return False
        if m.rig.hull<m.cap(1) and m.rig.credits>=2 and not self.transact("buy","repair",qty=min(m.cap(1)-m.rig.hull,m.rig.credits//2)):
            return False
        return True

    def travel(self,seq):
        """Dynamic route handler reads actual public interruptions, fuel and hull."""
        m=self.model
        while seq and m.outcome=="running":
            r=m.rig
            if r.items[1] and r.hull<=max(R.GAS_DMG_RANGE[1],R.CAVE_DMG_RANGE[1]+R.FALL_MAX*R.FALL_DMG):
                if not self.transact("use","repair_kit"):
                    return False
            if self.slow_left<=0:
                return False
            batch=seq[:1 if m.rs.action_set=="primitive" else min(R.MOVES_MAX,self.slow_left)]
            res=m.step({"type":"moves","seq":batch})
            self.slow_left-=max(1,res.executed)
            seq=seq[res.executed:]
            if res.interrupted=="hold_full" and seq:
                dx,dy=OFFSETS[seq[0]]
                ore=int(m.ore[m.rig.y+dy,m.rig.x+dx])
                over=R.cargo_mass(m.rig.cargo)+R.ORE_MASS[ore-1]-m.cap(2)
                dropped={}
                order=sorted(range(len(R.ORE_MASS)),
                             key=lambda j:sum(R.PRICE_RANGE[j])/R.ORE_MASS[j])
                for j in order:
                    n=min(m.rig.cargo[j],ceil(over/R.ORE_MASS[j]))
                    if n:
                        dropped[R.ORE_GLYPHS[j]]=n
                        over-=n*R.ORE_MASS[j]
                    if over<=0:
                        break
                if not dropped or not self.transact("jettison",items=dropped):
                    return False
            elif res.interrupted=="blocked" and seq and seq[0] in "DU":
                direction=seq[0]
                sign=1 if direction=="D" else -1
                ky=m.rig.y+sign
                band=next((rows for rows in self.p.keel_rows if ky in rows),())
                if not band or m.terrain[ky,m.rig.x]!=9:
                    return False
                if m.rig.items[2]:
                    if not self.transact("use","charge",dir=direction):
                        return False
                    continue
                count=(max(band)-ky+2 if sign==1 else ky-min(band)+2)
                if not seq.startswith(direction*count):
                    return False
                oldx=m.rig.x
                side=-1 if oldx<self.p.width//2 else 1
                for _ in range(2*self.p.width):
                    # Each tested target is in the passive light disk.
                    if m.terrain[ky,m.rig.x]!=9:
                        break
                    if not 0<=m.rig.x+side<self.p.width:
                        side=-side
                    if not self.travel("R" if side==1 else "L"):
                        return False
                else:
                    return False
                lateral=oldx-m.rig.x
                seq=direction*count+("R" if lateral>0 else "L")*abs(lateral)+seq[count:]
            elif res.interrupted=="fuel_low" and r.items[0]:
                if not self.transact("use","fuel_cell"):
                    return False
            elif res.interrupted=="hazard_damage":
                if m.visits and m.excavated:
                    fallen=m.visits[-1][0]-m.excavated[-1][0]
                    seq="U"*max(0,fallen)+seq
            elif res.interrupted:
                return False
        return not seq and m.outcome in ("running","arrived")

    def traverse(self,seq):
        """Batch a hazard-free, self-avoiding macro path using integer prefix sums."""
        m=self.model
        if not seq:
            return True
        ys,xs=route_cells(m.rig.x,m.rig.y,seq)
        if (ys.min()<0 or xs.min()<0 or ys.max()>=self.p.height or xs.max()>=self.p.width):
            return False
        if len(set(zip(ys,xs)))!=len(xs):
            return self.travel(seq)
        if (m.rig.items[1] and m.rig.hull<=max(R.GAS_DMG_RANGE[1],R.CAVE_DMG_RANGE[1]+R.FALL_MAX*R.FALL_DMG)):
            return self.travel(seq)
        if m.rs.call_cap-m.calls <= 2:
            return self.travel(seq)
        hits=np.flatnonzero(m.hazard[ys,xs])
        if len(hits) and hits[0]>0:
            first=int(hits[0])
            if not self.traverse(seq[:first]):
                return False
            result=m.step({"type":"moves","seq":seq[first]})
            if result.executed!=1 or m.outcome!="running":
                return False
            fallen=m.rig.y-int(ys[first])
            if fallen and not self.travel("U"*fallen):
                return False
            # Entry into the hazard closes the preceding batch.
            if m.rs.action_set!="primitive" and first%R.MOVES_MAX:
                m.calls-=1
            return self.traverse(seq[first+1:])
        if len(hits) or any(lo<=ys.max() and hi>=ys.min() and lv>m.rig.tiers[3]
                                           for lo,hi,lv in self.p.heat_bands):
            return self.travel(seq)
        terrain,ore=m.terrain[ys,xs],m.ore[ys,xs]
        if (terrain==9).any():
            return self.travel(seq)
        r=m.rig
        mass=np.array((0,*R.ORE_MASS))[ore]
        before=np.cumsum(mass)-mass+R.cargo_mass(r.cargo)
        if (before+mass>m.cap(2)).any():
            return self.travel(seq)
        up=np.frombuffer(seq.encode(),np.uint8)==ord("U")
        burns = m.scenario.burn
        cost = lambda b: np.array([1,1,*[R.dig_fuel(v,j+2,r.bit_active) for j,v in enumerate(b)],
                         R.dig_fuel(b[0],8,r.bit_active),1,1,1])[terrain]+up*(before//80)
        fu=cost(burns)
        hi=cost(m.burn_hi)
        ticks=np.array([1,1,*R.BIT_TICKS[r.bit_active],R.BIT_TICKS[r.bit_active][0],1,1,1])[terrain]+up*(before//400)
        n_calls=ceil(len(seq)/(1 if m.rs.action_set=="primitive" else R.MOVES_MAX))
        if (np.any(fu.cumsum()-fu+hi>r.fuel) or m.tick+ticks.sum()>m.rs.tick_budget
                or m.calls+n_calls>=m.rs.call_cap or m.tick+ticks.sum()>=m.rs.tick_budget):
            return self.travel(seq)
        m.writable()
        solid=(terrain>=2)&(terrain<=8)
        m.terrain[ys[solid],xs[solid]]=1
        m.ore[ys,xs]=0
        learned=list(m.burn_hi)
        for t in np.unique(terrain[solid]):
            j=R.burn_slot(int(t))
            learned[j]=burns[j]
        m.burn_hi=tuple(learned)
        cargo=tuple(int(c+n) for c,n in zip(r.cargo,np.bincount(ore,minlength=7)[1:]))
        m.rig=replace(r,x=int(xs[-1]),y=int(ys[-1]),fuel=r.fuel-int(fu.sum()),cargo=cargo)
        m.tick+=int(ticks.sum())
        m.calls+=n_calls
        if m.rig.y==self.p.depot_row:
            m.rig=replace(m.rig,cargo=(0,)*6,credits=r.credits+sale(m.scenario.price,cargo,(0,)*6))
            m.outcome="arrived"
        return True

    def play(self,road,back,cfg):
        m,p=self.model,self.p
        fy,fx=route_cells(*road.base,road.farm)
        match=np.flatnonzero((fy==m.rig.y)&(fx==m.rig.x))
        in_field=bool(match.size and m.rig.y and m.rig.fuel>0)
        head=int(match[0])+1 if in_field else 0
        if not in_field and (not self.traverse(back) or (m.rig.x,m.rig.y)!=road.base or not m.at_base()):
            return 0
        supply=sum(p.tier_price[3][m.rig.tiers[3]+1:R.mandatory_shield_tier(p)+2])
        for _ in range(cfg["max_trips"]):
            if not in_field and not self.prepare(False):
                return 0
            # Terminal supplies are chosen from the public burn ceiling along the
            # proposed path. On unseen digs an individual admitted step may cost less.
            fy,fx=route_cells(*road.base,road.finish)
            rates=np.array([1,1,*[R.dig_fuel(b,i+2,m.rig.bit_active) for i,b in enumerate(m.burn_hi)],
                            R.dig_fuel(m.burn_hi[0],8,m.rig.bit_active),1,1,1])
            # Budget uses worst permitted dig in each band before it is visited.
            budget=sum((hi-lo+1)*max(rates[list(codes)]) for (_,lo,hi),codes in zip(p.bands,p.band_terrains))
            budget+=max(0,len(fx)-p.depot_row)
            if road.fuel_budget is not None:
                budget=road.fuel_budget
            cells=min(p.item_max[0],max(0,ceil((budget-m.rig.fuel)/R.CELL_FU)))
            need=supply+max(0,cells-m.rig.items[0])*p.item_price[0]
            if not in_field and m.rig.credits>=need:
                if not self.prepare(True):
                    return 0
                if cells>m.rig.items[0] and not self.transact("buy","fuel_cell",qty=cells-m.rig.items[0]):
                    return 0
                if not self.traverse(road.finish) or m.outcome!="arrived":
                    return 0
                return m.rig.credits
            if head>=len(road.farm) or not in_field and not self.traverse(road.farm[:head]):
                return 0
            # Stop at the first visible ore that would overfill the hold, or
            # when admission leaves too little fuel for the excavated return.
            seq=road.farm[head:]
            ys,xs=route_cells(m.rig.x,m.rig.y,seq)
            if np.any((xs<0)|(ys<0)|(xs>=p.width)|(ys>=p.height)):
                return 0
            terrain=m.terrain[ys,xs]
            ore=m.ore[ys,xs]
            mass=R.cargo_mass(m.rig.cargo)+np.cumsum(np.array((0,*R.ORE_MASS))[ore])
            upper=rates[terrain]
            ret=len(road.farm[:head])+np.arange(1,len(seq)+1)+ys*(mass//80)
            # This policy checks the upper cost at each tile. Future rule learning
            # can only reduce this conservative excursion length.
            over=(mass>m.cap(2))|(m.rig.fuel<np.cumsum(upper)+ret)|(terrain==9)
            n=int(np.argmax(over)) if over.any() else len(seq)
            if not n and not in_field or not self.traverse(seq[:n]):
                return 0
            head+=n
            in_field=False
            if not self.traverse(reverse(road.farm[:head])):
                return 0
        return 0


@dataclass
class Leg:
    seq: str
    fuel: int
    ticks: int
    calls: int


@lru_cache(maxsize=256)
def keel_survey(width, spawn_x, scan_radius, rock_bytes, gap_bytes):
    """Return the public opening probabilities and a guaranteed survey, if any."""
    from frp_sampler import gap_law
    _, weights, masks = gap_law(width)
    rock = np.frombuffer(rock_bytes, dtype=bool)
    gap = np.frombuffer(gap_bytes, dtype=bool)
    valid = ~np.any(masks & rock, axis=1) & ~np.any(~masks & gap, axis=1)
    compatible = masks[valid]
    mass = weights[valid]
    probabilities = (mass[:,None]*compatible).sum(axis=0)/max(mass.sum(),1e-300)
    if not compatible.size:
        return probabilities,None
    columns = np.arange(width)
    choices = []
    for column in range(width):
        reach = int(np.where(compatible,abs(columns-column),width).min(axis=1).max())
        if 1+reach**2<=scan_radius**2:
            choices.append((reach,abs(column-spawn_x),column))
    if not choices:
        return probabilities,None
    reach,_,column = min(choices)
    return probabilities,(column,reach)


class ArrivalPlan:
    """Public resource controller. Financing, return and the committed descent
    have separate stopping conditions. Every call reconstructs the certificate
    from the current (possibly collapsed) tunnels and the actual rig position.
    """
    def __init__(self,voi_scans=True):
        self.voi_scans = voi_scans
        self.vent_prob = VENT_PRIOR  # set from the belief after each update
        self.known_hazard = None
        self.returning = False
        self.service_return = False
        self.excavation = None
        self.detour = None
        self.departed = False
        self.hits = set()
        self.minerals = None
        self.banked_trip = 0
        self.last_sale = None
        self.net_rate = None
        self.exhausted = set()

    def begin_collect(self, view, option):
        """Save the observable option program, including its modelled rejoin."""
        start=(view.rig.x,view.rig.y)
        ys,xs=route_cells(*start,self.finish)
        main={xy:i for i,xy in enumerate([start,*zip(xs,ys)])}
        oy,ox=route_cells(*start,option.seq)
        outward=[start,*zip(ox,oy)]
        meet=next(i for i in range(len(outward)-1,-1,-1) if outward[i] in main)
        trail=option.seq+reverse(option.seq[meet:])
        dy,dx=route_cells(*start,trail)
        self.detour=dict(path=trail,turn=len(option.seq),positions=[start,*zip(dx,dy)],
                         index=0,sent=len(option.action["seq"]),resume=self.finish[main[outward[meet]]:])

    def plan(self, view, action_set, receipt=None):
        self.cadence_safe = False
        r,k,p = view.rig,view.know,R.profile(view.profile)
        t,o = k.terrain_k,k.ore_k
        detour=self.detour
        if detour and detour["sent"]:
            n=min(detour["sent"],(receipt or {}).get("executed",0))
            detour["index"]+=n
            detour["sent"]=0
            if not n or detour["positions"][detour["index"]]!=(r.x,r.y):
                self.detour=None
        if receipt:
            self.hits.update(tuple(e["pos"]) for e in receipt.get("events",()) if e["e"] in ("cave","gas"))
        if self.minerals is None:
            self.minerals=o.copy()
        np.copyto(self.minerals,o,where=o!=0)
        if receipt and (receipt.get("revealed_tiles") or receipt.get("learned") or
                        any(e["e"] in ("pickup","sell","buy","scan","cave","gas") for e in receipt.get("events",()))):
            self.exhausted.clear()
        self.exhausted.add((r.y,r.x))
        y,x = np.indices(t.shape)
        self.options = []
        self.road = None
        self.admit = None
        self.slack = False
        self.finish = ""
        self.can_finish = False
        self.kind = "procure"
        base = r.y==0 and p.base_x[0]<=r.x<=p.base_x[1]
        if base:
            self.returning = False
            self.service_return = False
            if any(r.cargo):
                self.banked_trip=sum(n*(a+b)//2 for n,a,b in zip(r.cargo,k.price_lo,k.price_hi))
        bit = r.bit_active
        mass = R.cargo_mass(r.cargo)
        tank,hcap,hold = (p.tier_value[i][r.tiers[i]] for i in range(3))
        health = max(R.armour(R.gas_after_shield(k.dmg_seen[0] if k.dmg_seen[0]>=0 else R.GAS_DMG_RANGE[1],r.tiers[3]),r.tiers[1]),
                     R.armour(k.dmg_seen[1] if k.dmg_seen[1]>=0 else R.CAVE_DMG_RANGE[1],r.tiers[1])
                     +R.FALL_MAX*R.armour(R.FALL_DMG,r.tiers[1]))
        fuel_lut = np.array([1,1,*[R.dig_fuel(b,i+2,bit) for i,b in enumerate(k.burn_hi)],
                             R.dig_fuel(k.burn_hi[0],8,bit),1,1,1])
        tick_lut = np.array([1,1,*R.BIT_TICKS[bit],R.BIT_TICKS[bit][0],1,1,1])
        fu,dt = fuel_lut[t],tick_lut[t]
        for (_,lo,hi),codes in zip(p.bands,p.band_terrains):
            np.copyto(fu[lo:hi+1],fuel_lut[list(codes)].max(),where=t[lo:hi+1]==0)
            np.copyto(dt[lo:hi+1],tick_lut[list(codes)].max(),where=t[lo:hi+1]==0)
        gap_cost = np.zeros_like(fu,float)
        survey={}
        scan_radius=R.SCAN_R[r.tiers[4]]
        if p.keel_rows:
            for band in p.keel_rows:
                rows=t[list(band)]
                probs,site=keel_survey(p.width,p.spawn[0],scan_radius,(rows==9).any(axis=0).tobytes(),
                                       (rows==4).any(axis=0).tobytes())
                gap_cost[list(band)]=np.where(rows!=0,0,np.where(probs>0,2/(.01+probs),np.inf))
                if site is not None:
                    survey[band[0]]=site
                    gap_cost[list(band)]+=np.where(rows==0,np.abs(np.arange(p.width)-site[0])*2,0)
                for yy in band:
                    fu[yy,t[yy]==0]=fuel_lut[4]
                    dt[yy,t[yy]==0]=tick_lut[4]
        capacities=np.array((0,*R.ORE_MASS))
        price = np.array([R.unit_price((int(a)+int(b))//2,s) for a,b,s in zip(k.price_lo,k.price_hi,view.sold_surface)])
        value = np.array((0,*price))[o]
        known_bad = (k.hz_pos>0)&(o==0)
        # Use published ring geometry conservatively near visible lode/shelf ore.
        danger = np.zeros_like(t,bool)
        # RULES rings only shelf and lode blobs (not crust, core veins or the vent seam).
        ringed = sorted({row[1] for spec in SPECS for row in spec if row[0] in ("shelf","lode")})
        for lo,hi in ringed:
            pad = np.pad(o[lo:hi+1]>0,2)
            danger[lo:hi+1] |= np.logical_or.reduce([pad[i:i+hi-lo+1,j:j+p.width] for i in range(5) for j in range(5)])
        danger &= (o==0)&(t!=1)&(t!=6)
        if self.known_hazard is not None:
            known_bad = danger = self.known_hazard!=0
        cost = dt+.35*fu+danger*16+known_bad*45
        rcost=fu.astype(float)+dt*.05+((t>=2)&(t<=7))*(35+danger*20+known_bad*40)
        rcost[(t==0)|(t==9)|(mass+capacities[o]>hold)] = np.inf
        # Known ore the shield cannot cut is refused (heat_lock): no route enters it.
        seal = sealed_grid(o,r.tiers[3],p)
        cost[seal] = np.inf
        rcost[seal] = np.inf
        # Existing excavations provide an unobstructed cargo return. If a cave
        # interrupts, both the changed rubble and the new endpoint enter here.
        rd,rpath = routes(view,rcost)
        bx = p.base_x[0]+int(np.argmin(rd[0,p.base_x[0]:p.base_x[1]+1]))
        home = rpath(bx,0)
        def measure(seq,sx,sy,cargo_mass):
            ys,xs=route_cells(sx,sy,seq)
            up=np.frombuffer(seq.encode(),np.uint8)==ord("U")
            fuel=int(fu[ys,xs].sum())+int(up.sum())*R.lift_fuel(cargo_mass)
            ticks=int(dt[ys,xs].sum())+int(up.sum())*R.lift_ticks(cargo_mass)
            # Known open tunnels pack up to 64; new fog must stop at the edge of light.
            unseen=int((t[ys,xs]==0).sum())
            calls=(len(seq) if action_set=="primitive" else
                   ceil(len(seq)/R.MOVES_MAX)+ceil(unseen/max(1,R.PASSIVE_R[r.tiers[4]])))
            return Leg(seq,fuel,ticks,calls)
        back=measure(home,r.x,r.y,mass)
        cash = r.credits
        def buy(item,qty=1):
            return dict(type="buy",item=item,**({"qty":qty} if qty!=1 or item in ("refuel","repair") else {}))
        def use(item):
            return dict(type="use",item=item)
        def move(seq):
            batch=safe_prefix(view,seq,action_set)
            return {"type":"moves","seq":batch} if batch else None
        def drop():
            j=min((i for i,n in enumerate(r.cargo) if n),key=lambda i:price[i]/R.ORE_MASS[i])
            return dict(type="jettison",items={R.ORE_GLYPHS[j]:1})
        def advance(seq):
            if seq:
                dx,dy=OFFSETS[seq[0]]
                nx,ny=r.x+dx,r.y+dy
                if t[ny,nx]==9 and r.items[2]:
                    return dict(type="use",item="charge",dir=seq[0])
                if mass+capacities[o[ny,nx]]>hold and mass:
                    return drop()
                batch=move(seq)
                if batch:
                    return batch
            if r.items[0] and r.fuel<tank:
                return use("fuel_cell")
            if r.items[3]:
                return use("recall")
            from frp_model import fallback
            return fallback(view,action_set,allow_scan=self.voi_scans)
        if r.y==p.depot_row-1:
            return advance("D")
        if not base and r.items[1] and r.hull<=max(health,hcap-R.KIT_HP):
            return use("repair_kit")
        if not base and r.items[0] and r.fuel<=max(fuel_lut)+R.lift_fuel(hold):
            return use("fuel_cell")
        if base and mass:
            capital=(cash + sale(k.price_lo,r.cargo,view.sold_surface)
                     +sum(p.tier_price[3][1:r.tiers[3]+1])
                     -ceil((tank-r.fuel)/REFUEL_FU_PER_CREDIT))
            if self.last_sale and view.tick>self.last_sale[0]:
                rate=(capital-self.last_sale[1])/(view.tick-self.last_sale[0])
                self.net_rate=rate if self.net_rate is None else (self.net_rate+rate)/2
            self.last_sale=(view.tick,capital)
            return {"type":"sell"}

        if self.detour is not None:
            detour=self.detour
            i=detour["index"]
            if i<len(detour["path"]):
                stop=detour["turn"] if i<detour["turn"] else len(detour["path"])
                seq=detour["path"][i:stop]
                a=move(seq)
                if a:
                    self.kind="collect" if i<detour["turn"] else "return"
                    detour["sent"]=len(a["seq"])
                    return a
            else:
                a=move(detour["resume"])
                self.detour=None
                if a:
                    self.kind="arrival"
                    return a
            self.detour=None
        if self.excavation is not None:
            # The first pass excavates a specified prefix. Rejoin by observed
            # position after a shortened batch. A displaced rig returns home.
            suffix=self.excavation.get((r.x,r.y),"")
            if suffix and r.hull>health:
                action=advance(suffix)
                if action.get("seq") or action["type"]=="jettison":
                    return action
            self.excavation=None
            if not base:
                self.returning=True
                return advance(home)

        if base and bit!=3 and p.bit_price[3]>=0 and cash>=p.bit_price[3]+85 and not r.bits_owned&8:
            return buy("auger")
        if base and r.tiers[0]==0 and len(p.tier_price[0])>1 and cash>=p.tier_price[0][1]+500 and r.tiers[3]>=2:
            return buy("tank")
        if base and r.fuel<tank and cash:
            return buy("refuel",min(tank-r.fuel,REFUEL_FU_PER_CREDIT*cash))
        if base and r.hull<hcap and (r.tiers[3]>=2 or r.hull<max(health+28,hcap//2)) and cash>=2:
            return buy("repair",min(hcap-r.hull,cash//REPAIR_CREDITS_PER_HP))

        # An explicit route from base (or from the rig after commitment).
        # Unknown keel rows reserve either a guaranteed gap survey or a charge.
        # Restrict every intact band to vertical entry through one crossing.
        fx,fy = (r.x,r.y) if self.departed else (bx,0)
        departure=replace(view,rig=replace(r,x=fx,y=fy))
        fcost=cost.copy()
        # After crossing a band, keep the suffix on its lower side. This also
        # excludes a purported shortcut that would cross the same band twice.
        if self.departed:
            for band in p.keel_rows:
                if fy>band[-1]:
                    fcost[:band[-1]+1]=np.inf
        hazard_hosts=(o==0)&((t==0)|((t>=2)&(t<=7)))&(y>=R.HAZARD_MIN_ROW)
        if self.known_hazard is not None:
            hazard_hosts = self.known_hazard!=0
        for hx,hy in sorted(self.hits):
            fcost+=hazard_hosts*(np.maximum(0,5-np.maximum(abs(y-hy),abs(x-hx))))*5
        fcost+=hazard_hosts*(danger*20+known_bad*65)
        fcost[t==9]=np.inf
        blast=set()
        survey_fuel=survey_ticks=survey_calls=0
        waypoints=[]
        for band in p.keel_rows:
            if band[-1]<fy:
                continue
            rows=t[list(band)]
            gaps=((rows!=9)&(rows!=0)).all(axis=0)|(rows==4).any(axis=0)
            if gaps.any():
                fcost[list(band)] = np.where(gaps,fcost[list(band)],np.inf)
            else:
                # One vertical column suffices for the full published band width.
                if band[0] in survey and not r.items[2]:
                    chosen,reach=survey[band[0]]
                    waypoints.append((chosen,band[0]-1))
                    bend=2*reach
                    _,lo,hi=next(b for b in p.bands if b[1]<=band[0]<=b[2])
                    codes=next(c for b,c in zip(p.bands,p.band_terrains) if b[1]==lo)
                    survey_fuel+=R.SCAN_FUEL+bend*int(fuel_lut[list(codes)].max())
                    survey_ticks+=R.SCAN_TICKS+bend*int(tick_lut[list(codes)].max())
                    survey_calls+=bend+2
                else:
                    chosen=int(np.clip(fx,0,p.width-1))
                    blast.add(band[0])
                fcost[list(band)]=np.inf
                fcost[list(band),chosen]=1
        pieces=[]
        cursor=departure
        for wx,wy in waypoints:
            if wy<fy:
                continue
            if (cursor.rig.x,cursor.rig.y)!=(wx,wy):
                _,wp=routes(cursor,fcost)
                pieces.append(wp(wx,wy))
            cursor=replace(cursor,rig=replace(cursor.rig,x=wx,y=wy))
        enddist,endpath=routes(cursor,fcost)
        ex=int(np.argmin(enddist[-1]))
        finish="".join(pieces)+endpath(ex,p.depot_row)
        self.finish = finish
        leg=measure(finish,fx,fy,hold)
        ys,xs=route_cells(fx,fy,finish)
        charges=sum(1 for yy in blast if yy in ys)
        fall_tiles=R.FALL_MAX
        rubble=R.RUBBLE_MAX
        if self.departed and not r.items[1]:
            # Fuel for a rejoin is only spent on surviving branches. On a
            # critically damaged rig, a lethal fall cannot consume both its
            # rejoin allowance and the scan that could route around it.
            cave_min=k.dmg_seen[1] if k.dmg_seen[1]>=0 else R.CAVE_DMG_RANGE[0]
            after_hit=r.hull-R.armour(cave_min,r.tiers[1])
            fall_tiles=min(fall_tiles,max(0,(after_hit-1)//R.armour(R.FALL_DMG,r.tiers[1])))
            if after_hit<=0:
                rubble=0
        reserve_fuel=leg.fuel+survey_fuel+fall_tiles*(1+R.lift_fuel(hold))+rubble*fuel_lut[8]
        launch_fuel=r.fuel if base else tank
        cells=max(0,ceil((reserve_fuel-launch_fuel)/R.CELL_FU))
        gate=R.mandatory_shield_tier(p)
        safe_gate=max([gate]+[level for lo,hi,level in p.heat_bands if hi>=fy])
        # Worst hot-row expenditure includes dig ticks and integer armour.
        heat_rate=k.heat_rate_seen if k.heat_rate_seen>=0 else R.HEAT_RATE_RANGE[1]
        hot_ticks=sum(int(dt[yy,xx]) for yy,xx in zip(ys,xs) if R.heat_level(yy,p)>gate)
        shield=gate if hot_ticks*R.armour(heat_rate,r.tiers[1])+health<hcap else safe_gate
        kits=min(p.item_max[1],1)
        unpaid=sum(p.tier_price[3][r.tiers[3]+1:shield+1])
        supplies=(max(0,charges-r.items[2])*p.item_price[2]+max(0,cells-r.items[0])*p.item_price[0]
                  +max(0,kits-r.items[1])*p.item_price[1])
        ticks_left=view.tick_budget-view.tick
        calls_left=view.call_cap-view.calls
        # Each remaining unknown mineral can require a jettison decision; a cave
        # can break the route. Keep operating slack beyond the route totals.
        free_ticks=ticks_left-leg.ticks-survey_ticks-4*charges-2*R.USE_TICKS[1]-len(p.keel_rows)*8-25
        free_calls=calls_left-leg.calls-survey_calls-12-max(4,len(finish)//8)
        ready=bool(finish and r.tiers[3]>=shield and r.items[2]>=charges and
                   r.items[0]>=cells and r.items[1]>=kits)
        self.can_finish=bool(finish and r.tiers[3]>=shield and r.items[2]>=charges
                             and r.fuel+r.items[0]*R.CELL_FU>=reserve_fuel
                             and free_ticks>=0 and free_calls>=0 and (r.hull>health or r.items[1]))
        # Lock the sale/return before discretionary work encroaches on departure.
        trip_time=2*max(25,r.y)+100
        # Procure the whole crossing before optional capital spending. A kit is
        # useful insurance but a shortage of its price cannot veto a feasible
        # shielded descent with full hull. Keep the purchased charge in escrow.
        minimum=unpaid+max(0,charges-r.items[2])*p.item_price[2]+max(0,cells-r.items[0])*p.item_price[0]
        if base:
            if not unpaid and bit==3 and cells>p.item_max[0] and r.tiers[0]+1<len(p.tier_price[0]) and cash>=p.tier_price[0][r.tiers[0]+1]+50:
                return buy("tank")
            # The next financing trip may return empty. Keep enough working
            # capital for its refill until the whole crossing can be procured.
            service_float=ceil(tank/REFUEL_FU_PER_CREDIT) if cash<minimum else 0
            if unpaid and cash>=p.tier_price[3][r.tiers[3]+1]+service_float:
                return buy("shield")
            if (not self.departed and not unpaid and cash<minimum and r.fuel==tank and r.hull>health
                    and r.items[2]>=charges and finish and free_ticks>30):
                # On two passes, digs on the first pass become one-fuel moves
                # on the second. The extra time is the return plus re-entry,
                # and the base refill is cheaper than buying expedition cells.
                # Choose a prefix only if its return actually funds the depot.
                seen={(r.x,r.y)}
                spent=dug=earn=0
                all_visible=True
                y_up=y_down=0
                margin=R.RUBBLE_MAX*fuel_lut[8]+R.FALL_MAX*(1+R.lift_fuel(hold))
                cap=p.item_max[0]
                prefix_mass=0
                load=[0]*len(price)
                for index,(yy,xx,d) in enumerate(zip(ys,xs,finish),1):
                    xy=(int(xx),int(yy))
                    if xy in seen or t[yy,xx]==9 or (t[yy,xx]==0 and any(yy in band for band in p.keel_rows)):
                        break
                    seen.add(xy)
                    all_visible=all_visible and t[yy,xx]!=0
                    y_up+=d=="U"
                    y_down+=d=="D"
                    spent+=int(fu[yy,xx])+(d=="U")*R.lift_fuel(hold)
                    dug+=int(fu[yy,xx])-1
                    retreat=index+y_down*R.lift_fuel(hold)
                    if (spent+retreat+margin>tank or free_ticks<2*index+(y_up+y_down)*R.lift_ticks(hold)+12
                            or free_calls<2*ceil(index/R.MOVES_MAX)+8):
                        break
                    ore=int(o[yy,xx])
                    if ore:
                        prefix_mass+=R.ORE_MASS[ore-1]
                        if prefix_mass>hold:
                            break
                        earn+=R.unit_price(k.price_lo[ore-1],view.sold_surface[ore-1]+load[ore-1])
                        load[ore-1]+=1
                    needed_cells=max(0,ceil((reserve_fuel-dug-tank)/R.CELL_FU))
                    refill=ceil((spent+retreat)/REFUEL_FU_PER_CREDIT)
                    proceeds=earn if all_visible else 0
                    if (needed_cells<=cap and cash+proceeds>=refill+max(0,needed_cells-r.items[0])*p.item_price[0]
                            and dug>0):
                        seq=finish[:index]
                        positions=[(r.x,r.y),*zip(xs[:index-1],ys[:index-1])]
                        self.excavation={tuple(pos):seq[j:] for j,pos in enumerate(positions)}
                        return advance(seq)
            if not unpaid and cells<=p.item_max[0] and cash>=minimum:
                for item,needed,i in (("charge",charges,2),("fuel_cell",cells,0)):
                    if needed>r.items[i]:
                        return buy(item,needed-r.items[i])
                if r.items[1]<kits and cash>=p.item_price[1]:
                    return buy("repair_kit")
                ready=True
                if free_ticks<2*trip_time or free_calls<55:
                    self.departed=True
        if self.departed:
            self.kind="arrival"
            # Repeated damage can exhaust the insurance bought at departure.
            # Check whether the actual tunnel supports a repair and a second
            # approach before exposing critically low hull to another dig.
            exposure=hazard_hosts[ys,xs] & (t[ys,xs]!=6)
            if not base and not r.items[1] and r.hull<=health and home and (self.service_return or exposure.any()):
                by,bxx=route_cells(r.x,r.y,home)
                retreat_safe=np.isin(t[by,bxx],(1,8,10,11)).all()
                recall=bool(r.items[3] and R.heat_level(r.y,p)<=r.tiers[3])
                return_ticks=R.USE_TICKS[3] if recall else back.ticks
                return_fuel=0 if recall else back.fuel
                refill=ceil(max(0,tank-r.fuel+return_fuel)/REFUEL_FU_PER_CREDIT)
                capital=cash+sale(k.price_lo,r.cargo,view.sold_surface)-refill
                topup=max(0,min(hcap,r.hull+R.KIT_HP)-r.hull)*REPAIR_CREDITS_PER_HP
                reentry=len(home)+abs(p.spawn[0]-bx)*int(recall)
                viable=(recall or retreat_safe and r.fuel>=return_fuel)
                if (viable and capital>=topup and free_ticks>return_ticks+reentry+R.SELL_TICKS+2*R.SERVICE_TICKS
                        and free_calls>2*back.calls+6 and tank+r.items[0]*R.CELL_FU>=reserve_fuel+reentry):
                    self.service_return=True
                if self.service_return:
                    self.kind="return"
                    return use("recall") if recall else advance(home)
            if finish and self.known_hazard is None:
                dy,dx=route_cells(r.x,r.y,finish[:R.PASSIVE_R[r.tiers[4]]])
                unknown_hazard=hazard_hosts[dy,dx] & (k.hz_tot[dy,dx]==0)
                if (r.hull<=health+20 or danger[dy,dx].any()) and unknown_hazard.any() and free_ticks>30 and free_calls>10 and r.fuel+r.items[0]*R.CELL_FU>reserve_fuel+R.SCAN_FUEL:
                    return {"type":"scan"}
            if (r.x,r.y) in waypoints:
                return {"type":"scan"}
            action=advance(finish)
            if not self.voi_scans:
                self.cadence_safe = (self.can_finish and free_ticks>=R.SCAN_TICKS and free_calls>=1
                                     and r.fuel+r.items[0]*R.CELL_FU>=reserve_fuel+R.SCAN_FUEL)
            if base and action["type"]=="moves":
                if r.tiers[3]+1<len(p.tier_price[3]) and cash>=p.tier_price[3][r.tiers[3]+1] and free_ticks>2 and free_calls>2:
                    self.options.append(Option("shield",buy("shield")))
                if r.items[1]<p.item_max[1] and cash>=p.item_price[1] and free_ticks>R.USE_TICKS[1]+2 and free_calls>2:
                    self.options.append(Option("repair_kit",buy("repair_kit")))
            if action["type"]=="moves" and r.y and r.hull>health and free_ticks>20 and free_calls>8:
                spare=r.fuel+r.items[0]*R.CELL_FU-reserve_fuel
                time_slack=free_ticks
                call_slack=free_calls
                if not r.items[1] and self.known_hazard is None:
                    # Price the scans a damaged rig may need on its protected
                    # route. Each paid disk covers its actual grid coordinates.
                    unseen=hazard_hosts[ys,xs] & (t[ys,xs]!=6) & (k.hz_tot[ys,xs]==0)
                    for (_,lo,hi),codes in zip(p.bands,p.band_terrains):
                        if tuple(codes)==(6,):
                            unseen&=~((ys>=lo)&(ys<=hi))
                    disks=0
                    for i in range(len(ys)):
                        if unseen[i]:
                            before=i-R.PASSIVE_R[r.tiers[4]]
                            cy,cx=(ys[before],xs[before]) if before>=0 else (r.y,r.x)
                            unseen&=(ys-cy)**2+(xs-cx)**2>scan_radius**2
                            disks+=1
                    spare-=disks*R.SCAN_FUEL
                    time_slack-=disks*R.SCAN_TICKS
                    call_slack-=disks
                nearby=(o>0)&~seal&(capacities[o]+mass<=hold)&(abs(y-r.y)+abs(x-r.x)<=9)&(y>=r.y)
                if spare>4 and nearby.any():
                    local_cost=fcost.copy()
                    local_cost[(t==0)|(t==9)|(mass+capacities[o]>hold)]=np.inf
                    distances,local_path=routes(view,local_cost)
                    choices=np.where(nearby,value/(3+distances),0)
                    for _ in range(3):
                        oy,ox=map(int,np.unravel_index(choices.argmax(),choices.shape))
                        if choices[oy,ox]<=0:
                            break
                        choices[oy,ox]=0
                        segment=local_path(ox,oy)
                        side=measure(segment,r.x,r.y,hold)
                        ret=len(segment)*(1+R.lift_fuel(hold))
                        sy,sx=route_cells(r.x,r.y,segment)
                        ry,rx=route_cells(r.x,r.y,finish)
                        main_cells=set(zip(ry,rx))
                        # These digs consume hull in addition to the funded
                        # route. Protect a response to the next hazard on it.
                        risk=sum(hazard_hosts[i,j] and t[i,j]!=6 and (i,j) not in main_cells for i,j in zip(sy,sx))
                        if risk and r.hull+r.items[1]*R.KIT_HP<=(risk+1)*health:
                            continue
                        a=move(segment)
                        if a and side.fuel+ret<=spare and side.ticks+ret<time_slack and len(segment)*2+3<call_slack:
                            self.options.append(Option("collect",a,segment,(ox,oy),rank=float(value[oy,ox])))
            return action
        if base and ready and r.tiers[1]==0 and len(p.tier_price[1])>1 and cash>=p.tier_price[1][1]+200:
            return buy("hull")
        if base and ready and not r.items[3] and r.tiers[2]>=2 and free_ticks>2*trip_time and self.banked_trip>2*p.item_price[3] and cash>=p.item_price[3]+100:
            return buy("recall")
        if base and r.tiers[2]<3 and r.tiers[2]+1<len(p.tier_price[2]):
            hprice=p.tier_price[2][r.tiers[2]+1]
            if cash>=unpaid+supplies+hprice+100 and free_ticks>4*trip_time:
                return buy("hold")

        # When the load is still financing the launch, return on reaching
        # the liability, not repeatedly after the first low-priced chunk.
        liquidation=sale(k.price_lo,r.cargo,view.sold_surface)
        bankable=cash+liquidation>=minimum+ceil((tank-r.fuel+back.fuel)/REFUEL_FU_PER_CREDIT)
        if not base and cash<minimum and bankable and mass and free_ticks<3*trip_time:
            self.returning=True
        if not base and ((free_ticks<=back.ticks+90 or free_calls<=back.calls+20) and bankable or
                         (r.hull<=health and not r.items[1] and (mass or cash>=25)
                          and not any(o[r.y+dy,r.x+dx] and mass+capacities[o[r.y+dy,r.x+dx]]<=hold
                                      for dx,dy in OFFSETS.values() if 0<=r.x+dx<p.width and 0<=r.y+dy<p.height))):
            self.returning=True
        def head_home():
            self.kind="return"
            if r.items[3] and (not home or back.fuel+4>r.fuel or back.ticks>R.USE_TICKS[3]):
                return use("recall")
            return advance(home)

        # A financed rig in the field can sometimes reach the depot for less
        # than returning, selling and repeating its approach. Reprice the
        # actual remaining route before spending that return reserve.
        if (not base and r.tiers[3]>=shield and
                (free_ticks<=back.ticks+trip_time or cash<minimum and cash<ceil(tank/REFUEL_FU_PER_CREDIT))):
            field=copy(self)
            field.departed=True
            action=field.plan(view,action_set)
            if field.can_finish:
                self.departed=True
                self.kind,self.finish,self.options=field.kind,field.finish,field.options
                self.cadence_safe=field.cadence_safe
                self.can_finish=True
                return action
        if self.returning:
            return head_home()
        # A dig on the financed descent both earns this trip's revenue and
        # removes a future dig. Credit the reusable part of its excavation.
        saved=np.zeros_like(cost)
        saved[ys,xs]=np.maximum(0,dt[ys,xs]-1)+.35*np.maximum(0,fu[ys,xs]-1)
        fc=cost+gap_cost-.3*saved
        fc[(t==9)|(mass+capacities[o]>hold)] = np.inf
        if r.hull<=health and not r.items[1]:
            fc[(o==0)&((t==0)|((t>=2)&(t<=7)))&(y>=R.HAZARD_MIN_ROW)]+=180
        for lo,hi,level in p.heat_bands:
            if level>r.tiers[3]:
                fc[lo:hi+1]=np.inf
        dist,path=routes(view,fc)
        # Estimate the value of a short harvesting circuit around each target.
        # Visible filled neighbours are bankable; unseen lode frontiers have
        # the published blob density, type mix and remaining illuminated area.
        room=hold-mass
        unk=t==0
        # Compare whole loads at visible deposits with excursions to survey disks.
        # The approach can be amortised over several sale trips to a large vein.
        pad=np.pad((o>0).astype(int),2)
        filled=sum(pad[i:i+p.height,j:j+p.width] for i in range(5) for j in range(5))
        units=np.minimum(room//np.maximum(1,capacities[o]),filled)
        rank=np.where(o>0,value*(1+.85*np.maximum(0,units-1)),0)/(18+dist+.8*y)

        out=np.zeros_like(cost)
        rad=R.SCAN_R[r.tiers[4]]
        slots=np.zeros_like(cost)
        # Public mineral densities per province, mixed by the belief's province probability.
        for weight,spec,rates in province_bands(self.vent_prob):
            for idx,(_,lo,hi) in enumerate(p.bands):
                scatter=weight*rates[idx]/1000
                expected=sum(price[j-1]*w/1000 for j,w in R.SCATTER_MIX[idx])
                out[lo:hi+1]+=scatter*expected
                slots[lo:hi+1]+=scatter
            for _,(lo,hi),count,size,mix,_,_ in spec:
                density=weight*count*sum(size)/2*R.VEIN_FILL_PERMILLE/1000/((hi-lo+1)*p.width)
                out[lo:hi+1]+=density*sum(price[j-1]*w/1000 for j,w in mix)
                slots[lo:hi+1]+=density
        # Revealed ore inside a finite connected vein carries information
        # across the light boundary. Keep mined observations for this proposal.
        for (lo,hi),mix in sorted({(row[1],row[4]) for spec in SPECS for row in spec}):
            for ore,_ in mix:
                patch=self.minerals[lo:hi+1]==ore
                if not patch.any():
                    continue
                padded=np.pad(patch.astype(float),2)
                neighbors=sum(padded[a:a+hi-lo+1,b:b+p.width] for a in range(5) for b in range(5))
                excess=np.minimum(.5,neighbors*.075)
                out[lo:hi+1]+=excess*price[ore-1]
                slots[lo:hi+1]+=excess
        def disk_sum(a):
            pad=np.pad(a*unk,rad)
            sums=np.pad(np.cumsum(pad,axis=1),((0,0),(1,0)))
            counts=np.zeros_like(out)
            for dy in range(-rad,rad+1):
                dx=int(np.sqrt(rad*rad-dy*dy))
                row=sums[rad+dy:rad+dy+p.height]
                counts+=row[:,rad+dx+1:rad+dx+1+p.width]-row[:,rad-dx:rad-dx+p.width]
            return counts
        discoveries=disk_sum(slots)
        gain=disk_sum(out)*np.minimum(1,room/(20*np.maximum(1,discoveries)))
        # Pay for travel, a scan, the local extraction loop and a loaded return.
        explore=gain/(35+dist+1.3*y+4*discoveries)
        # Opening a new deep access road is a distinct investment. A later
        # return can reuse it, but this trip must first reach the prospective
        # vein, mine a saleable load and lift that load along the actual road.
        lode=band_rows("lode")[0]
        if not np.any((t[lode:]==1)|(o[lode:]>0)):
            explore[y>=lode]*=.8
        # Shallow exploration can use the entire 1-tick surface to reach a
        # different field before digging, keeping capital available for gates.
        shallow=p.bands[1][2]
        frac=np.count_nonzero(unk[1:shallow+1])/max(1,shallow*p.width)
        if frac>.38 and not np.any(o>=4):
            explore[y<=shallow]*=1.6
        can_survey=(free_ticks>back.ticks+85 and free_calls>back.calls+18 and
                    r.fuel>back.fuel+R.SCAN_FUEL+25 and r.hull>health)
        if can_survey:
            rank=np.maximum(rank,np.where(unk,.88,.7)*explore)
        else:
            rank=np.maximum(rank,np.where(unk,.6*explore,0))
        # Compare the remaining liability with our actual net earning rate.
        # If the gate will miss its funding deadline, make bankable ore compete
        # at the return for the entire load, including the loaded trip home.
        # Gross unexplored disk value cannot pay this liability at the base.
        equity=(cash+liquidation+sum(p.tier_price[3][1:r.tiers[3]+1])
                -p.start_credits+(p.bit_price[bit] if bit else 0))
        needed=max(0,minimum-cash)
        income_rate=equity/max(1,view.tick)
        if self.net_rate is not None:
            income_rate=min(income_rate,self.net_rate)
        tight=needed and (needed>max(0,free_ticks)*max(0,income_rate) or cash<ceil(tank/REFUEL_FU_PER_CREDIT))
        if tight and self.banked_trip and view.tick>free_ticks//2 and np.any(o):
            feasible=[]
            known=np.where((o>0)&np.isfinite(dist),value*(1+np.maximum(0,units-1))/(18+dist+y),0.)
            for _ in range(min(24,np.count_nonzero(known))):
                oy,ox=map(int,np.unravel_index(known.argmax(),known.shape))
                seq=path(ox,oy)
                known[oy,ox]=0
                if not seq:
                    continue
                iy,ix=route_cells(r.x,r.y,seq)
                picked=np.bincount(o[iy,ix],minlength=len(price)+1)[1:]
                load=mass+int(picked@capacities[1:])
                if load>hold:
                    continue
                # Extend the access route over the adjacent known vein. Score
                # each possible load at its own lift tier and market counters.
                cx,cy=ox,oy
                seen=set(zip(iy,ix))
                circuit=seq
                fuel_used=measure(seq,r.x,r.y,load)
                best_rate=0.
                for _ in range(room//min(R.ORE_MASS)+1):
                    lift=R.lift_fuel(load)
                    retrace=back.fuel+home.count("U")*(lift-R.lift_fuel(mass))+len(circuit)+circuit.count("D")*lift
                    total_fuel=fuel_used.fuel+retrace
                    reserve=R.RUBBLE_MAX*fuel_lut[8]+R.FALL_MAX*(1+lift)
                    if total_fuel+reserve>r.fuel and not r.items[3]:
                        break
                    sales=sale(tuple((int(a)+int(b))//2 for a,b in zip(k.price_lo,k.price_hi)),
                               picked,tuple(a+b for a,b in zip(view.sold_surface,r.cargo)))
                    net=sales-total_fuel/REFUEL_FU_PER_CREDIT
                    best_rate=max(best_rate,net/(12+fuel_used.ticks+len(circuit)+back.ticks))
                    neighbors=[]
                    for direction,(dx,dy) in OFFSETS.items():
                        nx,ny=cx+dx,cy+dy
                        if not (0<=nx<p.width and 0<ny<p.depot_row) or (ny,nx) in seen:
                            continue
                        ore=int(o[ny,nx])
                        if ore and load+capacities[ore]<=hold and np.isfinite(fc[ny,nx]):
                            neighbors.append((-price[ore-1]/dt[ny,nx],direction,nx,ny,ore))
                    if not neighbors:
                        break
                    _,d,cx,cy,ore=min(neighbors)
                    seen.add((cy,cx))
                    picked[ore-1]+=1
                    load+=capacities[ore]
                    circuit+=d
                    fuel_used=Leg(circuit,fuel_used.fuel+fu[cy,cx]+(d=="U")*lift,
                                  fuel_used.ticks+dt[cy,cx]+(d=="U")*R.lift_ticks(load),0)
                if best_rate>0:
                    feasible.append((best_rate,oy,ox))
            if feasible and (max(feasible)[0]>=needed/max(1,free_ticks) or cash<ceil(tank/REFUEL_FU_PER_CREDIT)):
                rank.fill(0)
                for score,oy,ox in feasible:
                    rank[oy,ox]=score
                can_survey=False
        local_scan=explore[r.y,r.x]
        for ey,ex in self.exhausted:
            rank[ey,ex]=0
        rank[y>max((v[1][1] for spec in SPECS for v in spec),default=p.depot_row)]=0
        rank[~np.isfinite(dist)]=0
        separation=abs(x-r.x)+abs(y-r.y)
        projected_mass=np.minimum(hold,mass+capacities[o])
        return_floor=back.fuel+home.count("U")*(projected_mass//80-R.lift_fuel(mass))
        target_floor=2*separation+np.maximum(0,y-r.y)*(projected_mass//80)
        if not r.items[3]:
            rank[return_floor+target_floor+6>r.fuel]=0
        # At a reached deposit, swap cheap surface chunks for more valuable
        # ore. The reversal to the current public tunnel must still be funded.
        available=r.fuel
        if mass and not self.returning and free_ticks>back.ticks+50:
            best_gain=0
            swap=None
            for d,(dx,dy) in OFFSETS.items():
                nx,ny=r.x+dx,r.y+dy
                if not (0<=nx<p.width and 0<=ny<p.height):
                    continue
                ore=int(o[ny,nx])
                if not ore or R.heat_level(ny,p)>r.tiers[3]:
                    continue
                over=mass+R.ORE_MASS[ore-1]-hold
                if over<=0:
                    continue
                lost=0
                remove={}
                for j in sorted(range(len(r.cargo)),key=lambda j:price[j]/R.ORE_MASS[j]):
                    n=min(r.cargo[j],ceil(over/R.ORE_MASS[j]))
                    if n>0:
                        remove[R.ORE_GLYPHS[j]]=n
                        lost+=n*price[j]
                        over-=n*R.ORE_MASS[j]
                    if over<=0:
                        break
                swap_gain=price[ore-1]-lost
                if swap_gain>max(best_gain,20) and r.fuel>back.fuel+int(fu[ny,nx])+home.count("U")*(R.lift_fuel(hold)-R.lift_fuel(mass))+15:
                    swap=dict(type="jettison",items=remove)
                    best_gain=swap_gain
            if swap:
                return swap
        route=None
        for _ in range(16):
            yy,xx=map(int,np.unravel_index(rank.argmax(),rank.shape))
            if rank[yy,xx]<=0:
                break
            seq=path(xx,yy)
            prefix=move(seq)
            if prefix:
                walked=prefix["seq"]
                forward=measure(walked,r.x,r.y,mass)
                wy,wx=route_cells(r.x,r.y,walked)
                end_mass=min(hold,mass+int(capacities[o[wy,wx]].sum()))
                lift=R.lift_fuel(end_mass)
                retreat=len(walked)+walked.count("D")*lift+back.fuel+home.count("U")*(lift-R.lift_fuel(mass))
                reserve=R.RUBBLE_MAX*fuel_lut[8]+R.FALL_MAX*(1+lift)
                while walked and (not r.items[3] and forward.fuel+retreat+reserve>available):
                    walked=walked[:-1]
                    forward=measure(walked,r.x,r.y,mass)
                    retreat=len(walked)+walked.count("D")*lift+back.fuel+home.count("U")*(lift-R.lift_fuel(mass))
                if walked:
                    route=walked
                    break
            rank[yy,xx]=0
        # With a useful load in hand, avoid speculative distant targets.
        held=sum(n*v for n,v in zip(r.cargo,price))
        marginal=(value[yy,xx] if o[yy,xx] else .45*gain[yy,xx]) if route else 0.
        extra=(dist[yy,xx]+max(0,yy-r.y)+.4*abs(xx-r.x)) if route else np.inf
        # The cost of a fifth chunk beside the rig is one dig. Charging that
        # chunk another whole base round trip systematically underfills holds.
        rate=held/max(1,2*back.ticks+20)
        if not base and (route is None or room<min(R.ORE_MASS) or
                         (mass and room<hold*.6 and extra*rate>marginal)):
            self.returning=True
            return head_home()
        if route:
            # Offer the public financing road itself as a shared continuation
            # after every competing information option. A paid scan can then
            # improve on an executable plan even when the kernel tapes fail.
            site=(xx,yy)
            farm=simplify(bx,0,reverse(home)+path(*site))
            cx,cy=site
            visited=set(zip(*route_cells(bx,0,farm)))
            for _ in range(hold//min(R.ORE_MASS)):
                neighbors=[]
                for direction,(dx,dy) in OFFSETS.items():
                    nx,ny=cx+dx,cy+dy
                    if 0<=nx<p.width and 0<ny<p.depot_row and o[ny,nx] and not seal[ny,nx] and (ny,nx) not in visited:
                        neighbors.append((-value[ny,nx]/dt[ny,nx],direction,nx,ny))
                if not neighbors:
                    break
                _,direction,cx,cy=min(neighbors)
                visited.add((cy,cx))
                farm+=direction
            self.road=Road(home,farm,finish,(bx,0),site,reserve_fuel)
            self.mine_rate=rank.max()
            self.kind="finance"
            # Buying the remaining shield and cells also costs mining time.
            # Price optional travel against the observed post-service earning
            # rate and credit only the load already available for liquidation.
            debt=max(0,minimum-cash-liquidation)
            next_y,next_x=route_cells(r.x,r.y,route)
            stock=np.bincount(o[next_y,next_x],minlength=len(price)+1)[1:]
            banked=sale(k.price_lo,tuple(a+b for a,b in zip(r.cargo,stock)),view.sold_surface)
            repayment=ceil((tank-r.fuel+forward.fuel+retreat)/REFUEL_FU_PER_CREDIT)
            funded=cash+banked>=minimum+repayment
            needs_load=cash+liquidation<minimum+repayment
            acquisition_fuel=forward.fuel+retreat+reserve
            finance_time=ceil(debt/max(.05,income_rate)) if debt else 0
            discretionary_ticks=free_ticks-finance_time
            self.slack=can_survey and discretionary_ticks>back.ticks+R.SCAN_TICKS
            self.scan_budget=(available-back.fuel>R.SCAN_FUEL+30 and
                              bool(discoveries[r.y,r.x]>0))
            if not self.voi_scans:
                self.cadence_safe = (r.hull>health and available>=acquisition_fuel+R.SCAN_FUEL
                                     and free_ticks>=forward.ticks+back.ticks+R.SCAN_TICKS
                                     and free_calls>=forward.calls+back.calls+1)
            def admit(option):
                if not self.slack:
                    return False
                if option.kind=="scan":
                    return (self.scan_budget and local_scan>.3*self.mine_rate and
                            (not needs_load or available>=R.SCAN_FUEL+acquisition_fuel))
                if option.kind not in ("frontier","mine","move_scan","burn_probe","heat_probe","kernel","trip"):
                    return False
                batch=option.action.get("seq","")
                if not batch or safe_prefix(view,batch,action_set)!=batch:
                    return False
                oy,ox=route_cells(r.x,r.y,batch)
                possible_mass=min(hold,mass+int(capacities[o[oy,ox]].sum()))
                lift=R.lift_fuel(possible_mass)
                leg=measure(batch,r.x,r.y,hold)
                retrace=back.fuel+home.count("U")*(lift-R.lift_fuel(mass))+len(batch)+batch.count("D")*lift
                extra=R.SCAN_FUEL if option.kind=="move_scan" else 0
                if needs_load and not route.startswith(batch):
                    rejoin=len(batch)+batch.count("D")*lift
                    extra_used=leg.fuel+rejoin+extra
                    if (available<extra_used+acquisition_fuel or
                            cash+banked<minimum+repayment+ceil(extra_used/REFUEL_FU_PER_CREDIT)
                            or possible_mass+int(stock@capacities[1:])>hold):
                        return False
                if r.fuel<leg.fuel+retrace+extra+R.FALL_MAX*(1+lift)+R.RUBBLE_MAX*fuel_lut[8]:
                    return False
                if discretionary_ticks<=leg.ticks+len(batch)*(1+R.lift_ticks(hold))+back.ticks+R.SCAN_TICKS+70:
                    return False
                if free_calls<=back.calls+len(batch)+18:
                    return False
                if option.kind=="heat_probe":
                    return (len(option.seq)==1 and
                            r.hull>health+R.HEAT_RATE_RANGE[1]*R.dig_ticks(6,bit))
                return option.sense or bool(o[oy,ox].any()) or batch==route
            # Discretionary route changes must leave the crossing funded.
            # Until this loaded return can meet the invoice, the supported
            # financing program is the only candidate with an arrival reserve.
            if funded:
                self.admit=admit
                self.options.append(Option("finance",{"type":"moves","seq":route},route))

            if self.voi_scans and can_survey and self.scan_budget and local_scan>max(.25,self.mine_rate*.82):
                return {"type":"scan"}
            return {"type":"moves","seq":route}
        if ready and base:
            self.departed=True
            return advance(finish)
        return advance(home or finish)


def arrival_rollouts(view,belief,backbone,plan,rng,cfg,action_set,guard):
    """Compare the remaining descent directly with a bounded ore pickup.
    The scratch rig handles cargo overflow, damage, fall rejoin and cells.
    Every policy returns to the identical public road after its side trip.
    """
    rs=rig_state(view,action_set)
    candidates=[backbone,*plan.options]
    ticket=int(rng.integers(2**31))
    screen=belief.draw(rng,cfg["particles"])
    kernel_options(screen,view,action_set,cfg,ticket,guard)
    risk_cache={}
    insurance=any(o.action["type"]=="buy" for o in candidates)
    ys,xs=route_cells(view.rig.x,view.rig.y,plan.finish)
    fixed=insurance and np.all((view.know.terrain_k[ys,xs]!=0)&(view.know.terrain_k[ys,xs]!=9))
    def run(w,opt,q):
        scenario=replace(w,hazard=np.zeros_like(w.hazard),heat_rate=0) if fixed else w
        runner=Corridor(scenario,rs)
        runner.slow_left=min(rs.tick_budget-rs.tick,4*view.height)
        road=plan.finish
        if opt.action["type"]=="buy":
            if not runner.transact("buy",opt.action["item"]):
                return 0,0,runner.model.calls
        elif opt is not backbone:
            if not runner.traverse(opt.seq):
                return 0,0,runner.model.calls
            road=simplify(runner.model.rig.x,runner.model.rig.y,reverse(opt.seq)+road)
        start=runner.model.rig
        arrived=runner.traverse(road) and runner.model.outcome=="arrived"
        success=float(arrived)
        if arrived and fixed:
            margins=(runner.model.rig.fuel+runner.model.rig.items[0]*R.CELL_FU,
                     rs.tick_budget-runner.model.tick,rs.call_cap-runner.model.calls)
            key=(id(q),start.hull,start.items,start.tiers,w.gas_dmg,w.cave_dmg,w.heat_rate,margins)
            if key not in risk_cache:
                risk_cache[key]=route_survival(replace(view,rig=start),road,belief,w,q,margins,guard)
            success=risk_cache[key]
        return success*runner.model.rig.credits,success,runner.model.calls
    n=cfg["outer"]
    origins=[]
    outer=belief.draw(rng,2*n,origins=origins)
    scores,arrivals,calls=([[] for _ in candidates] for _ in range(3))
    def sample(j,i):
        guard()
        value,success,used=run(outer[i],candidates[j],origins[i])
        scores[j].append(value)
        arrivals[j].append(success)
        calls[j].append(used)
    for j in range(len(candidates)):
        for i in range(n):
            sample(j,i)
    order=paired_order(scores,arrivals,calls,candidates)
    if len(order)>1:
        a,b=order[:2]
        diff=np.subtract(scores[a],scores[b])
        if diff.std(ddof=1)/np.sqrt(n)>diff.mean():
            for j in (a,b):
                for i in range(n,2*n):
                    sample(j,i)
            order=paired_order(scores,arrivals,calls,candidates)
    return candidates[order[0]] if any(arrivals[order[0]]) else backbone
