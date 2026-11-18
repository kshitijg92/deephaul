"""Common-world route options, finite-particle lookahead and risk integration."""
from dataclasses import dataclass, replace
from frp_belief import ConditionalPanel
from heapq import heappop, heappush
from functools import lru_cache
import json
from math import ceil

import numpy as np

from dh_api import public_rules as R
from dh_api.local_preview import plan_path
from frp_model import Model, OFFSETS, rig_state, safe_prefix, sale
from trip_kernel import complete, propose


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":")).encode()


def choose_continuation(payoffs):
    """Rows are executable shared policies; columns are equally weighted worlds."""
    return int(np.argmax(np.mean(payoffs,axis=1)))


def survival_dp(hull, kits, capacity, steps):
    """Each step gives gas/cave probabilities and already rounded integer costs.
    The kit handler can observe its current hull; it pays departure heat before healing.
    Cave cost includes per-fall armour and fall-row heat on the given route.
    """
    dist = np.zeros((kits+1,capacity+1))
    dist[kits,hull] = 1
    for gas,cave,gdamage,cdamage,heat,kit_heat in steps:
        ready = dist.copy()
        threshold = max(gdamage,cdamage)+heat
        h = np.arange(1,min(capacity,threshold+kit_heat+1))
        if len(h):
            for k in range(1,kits+1):
                ready[k,h] -= dist[k,h]
                ok = h[h>kit_heat]
                np.add.at(ready[k-1],np.minimum(capacity,ok-kit_heat+R.KIT_HP),dist[k,ok])
        dist = np.zeros_like(ready)
        for prob,damage in ((1-gas-cave,heat),(gas,heat+gdamage),(cave,heat+cdamage)):
            if damage<capacity and prob:
                dist[:,1:capacity-damage+1] += prob*ready[:,1+damage:]
    return float(dist.sum())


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
    if r.fuel>=R.SCAN_FUEL and view.tick+R.SCAN_TICKS<view.tick_budget:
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


def route_survival(view,seq,belief,rule_sample=None,geometry_sample=None):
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
    for y,x,g,c in zip(ys,xs,pg,pc):
        tile = int(terrain[y,x])
        if (y,x) in seen:
            tile,g,c=1,0.,0.
        seen.add((y,x))
        hot = heat_rate if R.heat_level(y,p)>r.tiers[3] else 0
        ticks = R.dig_ticks(tile,r.bit_active) if 2<=tile<=8 else 1
        fall = 0
        for fy in range(y+1,min(p.depot_row,y+1+R.FALL_MAX)):
            if terrain[fy,x]!=1 or R.heat_level(fy,p)>r.tiers[3]+1:
                break
            fall += R.armour(R.FALL_DMG,ha) + heat_rate*(R.heat_level(fy,p)>r.tiers[3])
        if g or c or hot:
            steps.append((g,c,R.armour(R.gas_after_shield(gas,r.tiers[3]),ha),
                          R.armour(cave,ha)+fall,ticks*hot,R.USE_TICKS[1]*heat_rate*(R.heat_level(previous_y,p)>r.tiers[3])))
        previous_y=y
    return survival_dp(r.hull,r.items[1],p.tier_value[1][ha],steps)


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


def decide(view,belief,rng,cfg,action_set,guard,incumbent):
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
    programs = proposals + opts
    pool = []
    seen = set()
    for o in programs:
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
    ordinary = next((o for o in pool if not o.sense),None)
    if ordinary and all(o.sense for o in opts):
        opts[-1] = ordinary
    # Cached tapes are coordinate-free action programs, with no outer-world decisions.
    library = list(dict((canonical(o.tape),o.tape) for o in proposals if o.tape).values())[:2]
    if descent:
        library.append(tuple({"type":"moves","seq":descent[i:i+R.MOVES_MAX]}
                             for i in range(0,len(descent),R.MOVES_MAX)))
    circuits = roads(view,worlds,home,cfg)
    return evaluate(view,belief,opts,library,rs,ticket,rng,cfg,guard,circuits,incumbent)


def evaluate(view,belief,opts,library,rs,ticket,rng,cfg,guard,circuits,incumbent):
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
                        value=ctrl.play(circuits[j-len(library)],rejoin,cfg)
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
                    risk_cache[key]=route_survival(replace(view,rig=before),fixed_road,belief,outer[i],geometry[i])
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
        for _ in range(3*max(n[3][1] for n in R.VEIN_SPEC)):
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
        self.slow_left = R.MOVES_MAX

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
