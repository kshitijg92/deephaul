"""Sequential inference over public evidence, including readings on consumed hazards."""
from dataclasses import dataclass, replace
from hashlib import blake2b
import json

import numpy as np

from dh_api import public_rules as R
from frp_model import OFFSETS
from frp_sampler import SPECS, Sampler, VENT_PRIOR, geometry_sweep
from trip_kernel import Scenario


def probabilities(terrain, ore, ring, multipliers):
    """Per-tile prior probabilities of gas and cave, including unfilled blob hosts."""
    y = np.arange(terrain.shape[0])[:,None]
    h = terrain.shape[0]
    g,c = multipliers
    gas = np.broadcast_to(R.gas_ppm(y,int(g),h)*1e-6,terrain.shape)
    cave = np.broadcast_to(R.cave_ppm(y,int(c),h)*1e-6,terrain.shape)
    rate = R.ring_permille(int(g),int(c))
    replacement = np.where(ring==1,rate//2,rate)/1000
    eligible = (y>=R.HAZARD_MIN_ROW)&(terrain>=2)&(terrain<=7)&(ore==0)&(terrain!=6)
    gas = np.where(ring,replacement*(R.RING_GAS_PERMILLE/1000),gas)
    cave = np.where(ring,replacement*(1-R.RING_GAS_PERMILLE/1000),cave)
    return np.where(eligible,gas,0.),np.where(eligible,cave,0.)


def scan_logs(positive, negative):
    s = 1-np.asarray(R.FN_PERMILLE)/1000
    f = np.asarray(R.FP_PERMILLE)/1000
    axes = (-1,)+(1,)*(positive.ndim-1)
    def total(p):
        return np.sum(positive*np.log(p).reshape(axes) + negative*np.log1p(-p).reshape(axes),axis=0)
    return total(s),total(f)


def hazard_evidence(gas,cave,lh,lc,exposure):
    """Joint log evidence and P(any hazard | scans,dig); -1 denotes no dig."""
    p = np.minimum(1,gas+cave)
    with np.errstate(divide="ignore",invalid="ignore"):
        hit = np.log(p)+lh
        clean = np.log1p(-p)+lc
        denominator = np.logaddexp(hit,clean)
        post = np.where(p>0,np.exp(hit-denominator),0)
        loglike = np.select([exposure==0,exposure==1,exposure==2,exposure==3],
                            [clean,np.log(gas)+lh,np.log(cave)+lh,hit],default=denominator)
    return loglike,np.where(exposure<0,post,exposure>0)


class Evidence:
    def __init__(self,shape):
        self.original = np.zeros(shape,np.uint8)
        self.ore = np.zeros(shape,np.uint8)
        self.changed = np.zeros(shape,bool)
        self.exposure = np.full(shape,-1,np.int8)
        self.positive = np.zeros((len(R.FN_PERMILLE),*shape),np.int32)
        self.negative = np.zeros_like(self.positive)
        self.view = None

    def observe(self,view,receipt,action):
        prev,now = self.view,view.know
        if prev and prev.calls == view.calls:
            return False
        if prev and receipt and receipt.get("kind")=="result":
            before = prev.know
            if action and action["type"]=="scan" and receipt["ok"]:
                n = now.hz_tot.astype(np.int32)-before.hz_tot
                k = now.hz_pos.astype(np.int32)-before.hz_pos
                tier = prev.rig.tiers[4]
                # Rubble is an intervention with no original hazard.
                mask = ~self.changed
                self.positive[tier] += np.where(mask,np.maximum(k,0),0)
                self.negative[tier] += np.where(mask,np.maximum(n-k,0),0)
            events = receipt["events"]
            hits = {tuple(e["pos"]):1 if e["e"]=="gas" else 2 for e in events if e["e"] in ("gas","cave")}
            digs = {tuple(e["pos"]):R.TERRAIN_GLYPHS.index(e["terrain"]) for e in events if e["e"]=="dig"}
            ore = {tuple(e["pos"]):R.ORE_GLYPHS.index(e["ore"])+1 for e in events if e["e"]=="pickup"}
            if action and action["type"]=="moves":
                seq = action["seq"][:receipt["executed"]]
                x,y = prev.rig.x,prev.rig.y
                truncated = any(e["e"]=="more" for e in events)
                for i,d in enumerate(seq):
                    dx,dy = OFFSETS[d]
                    x,y = x+dx,y+dy
                    if self.changed[y,x]:
                        continue
                    t = digs.get((x,y),int(before.terrain_k[y,x]))
                    if t in (1,10,11):
                        continue
                    if t:
                        self.original[y,x] = t
                    if (x,y) in ore:
                        self.ore[y,x] = ore[x,y]
                    known_ore = before.terrain_k[y,x]!=0 or (x,y) in ore or not truncated
                    if known_ore and not self.ore[y,x] and 2<=t<=7 and t!=6 and y>=R.HAZARD_MIN_ROW:
                        hit = hits.get((x,y),0)
                        if i+1==len(seq) and receipt["interrupted"]=="hazard_damage" and not hit:
                            hit = 3
                        self.exposure[y,x] = hit
                    self.changed[y,x] = True
            if action and action.get("item")=="charge" and action["type"]=="use" and receipt["ok"]:
                dx,dy = OFFSETS[action["dir"]]
                x,y = prev.rig.x+dx,prev.rig.y+dy
                self.changed[max(1,y-1):min(view.height-1,y+2),max(0,x-1):min(view.width,x+2)] = True
            self.changed |= (before.terrain_k!=0)&(before.terrain_k!=now.terrain_k)
        fresh = (self.original==0)&(now.terrain_k!=0)&~self.changed
        self.original[fresh] = now.terrain_k[fresh]
        self.ore[fresh] = now.ore_k[fresh]
        self.view = view
        self.lh,self.lc = scan_logs(self.positive,self.negative)
        return bool(fresh.any())


def normalise(log_w):
    w = np.asarray(log_w,dtype=float)
    if len(w)==0 or not np.isfinite(w).any():
        return np.zeros_like(w)
    w = np.exp(w-np.max(w))
    return w/w.sum()


def systematic(weights,rng,n=None):
    n = len(weights) if n is None else n
    return np.minimum(len(weights)-1,np.searchsorted(np.cumsum(weights),(np.arange(n)+rng.random())/n))


@dataclass
class Particle:
    geometry: object
    multipliers: tuple
    evidence: float = 0.


class Belief:
    def __init__(self,view,config):
        self.profile = R.profile(view.profile)
        self.data = Evidence((view.height,view.width))
        self.config = config
        self.particles = []
        self.weights = np.zeros(0)
        self.rebuilds = self.accepted = self.proposals = 0
        self.ess = 0.
        self.sampler = None

    @property
    def vent_probability(self):
        """Particle estimate of P(vent province) (the prior before any particle exists).

        With 24 particles it collapses to 0 or 1 after each resample, so it only steers the
        province proposal (clipped and importance-corrected); see province_hint.
        """
        if not self.particles:
            return VENT_PRIOR
        return float(np.dot(self.weights,[q.geometry.vent for q in self.particles]))

    @property
    def province_hint(self):
        """P(vent) for the public heuristics: exact once observed ore forces the province, else the prior."""
        forced = getattr(self.sampler,"forced",None)
        return VENT_PRIOR if forced is None else float(forced)

    def multiplier(self,rng):
        lo,hi = R.MULT_RANGE
        return tuple(map(int,rng.integers(lo,hi+1,2)))

    def likelihood(self,p):
        g,d = p.geometry,self.data
        gas,cave = probabilities(g.terrain,g.ore,g.ring,p.multipliers)
        logp,_ = hazard_evidence(gas,cave,d.lh,d.lc,d.exposure)
        return float(logp.sum())

    def update(self,view,receipt,action,rng,guard):
        d,k = self.data,self.config["particles"]
        fresh = d.observe(view,receipt,action)
        old = self.particles
        good,w = [],[]
        known = d.original!=0
        for q,weight in zip(old,self.weights):
            g = q.geometry
            if np.any(g.terrain[known]!=d.original[known]) or np.any(g.ore[known]!=d.ore[known]):
                continue
            like = self.likelihood(q)
            if np.isfinite(like):
                w.append(np.log(max(weight,1e-300))+like-q.evidence)
                good.append(replace(q,evidence=like))
        if fresh or self.sampler is None:
            self.sampler = Sampler(d.original.copy(),d.ore.copy(),self.profile,self.config["terrain_beta"])
        if good:
            # Propose provinces near the surviving particles' mixture (importance-corrected).
            self.sampler.q_vent = float(np.dot(normalise(w),[q.geometry.vent for q in good]))
        if not good or fresh and len(good)<k:
            self.rebuilds += 1
            proposed,logs = [],[]
            # Independent full latent traces with a deterministic rejection budget.
            for _ in range(self.config["geometry_attempts"]):
                guard()
                g = self.sampler.draw(rng)
                self.proposals += 1
                if g is None:
                    continue
                q = Particle(g,self.multiplier(rng))
                q.evidence = self.likelihood(q)
                if np.isfinite(q.evidence):
                    proposed.append(q)
                    logs.append(g.log_weight+q.evidence)
                    self.accepted += 1
                if len(proposed)>=k:
                    break
            if proposed:
                mw = normalise(logs)
                mix = max(1/k,(k-len(good))/k) if good else 1.
                weights = np.r_[normalise(w)*(1-mix),mw*mix]
                good += proposed
            else:
                weights = normalise(w)
        else:
            weights = normalise(w)
        self.ess = float(1/np.dot(weights,weights)) if len(weights) else 0.
        if not good:
            self.particles,self.weights = [],weights
            return False
        if len(good)!=k or self.ess<k/2:
            pool = good
            indices = systematic(weights,rng,k)
            good = [replace(pool[i]) for i in indices]
            for _ in range(2):
                for q in good:
                    guard()
                    q.geometry,accepted = geometry_sweep(q.geometry,d.original,self.profile,
                                                          self.config["terrain_beta"],rng)
                    # These moves keep every observed host and its ring class.
                    self.proposals += 3
                    self.accepted += accepted
                    q2 = Particle(q.geometry,self.multiplier(rng))
                    ll = self.likelihood(q2)
                    self.proposals += 1
                    if np.log(rng.random()) < min(0,ll-q.evidence):
                        q.multipliers,q.evidence = q2.multipliers,ll
                        self.accepted += 1
            weights = np.full(k,1/k)
        self.particles,self.weights = good,weights
        return True

    def draw(self,rng,n,origins=None):
        d = self.data
        k = d.view.know
        result = []
        for i in rng.choice(len(self.weights),n,p=self.weights):
            q = self.particles[int(i)]
            if origins is not None:
                origins.append(q)
            g = q.geometry
            gas,cave = probabilities(g.terrain,g.ore,g.ring,q.multipliers)
            _,post = hazard_evidence(gas,cave,d.lh,d.lc,d.exposure)
            frac = np.divide(gas,gas+cave,out=np.zeros_like(gas),where=gas+cave>0)
            u = rng.random(post.shape)
            hz = np.where(u<post*frac,1,np.where(u<post,2,0)).astype(np.uint8)
            hz[d.changed] = 0
            terrain = np.where(d.changed,k.terrain_k,g.terrain)
            ore = np.where(d.changed,k.ore_k,g.ore)
            def value(exact,bounds):
                return int(rng.integers(bounds[0],bounds[1]+1)) if exact<0 else exact
            result.append(Scenario(self.profile.name,terrain,ore,hz,
                tuple(map(int,rng.integers(k.price_lo,np.asarray(k.price_hi)+1))),
                tuple(map(int,rng.integers(k.burn_lo,np.asarray(k.burn_hi)+1))),
                value(k.dmg_seen[0],R.GAS_DMG_RANGE),value(k.dmg_seen[1],R.CAVE_DMG_RANGE),
                value(k.heat_rate_seen,R.HEAT_RATE_RANGE)))
        return result


def history_rng(root, state, history):
    h = blake2b(digest_size=16)
    h.update(json.dumps([root,state],sort_keys=True,separators=(",",":")).encode())
    h.update(history)
    return np.random.default_rng(int.from_bytes(h.digest(),"big"))


@dataclass(frozen=True)
class RevealedMap:
    terrain: np.ndarray
    ore: np.ndarray
    veins: np.ndarray
    hazard: np.ndarray


class DiagnosticBelief:
    """The registered reset projection is the prior. Live excavations override it."""
    def __init__(self,info,config,rng):
        self.config = config
        self.profile = R.profile(info["profile"])
        shape = (info["height"],info["width"])
        oracle = info["oracle"]
        source = oracle["map"]
        terrain = np.array([[R.TERRAIN_GLYPHS.index(g) for g in row]
                            for row in source["terrain"]],dtype=np.uint8)
        if terrain.shape != shape:
            raise ValueError("diagnostic terrain dimensions differ from reset")
        def layer(entries,decode):
            grid = np.zeros(shape,np.uint8)
            for x,y,value in entries:
                if not (0<=x<shape[1] and 0<=y<shape[0]):
                    raise ValueError("diagnostic coordinate outside the map")
                grid[y,x] = decode(value)
            return grid
        self.original = RevealedMap(terrain,layer(source["ores"],lambda g:R.ORE_GLYPHS.index(g)+1),
                                    layer(source["veins"],int),layer(oracle["hazards"],{"gas":1,"unstable":2}.__getitem__))
        # Truth-injected only: the injected blob count names the province (dense 14, vent 13).
        self.vent_probability = float(self.original.veins.max()==sum(row[2] for row in SPECS[1])
                                      and self.profile.name=="default")
        self.province_hint = self.vent_probability
        self.exact = {}
        if "rules" in oracle:
            rules = oracle["rules"]
            price = tuple(rules["price"][g] for g in R.ORE_GLYPHS)
            burn = tuple(rules["burn"][g] for g in R.TERRAIN_GLYPHS[2:8])
            self.exact = dict(price_lo=price,price_hi=price,burn_lo=burn,burn_hi=burn,
                              dmg_seen=(rules["gas_dmg"],rules["cave_dmg"]),heat_rate_seen=rules["heat_rate"])
            multipliers = [(rules["gas_mult_pct"],rules["cave_mult_pct"])]
        else:
            lo,hi = R.MULT_RANGE
            multipliers = rng.integers(lo,hi+1,(config["particles"],2))
        self.particles = [Particle(self.original,tuple(map(int,pair))) for pair in multipliers]
        self.weights = np.full(len(self.particles),1/len(self.particles))
        self.ess = float(len(self.particles))
        self.rebuilds = self.accepted = self.proposals = 0
        self.data = Evidence(shape)

    def project(self,view):
        k,g = view.know,self.original
        visible = k.terrain_k!=0
        terrain = np.where(visible,k.terrain_k,g.terrain)
        ore = np.where(visible,k.ore_k,g.ore)
        # A dug or blasted host stays open or becomes rubble. Neither carries
        # its original hazard. The server publishes all such interventions.
        self.hazard = np.where(terrain==g.terrain,g.hazard,0)
        return replace(view,know=replace(k,terrain_k=terrain,ore_k=ore,**self.exact))

    def update(self,view,receipt,action,rng,guard):
        self.data.view = view
        return True

    def draw(self,rng,n,origins=None):
        k = self.data.view.know
        worlds = []
        for i in rng.choice(len(self.particles),n,p=self.weights):
            if origins is not None:
                origins.append(self.particles[i])
            worlds.append(scenario_from_support(self.profile.name,k.terrain_k,k.ore_k,self.hazard,rng,
                          k.price_lo,k.price_hi,k.burn_lo,k.burn_hi,k.dmg_seen,k.heat_rate_seen))
        return worlds


def scenario_from_support(profile,terrain,ore,hazard,rng,price_lo,price_hi,burn_lo,burn_hi,damage,heat):
    def sample(exact,bounds):
        return int(rng.integers(bounds[0],bounds[1]+1)) if exact<0 else exact
    return Scenario(profile,terrain,ore,hazard,tuple(map(int,rng.integers(price_lo,np.asarray(price_hi)+1))),
                    tuple(map(int,rng.integers(burn_lo,np.asarray(burn_hi)+1))),sample(damage[0],R.GAS_DMG_RANGE),
                    sample(damage[1],R.CAVE_DMG_RANGE),sample(heat,R.HEAT_RATE_RANGE))


class ConditionalPanel:
    """Reuse map/risk buffers across branches. Condition only on emitted evidence."""
    def __init__(self,belief):
        self.belief = belief
        d = belief.data
        k = d.view.know
        if isinstance(belief,DiagnosticBelief):
            shape = (len(belief.weights),*belief.hazard.shape)
            self.terrain,self.ore,self.gas,self.cave = (np.broadcast_to(a,shape) for a in
                    (k.terrain_k,k.ore_k,(belief.hazard==1).astype(float),(belief.hazard==2).astype(float)))
            return
        self.terrain,self.ore,self.gas,self.cave = [],[],[],[]
        for q in belief.particles:
            g = q.geometry
            gas,cave = probabilities(g.terrain,g.ore,g.ring,q.multipliers)
            _,prob = hazard_evidence(gas,cave,d.lh,d.lc,d.exposure)
            frac = np.divide(gas,gas+cave,out=np.zeros_like(gas),where=gas+cave>0)
            self.gas.append(np.where(d.changed,0,frac*prob))
            self.cave.append(np.where(d.changed,0,(1-frac)*prob))
            self.terrain.append(np.where(d.changed,k.terrain_k,g.terrain))
            self.ore.append(np.where(d.changed,k.ore_k,g.ore))
        self.terrain,self.ore,self.gas,self.cave = map(np.asarray,
                    (self.terrain,self.ore,self.gas,self.cave))

    def conditional(self,model,option,scan_noise,root,cache):
        d,view = self.belief.data,self.belief.data.view
        k,r = view.know,model.rig
        p = model.profile
        visible = np.zeros((p.height,p.width),bool)
        radius = R.PASSIVE_R[r.tiers[4]]
        for y,x in [*model.visits,(r.y,r.x)]:
            visible[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1] = True
        tier = r.tiers[4]
        scan = model.scanned
        host = np.zeros_like(visible)
        pos = np.zeros_like(visible)
        price_lo,price_hi = np.array(k.price_lo),np.array(k.price_hi)
        burn_lo,burn_hi = np.array(k.burn_lo),np.array(k.burn_hi)
        if scan:
            yy,xx = np.ogrid[:p.height,:p.width]
            disk = (xx-r.x)**2+(yy-r.y)**2<=R.SCAN_R[tier]**2
            visible |= disk
            host = disk & (model.terrain>=2)&(model.terrain<=8)
            s,f = 1-R.FN_PERMILLE[tier]/1000,R.FP_PERMILLE[tier]/1000
            pos[host] = scan_noise[host]<np.where(model.hazard[host]!=0,s,f)
            for lo,hi,values,codes,base,ore in (
                    (price_lo,price_hi,model.scenario.price,model.ore[disk],R.PRICE_RANGE,True),
                    (burn_lo,burn_hi,model.scenario.burn,model.terrain[disk],R.BURN_RANGE,False)):
                for t in np.unique(codes):
                    if ore and t or not ore and 2<=t<=8:
                        j = int(t)-1 if ore else R.burn_slot(int(t))
                        a,b = R.assay_interval(values[j],*base[j],R.ASSAY_BUCKETS[tier])
                        lo[j],hi[j] = max(a,lo[j]),min(b,hi[j])
        if option.action["type"]=="sell":
            for i,(old,new) in enumerate(zip(view.rig.cargo,r.cargo)):
                if old>new:
                    price_lo[i]=price_hi[i]=model.scenario.price[i]
        hit_types = list(k.dmg_seen)
        for y,x,t,ore,h in model.excavated:
            j = R.burn_slot(t)
            burn_lo[j]=burn_hi[j]=model.scenario.burn[j]
            if h:
                hit_types[h-1] = (model.scenario.gas_dmg,model.scenario.cave_dmg)[h-1]
        heat = k.heat_rate_seen
        if any(R.heat_level(y,p)>r.tiers[3] for y,_ in model.visits) or (
                model.tick>view.tick and R.heat_level(view.rig.y,p)>view.rig.tiers[3] and not model.visits):
            heat = model.scenario.heat_rate
        fresh = visible & (k.terrain_k==0)
        # The passive/scan observations specify original values on new untouched
        # cells. The public dig trace recovers the pre-intervention entry cell.
        for y,x,*_ in model.excavated:
            fresh[y,x] = True
        tr,ore = model.scenario.terrain[fresh],model.scenario.ore[fresh]
        key = b"".join((fresh.tobytes(),tr.tobytes(),ore.tobytes(),host.tobytes(),pos.tobytes(),
                repr((r,model.tick,model.calls,model.excavated,hit_types,heat,model.sold)).encode(),
                price_lo.tobytes(),price_hi.tobytes(),burn_lo.tobytes(),burn_hi.tobytes()))
        state = (option.kind,option.action)
        cachekey = (option.kind,key)
        if cachekey in cache:
            return cache[cachekey]
        rng = history_rng(root,state,key)
        weights = self.belief.weights.copy()
        if fresh.any():
            match = np.all((self.terrain[:,fresh]==tr)&(self.ore[:,fresh]==ore),axis=1)
            weights *= match
        with np.errstate(divide="ignore"):
            lw = np.log(weights)
        g,c = self.gas[:,host],self.cave[:,host]
        if scan:
            intervened = (model.terrain[host]!=model.scenario.terrain[host])
            g,c = np.where(intervened,0.,g),np.where(intervened,0.,c)
            h = g+c
            likelihood = np.where(pos[host],h*s+(1-h)*f,h*(1-s)+(1-h)*(1-f))
            lw += np.log(likelihood).sum(axis=1)
        for y,x,t,ore,h in model.excavated:
            g0,c0 = self.gas[:,y,x],self.cave[:,y,x]
            with np.errstate(divide="ignore"):
                lw += np.log((1-g0-c0,g0,c0)[h])
        weights = normalise(lw)
        if not weights.any():
            cache[cachekey] = []
            return []
        n = self.belief.config["inner"]
        alternatives = None
        if np.count_nonzero(weights)==1 and np.any((k.terrain_k==0)&~visible):
            parent = self.belief.particles[int(np.argmax(weights))]
            known = (d.original!=0)|visible|fresh|d.changed
            original = parent.geometry
            if p.name=="default":
                geo,_ = geometry_sweep(original,known,p,self.belief.config["terrain_beta"],rng)
            else:
                geo = Sampler(np.where(known,original.terrain,0),np.where(known,original.ore,0),
                              p,self.belief.config["terrain_beta"]).draw(rng)
            ag,ac = probabilities(geo.terrain,geo.ore,geo.ring,parent.multipliers)
            _,ap = hazard_evidence(ag,ac,d.lh,d.lc,d.exposure)
            frac = np.divide(ag,ag+ac,out=np.zeros_like(ag),where=ag+ac>0)
            alternatives = (np.where(d.changed,k.terrain_k,geo.terrain),np.where(d.changed,k.ore_k,geo.ore),
                            np.where(d.changed,0,ap*frac),np.where(d.changed,0,ap*(1-frac)))
        worlds = []
        for j,i in enumerate(rng.choice(len(lw),n,p=weights)):
            terrain,ore,gas,cave = (alternatives if alternatives is not None and j%2 else
                                     (self.terrain[i],self.ore[i],self.gas[i],self.cave[i]))
            u = rng.random(gas.shape)
            hz = np.where(u<gas,1,np.where(u<gas+cave,2,0)).astype(np.uint8)
            if scan:
                factor = np.where(pos[host],s,1-s)/likelihood[i]
                hz[host] = np.where(u[host]<g[i]*factor,1,np.where(u[host]<(g[i]+c[i])*factor,2,0))
            changed = (model.terrain!=model.scenario.terrain)
            if changed.any():
                terrain = np.where(changed,model.terrain,terrain)
                ore = np.where(changed,model.ore,ore)
                hz[changed] = 0
            worlds.append(scenario_from_support(p.name,terrain,ore,hz,rng,price_lo,price_hi,
                                                burn_lo,burn_hi,hit_types,heat))
        cache[cachekey] = worlds
        return worlds
