"""Observation-conditioned proposals for original maps. No seed identification."""
from dataclasses import dataclass
from collections import deque
from functools import lru_cache
import json
from math import log
from pathlib import Path

import numpy as np

from dh_api import public_rules as R

# R2c provinces (RULES "Provinces and sealed ore"). dh_api does not export these names, so the
# bundle carries them in its own public prior, built from the RULES.md text alone by
# tests/B3/regen_public_prior.py. The vent seam's spine distance and centre offset are not
# published; the prior gives 0 for both, meaning no constraint beyond the general vein rules.
PRIOR = json.loads(Path(__file__).with_name("frp_public_prior.json").read_bytes())
_PROVINCE = PRIOR["province"]
VENT_PRIOR = _PROVINCE["vent_permille"]/1000


def _spec_row(row):
    name,(lo,hi),count,(nmin,nmax),mix,dist,offset = row
    return (name,(lo,hi),count,(nmin,nmax),tuple(tuple(m) for m in mix),dist,offset)


# Indexed by province: 0 dense (the published VEIN_SPEC), 1 vent.
SPECS = (tuple(R.VEIN_SPEC),tuple(map(_spec_row,_PROVINCE["vent_spec"])))
SCATTER = (tuple(R.SCATTER_PERMILLE),tuple(_PROVINCE["vent_scatter_permille"]))
LODE_MIX = next(row[4] for row in R.VEIN_SPEC if row[0]=="lode")


def band_slice(spec, name):
    """Growth-trace indices of one named vein band."""
    start = 0
    for row in spec:
        if row[0]==name:
            return slice(start,start+row[2])
        start += row[2]
    return slice(start,start)


@lru_cache(None)
def ore_rows(vent, height):
    """Rows where a province can hold any ore (vein band or positive scatter weight)."""
    rows = np.zeros(height,bool)
    for _,(lo,hi),*_ in SPECS[vent]:
        rows[lo:hi+1] = True
    p = R.profile("default")
    for (_,lo,hi),rate,mix in zip(p.bands,SCATTER[vent],R.SCATTER_MIX):
        if rate and mix:
            rows[max(3,lo):hi+1] = True
    rows.flags.writeable = False
    return rows


def forced_province(ore):
    """Observed ore in a row only one province can fill decides the province (None if neither)."""
    rows = np.flatnonzero((ore>0).any(axis=1))
    possible = [v for v in (0,1) if ore_rows(v,ore.shape[0])[rows].all()]
    return possible[0] if len(possible)==1 else None


def categorical(rng, weights):
    cum = np.cumsum(weights)
    return min(len(cum)-1, int(cum.searchsorted(rng.random()*cum[-1], side="right")))


@lru_cache(None)
def gap_law(width):
    cols = [g for g in R.KEEL_GAP_LEFT if g+R.KEEL_GAP_WIDTH <= width]
    pairs, mass, masks = [], [], []
    for a in cols:
        other = [b for b in cols if abs(b-a) >= R.KEEL_GAP_MIN_SEP]
        for b in other:
            pairs.append((a,b))
            mass.append(1/(len(cols)*len(other)))
            masks.append([a <= x < a+R.KEEL_GAP_WIDTH or b <= x < b+R.KEEL_GAP_WIDTH
                          for x in range(width)])
    return pairs, np.array(mass), np.array(masks)


def gap_draw(rows, rng):
    pairs, weights, masks = gap_law(rows.shape[1])
    ok = np.all(~masks | ~(rows == 9).any(axis=0), axis=1)
    ok &= np.all(masks | ~(rows == 4).any(axis=0), axis=1)
    if not ok.any():
        raise ValueError("incompatible keel evidence")
    idx = categorical(rng, weights*ok)
    return pairs[idx], masks[idx]


@lru_cache(None)
def pocket_catalog(p):
    """Equal-mass centre/axis tuples; invalid draws contribute to the skip atom."""
    catalogs = []
    top, kmargin, _, bottom, (left,right), spawn_y = R.POCKET_EXCLUSIONS
    for (_, lo, hi), count in zip(p.bands, R.POCKET_COUNT):
        groups = []
        total = 0
        if count:
            for a in range(R.POCKET_HALF_W[0], R.POCKET_HALF_W[1]+1):
                for b in range(R.POCKET_HALF_H[0], R.POCKET_HALF_H[1]+1):
                    total += (hi-lo+1)*(R.POCKET_CENTRE_X[1]-R.POCKET_CENTRE_X[0]+1)
                    offsets = np.array([(dy,dx) for dy in range(-b,b+1) for dx in range(-a,a+1)
                                        if (dx*b)**2+(dy*a)**2 <= (a*b)**2])
                    y,x = np.mgrid[lo:hi+1, 1:p.width-1]
                    y,x = y.ravel(), x.ravel()
                    ok = ((x-a>=0)&(x+a<p.width)&(y-b>=max(top+1,lo))&(y+b<=min(bottom-1,hi)))
                    for band in p.keel_rows:
                        for row in band:
                            ok &= abs(y-row)>b+kmargin
                    ys = y[ok,None]+offsets[:,0]
                    xs = x[ok,None]+offsets[:,1]
                    keep = ~((ys<=spawn_y)&(xs>=left)&(xs<=right)).any(axis=1)
                    groups.append(((ys[keep]*p.width+xs[keep]).astype(np.int32), a,b))
        catalogs.append((groups,total))
    return catalogs


def pocket_support(known, p):
    flat = known.ravel()
    result = []
    for (groups,total), (_,lo,hi) in zip(pocket_catalog(p),p.bands):
        viable, valid_count = [], 0
        for coords,a,b in groups:
            valid_count += len(coords)
            mask = np.all(flat[coords] <= 1, axis=1)
            viable.extend(coords[mask])
        # The skip probability is independent of observational censoring.
        skip = (1-valid_count/total)**R.POCKET_ATTEMPTS if total else 1
        required = set(map(int,np.flatnonzero((known[lo:hi+1] == 1).ravel())+lo*p.width))
        lookup = {v:1<<i for i,v in enumerate(sorted(required))}
        grouped = {}
        for j,shape in enumerate(viable):
            bits = sum(lookup[v] for v in required.intersection(shape.tolist())) if required else 0
            grouped.setdefault(bits,[]).append(j)
        result.append(PocketBand(viable,grouped,valid_count,skip,len(lookup)))
    return result


class PocketBand:
    def __init__(self,cells,groups,n,skip,required):
        self.cells,self.groups,self.n,self.skip = cells,groups,n,skip
        self.required = (1<<required)-1
        self.cover = {}
        for b in range(required):
            bit = 1<<b
            self.cover[bit] = sorted((m for m in groups if m&bit),key=lambda m:-m.bit_count())
        self.feasible = {}
        self.choices = {}

    def possible(self,missing,left):
        if not missing:
            return True
        if not left:
            return False
        key = missing,left
        if key not in self.feasible:
            shortest = min((ms for b,ms in self.cover.items() if b&missing),key=len)
            self.feasible[key] = any(self.possible(missing & ~m,left-1) for m in shortest)
        return self.feasible[key]

    def draw(self,count,rng):
        missing=self.required
        selected=[]
        log_w=0.
        for left in range(count-1,-1,-1):
            key=missing,left
            if key not in self.choices:
                choices=[]
                for mask,group in self.groups.items():
                    if self.possible(missing & ~mask,left):
                        mass=(1-self.skip)*len(group)/self.n
                        # Clipping changes only the importance proposal.
                        guide=1+min(64,(mask&missing).bit_count()**2)
                        choices.append((mask,mass,guide))
                if self.skip and self.possible(missing,left):
                    choices.append((None,self.skip,1.))
                self.choices[key]=choices
            choices=self.choices[key]
            if not choices:
                return None
            weights=[mass*guide for _,mass,guide in choices]
            mask,_,guide=choices[categorical(rng,weights)]
            log_w+=log(sum(weights)/guide)
            if mask is None:
                selected.append(None)
            else:
                group=self.groups[mask]
                selected.append(self.cells[group[int(rng.integers(len(group)))]])
                missing &= ~mask
        return selected,log_w


def pockets(support,p,rng):
    mask=np.zeros((p.height,p.width),bool)
    choices=[]
    weight=0.
    for count,band in zip(R.POCKET_COUNT,support):
        result=band.draw(count,rng)
        if result is None:
            return None
        shapes,lw=result
        for shape in shapes:
            if shape is not None:
                mask.ravel()[shape]=True
        choices.extend(shapes)
        weight+=lw
    return mask,tuple(choices),weight


def terrain_bridge(known, p, beta, rng):
    """Exact row Markov bridge using the nearest right observation as backward message."""
    terrain = np.zeros_like(known)
    for (_,lo,hi),mix in zip(p.bands,R.BAND_MIX):
        if len(mix) == 1:
            terrain[lo:hi+1] = mix[0][0]
            continue
        codes = np.array([c for c,_ in mix])
        prob = np.array([w/1000 for _,w in mix])
        truth = known[lo:hi+1]
        n = len(truth)
        fixed = np.isin(truth,codes)
        right = np.minimum.accumulate(np.where(fixed,np.arange(p.width),p.width)[:,::-1],axis=1)[:,::-1]
        prev = np.full(n,-1)
        uniforms = rng.random((p.width,n))
        for x in range(p.width):
            idx = right[:,x]
            tip = truth[np.arange(n),np.minimum(idx,p.width-1)]
            weights = np.broadcast_to(prob,(n,len(prob))).copy()
            if x:
                weights *= 1-beta
                weights += beta*(prev[:,None]==codes)
            decay = np.where(idx < p.width, beta**(idx-x), 0)
            # Scale the bridge likelihood by the stationary probability of the right endpoint.
            weights *= 1-decay[:,None]+decay[:,None]*(tip[:,None]==codes)/prob
            cum = weights.cumsum(axis=1)
            prev = codes[(cum[:,:-1] <= uniforms[x,:,None]*cum[:,-1:]).sum(axis=1)]
            terrain[lo:hi+1,x] = prev
    terrain[0] = 1
    terrain[0,p.base_x[0]:p.base_x[1]+1] = 10
    terrain[-1] = 11
    return terrain


def spine(terrain, spawn):
    """Row DP on D/L/R. Pack (cost,steps) for exact lexicographic comparisons."""
    h,w = terrain.shape
    stride = h*w+1
    inf = np.int64(1<<52)
    lookup = np.array([0,1,*R.BIT_TICKS[0],R.BIT_TICKS[0][0],0,1,1])
    cost = lookup[terrain]*stride+1
    cost[terrain==9] = inf//(w*h+1)
    pref = np.cumsum(cost,axis=1)
    prev = np.full(w,inf)
    prev[spawn[0]] = -cost[0,spawn[0]]
    distance = np.empty_like(cost)
    for y in range(h):
        row = prev+cost[y]
        left = np.minimum.accumulate(row-pref[y])+pref[y]
        right = np.minimum.accumulate((row+pref[y]-cost[y])[::-1])[::-1]-pref[y]+cost[y]
        prev = distance[y] = np.minimum(left,right)
    y,x = h-1,int(np.argmin(prev))
    trace = [(y,x)]
    while (x,y) != spawn:
        target = distance[y,x]-cost[y,x]
        for yy,xx in ((y-1,x),(y,x-1),(y,x+1)):
            if 0 <= yy < h and 0 <= xx < w and distance[yy,xx] == target:
                y,x = yy,xx
                trace.append((y,x))
                break
        else:
            raise ValueError("disconnected spine")
    return tuple(reversed(trace))


def near_spine(spine_mask, dist):
    """Tiles closer than the band's minimum Chebyshev spine distance (none for distance 0)."""
    return dilate(spine_mask,dist-1) if dist>0 else np.zeros_like(spine_mask)


def dilate(array, radius):
    h,w = array.shape
    pad = np.pad(array,radius)
    return np.maximum.reduce([pad[dy:dy+h,dx:dx+w] for dy in range(2*radius+1)
                              for dx in range(2*radius+1)])


@dataclass
class Geometry:
    terrain: np.ndarray
    ore: np.ndarray
    blobs: np.ndarray
    ring: np.ndarray
    gaps: tuple
    pockets: tuple
    path: tuple
    growth: tuple
    log_weight: float
    vent: int = 0


def mandatory_tree(center, required, allowed, width, size):
    """Proposal guide linking ore that has zero scatter probability."""
    tree = {center}
    targets = set(map(int,np.flatnonzero(required))) - tree
    while targets and len(tree)<size:
        queue = deque(sorted(tree))
        prev = dict.fromkeys(queue)
        while queue:
            cur = queue.popleft()
            if cur in targets:
                break
            for v in (cur-width,cur-1,cur+1,cur+width):
                if (0<=v<len(allowed) and abs(cur%width-v%width)<=1 and
                        allowed[v] and v not in prev):
                    prev[v]=cur
                    queue.append(v)
        else:
            break
        add=[]
        while cur not in tree:
            add.append(cur)
            cur=prev[cur]
        if len(add)+len(tree)>size:
            break
        tree.update(add)
        targets.difference_update(add)
    return tree


def centre_success(cells,starts,minimum):
    """A flood-fill growth stalls early iff its entire component is too small."""
    h,w=cells.shape
    available=set(map(int,np.flatnonzero(cells)))
    bad=[]
    while available:
        root=available.pop()
        cluster=[root]
        for v in cluster:
            for n in (v-w,v-1,v+1,v+w):
                if n in available and abs(v%w-n%w)<=1:
                    available.remove(n)
                    cluster.append(n)
        if len(cluster)<minimum:
            bad.extend(cluster)
    viable=starts.copy()
    viable.flat[bad]=False
    return viable


@lru_cache(None)
def lode_factor(n):
    """Integrate the capped rejection sampler over its unobserved rejected tuples."""
    if n<R.LODE_MIN_TYPES:
        return 0.
    mix=[w/1000 for _,w in LODE_MIX]
    one=sum(v**n for v in mix)
    two=sum((a+b)**n for j,a in enumerate(mix) for b in mix[j+1:])
    ok=1-(two-(len(mix)-2)*one)
    return (1-(1-ok)**R.LODE_TYPE_ATTEMPTS)/ok


def mineralize(terrain, known, observed, path, p, rng, vent=0):
    spec, rates = SPECS[vent], SCATTER[vent]
    h,w = terrain.shape
    solid = (terrain>=2)&(terrain<=7)
    ore = np.zeros_like(terrain)
    labels = np.zeros_like(terrain)
    exclude = np.zeros_like(solid)
    spine_mask = np.zeros_like(solid)
    yy,xx = zip(*path)
    spine_mask[yy,xx] = True
    forbidden_scatter = np.zeros_like(solid)
    scatter_log = np.zeros_like(terrain,dtype=float)
    for i,(_,lo,hi) in enumerate(p.bands):
        ys = slice(max(3,lo),hi+1)
        prob = rates[i]/1000 if R.SCATTER_MIX[i] else 0.
        c = np.zeros(7)
        c[0] = 1-prob
        for typ,frac in R.SCATTER_MIX[i]:
            # An ore id can be listed twice (shelf); the generator adds its weights.
            c[typ] += prob*frac/1000
        cum = c.cumsum()
        draw = np.searchsorted(cum/cum[-1],rng.random(ore[ys].shape))
        ore[ys] = np.where(solid[ys],draw,0)
        seen = known[ys]
        forbidden_scatter[ys] = seen & (c[observed[ys]]==0)
        scatter_log[ys] = np.where(seen & solid[ys],np.log(np.maximum(c[observed[ys]],1e-300)),0)
    ore[known] = observed[known]
    log_w = scatter_log.sum()  # Replace scatter likelihood by occupancy likelihood inside blobs.
    traces = []
    idx = 0
    cols = np.arange(w)
    for band,(name,(lo,hi),count,(nmin,nmax),mix,dist,offset) in enumerate(spec):
        eligible = solid & ~near_spine(spine_mask,dist)
        eligible[:lo] = False
        eligible[hi+1:] = False
        centers,types = [], []
        for pos in range(count):
            idx += 1
            cells = eligible & ~exclude
            starts = cells & (abs(cols-p.spawn[0])>=offset)
            if name=="lode":
                for y,x in centers:
                    starts[max(0,y-R.LODE_CENTRE_SEP+1):y+R.LODE_CENTRE_SEP,
                           max(0,x-R.LODE_CENTRE_SEP+1):x+R.LODE_CENTRE_SEP] = False
            viable=centre_success(cells,starts,nmin)
            candidates = np.flatnonzero(viable)
            if not len(candidates):
                return None
            prob=len(candidates)/np.count_nonzero(starts)
            log_w+=log(1-(1-prob)**R.VEIN_CENTRE_ATTEMPTS)
            required = forbidden_scatter & cells
            guide = np.where(required,1e5,np.where(observed>0,16.,1.)).ravel()[candidates]
            k = categorical(rng,guide)
            center = int(candidates[k])
            log_w += log(guide.sum()/len(candidates)/guide[k])
            stamp = int(observed.flat[center])
            type_w = [v*(1 if not stamp or t==stamp else 0) for t,v in mix]
            if not sum(type_w):
                return None
            j = categorical(rng,type_w)
            typ = mix[j][0]
            log_w += log(sum(type_w)/1000)
            cells = cells & ((observed==0)|(observed==typ))
            size = int(rng.integers(nmin,nmax+1))
            if forbidden_scatter.flat[center]:
                if rng.random()<.9:
                    size = nmax
                log_w -= log(.1+(.9*(nmax-nmin+1) if size==nmax else 0))
            tree = mandatory_tree(center,required,cells.ravel(),w,size) if required.flat[center] else ()
            grow, frontier, visited = [center], [], {center}
            current = center
            base_cells = (eligible & ~exclude).ravel()
            all_frontier = set()
            for _ in range(1,size):
                cy,cx = divmod(current,w)
                for v in (current-w,current-1,current+1,current+w):
                    if (0<=v<w*h and abs(v%w-cx)<=1 and v not in visited and base_cells[v]):
                        all_frontier.add(v)
                        visited.add(v)
                        if cells.flat[v]:
                            frontier.append(v)
                if not frontier:
                    if len(grow)<nmin or all_frontier:
                        return None
                    break
                weights = [1e6 if v in tree else 64. if observed.flat[v]==typ else 1. for v in frontier]
                j = categorical(rng,weights)
                log_w += log(sum(weights)/len(all_frontier)/weights[j])
                current = frontier.pop(j)
                all_frontier.remove(current)
                grow.append(current)
            gs = np.array(grow)
            y,x = divmod(center,w)
            centers.append((y,x))
            labels.flat[gs] = idx
            mask = np.zeros_like(solid)
            mask.flat[gs] = True
            exclude |= dilate(mask,1)
            fill = R.VEIN_FILL_PERMILLE/1000
            occupied = np.where(known.flat[gs],observed.flat[gs]>0,rng.random(len(gs))<fill)
            if occupied.any():
                types.append(typ)
            ore.flat[gs] = typ*occupied
            seen = known.flat[gs]
            log_w += np.where(occupied[seen],log(fill),log(1-fill)).sum()-scatter_log.flat[gs].sum()
            traces.append((size,typ,tuple(grow)))
        if name=="lode":
            if len(set(types)) < R.LODE_MIN_TYPES:
                return None
            log_w+=log(lode_factor(len(types)))
    if np.any(forbidden_scatter & (labels==0)):
        return None
    # RULES: rings surround lode blobs (lode rate) and shelf blobs (half rate) only; crust blobs,
    # core veins and the vent seam have none. (The generator also rings core veins and the
    # seam at the lode rate; RULES does not publish that, so the FRP does not use it.)
    ring = ring_classes(labels,spec)
    return ore,labels,ring,tuple(traces),float(log_w)


def ring_classes(labels, spec):
    """Ring class per tile: 2 near a lode blob, 1 near a shelf blob, 0 otherwise or inside any blob."""
    def blobs(name):
        ids = band_slice(spec,name)
        return (labels>ids.start)&(labels<=ids.stop)  # blob labels are one-based
    ring = np.maximum(dilate(blobs("shelf"),2),2*dilate(blobs("lode"),2)).astype(np.uint8)
    ring[labels>0] = 0
    return ring


class Sampler:
    def __init__(self, terrain, ore, profile, beta):
        self.terrain,self.ore,self.profile,self.beta = terrain,ore,profile,beta
        self.full = bool(terrain.all())
        self.support = pocket_support(terrain,profile) if profile.name=="default" else None
        self.full_path = spine(terrain,profile.spawn) if self.full and profile.name=="default" else None
        self.structural = profile.name=="default"
        # The province is a latent of every proposal. Observed ore in rows that only one
        # province can fill fixes it; otherwise propose vent with probability q_vent and
        # correct by prior/proposal in the log weight.
        self.forced = forced_province(ore) if self.structural else 0
        self.q_vent = VENT_PRIOR

    def province(self,rng):
        if self.forced is not None:
            return self.forced,0.
        q = min(.9,max(.1,self.q_vent))
        vent = int(rng.random()<q)
        return vent,(log(VENT_PRIOR/q) if vent else log((1-VENT_PRIOR)/(1-q)))

    def draw(self,rng):
        p, known = self.profile, self.terrain
        if not self.structural:
            # A fixture profile publishes its own geometry, not default-size vein or gap counts.
            terrain = known.copy()
            for (_,lo,hi),support in zip(p.bands,p.band_terrains):
                area=terrain[lo:hi+1]
                miss=area==0
                area[miss]=rng.choice(support,miss.sum())
            terrain[0]=1
            terrain[0,p.base_x[0]:p.base_x[1]+1]=10
            terrain[-1]=11
            terrain[known!=0]=known[known!=0]
            blank=np.zeros_like(terrain)
            return Geometry(terrain,self.ore.copy(),blank,blank,(),(),(),(),0.)
        gaps = tuple(gap_draw(known[list(rows)],rng) for rows in p.keel_rows)
        sampled = pockets(self.support,p,rng)
        if sampled is None:
            return None
        mask, shapes, weight = sampled
        if self.full:
            base,path = known,self.full_path
        else:
            base = terrain_bridge(known,p,self.beta,rng)
            base[mask] = 1
            for rows,(_,gap) in zip(p.keel_rows,gaps):
                base[list(rows)] = np.where(gap,4,9)
            if ((known!=0)&(base!=known)).any():
                return None
            path = spine(base,p.spawn)
        vent,province_lw = self.province(rng)
        result = mineralize(base,known!=0,self.ore,path,p,rng,vent)
        if result is None:
            return None
        ore,labels,ring,growth,lw = result
        return Geometry(base,ore,labels,ring,tuple(pair for pair,_ in gaps),shapes,path,growth,
                        weight+lw+province_lw,vent)


def geometry_sweep(g,known,p,beta,rng):
    """Reversible structure, row-conditional terrain and mineral-trace proposals."""
    from dataclasses import replace
    accepted = 0
    if g.gaps:
        index=int(rng.integers(len(g.gaps)))
        a,b=g.gaps[index]
        na=sum(abs(a-v)>=R.KEEL_GAP_MIN_SEP for v in R.KEEL_GAP_LEFT)
        nb=sum(abs(b-v)>=R.KEEL_GAP_MIN_SEP for v in R.KEEL_GAP_LEFT)
        if rng.random()*nb<na:
            gaps=list(g.gaps)
            gaps[index]=(b,a)
            # Pocket candidates are exchangeable within a band, including skips.
            shapes=list(g.pockets)
            start=0
            for count in R.POCKET_COUNT:
                if count:
                    order=rng.permutation(count)
                    shapes[start:start+count]=[shapes[start+i] for i in order]
                start+=count
            g=replace(g,gaps=tuple(gaps),pockets=tuple(shapes))
            accepted+=1
    y=int(rng.integers(1,p.height-1))
    x=int(rng.integers(p.width))
    if not known[y,x] and all(y not in rows for rows in p.keel_rows):
        band=next((i for i,(_,lo,hi) in enumerate(p.bands) if lo<=y<=hi),None)
        if band is not None and g.growth:
            mix=dict(R.BAND_MIX[band])
            neighbors=[int(g.terrain[y,xx]) for xx in (x-1,x+1) if 0<=xx<p.width]
            old=int(g.terrain[y,x])
            if old in mix and all(t in mix for t in neighbors):
                codes=list(mix)
                weights=[]
                for tile in codes:
                    pi=mix[tile]/1000
                    prob=pi if x==0 else (1-beta)*pi+beta*(tile==g.terrain[y,x-1])
                    if x+1<p.width:
                        nxt=int(g.terrain[y,x+1])
                        prob*=(1-beta)*mix[nxt]/1000+beta*(tile==nxt)
                    weights.append(prob)
                tile=codes[categorical(rng,weights)]
                if tile!=old:
                    candidate=g.terrain.copy()
                    candidate[y,x]=tile
                    if spine(candidate,p.spawn)==g.path:
                        g=replace(g,terrain=candidate)
                        accepted+=1
    if g.growth:
        spec=SPECS[g.vent]
        b=int(rng.integers(len(g.growth)))
        size,typ,order=g.growth[b]
        group=int(np.searchsorted(np.cumsum([v[2] for v in spec]),b,side="right"))
        mix=spec[group][4]
        members=np.array(order)
        seen=known.ravel()[members]!=0
        original=g.ore.ravel()[members]
        fixed=original[seen & (original!=0)]
        draw=typ if len(fixed) else mix[categorical(rng,[w for _,w in mix])][0]
        ore=g.ore.copy()
        free=members[~seen]
        ore.flat[members[original!=0]]=draw
        ore.flat[free]=draw*(rng.random(len(free))<R.VEIN_FILL_PERMILLE/1000)
        lodes=band_slice(spec,"lode")
        occupied_types={draw if j==b else t for j,(_,t,trace) in enumerate(g.growth)
                        if lodes.start<=j<lodes.stop and np.any(ore.ravel()[list(trace)])}
        lode=g.growth[lodes]
        nold=sum(bool(np.any(g.ore.ravel()[list(trace)])) for _,_,trace in lode)
        nnew=sum(bool(np.any(ore.ravel()[list(trace)])) for _,_,trace in lode)
        if len(occupied_types)>=R.LODE_MIN_TYPES and rng.random()*lode_factor(nold)<=lode_factor(nnew):
            # Two neighboring siblings can exchange growth order if they were
            # both on the frontier. Account for the different frontier sizes.
            j=int(rng.integers(1,len(order)-1)) if len(order)>2 else 0
            if j:
                _,(lo,hi),_,_,_,dist,_=spec[group]
                field=(g.terrain>=2)&(g.terrain<=7)
                field[:lo]=field[hi+1:]=False
                sp=np.zeros_like(field)
                sy,sx=zip(*g.path)
                sp[sy,sx]=True
                field &= ~near_spine(sp,dist) & ~dilate((g.blobs>0)&(g.blobs<=b),1)
                prefix=set(order[:j])
                def fringe(cells):
                    return {n for v in cells for n in (v-p.width,v-1,v+1,v+p.width)
                            if 0<=n<p.width*p.height and abs(n%p.width-v%p.width)<=1
                            and field.flat[n] and n not in cells}
                f=fringe(prefix)
                a,c=order[j:j+2]
                if a in f and c in f and rng.random()*len(fringe(prefix|{c}))<len(fringe(prefix|{a})):
                    order=(*order[:j],c,a,*order[j+2:])
            traces=list(g.growth)
            traces[b]=(size,draw,order)
            g=replace(g,ore=ore,growth=tuple(traces))
            accepted+=1
    return g,accepted
