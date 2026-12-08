"""A prospecting and haulage controller for the Kessrin rig."""
from heapq import heappop, heappush
from math import ceil, inf, exp, log
import numpy as np

WIDTH = 32
HEIGHT = 120
STRIDE = WIDTH + 2
SIZE = (HEIGHT + 2) * STRIDE
ORE = 'hctaqn'
MASS = np.array([0, 65, 20, 12, 25, 18, 40])
TICKS = np.array([[2, 3, 4, 6, 5, 5], [1, 1, 5, 7, 6, 6],
                  [3, 4, 2, 3, 2, 2], [3, 4, 5, 6, 6, 6]])
BURN = np.array([[100]*6, [100, 75, 125, 150, 150, 150],
                 [125, 125, 135, 135, 140, 140], [50]*6])
GAPS = [(a,b) for a in (*range(1,10), *range(22,30))
        for b in (*range(1,10), *range(22,30)) if b-a >= 8]
GAP_MASK = np.array([[x in (a,a+1,b,b+1) for x in range(WIDTH)] for a,b in GAPS])
TERRAIN = np.zeros(256, dtype=np.uint8)
for i, g in enumerate('~.:=#%^&;X$_'):
    TERRAIN[ord(g)] = i
OFFSETS = (STRIDE, -1, 1, -STRIDE)
LETTERS = dict(zip(OFFSETS, 'DLRU'))
BASE = tuple(STRIDE + 1 + x for x in range(12,20))
Y, X = np.mgrid[:HEIGHT, :WIDTH]


def index(x, y):
    return (y+1)*STRIDE+x+1


def coords(p):
    return p % STRIDE - 1, p // STRIDE - 1


def buy(item, qty=None):
    a = {'type': 'buy', 'item': item}
    if qty is not None:
        a['qty'] = qty
    return a


def use(item):
    return {'type': 'use', 'item': item}


def window_sum(a, radius):
    s = np.pad(a, radius).cumsum(0).cumsum(1)
    s = np.pad(s, ((1,0),(1,0)))
    w = 2*radius+1
    return s[w:,w:] - s[:-w,w:] - s[w:,:-w] + s[:-w,:-w]


def disk_sum(a, radius):
    # Add one horizontal interval per row in the circular scan footprint.
    h,w = a.shape
    row = np.pad(a, ((0,0),(radius+1,radius))).cumsum(1)
    result = np.zeros((h,w),float)
    for dy in range(-radius,radius+1):
        dx = int((radius*radius-dy*dy)**.5)
        lo = radius-dx
        hi = radius+dx+1
        strip = row[:,hi:hi+w]-row[:,lo:lo+w]
        if dy < 0:
            result[-dy:] += strip[:h+dy]
        else:
            result[:h-dy] += strip[dy:]
    return result


class Policy:
    def reset(self, info):
        self.stage = 'shallow'
        self.returning = False
        self.final = False
        self.exiting = False
        self.final_eta = 520
        self.final_trip = 520
        self.final_detour = 110
        self.swap_goal=None
        self.final_inventory=False
        self.sweeping=False
        self.no_sweep=False
        self.return_extras=0
        self.trip_started=0
        self.coming_home=False
        self.province = None
        self.deepest = 0
        self.starter_cell = False
        self.home_maps = {}
        self.scans = np.zeros((HEIGHT,WIDTH),np.uint8)
        self.primitive = (info.get('action_set') if isinstance(info,dict)
                          else info.action_set) == 'primitive'
        self.found = np.zeros((HEIGHT,WIDTH), np.uint8)

    def load(self, obs):
        s = self.s = obs['status']
        self.x, self.y = s['pos']
        self.p = index(self.x,self.y)
        self.deepest = max(self.deepest,self.y)
        self.t = TERRAIN[np.frombuffer(''.join(obs['known_terrain']).encode(), dtype=np.uint8)].reshape(HEIGHT,WIDTH)
        self.o = np.zeros_like(self.t)
        for x,y,g in obs['ores']:
            self.o[y,x] = ORE.index(g)+1
        self.found = np.maximum(self.found,self.o)
        if self.found[78:82].any():
            self.province = 'vent'
        elif self.found[82:].any():
            self.province = 'dense'
        self.hazard = np.zeros((HEIGHT,WIDTH))
        for x,y,pos,n in obs['hz']:
            self.hazard[y,x] = 1 if pos*2 >= n else .15
        self.clean = np.zeros((HEIGHT,WIDTH), bool)
        for row, counts in obs['scan_tot'].items():
            self.clean[int(row)] = counts
        self.hold = s['cargo_cap']
        self.mass = s['cargo_mass']
        self.free = self.hold - self.mass
        self.tier = s['tiers']
        self.items = s['items']
        self.price = np.array([0]+[sum(s['prices'][g])/2 for g in ORE])
        self.market = self.price * np.array([0]+[max(.4, 1-.02*(s['sold_surface'][g]+s['cargo'][g])) for g in ORE])
        self.remaining = s['tick_budget']-s['tick']
        self.calls = s['call_cap']-s['calls_used']
        self.scanner = self.tier['scanner']
        self.radius = [7,9,11,13,15][self.scanner]
        self.bit = ('stock','comb','punch','auger').index(s['bits']['active'])
        self.totalfuel = s['fuel']+150*self.items['fuel_cell']

    def geology(self):
        # Keep separate estimates for the single vein in each deep band.
        t, f, o = self.t, self.found, self.o
        lode = f[46:70]
        fraction = np.count_nonzero(t[46:70]) / lode.size
        if self.province:
            self.pvent = float(self.province=='vent')
        else:
            n=np.count_nonzero(lode)
            large=max(int(window_sum(lode==i,4).max()) for i in (3,4,5,6))
            odds=log(.22/.78)
            if fraction>.23:
                # The excavator surveys preferentially around promising samples.
                # The dense province has at least 60 occupied lode squares.
                density=n/max(.01,fraction)
                odds+=min(4.5,max(-5,(62-density)*.085))*min(1,fraction*1.6)
                if large<=7 and fraction>.53:
                    odds+=1.8
                if n<60 and fraction>.97:
                    odds+=6
            if large>=10:
                odds-=min(9,large-7)
            if n>59:
                odds-=7
            odds+=min(12,np.count_nonzero(t[82:119])*.026)
            empty_heat=np.count_nonzero(t[78:82])/128
            odds+=log(max(.00001,1-empty_heat**1.65))
            self.pvent=1/(1+exp(-min(17,max(-17,odds))))
        self.survey_h = np.zeros((HEIGHT,WIDTH))
        self.h_left = float(np.count_nonzero(o==1))
        for lo,hi,prior,units in ((78,81,self.pvent,3.3),
                                  (84,95,.7*(1-self.pvent),11),
                                  (102,115,1-self.pvent,14.5)):
            h = f[lo:hi+1]==1
            unknown = t[lo:hi+1]==0
            missing = np.count_nonzero(unknown)
            if not missing or prior<=0:
                continue
            if h.any():
                area = (window_sum(h,3)>0)&unknown
                expected = min(max(1.,units-h.sum()),area.sum()*.25)
            else:
                if lo==84 and window_sum(f[lo:hi+1]==6,3).max()>=3:
                    continue
                area=unknown
                expected=units*prior*min(1.,missing/(.28*area.size))
            if expected>0:
                self.survey_h[lo:hi+1] = area*expected/max(1,area.sum())
                self.h_left+=expected

    def reserve_halvine(self):
        h=self.o==1
        self.reserved=np.zeros_like(h)
        if self.final or self.tier['shield']<3:
            return
        sold=self.s['sold_surface']['h']
        total=self.h_left+sold+self.s['cargo']['h']
        count=min(self.hold//65,ceil(total/2))
        if self.province=='vent':
            count=min(self.hold//65, h.sum())
        elif sold==0 and self.s['credits']<1300:
            count=min(count,max(0,int(self.h_left)-4))
        # The lower vein can supply most of the fresh depot load. When its
        # location is still unknown, the upper vein can finance the search.
        if not np.any(self.found[102:]==1):
            count=max(0,count-int(self.survey_h[102:].sum()*.84))
        if count<=0 or not h.any():
            return
        density=window_sum(self.found==1,3)
        coords_h=list(zip(*np.nonzero(h)))
        lower_first = np.count_nonzero(h[102:])>=count or np.count_nonzero(h[84:96])<count
        coords_h.sort(key=lambda pos: ((pos[0]>=102)==lower_first,density[pos],pos[0],-abs(pos[1]-16)),
                      reverse=True)
        for y,x in coords_h[:int(count)]:
            self.reserved[y,x]=True

    def final_sale(self):
        s=self.s
        self.final_inventory=True
        reserve=min(self.hold//65,ceil(self.h_left))
        space=self.hold-65*reserve
        if self.province!='vent':
            space-=min(100,15*np.count_nonzero(self.o[82:]==6))
        space=max(0,space-10)
        # Sell the units whose current surface price is still competitive.
        # Remaining cargo can use the undepleted depot counters on arrival.
        keep={g:0 for g in ORE}
        options=[]
        for i,g in enumerate(ORE,1):
            q=s['cargo'][g]
            incoming=reserve if g=='h' else 0
            for j in range(q):
                premium=self.price[i]*(max(.4,1-.02*(incoming+j))-
                                       max(.4,1-.02*(s['sold_surface'][g]+q-1-j)))
                if premium>1:
                    options.append((premium/MASS[i],g,j,int(MASS[i])))
        for _,g,j,m in sorted(options,reverse=True):
            if space>=m and j==keep[g]:
                space-=m
                keep[g]+=1
        sell={g:s['cargo'][g]-keep[g] for g in ORE if s['cargo'][g]>keep[g]}
        if sell:
            return {'type':'sell','items':sell}

    def surface_job(self):
        if self.final or self.no_sweep or self.deepest<48 or self.hold<400:
            return False
        shallow=(Y>=3)&(Y<=45)
        lode=(Y>=46)&(Y<=69)
        potential=self.market[self.o]
        unknown=self.t==0
        shallow_value=potential[shallow].sum()+unknown[shallow].mean()*37*(self.market[2]+self.market[3])*.65
        deep_value=potential[lode & (self.o>=4)].sum()+unknown[lode].mean()*(4300 if self.pvent<.65 else 900)
        if self.tier['shield']<3:
            return (self.deepest>=54 and self.remaining>670 and deep_value<shallow_value*.71
                    and shallow_value>400 and self.s['credits']<1000)
        if np.any((self.o==1)&~self.reserved) or (self.survey_h.sum()>.9 and self.pvent<.72):
            return False
        window=self.remaining-self.final_trip
        if window<115 or shallow_value<370:
            return False
        return deep_value<shallow_value*(1.25 if self.pvent>.7 else 1.03) or (
            window<235 and potential[shallow].sum()>560)

    def base(self):
        """Service the rig and choose the next trip using current ore and market estimates."""
        s, tier, c = self.s, self.tier, self.s['credits']
        self.returning = False
        if self.mass and not self.final_inventory:
            if (tier['shield']>=3 and self.deepest>=78 and self.remaining<self.final_trip+98 and
                    c>=max(180,(s['fuel_cap']-s['fuel'])*.2+80)):
                self.final=True
                a=self.final_sale()
                if a:
                    return a
            else:
                return {'type':'sell'}
        self.trip_started=s['tick']
        self.return_extras=0
        self.coming_home=False
        self.swap_goal=None
        if self.tier['shield']>=3 and self.deepest>=78 and self.remaining<self.final_trip+95:
            self.final=True
        if s['fuel'] < s['fuel_cap']-12 and c:
            return buy('refuel', min(c*5,s['fuel_cap']-s['fuel']))
        economical=tier['shield']<3 and c<1100
        if s['hull'] <= (57 if economical else 72) and c>=2:
            target=82 if economical else s['hull_cap']
            return buy('repair',min(c//2,target-s['hull']))
        if self.surface_job():
            self.sweeping=True
            self.stage='shallow'
            if self.bit!=1 and 'comb' in s['bits']['owned']:
                return {'type':'switch_bit','bit':'comb'}
            if self.bit!=1 and c>400 and tier['shield']>=3 and self.remaining-self.final_trip>155:
                return buy('comb')
            if self.bit not in (0,1):
                return {'type':'switch_bit','bit':'stock'}
            return None
        if self.sweeping:
            self.sweeping=False
            bit='punch' if 'punch' in s['bits']['owned'] else 'auger'
            if bit!=s['bits']['active'] and bit in s['bits']['owned']:
                return {'type':'switch_bit','bit':bit}
        if tier['hold']<2 and c >= (360,240)[tier['hold']]:
            return buy('hold')
        if 'auger' not in s['bits']['owned'] and c >= 210:
            return buy('auger')
        prepared = tier['hold']>=2 and self.bit in (2,3)
        if prepared:
            if (tier['tank']==0 and 110<=c<178 and not self.starter_cell and
                    self.deepest>=34 and self.remaining>1400 and not self.items['fuel_cell'] and
                    self.market[self.o[:28]].sum()<320):
                self.starter_cell=True
                return buy('fuel_cell')
            if tier['tank']==0 and c>=178:
                return buy('tank')
            if tier['tank']==1 and c>=230:
                return buy('tank')
            if (not self.items['recall'] and c >= 220 and tier['shield']>=3 and not self.final
                    and (self.pvent<.64 or tier['tank']<2 or self.deepest<70)):
                return buy('recall')
            if (not self.final and tier['tank']>=2 and not self.items['recall'] and c>=285
                    and self.market[6]>=190 and np.count_nonzero(self.o[46:70]==6)>=6):
                return buy('recall')
            if tier['shield']<3 and c >= (350,700,180)[tier['shield']]:
                return buy('shield')
            if tier['shield']>=3:
                if (tier['scanner']<2 and c >= (260,160)[tier['scanner']]+40 and
                        (self.pvent<.65 or tier['scanner']==0 or self.remaining>=1400)):
                    return buy('scanner')
                if self.items['repair_kit']==0 and c>=220 and (
                        self.scanner==0 or self.s['hull']<70 or self.s['damage_seen']['gas'] is not None and
                        self.s['damage_seen']['gas']>38 and self.deepest<80):
                    return buy('repair_kit')
                if tier['hold']==2 and self.pvent<.7 and c>=440:
                    return buy('hold')
                if tier['tank']==2 and self.pvent<.7 and c>=500 and (self.remaining>720 or self.deepest<92):
                    return buy('tank')
                if (tier['tank']>=3 and self.pvent<.65 and c>=600 and self.remaining>545
                        and self.deepest>=82 and self.h_left>8 and 'punch' not in s['bits']['owned']):
                    return buy('punch')
                if (tier['hold']==3 and self.pvent<.7 and c>=780 and
                        (self.remaining>920 or self.h_left>8.2)):
                    return buy('hold')
                if tier['scanner']==2 and self.pvent<.7 and c>=440 and (self.remaining>930 or self.deepest<96):
                    return buy('scanner')
                if (self.pvent<.7 and tier['tank']>=3 and 'punch' not in s['bits']['owned']
                        and c>=760 and (self.remaining>780 or self.remaining>500 and self.h_left>8.2)):
                    return buy('punch')
                cells = (1+(self.deepest<96)) if self.bit==2 else (
                    1 if tier['tank']<3 and (self.deepest<88 or self.final) else 0)
                if self.final and self.deepest>=96 and self.totalfuel>=520:
                    cells=0
                if self.items['fuel_cell']<cells and c>=160:
                    return buy('fuel_cell',min(c//110,cells-self.items['fuel_cell']))
        if tier['shield']>=3 and (self.items['recall'] or self.remaining<1150 or self.final or
                (self.pvent>.7 and tier['tank']>=2) or self.deepest>=90):
            self.stage='deep'
        elif prepared and tier['tank']==0 and not self.items['fuel_cell'] and self.deepest<34:
            self.stage='shelf'
        elif prepared or (s['tick']>400 and tier['hold']>=1):
            self.stage='lode'
        else:
            self.stage='shallow'
        return None

    def graph(self):
        """Price each step using fuel, time, hazard evidence and probable keel gaps."""
        s, t, o = self.s, self.t, self.o
        burn = np.array([s['burn'][c][1] for c in ':=#%^&'])
        fuels = np.ceil(burn*BURN[self.bit]/100)
        tick = np.array([4,1,*TICKS[self.bit],TICKS[self.bit,0],0,1,1],float)[t]
        fuel = np.array([4,1,*fuels,fuels[0],0,1,1],float)[t]
        unknown = t == 0
        for first,last,i in ((0,0,-1),(1,17,0),(18,45,1),(46,69,2),
                             (70,81,4),(82,118,5),(119,119,-1)):
            select = unknown[first:last+1]
            tick[first:last+1][select] = TICKS[self.bit,i] if i>=0 else 1
            fuel[first:last+1][select] = fuels[i] if i>=0 else 1
        fw = .55 if self.items['recall'] else 1.1
        if self.stage=='deep' and self.totalfuel>=400:
            fw=.24 if self.bit==2 else .40
        if self.stage == 'deep' and self.totalfuel < 330:
            fw = 1.8
        self.fuel_map = fuel
        cost = tick + fw * fuel + .35
        cost += unknown * 2
        # A second survey is occasionally noisy. Ore itself is always safe.
        solid = ((t != 1) & (t < 9) & (o==0))
        risk = (1+((Y>=18)&(Y<=69))*3)*(~self.clean)*solid
        cost += risk + self.hazard * (110 if s['hull']>45 else 800)
        cost[o>0] *= .68
        if self.stage == 'deep':
            cost[(o>1) & (o!=6)] += 5
        elif self.stage=='lode':
            if self.hold<200:
                cost[(o>0)&(Y<46)]+=12
            else:
                cost[(o>0)&(Y<46)] *= .78
        for first,last in ((30,31),(57,57),(98,99)):
            slab = t[first:last+1]
            rock = (slab==9).any(axis=0)
            gap = ((slab!=9)&(slab!=0)).any(axis=0)
            possible = GAP_MASK[(~GAP_MASK[:,rock].any(axis=1)) &
                                GAP_MASK[:,gap].all(axis=1)]
            if len(possible):
                pr = possible.mean(axis=0)
                c = cost[first:last+1]
                unk = slab == 0
                c += unk * (15*(1-pr))
                c[unk & (pr==0)] = inf
        cost[(t==9) | (MASS[o] > self.free)] = inf
        self.tick_map = tick
        if self.tier['shield'] < 3:
            cost[(70,74,78)[self.tier['shield']]:] = inf
        if self.stage == 'shallow':
            cost[46:] = inf
        # Depot is a terminal node, so mining paths never need it as a shortcut.
        cost[119] = np.where(np.isfinite(cost[118]),cost[119]+1000,inf)
        cost[self.reserved] += 90
        self.cost = cost
        self.edges = np.pad(cost,1,constant_values=inf).ravel().tolist()
        self.d, self.prev = self.search(self.edges, self.p, .5*(self.mass//80))
        self.dist = np.array(self.d).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1]
        # Accumulate actual travel time and energy along the selected routes.
        self.travel, self.fuel_out = self.path_costs()
        if self.stage=='deep':
            self.floor_routes()


    def floor_routes(self):
        # Label the entire map with a feasible route to the terminal row.
        # These labels also bound detours during a mining batch.
        cost=self.cost.copy()
        cost[self.reserved] -= 90
        cost[119]=1
        cost[self.o>0]+=1.4
        tick=self.tick_map.copy()
        unknown=self.t==0
        tick += unknown*.65 + ((self.t>=2)&(self.t<=8)&~self.clean)*.24
        tick[119]=1
        for row in (30,57,98):
            tick[row] += unknown[row]*(28 if self.bit==3 else 16)
        edges=np.pad(cost,1,constant_values=inf).ravel().tolist()
        t=np.pad(tick,1).ravel().tolist()
        f=np.pad(self.fuel_map,1).ravel().tolist()
        dist=[inf]*SIZE
        ticks=[inf]*SIZE
        fuel=[inf]*SIZE
        nxt=[0]*SIZE
        queue=[]
        for x in range(WIDTH):
            p=index(x,119)
            dist[p]=ticks[p]=fuel[p]=0
            heappush(queue,(0,p))
        lift=self.mass//80
        while queue:
            d,p=heappop(queue)
            if d!=dist[p]:
                continue
            nd0=d+edges[p]
            for off in OFFSETS:
                n=p+off
                nd=nd0+(.6*lift if off==STRIDE else 0)
                if nd<dist[n] and edges[n]!=inf:
                    dist[n]=nd
                    ticks[n]=ticks[p]+t[p]+(self.mass//400 if off==STRIDE else 0)
                    fuel[n]=fuel[p]+f[p]+(lift if off==STRIDE else 0)
                    nxt[n]=-off
                    heappush(queue,(nd,n))
        self.floor_t=ticks
        self.floor_f=fuel
        self.floor_next=nxt
        self.final_eta=min(ticks[b] for b in BASE)
        if self.s['at_base']:
            known_h = (self.o==1)
            if known_h.any():
                hcost=self.travel[known_h]+np.array(ticks).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1][known_h]
                detour=max(0,hcost.min()-self.final_eta)
                self.final_detour=min(300,detour)+min(self.hold//65,self.h_left)*(TICKS[self.bit,5]+2.3)+30
            elif self.h_left<.6:
                self.final_detour=40
            else:
                self.final_detour=100 if self.bit==2 else 180
        self.final_trip=self.final_eta+self.final_detour+25
        self.eta_map=np.array(ticks).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1]

    def search(self, edges, start, lift):
        dist = [inf]*SIZE
        prev = [0]*SIZE
        self.order=[]
        dist[start] = 0
        queue = [(0,start)]
        while queue:
            d,p = heappop(queue)
            if d != dist[p]:
                continue
            self.order.append(p)
            for off in OFFSETS:
                n = p+off
                nd = d+edges[n]+(lift if off==-STRIDE else 0)
                if nd < dist[n]:
                    dist[n] = nd
                    prev[n] = off
                    heappush(queue,(nd,n))
        return dist, prev

    def path_costs(self):
        t = np.pad(self.tick_map,1).ravel().tolist()
        f = np.pad(self.fuel_map,1).ravel().tolist()
        time_out=[inf]*SIZE
        fuel_out=[inf]*SIZE
        time_out[self.p]=fuel_out[self.p]=0
        for n in self.order:
            if n==self.p:
                continue
            off=self.prev[n]
            parent=n-off
            time_out[n]=time_out[parent]+t[n]+(self.mass//400 if off==-STRIDE else 0)
            fuel_out[n]=fuel_out[parent]+f[n]+(self.mass//80 if off==-STRIDE else 0)
        shape=(HEIGHT+2,STRIDE)
        return (np.array(time_out).reshape(shape)[1:-1,1:-1],
                np.array(fuel_out).reshape(shape)[1:-1,1:-1])

    def path(self, target):
        if self.d[target] == inf:
            return []
        seq = []
        while target != self.p:
            off = self.prev[target]
            seq.append(target)
            target -= off
        return seq[::-1]

    def move(self, path, limit=64, harvest=False):
        if not path:
            return None
        s, p = self.s, self.p
        budget = s['fuel']
        seq = ''
        used = set()
        mass = self.mass
        unknown = 0
        guard_home = not (self.returning or self.items['recall'] or self.final)
        visited = [p]
        spent_ticks=0
        def can_return(n,mass_after,fuel_after):
            if not guard_home:
                return True
            lift = mass_after//80
            home = self.home(lift)[0]
            need = home[n]
            steps = 0
            prev = n
            for point in reversed(visited):
                steps += 1 + (lift if point-prev==-STRIDE else 0)
                need=min(need, steps+home[point])
                prev=point
            return need+6<=fuel_after+150*self.items['fuel_cell']
        for n in path:
            x,y = coords(n)
            ore = self.o[y,x]
            f = self.fuel_map[y,x] + (mass//80 if n-p == -STRIDE else 0)
            if MASS[ore] > self.hold-mass or budget < f:
                break
            spent_ticks+=self.tick_map[y,x]+(mass//400 if n-p==-STRIDE else 0)
            if (self.stage=='deep' and not self.exiting and
                    spent_ticks+self.floor_t[n]+24>self.remaining):
                self.final=self.exiting=True
                self.returning=False
                if not seq:
                    return self.finish()
                break
            if (self.final and not self.exiting and self.stage=='deep' and
                    budget-f+150*self.items['fuel_cell']<self.floor_f[n]+18):
                self.exiting=True
                if not seq:
                    return self.finish()
                break
            if not can_return(n,mass+MASS[ore],budget-f):
                self.returning = True
                break
            visited.append(n)
            seq += LETTERS[n-p]
            mass += MASS[ore]
            budget -= f
            used.add(n)
            p = n
            if self.t[y,x] == 0:
                unknown += 1
            # Stop the batch before the next unsurveyed dig. On the final
            # approach the route must also leave time and fuel for the depot.
            unsurveyed = (4 <= y <= 118 and not self.clean[y, x] and
                          self.t[y, x] not in (1, 9) and ore == 0)
            can_scan = self.scans[self.y, self.x] < self.radius
            if unsurveyed and budget >= 8 and not self.returning and (len(seq) > 1 or can_scan):
                survey = True
                if self.exiting:
                    enough_time = self.remaining > self.floor_t[self.p] + 18
                    check_hazards = self.y < 114 and (s['hull'] < 58 or can_scan)
                    survey = (enough_time or check_hazards) and self.totalfuel > self.floor_f[self.p] + 24
                if survey:
                    if len(seq) == 1:
                        return self.scan()
                    return {'type': 'moves', 'seq': seq[:1] if self.primitive else seq[:-1]}
            if len(seq)>=limit or unknown>=4:
                break
        if harvest and p==path[-1] and seq:
            x,y = coords(p)
            target_ore = self.o[y,x]
            while target_ore and len(seq)<min(limit,24):
                possible = []
                for off in OFFSETS:
                    n = p+off
                    xx,yy = coords(n)
                    if not (0<=xx<WIDTH and 0<=yy<119) or n in used:
                        continue
                    if self.reserved[yy,xx] and not self.final:
                        continue
                    if self.stage=='deep' and self.floor_t[n]+spent_ticks+28>self.remaining:
                        continue
                    if self.o[yy,xx] != target_ore or MASS[target_ore] > self.hold-mass:
                        continue
                    f = self.fuel_map[yy,xx]+(mass//80 if off==-STRIDE else 0)
                    if budget < f+4:
                        continue
                    around = sum((n+k not in used and self.edges[n+k]!=inf and
                                  0<=coords(n+k)[0]<WIDTH and self.o[coords(n+k)[1],coords(n+k)[0]]==target_ore)
                                 for k in OFFSETS)
                    possible.append((around, f, n, off))
                if not possible:
                    break
                _, f,n,off = min(possible)
                if not can_return(n,mass+MASS[target_ore],budget-f):
                    self.returning=True
                    break
                spent_ticks+=self.tick_map[coords(n)[1],coords(n)[0]]+(mass//400 if off==-STRIDE else 0)
                visited.append(n)
                seq += LETTERS[off]
                mass += MASS[target_ore]
                budget -= f
                used.add(n)
                p = n
        if seq:
            return {'type':'moves','seq':seq[:1] if self.primitive else seq}
        if self.items['fuel_cell']:
            return use('fuel_cell')
        if self.returning and guard_home:
            return self.back()
        return None

    def scan(self):
        if self.s['fuel'] >= 4 and self.scans[self.y,self.x]<self.radius:
            self.scans[self.y,self.x]=self.radius
            return {'type':'scan'}

    def home(self, lift):
        if lift in self.home_maps:
            return self.home_maps[lift]
        # Reverse search on traversed squares. Rubble is passable at its dig cost.
        valid = (self.t==1)|(self.t==10)|(self.t==8)
        valid[0]=True
        edges = np.pad(np.where(valid,self.fuel_map,inf),1,constant_values=inf).ravel().tolist()
        dist = [inf]*SIZE
        prev = [0]*SIZE
        queue = []
        for p in BASE:
            dist[p] = 0
            heappush(queue,(0,p))
        while queue:
            d,p = heappop(queue)
            if d!=dist[p]:
                continue
            for off in OFFSETS:
                n=p+off
                if edges[n]==inf:
                    continue
                nd=d+edges[p]+(lift if off==STRIDE else 0)
                if nd<dist[n]:
                    dist[n]=nd
                    prev[n]=-off
                    heappush(queue,(nd,n))
        self.home_maps[lift] = dist,prev
        return dist,prev

    def return_pickup(self,path,homefuel):
        if self.free<12 or self.final or self.return_extras>=10 or not path:
            return None
        if self.stage=='deep' and self.remaining<self.final_trip+len(path)*1.8+38:
            return None
        if self.sweeping and self.no_sweep:
            return None
        layers=[self.p,*path]
        ascents=sum(n-p==-STRIDE for p,n in zip(layers,layers[1:]))
        best=0
        option=None
        for j,p in enumerate(layers[:-1]):
            if j and p-layers[j-1]==-STRIDE:
                ascents-=1
            for off in OFFSETS:
                n=p+off
                x,y=coords(n)
                if not (0<=x<32 and 0<y<119):
                    continue
                ident=self.o[y,x]
                if not ident or MASS[ident]>self.free or self.reserved[y,x]:
                    continue
                loaded=self.mass+MASS[ident]
                future_fuel=(homefuel+self.fuel_map[y,x]+1+
                             ascents*(loaded//80-self.mass//80))
                future_fuel+=(self.mass//80 if off==-STRIDE else loaded//80 if off==STRIDE else 0)
                if future_fuel+6>self.s['fuel']:
                    continue
                extra_t=self.tick_map[y,x]+1+ascents*(loaded//400-self.mass//400)
                score=(self.market[ident]-.2*(future_fuel-homefuel))/(extra_t+1.4)
                if extra_t>38 and self.market[ident]<170:
                    continue
                if score>best and score>(1.10 if self.tier['shield']<3 else 1.75):
                    best=score
                    option=path[:j]+[n]
        if option:
            self.return_extras+=1
            return self.move(option)

    def back(self):
        self.returning = True
        dist,prev=self.home(self.mass//80)
        path=[]
        p=self.p
        while prev[p]:
            p+=prev[p]
            path.append(p)
        walking = len(path)+sum(self.mass//400 for n in path if prev[n]==-STRIDE)
        remaining_ore=(self.o!=0)&~self.reserved
        sale_value=self.market[self.o]
        if self.province=='vent':
            sale_value=np.where(self.o==1,0,sale_value)
        future=float(sale_value[remaining_ore].sum())
        opportunity=max(.8,min(11., future/max(110.,self.remaining-self.final_trip)))
        if self.tier['shield']<3:
            opportunity=.90 if self.market[6]<170 or np.count_nonzero(self.o==6)<4 else 3
        recall_payoff=(walking-20)*opportunity+.2*dist[self.p]
        if self.items['recall'] and (
                dist[self.p]+7>self.s['fuel'] or
                (self.stage=='deep' and self.remaining<self.final_trip+walking+42) or
                (self.y>=22 and recall_payoff>232)):
            return use('recall')
        pickup=self.return_pickup(path,dist[self.p])
        if pickup:
            return pickup
        if not path:
            path = self.path(min(BASE,key=self.d.__getitem__))
        a = self.move(path)
        if a:
            return a
        if self.items['recall']:
            return use('recall')
        return self.dump(80)

    def trade_cargo(self):
        if self.y<9 or self.mass<self.hold*.52:
            return None
        val=self.price if self.final else self.market
        inventory=np.array([self.s['cargo'][g] for g in ORE])
        density=val[1:]/MASS[1:]
        best=None
        best_rate=0
        manhattan=abs(X-self.x)+abs(Y-self.y)
        region=(Y>=46) if self.stage=='lode' else np.ones_like(self.o,bool)
        for typ in range(1,7):
            if self.free>=MASS[typ] or not np.any((self.o==typ)&(manhattan<=12)&region&~self.reserved):
                continue
            candidates=(self.o==typ)&(manhattan<=12)&region&~self.reserved
            if typ!=1 and self.stage=='deep' and self.h_left>1 and self.y>=74:
                candidates &= (self.o==6)
            if not candidates.any():
                continue
            # A fresh trip can still sell the displaced cargo. Trade only for a
            # considerable increase in value at the current depth.
            cheaper=inventory*(density < density[typ-1]*(.83 if self.final else .52))
            expendable=int(cheaper@MASS[1:])
            can_fit=(expendable+self.free)//MASS[typ]
            if can_fit<1:
                continue
            distance=int(manhattan[candidates].min())
            amount=min(can_fit,int(np.count_nonzero(candidates&(manhattan<=distance+4))),6)
            loss=0.
            left=int(amount*MASS[typ]-self.free)
            discard={}
            for i in density.argsort():
                q=int(min(cheaper[i],ceil(left/MASS[i+1])))
                if q:
                    discard[ORE[i]]=q
                    loss+=q*val[i+1]
                    left-=q*MASS[i+1]
                    if left<=0:
                        break
            gain=val[typ]*amount-loss
            rate=gain/(16+distance*4+amount*4)
            threshold=45 if self.hold<=140 else 120
            if discard and gain>threshold and rate>max(best_rate,1.8):
                y,x=np.unravel_index(np.where(candidates,manhattan,9999).argmin(),self.o.shape)
                best=(discard,(int(x),int(y)))
                best_rate=rate
        if best:
            discard,self.swap_goal=best
            return {'type':'jettison','items':discard}

    def dump(self, amount):
        items = {}
        left = amount
        s = self.s
        for i in sorted(range(1,7),key=lambda i:self.price[i]/MASS[i]):
            g = ORE[i-1]
            q = min(s['cargo'][g],max(1,ceil(left/MASS[i])))
            if q:
                items[g] = q
                left -= q*MASS[i]
                if left<=0:
                    break
        if items:
            return {'type':'jettison','items':items}
        return {'type':'scan'}

    def finish(self):
        self.final = self.exiting = True
        if self.free>=12 and self.calls>12:
            possible=(self.o>0)&(MASS[self.o]<=self.free)&np.isfinite(self.travel)
            if possible.any():
                ft=np.asarray(self.floor_f).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1]
                eta=self.travel+self.eta_map
                power=self.fuel_out+ft
                value=self.price[self.o].copy()
                if self.h_left>.6 and self.free>=65:
                    value[(self.o!=1)]*=.08
                detour=np.maximum(0,eta-self.floor_t[self.p])
                merit=value/(10+detour+.12*self.travel)
                feasible=(possible & (eta+28<self.remaining) &
                          (power+24<self.totalfuel) & (Y>=self.y-4))
                merit=np.where(feasible,merit,0)
                if merit.max()>1.4:
                    y,x=np.unravel_index(merit.argmax(),merit.shape)
                    a=self.move(self.path(index(x,y)),limit=25)
                    if a:
                        return a
        if self.pvent>.58 and self.province is None and 65<=self.y<=85 and self.free>=65:
            unseen_vent=self.survey_h.copy()
            unseen_vent[:78]=0
            unseen_vent[82:]=0
            covered=disk_sum(unseen_vent,self.radius)
            feasible=(self.travel+self.eta_map+28<self.remaining)&(self.travel<65)&(Y>=self.y-2)
            ft=np.asarray(self.floor_f).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1]
            feasible &= self.fuel_out+ft+36<self.totalfuel
            coverage=np.where(feasible,covered/(12+self.travel),0)
            if coverage.max()>.004:
                y,x=np.unravel_index(coverage.argmax(),coverage.shape)
                a=self.scan() if (x,y)==(self.x,self.y) else self.move(self.path(index(x,y)),limit=12)
                if a:
                    return a
        if self.floor_next[self.p]:
            p=self.p
            path=[]
            while self.floor_next[p]:
                p+=self.floor_next[p]
                path.append(p)
            a=self.move(path)
            if a:
                return a
            if self.items['recall']:
                return self.back()
            return self.dump(40)
        return self.dump(65)

    def along_descent(self,path,room):
        if len(path)<6 or room<12 or self.mass>self.hold-12:
            return None
        section=path[:60]
        choice=None
        best=0.
        slack=self.remaining-self.floor_t[self.p]-60
        detour_limit=min(29,max(7,slack*.16)) if self.final else 12
        radius=7 if self.final and slack>95 else 4
        if self.final and self.remaining<self.final_trip-15 and self.y<32:
            return None
        for anchor in section[3::4]:
            ax,ay=coords(anchor)
            if ay>77 or ay<self.y-3:
                continue
            x0=max(0,ax-radius)
            x1=min(32,ax+radius+1)
            y0=max(1,ay-radius)
            y1=min(78,ay+radius+1)
            sub=self.o[y0:y1,x0:x1]
            yy,xx=np.nonzero((sub>1)&(MASS[sub]<=room))
            for y,x in zip(yy+y0,xx+x0):
                if self.reserved[y,x]:
                    continue
                extra=max(1,self.travel[y,x]-self.travel[ay,ax]+(abs(y-ay)+abs(x-ax))*2.25)
                if extra>detour_limit or self.travel[y,x]>self.remaining-self.eta_map[y,x]-66:
                    continue
                i=self.o[y,x]
                if self.final and self.fuel_out[y,x]+self.floor_f[index(x,y)]+75>self.totalfuel:
                    continue
                rate=(self.price[i] if self.final else self.market[i])/(extra+3+.045*self.travel[y,x])
                if rate>best and rate>2.8:
                    best=rate
                    choice=(x,y)
        if choice:
            return self.move(self.path(index(*choice)),harvest=False)
        return None

    def haul_target(self, scores, val, initial):
        # Try several short itineraries through visible deposits. Each row of
        # the simulation starts at a different deposit and includes the cost
        # of returning its resulting cargo to the surface.
        targets=(scores>0)&np.isfinite(self.dist)
        ys,xs=np.nonzero(targets)
        if len(xs)<4:
            return initial
        ids=self.o[ys,xs]
        unit=val[ids]
        size=MASS[ids]
        t=self.tick_map[ys,xs]
        f=self.fuel_map[ys,xs]
        dx=abs(xs[:,None]-xs)
        dy=abs(ys[:,None]-ys)
        extra=np.zeros_like(dx)
        for row in (30,57,98):
            crossing=(ys[:,None]<row)!=(ys<row)
            if not crossing.any():
                continue
            gaps=np.flatnonzero((self.t[row]!=0)&(self.t[row]!=9))
            if len(gaps):
                route=np.full_like(dx,96)
                for g in gaps:
                    route=np.minimum(route,abs(xs[:,None]-g)+abs(xs-g))
                extra+=crossing*(route-dx)
        steps=dx+dy+extra
        pair_t=t+(np.maximum(steps-1,0))*(1+.59*(t-1))
        pair_f=f+(np.maximum(steps-1,0))*(1+.56*(f-1))
        up=np.maximum(ys[:,None]-ys,0)
        adjacent=(steps<=3).sum(axis=1)
        attraction=unit*(1+.045*np.minimum(adjacent,12))
        if self.stage=='lode' and self.deepest<46:
            attraction=np.where(ys<46,attraction*.80,attraction)
        starts=np.arange(len(xs))
        if len(xs)>70:
            starts=np.argpartition(scores[ys,xs],-70)[-70:]
        n=len(starts)
        row_idx=np.arange(n)
        cur=starts.copy()
        taken=np.zeros((n,len(xs)),bool)
        ticks=self.travel[ys[cur],xs[cur]].copy()
        fuel=self.fuel_out[ys[cur],xs[cur]].copy()
        carried=self.mass+size[cur]
        revenue=unit[cur].copy()
        available=self.totalfuel
        best=np.full(n,-1000.)
        alive=np.ones(n,bool)
        sunk=max(8.,min(80.,(self.s['tick']-self.trip_started)*.38))
        existing=sum(self.market[i+1]*self.s['cargo'][g] for i,g in enumerate(ORE))*.36
        home_steps=ys*1.15+np.minimum(abs(xs-12),abs(xs-19))+5
        for step in range(min(18,len(xs))):
            taken[row_idx,cur]=True
            homef=home_steps[cur]+ys[cur]*(carried//80)
            homet=home_steps[cur]+ys[cur]*(carried//400)
            recall=(fuel+homef+6>available)
            if self.items['recall']:
                if self.tier['shield']>=3:
                    recall |= homet>90
            else:
                alive &= ~recall
            spend=(fuel+np.where(recall,0,homef))*.2+recall*220
            elapsed=ticks+np.where(recall,20,homet)
            rate=(revenue+existing-spend)/(sunk+elapsed)
            best=np.maximum(best,np.where(alive,rate,-1000.))
            if step==17 or not alive.any():
                break
            added_t=pair_t[cur]+up[cur]*(carried//400)[:,None]
            added_f=pair_f[cur]+up[cur]*(carried//80)[:,None]
            new_mass=carried[:,None]+size
            feasible=(~taken)&(new_mass<=self.hold)&(fuel[:,None]+added_f+4<=available)
            if not self.items['recall']:
                feasible &= (fuel[:,None]+added_f+home_steps+ys*(new_mass//80)+5<=available)
            desirability=attraction/(5.5+added_t+.32*added_f)
            desirability[~feasible]=-1
            nxt=np.argmax(desirability,axis=1)
            alive &= feasible[row_idx,nxt]
            ticks+=added_t[row_idx,nxt]
            fuel+=added_f[row_idx,nxt]
            carried+=size[nxt]
            revenue+=unit[nxt]*(1-min(.13,step*.008))
            cur=nxt
        # The short itinerary omits unexplored continuations. Retain a local
        # preference for a nearby promising sample when estimates are close.
        local=scores[ys[starts],xs[starts]]
        if best.max()<=0:
            return initial
        adjusted=best*(.85+.15*local/max(.01,local.max()))
        choice=starts[adjusted.argmax()]
        return ys[choice],xs[choice]

    def act(self, obs):
        self.load(obs)
        self.geology()
        self.reserve_halvine()
        s = self.s
        if s['at_base']:
            action = self.base()
            if action:
                return action
        if self.items['repair_kit'] and (s['hull_cap']-s['hull']>=62 or s['hull']<=45):
            return use('repair_kit')
        if self.items['fuel_cell'] and s['fuel']<8:
            return use('fuel_cell')

        self.graph()
        self.home_maps.clear()
        deep = self.stage=='deep'
        if deep:
            eta=self.floor_t[self.p]
            directfuel=self.floor_f[self.p]
            if eta<inf:
                walk=self.home(0)[0][self.p]+self.y*(self.mass//400)
                return_time=24 if self.items['recall'] else walk+7
                if s['at_base'] and (self.remaining < self.final_trip+95 or self.calls<42):
                    self.final=True
                    self.reserved.fill(False)
                if not self.final and self.y and self.remaining < self.final_trip+return_time+42:
                    gross=sum(self.market[i+1]*s['cargo'][g] for i,g in enumerate(ORE))
                    can_sell=self.remaining>=self.final_eta+return_time+max(32,self.final_detour*.58)
                    if can_sell and gross>(280 if self.items['recall'] else 130):
                        self.coming_home=True
                        return self.back()
                    self.final=True
                    self.returning=False
                    self.reserved.fill(False)
                if (self.final and self.items['recall'] and self.y>=78 and s['cargo']['h']>=4
                        and self.h_left>=4 and self.remaining>self.final_trip+70 and self.calls>62):
                    self.final=False
                    self.exiting=False
                    self.final_inventory=False
                    self.coming_home=True
                    return use('recall')
                if self.coming_home and not s['at_base']:
                    return self.back()
                if self.remaining < eta+48 or self.calls < 12+(119-self.y)/6:
                    self.final=self.exiting=True
                if self.final and s['at_base'] and s['credits']>=110 and self.items['fuel_cell']<3:
                    reserve_fuel=directfuel+(160 if self.deepest<98 else 90)
                    if self.totalfuel<reserve_fuel:
                        return buy('fuel_cell',min(3-self.items['fuel_cell'],s['credits']//110,
                                                   ceil((reserve_fuel-self.totalfuel)/150)))
                if self.final and self.totalfuel < directfuel+6 and self.items['recall'] and self.y:
                    self.exiting=False
                    return self.back()
                if self.final and self.totalfuel < directfuel+45:
                    self.exiting=True
                if self.exiting:
                    return self.finish()
            elif self.final:
                return self.dump(65)
        if self.sweeping and not s['at_base'] and self.tier['shield']>=3:
            travel_home=self.home(0)[0][self.p]+self.y*(self.mass//400)
            if self.remaining<self.final_trip+travel_home+38:
                self.no_sweep=True
                return self.back()
        if self.returning and not s['at_base']:
            return self.back()
        if not self.items['recall'] and self.y and not self.final:
            if self.totalfuel < self.home(self.mass//80)[0][self.p]+13:
                return self.back()
        if self.y and s['hull']<43 and not self.items['repair_kit'] and not self.final and self.mass:
            return self.back()
        if self.totalfuel<32 and self.items['recall'] and not self.final:
            return self.back()

        if self.stage=='lode' and self.tier['shield']<3 and self.mass and self.remaining<1710:
            revenue=sum(self.market[i+1]*s['cargo'][g] for i,g in enumerate(ORE))
            need=(1230,880,180,0,0)[self.tier['shield']]
            homefuel=self.home(self.mass//80)[0][self.p]
            service=min(s['fuel_cap'],s['fuel_cap']-s['fuel']+homefuel)*.2
            next_trip_supply=12
            if self.free>=60 and self.pvent<.65 and self.remaining>1160 and not self.items['recall']:
                local_ore=self.o[max(46,self.y-7):min(70,self.y+8),max(0,self.x-7):self.x+8]
                if self.market[local_ore].sum()>380:
                    next_trip_supply+=220
            if s['credits']+revenue-service>=need+next_trip_supply and self.y:
                return self.back()

        # Inventory at the depot starts with a fresh demand curve. Keep the
        # most valuable part of a known Halvine vein for the final descent.
        val = (self.price if self.final else self.market).copy()
        spare_h = np.count_nonzero((self.o==1)&~self.reserved)
        unseen_h=self.survey_h.sum()
        save_h = (deep and not self.final and spare_h==0 and unseen_h<.80)
        if self.province=='vent' and not self.final and self.s['credits']>=180:
            save_h = True
        if deep and self.final and s['cargo']['h']<min(self.hold//65, s['cargo']['h']+self.h_left):
            if self.free<65 and self.h_left>.5:
                return self.dump(65-self.free)
        if self.swap_goal:
            x,y=self.swap_goal
            if self.o[y,x] and self.d[index(x,y)]<inf and self.free>=MASS[self.o[y,x]]:
                a=self.move(self.path(index(x,y)),harvest=True)
                if a:
                    return a
            self.swap_goal=None
        if self.free<66 and (not self.final or self.h_left<1):
            a=self.trade_cargo()
            if a:
                return a
        if not self.final and self.mass and self.free < (15 if not deep or save_h else 60):
            if deep and not save_h and self.y>=75 and self.free<65 and s['cargo']['h']<self.hold//65:
                cheapmass=self.mass-65*s['cargo']['h']-40*s['cargo']['n']
                if cheapmass>=65-self.free and self.h_left>=1:
                    return self.dump(65-self.free)
            return self.back()
        if deep and self.final and self.free<12:
            self.exiting=True
            return self.finish()

        ore=self.o
        # Utility of ore samples at the next stop. Reward adjacent deposits
        # as they share the travel cost to the first tile in the vein.
        grade=val[ore].astype(float)
        if self.stage in ('shallow','shelf'):
            allowed=(Y>=2)&(Y<=44)
            grade *= (20/np.maximum(12,MASS[ore]))**.48
        elif self.stage=='lode':
            allowed=(Y>=2)&(Y<=69)
            grade *= np.where(Y<46,.45,1.)
            grade *= (25/np.maximum(12,MASS[ore]))**.38
        else:
            allowed=(Y>=3)&(Y<119)
            grade *= np.where(Y<46,.48,1.)
            if not save_h:
                grade[(ore!=1)&(Y<78)]*= .18 if not self.final else .045
            if self.final and self.h_left>=1 and s['cargo']['h']<self.hold//65:
                grade[(ore!=1)]*=.10
            if save_h:
                grade[ore==1]=0
            if not self.final:
                grade[self.reserved]=0
            if self.final and self.h_left>.8 and self.free>=65:
                grade[ore!=1]*=.025
        financing=(self.stage=='lode' and self.remaining<1650 and self.tier['shield']<3 and
                   self.deepest>=46 and self.market[4]<74 and self.market[5]<76 and
                   np.count_nonzero(self.o[46:70]==6)<3)
        if financing:
            grade=np.where(allowed,val[ore],0.)*(22/np.maximum(12,MASS[ore]))**.22
        grade[(MASS[ore]>self.free)|~allowed]=0
        if not self.items['recall'] and self.stage!='deep' and 344<=self.mass<400:
            grade[(self.mass+MASS[ore])>=400]*=.14

        distance=self.dist*.36+self.travel*.64
        if self.stage=='shallow':
            distance=distance+.75*np.maximum(0,Y-self.y)
        if self.stage=='lode':
            distance=np.maximum(self.travel*.62,distance-.95*np.maximum(0,Y-self.deepest))
        units = np.ones_like(grade)
        for ident in range(1,7):
            same=(ore==ident)&(grade>0)
            if same.any():
                near=window_sum(same,2)
                adjacent=window_sum(same,4)
                units[same]=np.minimum(self.free/MASS[ident],
                                       1+.62*(near[same]-1)+.26*(adjacent[same]-near[same]))
        collect=self.tick_map+2.2+.25*self.fuel_map
        target_scores=grade*units/(8+distance+(units-1)*collect)
        if self.stage=='lode' and self.y<46 and s['tick']<1200:
            target_scores[:46]*=.70 if self.tier['tank']==0 else .44

        # Estimate a survey's yield in each ore band. Previously discovered
        # single veins concentrate the remaining probability at their edges.
        unknown=self.t==0
        field=np.zeros((HEIGHT,WIDTH))
        if self.stage in ('shallow','shelf'):
            field[3:18]=max(val[2],val[3])*0.021
            field[18:46]=max(val[2],val[3])*.021
            field*=np.where(abs(X-16)>=5,1.,.72)
            if self.stage=='shelf':
                field[18:46]*=1.8
        else:
            shallow=max(val[2],val[3])
            field[3:46]=shallow*.0045
            lode=max(60,val[4],val[5],val[6]*.55)
            field[46:70]=lode*(.029 if self.pvent<.6 else .019)
            for ident in (3,4,5,6):
                evidence=window_sum(self.found[46:70]==ident,3)
                field[46:70]+=val[ident]*.027*np.clip(evidence,0,4)

            if deep:
                if not save_h:
                    field[:70]*=.012 if self.final else .11
                    field += self.survey_h*val[1]*.92
                if self.final and self.h_left:
                    field[:70]*=.12
        gain=disk_sum(field*unknown,self.radius)
        gain[self.scans>=self.radius]=0
        # More than a few chunks per scan signals a worthwhile prospect.
        gain *= min(1., self.free/(88 if self.stage=='shallow' else 145))
        typical = (max(val[2],val[3]) if self.stage=='shallow' else max(65,val[4],val[5],val[6]*.5))
        if deep and not save_h:
            typical=max(typical,val[1]*.70)
        explore_scores=gain/(22+distance+gain/max(1,typical)*4.8)
        if not self.items['recall'] and not self.final:
            # Compare destinations by the load they can actually bring home.
            home_steps=Y+np.maximum(0,np.maximum(12-X,X-19))
            lift=np.floor_divide(self.mass+MASS[ore],80)
            margin=self.totalfuel-self.fuel_out-home_steps-lift*Y-8
            target_scores*=np.clip((margin+4)/42,0,1)
            margin=self.totalfuel-self.fuel_out-home_steps-(self.mass//80)*Y-18
            explore_scores*=np.clip((margin+4)/48,0,1)

        if deep:
            slack=self.remaining-self.travel-self.eta_map
            target_scores[slack<25]=0
            explore_scores[slack<32]=0
        best_o=np.unravel_index(target_scores.argmax(),target_scores.shape)
        best_e=np.unravel_index(explore_scores.argmax(),explore_scores.shape)
        oscore,escore=target_scores[best_o],explore_scores[best_e]
        local=explore_scores[self.y,self.x]
        if (self.stage=='lode' and not self.items['recall'] and 360<=self.mass<400 and self.y>30
                and max(oscore,escore)<4):
            return self.back()
        if self.mass>.80*self.hold and not self.final and max(oscore,escore)<max(1.1,.35*s['cargo_mass']/100):
            return self.back()
        if deep and self.final and self.h_left<.5 and not s['at_base'] and self.y>=76:
            if max(oscore,escore)<.8 or self.mass>self.hold*.82:
                self.exiting=True
                return self.finish()
        if local>0 and local>=max(escore*.70,oscore*1.1):
            a=self.scan()
            if a:
                return a
        if deep and not save_h and self.y<=75:
            goal=best_o if oscore>=escore*.87 and oscore>0 else best_e
            gy,gx=goal
            if gy>=76:
                quota=min(self.hold//65-s['cargo']['h'],
                          ceil(self.h_left if self.final else max(0,self.h_left-self.reserved.sum())))
                room=self.free-quota*65
                a=self.along_descent(self.path(index(gx,gy)),room)
                if a:
                    return a
        if oscore>0 and oscore>=escore*.87:
            if (not self.final and (not deep or save_h) and
                    (self.mass<self.hold*.13 or self.travel[best_o]>35)):
                best_o=self.haul_target(target_scores,val,best_o)
            y,x=best_o
            a=self.move(self.path(index(x,y)),limit=60,harvest=True)
            if a:
                return a
        if escore>.001:
            y,x=best_e
            if (x,y)==(self.x,self.y):
                a=self.scan()
            else:
                a=self.move(self.path(index(x,y)))
            if a:
                return a
        if deep and not self.final and self.mass and self.y:
            return self.back()
        if deep:
            self.final=True
            return self.finish()
        return self.back()


def make_policy():
    return Policy()
