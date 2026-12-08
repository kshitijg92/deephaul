from heapq import heappop, heappush

import numpy as np


SCANNER_MAX = 3
HOLD_MAX = 4
TANK_MAX = 3
GLYPHS = "hctaqn"
MASS = np.array([0, 65, 20, 12, 25, 18, 40])
WIDTH, HEIGHT, STRIDE = 32, 120, 34
Y, X = np.mgrid[:HEIGHT, :WIDTH]
OFFSETS = ((STRIDE, 'D'), (-1, 'L'), (1, 'R'), (-STRIDE, 'U'))
DELTA = dict((d, off) for off, d in OFFSETS)
TICKS = ((2, 3, 4, 6, 5, 5), (1, 1, 5, 7, 6, 6),
         (3, 4, 2, 3, 2, 2), (3, 4, 5, 6, 6, 6))
PCTS = ((100, 100, 100, 100, 100, 100), (100, 75, 125, 150, 150, 150),
        (125, 125, 135, 135, 140, 140), (50, 50, 50, 50, 50, 50))
PRICES = dict(hold=(360, 240, 330, 650), tank=(160, 200, 280, 580),
              hull=(120, 160, 220, 340), scanner=(260, 160, 180, 280),
              shield=(350, 700, 180, 220))
GAPS = np.array([x in range(1, 11) or x in range(22,31) for x in range(WIDTH)])
TRANS = bytes.maketrans(b'~.:=#%^&;X$_',bytes(range(12)))


def cell(x, y):
    return (y+1)*STRIDE + x+1


def xy(p):
    y, x = divmod(p, STRIDE)
    return x-1, y-1


def buy(item, qty=1):
    a = dict(type="buy", item=item)
    if qty != 1:
        a['qty'] = int(qty)
    return a


def use(item):
    return dict(type='use', item=item)


def field(grid, border=0):
    return np.pad(grid, 1, constant_values=border).ravel().tolist()


def disk_sum(values, radius):
    # Sum each horizontal chord of the disk using row prefixes.
    prefix = np.pad(np.cumsum(values, axis=1), ((0,0),(1,0)))
    result = np.zeros_like(values, dtype=float)
    cols = np.arange(WIDTH)
    for dy in range(-radius, radius+1):
        dx = int((radius*radius-dy*dy)**0.5)
        chord = prefix[:, (cols+dx+1).clip(0,WIDTH)] - prefix[:, (cols-dx).clip(0,WIDTH)]
        if dy > 0:
            result[:-dy] += chord[dy:]
        elif dy < 0:
            result[-dy:] += chord[:dy]
        else:
            result += chord
    return result


class Policy:
    def reset(self, info):
        self.primitive = info['action_set'] == 'primitive'
        self.h_limit = 999
        self.extra_cap = None
        self.keep_cargo = False
        self.stage = 'shallow'
        self.returning = False
        self.deepest = 0
        self.final = False
        self.core_done = False
        self.vent = False
        self.skip_extra=set()
        self.h_seen = set()
        self.rings = np.zeros((HEIGHT, WIDTH), bool)
        self.found = np.zeros((HEIGHT,WIDTH),dtype=np.uint8)
        self.reserve = False
        self.province = 'unknown'
        self.exit_only = False
        self.bridge=False
        self.prior_tick=-1
        self.stalls=0

    def read(self, o):
        self.o = o
        self.s = s = o['status']
        self.x, self.y = s['pos']
        self.pos = cell(self.x, self.y)
        self.deepest = max(self.deepest, self.y)
        self.left = s['tick_budget'] - s['tick']
        self.calls = s['call_cap'] - s['calls_used']
        self.terrain = np.frombuffer(''.join(o['known_terrain']).encode().translate(TRANS),
                                     dtype=np.uint8).reshape(HEIGHT, WIDTH)
        self.ore = ore = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        for x,y,g in o['ores']:
            ore[y,x] = GLYPHS.index(g)+1
            if g == 'h':
                self.h_seen.add((x,y))
                if y <= 81:
                    self.vent = True
            if 18 <= y <= 69:
                self.rings[max(0,y-2):y+3,max(0,x-2):x+3] = True
        self.found[ore>0] = ore[ore>0]
        for e in (o.get('last_receipt') or {}).get('events',[]):
            if e['e']=='pickup':
                xx,yy = e['pos']
                self.found[yy,xx] = GLYPHS.index(e['ore'])+1
                if e['ore']=='h':
                    self.h_seen.add((xx,yy))
                    self.vent |= (yy<=81)
        lode_count = np.count_nonzero(self.found[46:70])
        lode_coverage = np.mean(self.terrain[46:70] != 0)
        if self.vent:
            self.province = 'vent'
        elif self.found[82:].any() or lode_count>48:
            self.province = 'dense'
        elif self.province != 'dense' and lode_coverage>.65 and lode_count < 43*lode_coverage:
            self.province = 'sparse'
        self.credits = s['credits']
        self.it = s['items']
        self.t = s['tiers']
        self.mass = s['cargo_mass']
        self.free = s['cargo_cap'] - self.mass
        self.cargo = np.array([0]+[s['cargo'][g] for g in GLYPHS])
        self.price = np.array([0]+[sum(s['prices'][g])/2 for g in GLYPHS])
        self.value = self.price*np.array([0]+[max(.4, 1-.02*(s['sold_surface'][g]+self.cargo[i]/2))
                                            for i,g in enumerate(GLYPHS,1)])
        self.fuel = s['fuel']
        self.supply = self.fuel + 150*self.it['fuel_cell']
        self.radius = (7,9,11,13,15)[self.t['scanner']]
        self.scanned = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for row, line in o['scan_tot'].items():
            self.scanned[int(row)] = line
        self.flags = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for x,y,p,n in o['hz']:
            self.flags[y,x] = 2*p >= n

    def shop(self):
        s, t, c = self.s, self.t, self.credits
        self.returning = False
        sparse = self.province in ('vent','sparse')
        closing = t['shield']>=3 and self.left<self.final_reserve()+185 and (
            sparse or self.reserve or self.core_done or self.final)
        if self.mass and not self.keep_cargo:
            if closing and c>250:
                mask, unseen, vent = self.seam_forecast()
                h_count = int(np.count_nonzero(self.ore==1))
                if vent and not self.vent:
                    h_count = 5
                else:
                    h_count += int(np.ceil(unseen))
                spare = max(0,s['cargo_cap']-min(s['cargo_cap']//65,h_count)*65-12)
                if spare:
                    self.keep_cargo = True
                    sale=self.final_sale(spare)
                    if sale:
                        return dict(type='sell',items=sale)
                else:
                    return dict(type='sell')
            else:
                return dict(type='sell')
        shield_cost=sum(PRICES['shield'][t['shield']:3])
        if shield_cost and self.left<1100 and c>=shield_cost+8 and (
                self.fuel+(c-shield_cost)*5>=min(345 if s['bits']['active']=='auger' else 475,s['fuel_cap'])):
            return buy('shield')
        if s['fuel'] < s['fuel_cap']-4 and c:
            return buy('refuel',min(c*5, s['fuel_cap']-s['fuel']))
        if t['shield']>=3 and self.deepest<80 and self.left<1000 and not self.it['recall'] and (
                self.supply < (500 if s['bits']['active']=='auger' else 670) and c>=110 and self.it['fuel_cell']<3):
            return buy('fuel_cell')
        repair_to=s['hull_cap']
        if t['shield']<3 and s['tick']>850 and c<1240:
            repair_to=max(75,repair_to-20)
        repair_budget=c-3 if t['shield']>=3 and self.left<800 and not self.mass and c<90 else c
        if s['hull'] < repair_to-(20 if self.deepest>=82 else 8) and repair_budget >= 2:
            return buy('repair',min(repair_budget//2,repair_to-s['hull']))
        sparse = self.province in ('vent','sparse')
        if s['calls_used']==0:
            return buy('comb')
        if t['hold'] < 2 and c >= PRICES['hold'][t['hold']]+20:
            return buy('hold')
        near_value=self.value[self.ore[:30]]
        near_value=near_value[near_value>0]
        nearby = near_value.size>=6 and near_value.sum()>270
        early=(self.deepest<45 and s['tick']<215 and (t['hold']<2 or nearby))
        if early:
            self.stage = 'shallow'
            return None
        self.bridge=False
        if (not sparse or s['tick']>2000) and t['shield']<3 and s['tick']>1650 and 900<c<1230 and self.left>380:
            self.bridge=True
            local_value=np.sum(self.value[self.ore[:46]])
            if local_value>(1230-c)*.9+40:
                self.stage='shallow'
                if 'comb' in s['bits']['owned'] and s['bits']['active']!='comb':
                    return dict(type='switch_bit',bit='comb')
                return None
        if t['shield']<3 and c>=sum(PRICES['shield'][t['shield']:3])+10:
            return buy('shield')
        if t['shield']<3:
            grade=float(self.price[3]*.60+self.price[2]*.40)
            poor=(self.deepest>=45 and (s['tick']>560 or c>685))
            modest_burn=(s['burn']['#'][1]<=4 and s['burn']['%'][1]<=7)
            if t['tank']==0 and c>=185:
                return buy('tank')
            if 'auger' not in s['bits']['owned'] and not self.it['recall'] and c>=240 and not (poor and t['tank']>=1 and (modest_burn or c>=520)):
                return buy('auger')
            if poor and t['tank']==1 and 'auger' not in s['bits']['owned'] and 295<=c<760:
                return buy('auger')
            if t['tank']==1 and c>=300 and s['tick']<1350 and not (poor and 'auger' in s['bits']['owned']):
                return buy('tank')
            if t['scanner']==0 and c>=450 and s['tick']<950 and not poor:
                return buy('scanner')
            if not self.it['recall'] and c>=380 and s['tick']<1200 and not sparse and not (poor and c>825):
                return buy('recall')
        else:
            if 'auger' not in s['bits']['owned'] and 'punch' not in s['bits']['owned'] and c>=222:
                return buy('auger')
            if (not closing or not self.core_done and not self.reserve and not sparse) and not self.final and not self.it['recall'] and c>=235 and (not sparse or t['tank']==0) and self.left>445:
                return buy('recall')
            if t['tank']<2 and c>=PRICES['tank'][t['tank']]+55:
                return buy('tank')
            if t['scanner']<(1 if sparse else 2) and c>=PRICES['scanner'][t['scanner']]+100:
                return buy('scanner')
        if t['shield']>=3 and not sparse and t['tank']>=2 and self.it['recall'] and (
                self.deepest>=75 or c>=1300) and self.left>600 and 'punch' not in s['bits']['owned'] and c>=630:
            return buy('punch')
        if t['shield']>=3 and self.left>650 and not sparse and t['hold'] < HOLD_MAX and c>=PRICES['hold'][t['hold']]+240:
            return buy('hold')
        if t['shield']>=3 and self.left>800 and t['scanner']<SCANNER_MAX and not sparse and c>=PRICES['scanner'][t['scanner']]+300:
            return buy('scanner')
        if t['shield']>=3 and self.left>600 and t['tank']<TANK_MAX and c>=400 and not sparse:
            return buy('tank')
        if self.it['repair_kit']<1 and c>=265 and (self.deepest<94 or s['hull']<70) and (t['shield']>=3 or self.s['hull']<65) and not sparse:
            return buy('repair_kit')
        if t['shield']>=3 and self.left>600 and t['tank']>=2 and (self.deepest>=80 or c>=2000) and not sparse and 'punch' not in s['bits']['owned'] and c>=850:
            return buy('punch')
        need = 930 if s['bits']['active']=='punch' else 500
        if self.deepest>=102 and self.reserve and s['bits']['active']=='punch':
            need=745
        if self.final or closing:
            need += 100 if self.deepest<92 else 0
        if self.supply<need and self.it['fuel_cell']<3 and c>=150 and t['shield']>=3:
            return buy('fuel_cell')
        self.stage = 'lode'
        if s['bits']['active']=='comb':
            return dict(type='switch_bit',bit='auger' if 'auger' in s['bits']['owned'] else 'stock')
        if t['shield']>=3 and (self.it['recall'] or sparse or
                               ((self.supply>=450 or self.left<self.final_reserve()+115) and self.left<self.final_reserve()+220)):
            self.stage = 'profit' if self.reserve or self.core_done or sparse else 'deep'
            if self.keep_cargo or self.left < self.final_reserve()+170 or self.calls<40:
                self.stage='deep'
                self.final=True
        return None

    def final_sale(self, spare):
        # Keep the part of the last load whose fresh depot price most exceeds
        # the marginal surface price, allowing for depreciation at both markets.
        dp=np.zeros(spare+1)
        picks=[]
        for i,g in enumerate(GLYPHS,1):
            kg=int(MASS[i])
            prev=dp.copy()
            keep=np.zeros(spare+1,dtype=int)
            offered=int(self.cargo[i])
            gain=0.
            for n in range(1,min(offered,spare//kg)+1):
                surface=max(.4,1-.02*(self.s['sold_surface'][g]+offered-n))
                depot=max(.4,1-.02*(n-1))
                gain+=(depot-surface)*self.price[i]-kg*.18
                v=prev[:-n*kg]+gain
                better=v>dp[n*kg:]
                dp[n*kg:]=np.maximum(dp[n*kg:],v)
                keep[n*kg:][better]=n
            picks.append(keep)
        selling={}
        for i in range(6,0,-1):
            n=int(picks[i-1][spare])
            spare-=n*int(MASS[i])
            if self.cargo[i]>n:
                selling[GLYPHS[i-1]]=int(self.cargo[i]-n)
        return selling

    def final_reserve(self):
        bit = self.s['bits']['active']
        frontier = max(0,119-self.deepest)
        return 195 + (2.3 if bit=='punch' else 5.8)*frontier + (85 if bit=='punch' else 145)

    def graph(self):
        t, ore = self.terrain, self.ore
        b = ('stock','comb','punch','auger').index(self.s['bits']['active'])
        bases = [self.s['burn'][g][1] for g in ':=#%^&']
        fuel = [(a*p+99)//100 for a,p in zip(bases,PCTS[b])]
        fu = np.array([4.,1,*fuel,fuel[0],1000,1,1])[t]
        ticks = np.array([4.,1,*TICKS[b],TICKS[b][0],1000,1,1])[t]
        for lo, hi, ids in ((0,0,(1,)),(1,17,(2,3)),(18,45,(2,3,4)),(46,69,(3,4,5)),
                            (70,81,(6,)),(82,118,(5,7)),(119,119,(1,))):
            cut = t[lo:hi+1] == 0
            ticks[lo:hi+1][cut] = np.mean([1 if i==1 else TICKS[b][i-2] for i in ids])
            fu[lo:hi+1][cut] = np.mean([1 if i==1 else fuel[i-2] for i in ids])
        blocked = (t==9) | (MASS[ore]>self.free)
        for lo,hi in ((30,31),(57,57),(98,99)):
            blocked[lo:hi+1] |= (t[lo:hi+1]==0) & (~GAPS | (t[lo:hi+1]==9).any(axis=0))
        if self.t['shield'] < 3:
            blocked[70:] = True
        if self.stage == 'shallow':
            blocked[46:] = True
        if self.stage=='lode' and not self.returning:
            blocked[82:] = True
        kfuel = .45 if self.it['recall'] or self.final else .75
        if self.supply < 260 and self.y > 35:
            kfuel = 1.3
        if self.returning:
            kfuel = 1.3
        if self.final and not self.it['recall'] and self.supply<650 and self.deepest<98:
            kfuel=max(kfuel,1.7)
        c = ticks + fu*kfuel
        risky = ((t>=2)&(t<=8)) | (t==0)
        risky &= (ore==0) & ~self.scanned & ((Y>=4)&((Y<70)|(Y>81)))
        c += risky*(1+(self.rings*10))
        c += self.flags*(160 if self.s['hull']>55 else 1000)
        c[t==0] += 1.3
        c[(t==0)&((Y==30)|(Y==31)|(Y==57)|(Y==98)|(Y==99))] += 12
        if not self.returning:
            if self.y<50 and self.stage in ('deep','lode'):
                safe=(ore>0) | self.scanned | ((Y<18) & ~self.flags)
                c=np.where(safe & (c>0) & ~self.flags, c*.80+.20, c)
            c[ore>0] *= .70
            if self.stage in ('deep', 'lode'):
                c[(ore>0)&(Y<46)] += 4
        c[blocked] = 0
        home = fu + ticks*.26 + self.flags*120 + risky*(4+14*self.rings)
        home[(t==0)|(t==9)|(ore>0)] = 0
        self.homecost = field(home)
        self.fgrid = field(fu)
        self.tgrid = field(ticks)
        self.dirtygrid = field(risky)
        self.flaggrid = field(self.flags)
        self.terra = field(t)
        self.ogrid = field(ore)
        if self.stage=='profit' and self.reserve:
            c[ore==1] = 0
        self.cost = field(c)
        dist = [1e12]*len(self.cost)
        prev = [0]*len(dist)
        dist[self.pos] = 0
        queue = [(0,self.pos)]
        lift = (self.mass//80)*kfuel + self.mass//400
        add = ((STRIDE,0.),(-1,0.),(1,0.),(-STRIDE,lift))
        while queue:
            cost, p = heappop(queue)
            if cost != dist[p] or p//STRIDE==HEIGHT:
                continue
            for off, extra in add:
                q = p+off
                w = self.cost[q]
                if w:
                    val = cost+w+extra
                    if val < dist[q]:
                        dist[q] = val
                        prev[q] = off
                        heappush(queue,(val,q))
        self.dist = dist
        self.prev = prev
        self.dg = np.array(dist).reshape(HEIGHT+2,STRIDE)[1:-1,1:-1]

    def route(self, p):
        rev = []
        while p != self.pos and self.prev[p]:
            off = self.prev[p]
            rev.append((p,off))
            p -= off
        rev.reverse()
        return rev

    def travel(self, p, limit=64, chain=False):
        route = self.route(p)
        seq = []
        inv = {a:d for a,d in OFFSETS}
        mass = self.mass
        unseen = 0
        for q,off in route[:limit]:
            xx, yy = xy(q)
            if self.terrain[yy,xx]==0:
                unseen += 1
                if unseen > max(3,self.radius-3):
                    break
            mass += int(MASS[self.ogrid[q]])
            if mass > self.s['cargo_cap']:
                break
            seq.append(inv[off])
        if chain and len(seq)==len(route) and len(seq)<64 and route:
            got = {q for q,off in route}
            typ = self.ogrid[p]
            for _ in range(12):
                options = []
                for off,d in OFFSETS:
                    q = p+off
                    if q not in got and self.ogrid[q]==typ and mass+MASS[typ] <= self.s['cargo_cap']:
                        deg = sum(self.ogrid[q+o]==typ and q+o not in got for o,_ in OFFSETS)
                        options.append((deg, d, q))
                if not options:
                    break
                _,d,p = min(options)
                got.add(p)
                seq.append(d)
                mass += MASS[typ]
        # For a manual round trip, the mined prefix itself is a return path.
        # Check fuel for both legs with the mass after every prospective pickup.
        if self.stage=='deep' and self.h_limit<100:
            cur, collected=self.pos,0
            for i,d in enumerate(seq):
                cur+=DELTA[d]
                collected+=self.ogrid[cur]==1
                if collected>=self.h_limit:
                    seq=seq[:i+1]
                    break
        if self.extra_cap is not None and seq:
            cur,mass=self.pos,self.mass
            for i,d in enumerate(seq):
                cur+=DELTA[d]
                mass+=int(MASS[self.ogrid[cur]])
                if mass>self.extra_cap:
                    seq=seq[:i]
                    break
        if self.stage!='deep' and not self.it['recall'] and not self.returning:
            p = self.pos
            dcnt = spent = 0
            mass = self.mass
            for i,d in enumerate(seq):
                p += DELTA[d]
                spent += self.fgrid[p] + (mass//80 if d=='U' else 0)
                mass += int(MASS[self.ogrid[p]])
                dcnt += d=='D'
                back = self.home_base + i+1 + (self.home_up+dcnt)*(mass//80)
                if spent + back + 7 > self.supply:
                    if i==0:
                        return self.go_home()
                    seq = seq[:i]
                    break
        if self.stage=='deep' and not self.exit_only and (self.final or not self.it['recall']) and seq:
            cur = self.pos
            used_f = used_t = 0
            mass = self.mass
            for i,d in enumerate(seq):
                cur += DELTA[d]
                used_t += self.tgrid[cur] + (mass//400 if d=='U' else 0)
                used_f += self.fgrid[cur] + (mass//80 if d=='U' else 0)
                mass += int(MASS[self.ogrid[cur]])
                if (used_t+self.to_ticks[cur]+30>self.left or used_f+self.to_fuel[cur]+15>self.supply):
                    if not i:
                        return self.escape()
                    seq=seq[:i]
                    break
        if not seq:
            if self.extra_cap is not None:
                self.extra_cap=None
                return self.travel(self.best_row(min(90,self.y+8)),limit=8)
            return self.dump_one()
        return self.checked_moves(seq)

    def checked_moves(self,seq):
        # A scan before cutting an untested ring tile is cheaper than a repair.
        p=self.pos
        for i,d in enumerate(seq):
            p+=DELTA[d]
            x,y=xy(p)
            if (self.dirtygrid[p] and (not self.exit_only or self.s['hull']<53 and self.fuel>100) and (self.s['hull']<=58 or self.rings[y,x] or
                 44<=y<=69 or (self.terra[p]==0 and y>=82))) and self.fuel>=7:
                if (x-self.x)**2+(y-self.y)**2 < self.radius**2 and self.left>8:
                    return dict(type='scan')
                if i:
                    seq=seq[:i]
                    break
        return dict(type='moves',seq=''.join(seq[:1 if self.primitive else 64]))

    def dump_one(self):
        kinds = [i for i in range(1,7) if self.cargo[i]]
        if kinds:
            i = min(kinds, key=lambda k:self.price[k]/MASS[k])
            return dict(type='jettison',items={GLYPHS[i-1]:int(self.cargo[i])})
        return dict(type='scan')

    def best_row(self, y, lo=0, hi=WIDTH-1):
        return cell(lo+int(np.argmin(self.dg[y,lo:hi+1])),y)

    def plan_home(self):
        frontier = [(0,self.pos)]
        costs = {self.pos:0}
        prev = {}
        base = self.pos
        extra = self.mass//80 + .26*(self.mass//400)
        while frontier:
            value,p = heappop(frontier)
            if value!=costs[p]:
                continue
            if cell(12,0)<=p<=cell(19,0):
                base = p
                break
            for off,d in OFFSETS:
                q = p+off
                w = self.homecost[q]
                if not w:
                    continue
                v = value+w+(extra if d=='U' else 0)
                if v<costs.get(q,1e12):
                    costs[q]=v
                    prev[q]=off
                    heappush(frontier,(v,q))
        route = []
        p = base
        while p!=self.pos:
            off=prev[p]
            route.append((p,off))
            p-=off
        self.home_route = route[::-1]
        self.home_base = sum(self.fgrid[q] for q,off in route)
        self.home_up = sum(off==-STRIDE for q,off in route)
        self.home_fuel = self.home_base + self.home_up*(self.mass//80)
        self.home_time = sum(self.tgrid[q] for q,off in route) + self.home_up*(self.mass//400)

    def drop_to(self, capacity):
        # Keep the highest-valued feasible subset of the cargo.
        capacity = int(max(0,capacity))
        dp = np.zeros(capacity+1)
        choices = []
        for i,count in enumerate(self.cargo):
            weight = int(MASS[i])
            for _ in range(count):
                keep = np.zeros(capacity+1,dtype=bool)
                if weight<=capacity:
                    v = dp[:-weight]+self.value[i]
                    keep[weight:] = v>dp[weight:]
                    dp[weight:] = np.maximum(dp[weight:],v)
                choices.append((i,keep))
        drop = self.cargo.copy()
        for i,keep in reversed(choices):
            if keep[capacity]:
                drop[i]-=1
                capacity -= int(MASS[i])
        return dict(type='jettison',items={g:int(n) for g,n in zip(GLYPHS,drop[1:]) if n})

    def go_home(self):
        self.returning = True
        if self.it['recall'] and not self.s['at_base']:
            if self.y>=75 or self.s['hull']<40 or self.supply < self.home_fuel+15:
                return use('recall')
            enough_cash = self.credits+self.cargo@self.value>1000
            tick_value = 1.7 if self.province in ('vent','sparse') or not enough_cash else 5
            if self.reserve and self.left>self.final_reserve()+650 and self.home_fuel+12<self.fuel:
                tick_value=2.7
            if self.t['shield']<3 and self.credits+self.cargo@self.value<2050:
                tick_value=1.2
            if self.left < self.final_reserve()+200 or self.s['hull']<48:
                tick_value = 15
            if (self.home_time-20)*tick_value+self.home_fuel*.2 > 220:
                return use('recall')
        if not self.home_route:
            if self.it['recall'] and not self.s['at_base']:
                return use('recall')
            if self.s['at_base']:
                if self.base_retry:
                    return dict(type='scan') if self.fuel>=4 and self.stalls<2 else dict(type='end_run')
                self.base_retry=True
                self.returning = False
                self.stage = 'deep' if self.t['shield']>=3 else 'profit'
                self.final = self.stage=='deep'
                self.graph()
                if self.final:
                    return self.deep(0)
                p,score = self.choose_ore((Y>=3)&(Y<=69),self.value)
                if score>.001 and self.supply>=2*self.y+18:
                    route=self.route(p)
                    if route and self.fgrid[route[0][0]]+9<=self.supply:
                        return self.travel(p,chain=True)
            return self.dump_one()
        if self.supply < self.home_fuel and self.mass and self.home_up:
            lift = max(0, int((self.supply-self.home_base-1)//self.home_up))
            return self.drop_to(min(self.mass-1,80*lift+79))
        seq = ''.join(dict(OFFSETS)[off] for _,off in self.home_route[:64])
        return self.checked_moves(seq)

    def explore(self, mask):
        unknown = mask * (self.terrain==0)
        gain = disk_sum(unknown,self.radius)
        utility = gain/(25+self.dg)
        utility[-1] = 0
        idx = np.argmax(utility)
        y,x = divmod(int(idx),WIDTH)
        return (cell(x,y), utility[y,x], gain[y,x])

    def choose_ore(self, allowed, price):
        ore = self.ore
        values = price[ore]*allowed
        if self.stage=='profit' or self.bridge:
            return self.patch_route(values)
        count = np.ones_like(values)
        for i in range(1,7):
            sites = (ore==i)&(values>0)
            if sites.any():
                near = disk_sum(sites,3)
                outer = disk_sum(sites,6)
                count[sites] = (.55*near+.45*outer)[sites]
        n = np.maximum(1,np.minimum(count,self.free / np.maximum(1,MASS[ore])))
        bit = self.s['bits']['active']
        work = np.where(Y<46,3.3 if bit=='comb' else 5.4,4.5 if bit=='punch' else 7.4)
        overhead = (25+1.5*Y)*MASS[ore]/self.s['cargo_cap']
        utility = values*n/(5+self.dg+(n-1)*work+n*overhead)
        idx = int(np.argmax(utility))
        y,x = divmod(idx,WIDTH)
        return cell(x,y), utility[y,x]

    def patch_route(self, values):
        # Evaluate each possible first pickup together with a short sequence
        # of other nearby pickups. The first leg uses the actual route tree.
        ys,xs=np.nonzero((values>0)&(self.dg<1e9))
        if not len(ys):
            return self.pos,0.
        ids=self.ore[ys,xs]
        m=MASS[ids]
        val=values[ys,xs]
        n=len(xs)
        rows=np.arange(n)
        dx=np.abs(xs[:,None]-xs)
        dy=ys[None,:]-ys[:,None]
        l1=dx+np.abs(dy)
        bit=self.s['bits']['active']
        shallow_cost=1.45 if bit=='comb' else 2.7
        deep_cost=2.6 if bit=='punch' else 4.4
        cost_per_step=np.where(ys<44,shallow_cost,deep_cost)
        trans=(l1*cost_per_step + (l1>6)*(l1-6)*.65 +
               np.maximum(-dy,0)*(.18+self.mass/250))
        # A short projected dig through a wall would overvalue two distant
        # patches on opposite sides of a keel band.
        for y in (30,57,98):
            cross=(ys[:,None]<y)!=(ys<y)
            gaps=np.flatnonzero((self.terrain[y]>0)&(self.terrain[y]!=9))
            if len(gaps) and np.any(cross):
                nearest=np.min(np.abs(xs[:,None]-gaps),axis=1)
                trans+=cross*np.maximum(0,nearest[:,None]+nearest-dx)*1.6
        home_overhead = 30 + 1.5*ys
        if not self.it['recall']:
            home_overhead += ys*.65
        charge = m*home_overhead/self.s['cargo_cap']
        time=5+self.dg[ys,xs]+charge
        mass=m.copy()
        credit=val.copy()
        utility=credit/time
        available=np.ones((n,n),bool)
        cursor=rows
        for _ in range(min(10,n-1)):
            available[rows,cursor]=False
            steps=trans[cursor]+charge+1
            legal=available & (m[None,:]+mass[:,None]<=self.free) & (l1[cursor]<=10)
            priority=np.where(legal,val/steps,-1.)
            chosen=np.argmax(priority,axis=1)
            active=priority[rows,chosen]>0
            if not active.any():
                break
            time+=np.where(active,steps[rows,chosen],0)
            credit+=val[chosen]*active
            mass+=m[chosen]*active
            utility=np.maximum(utility,credit/time)
            cursor=np.where(active,chosen,cursor)
        best=int(np.argmax(utility))
        return cell(int(xs[best]),int(ys[best])),utility[best]

    def act(self, obs):
        self.read(obs)
        self.base_retry=False
        self.extra_cap=None
        self.stalls=self.stalls+1 if self.s['tick']==self.prior_tick else 0
        self.prior_tick=self.s['tick']
        if self.stalls>=2 and not self.s['at_base']:
            if self.it['fuel_cell'] and self.fuel<self.s['fuel_cap']-30:
                return use('fuel_cell')
            if self.it['recall']:
                return use('recall')
            if self.stalls==2 and self.mass:
                return self.dump_one()
            if self.stalls>=4:
                return dict(type='end_run')
        if not self.s['at_base']:
            self.keep_cargo=False
        if self.s['at_base']:
            self.exit_only = False
            a = self.shop()
            if a:
                return a
        if self.it['repair_kit'] and self.s['hull'] <= max(48,self.s['hull_cap']-70):
            return use('repair_kit')
        self.graph()
        self.plan_home()
        if self.fuel < 55 and self.it['fuel_cell'] and not (
            self.returning and self.home_fuel+3<=self.fuel):
            return use('fuel_cell')
        if self.returning:
            return self.go_home()
        if self.y>=12 and self.fuel>=8 and (not self.exit_only or self.left>190 and self.y>=80 and self.fuel>50):
            nearby = (X-self.x)**2+(Y-self.y)**2<=self.radius**2
            dirty = (self.terrain==0) | ((self.terrain>=2)&(self.terrain<=8)&
                                         (~self.scanned)&(self.ore==0))
            if np.count_nonzero(dirty & nearby) > .55*np.pi*self.radius**2:
                return dict(type='scan')
        r = self.radius
        current_unknown = np.count_nonzero((self.terrain==0)&((X-self.x)**2+(Y-self.y)**2<=r*r))
        if self.stage != 'deep' and not self.it['recall']:
            if self.y and self.supply < self.home_fuel+10:
                return self.go_home()
        if self.stage != 'deep' and self.it['recall'] and self.supply < 24:
            return self.go_home()
        if self.y and self.s['hull'] < (48 if self.it['recall'] else 35) and not self.final and (self.mass or self.credits>=70):
            return self.go_home()
        if self.stage == 'shallow':
            allowed = ((Y>=1)&(Y<=42))
            mask = (Y>=3)&(Y<=(45 if self.bridge else 27))
            if self.bridge:
                allowed=(Y>=1)&(Y<=45)
            price = self.value
            minfree = 12 if self.t['hold']==0 else 19
        elif self.stage in ('lode','profit'):
            allowed = (Y>=46)&(Y<=69)
            mask = allowed
            if self.stage=='lode' and self.t['shield']<3 and self.credits>820 and self.s['tick']>1100:
                allowed=np.where(Y>=46,(Y<=69)*1.,(Y>=3)*1.2)
                mask=np.where(Y>=46,mask*1.,((Y>=3)&(Y<=45))*.60)
            elif self.stage=='profit' or self.province in ('sparse','vent') or self.deepest>55:

                allowed = np.where(Y>=46,(Y<=69)*1.,(Y>=3)*(.80 if self.stage=='lode' else 1.))
                if self.stage=='profit' and self.province=='dense':
                    allowed = np.where(Y>=82,(self.ore!=1)*1.,allowed)
                mask = np.where(Y>=46, mask*1., ((Y>=3)&(Y<=45))*.20)
            price = self.value.copy()
            if self.stage=='lode' and self.s['cargo_cap']<200:
                price *= np.minimum(2.,25/np.maximum(MASS,1))
            minfree = 15
            if self.stage=='profit' and self.t['shield']>=3 and (self.left < self.final_reserve()+(35 if self.it['recall'] else self.home_time)+40 or self.calls < 35):
                if self.mass or self.it['recall']:
                    return self.go_home()
                self.stage = 'deep'
                self.final = True
                self.graph()
                return self.deep(current_unknown)
        else:
            return self.deep(current_unknown)
        if self.stage=='lode' and self.t['shield']>=3 and not self.it['recall'] and self.mass and self.credits+self.cargo@self.value>385:
            return self.go_home()
        if self.bridge and self.mass and self.y:
            required=1230+15+.2*(self.s['fuel_cap']-self.fuel+self.home_fuel)
            if self.credits+self.cargo@self.value>=required:
                return self.go_home()
        if self.stage=='shallow' and not self.bridge and self.y and self.mass and self.credits + self.cargo@self.value >= (
                680 if self.t['hold']==0 else 330 if self.t['hold']==1 else 1250):
            return self.go_home()
        remaining=sum(PRICES['shield'][self.t['shield']:3])
        shield_cost=sum(PRICES['shield'][self.t['shield']:3])
        cell_reserve=110 if self.s['bits']['active']!='auger' and not self.it['recall'] and self.s['fuel_cap']<=540 and self.left>650 else 0
        if self.stage=='lode' and shield_cost and self.mass and self.left<1500 and (
                self.credits+self.cargo@self.value>=shield_cost+cell_reserve+max(70,(self.s['fuel_cap']-self.supply+self.home_fuel)*.20)+18):
            return self.go_home()
        if self.stage=='lode' and self.t['shield']<3 and self.credits+self.cargo@self.value>=(
                remaining+85+200*(self.left>1000 and self.province not in ('sparse','vent') and not self.it['recall'])) and self.mass:
            return self.go_home()
        if self.free < minfree or (self.mass and self.y<4 and self.supply<50):
            return self.go_home()
        if current_unknown >= .34*np.pi*r*r and (self.y>=4 or self.stage=='shallow'):
            return dict(type='scan')
        p, score = self.choose_ore(allowed,price)
        dest, ex, gain = self.explore(mask)
        factor = .36 if self.stage=='shallow' else 1.35
        if self.bridge:
            factor*=.42
        if self.t['shield']>=3 and self.stage=='profit' and not self.mass and score < .35 and ex < .25:
            self.stage = 'deep'
            self.final = True
            self.graph()
            return self.deep(current_unknown)
        if self.mass >= self.s['cargo_cap']*.76 and score < .9:
            return self.go_home()
        if score >= max(.015,ex*factor):
            return self.travel(p,chain=True)
        if gain >= 3 and ex>0:
            if dest == self.pos:
                return dict(type='scan')
            return self.travel(dest,limit=18 if self.stage=='shallow' else 35)
        if score>.0001:
            return self.travel(p,chain=True)
        return self.go_home()

    def exit_map(self):
        # Reverse multi-source search. Store the ticks and fuel of the route
        # from every reachable tile to the depot as well as its first step.
        n=len(self.cost)
        dist=[1e12]*n
        ticks=[1e9]*n
        fuel=[1e9]*n
        succ=[0]*n
        queue=[]
        for x in range(WIDTH):
            p=cell(x,119)
            ticks[p]=fuel[p]=dist[p]=0
            queue.append((0,p))
        lift_f=self.mass//80
        lift_t=self.mass//400
        while queue:
            val,p=heappop(queue)
            if val!=dist[p]:
                continue
            w=self.cost[p]
            # Prefer a route through empty terrain when the hold is almost full.
            if self.ogrid[p] and self.free<85:
                w+=30
            for off,_ in OFFSETS:
                q=p-off
                if not self.cost[q]:
                    continue
                up=off==-STRIDE
                v=val+w+(lift_f*.6+lift_t if up else 0)
                if v<dist[q]:
                    dist[q]=v
                    ticks[q]=ticks[p]+self.tgrid[p]+(lift_t if up else 0)
                    fuel[q]=fuel[p]+self.fgrid[p]+(lift_f if up else 0)
                    succ[q]=off
                    heappush(queue,(v,q))
        self.to_ticks=ticks
        self.to_fuel=fuel
        self.exit_step=succ

    def escape(self):
        self.exit_only=True
        p=self.pos
        dmap=dict(OFFSETS)
        seq=[]
        horizon=12 if self.fuel<450 and self.y>68 and self.left>200 and self.deepest<103 else 24
        for _ in range(horizon):
            off=self.exit_step[p]
            if not off:
                break
            seq.append(dmap[off])
            p+=off
        if seq:
            return self.checked_moves(seq)
        return self.dump_one()

    def seam_forecast(self):
        h=self.found==1
        ore=self.ore
        unknown=self.terrain==0
        mask=np.zeros((HEIGHT,WIDTH))
        is_vent=self.vent or self.province=='sparse' or (
            self.province!='dense' and np.count_nonzero(self.terrain[82:]!=0)>125)
        if self.vent or (is_vent and unknown[78:82].any()):
            mask[78:82]=1
            if self.vent:
                xs=np.nonzero(h[78:82])[1]
                if xs.size:
                    mask[:, :max(0,min(xs)-4)]=0
                    mask[:,max(xs)+5:]=0
            missing=np.sum(mask*unknown)
            unseen = (min(3, missing*.32) if self.vent else min(4,missing*.12))
            return mask,unseen,True
        unseen=0.
        for lo,hi,prior in ((84,95,8.),(102,115,15.)):
            v=h[lo:hi+1]
            found_y,found_x=np.nonzero(v)
            region=mask[lo:hi+1]
            if found_y.size:
                # Every Halvine chunk in the band comes from one small blob.
                for yy,xx in zip(found_y,found_x):
                    region[max(0,yy-4):yy+5,max(0,xx-4):xx+5]=1.
                unseen+=min(6.,np.sum(region*unknown[lo:hi+1])*.12)
            elif lo==84 and np.max(disk_sum(self.found==6,3)[lo:hi+1])>=4:
                continue
            else:
                region[:]=1
                n=np.count_nonzero(unknown[lo:hi+1])
                unseen+=min(prior,n*.12)
                if n<8:
                    region[:]=.08
        if self.province!='dense':
            mask[78:82]=1.25
        return mask,unseen,False

    def deep(self, unknown):
        self.exit_map()
        end_t=self.to_ticks[self.pos]
        end_f=self.to_fuel[self.pos]
        # A recall is also a way out of a fuel-limited prospecting trip.
        if self.it['recall'] and self.supply<32 and (not self.final or self.supply<end_f):
            return self.go_home()
        surplus=48 if self.credits<160 and self.y>=76 else 85
        if self.exit_only and self.calls>15 and self.supply>end_f+surplus and self.left>end_t+95:
            self.exit_only=False
        if self.exit_only or self.calls<10 or self.left<end_t+36:
            return self.escape()
        if (self.final or not self.it['recall']) and self.supply < end_f+16:
            return self.escape()
        mask,unseen,is_vent=self.seam_forecast()
        visible=int(np.count_nonzero(self.ore==1))
        held=int(self.cargo[1])
        maxload=self.s['cargo_cap']//65
        after_sale_capacity=10 if self.credits+self.cargo@self.value>1800 and not is_vent else maxload
        # Allow enough time to retrace the established shaft, mine another
        # hold and continue to the exit. Open movement is cheap on descent.
        launch_time=len(self.home_route)+105+max(0,113-self.deepest)*(2 if self.s['bits']['active']=='punch' else 5)
        more_trip=self.it['recall'] and self.left>launch_time+70 and self.calls>34
        if self.final and self.y<=112 and not self.exit_only and (is_vent or unseen<1):
            h_left = min(maxload-held, (5 if is_vent and not self.vent else int(np.ceil(unseen))+visible))
            allowance=self.s['cargo_cap']-65*h_left
            room=allowance-self.mass
            if room>=12 and self.left>end_t+100 and self.supply>end_f+75:
                # Gather saleable ore en route in space the remaining Halvine will not use.
                nearby=(Y>=max(2,self.y-5)) & (Y<119) & (self.ore!=1) & (MASS[self.ore]<=room)
                for blocked in self.skip_extra:
                    bx,by=xy(blocked)
                    nearby[by,bx]=False
                p,score=self.choose_ore(nearby,self.price)
                if score>1.05 and self.dist[p] < 100 and self.to_ticks[p]<self.left-90:
                    pathmass=sum(MASS[self.ogrid[q]] for q,_ in self.route(p))
                    if pathmass<=room:
                        self.extra_cap=allowance
                        return self.travel(p,chain=True)
                    self.skip_extra.add(p)
        if unknown>=.26*np.pi*self.radius**2 and self.y>=67 and self.fuel>=4:
            return dict(type='scan')
        self.h_limit=999
        reserve_ready = unseen<.7 and visible<=after_sale_capacity
        if more_trip and self.left>launch_time+190 and not self.final:
            if unseen<1:
                self.h_limit=max(1,visible-after_sale_capacity)
            if reserve_ready and (self.credits>1000 or held>=2):
                self.reserve=True
                if self.free<45 or self.supply<90:
                    return self.go_home()
                self.stage='profit'
                self.graph()
                p,score=self.choose_ore((Y>=3)&(self.ore!=1),self.value)
                if score>.45:
                    return self.travel(p,chain=True)
                return self.go_home()
        if held>=maxload and more_trip and (visible+unseen>=1 or not self.final):
            return self.go_home()
        other_value=self.cargo[2:]@self.value[2:]
        if more_trip and not self.final and self.free<80 and other_value>500:
            return self.go_home()
        if self.free<65 and visible and held<maxload:
            return self.drop_to(max(65*held,self.s['cargo_cap']-65*min(visible,maxload-held)))
        if visible and self.free>=65:
            p,sc=self.choose_ore(self.ore==1,self.price)
            if sc>.0001:
                return self.travel(p,chain=True)
        if is_vent and self.vent and visible==0 and unseen<1:
            mask[:]=0
        if held<maxload and (unseen>.3 or (is_vent and not self.vent)):
            dest,ex,gain=self.explore(mask)
            if ex>.001 and gain>1:
                if dest==self.pos:
                    return dict(type='scan')
                return self.travel(dest,limit=28)
        if held>=maxload and more_trip and not self.final:
            return self.go_home()
        if more_trip and not self.final and self.left>launch_time+220:
            self.core_done=True
            self.reserve=True
            return self.go_home()
        p,sc=self.choose_ore((Y>=76)&(self.ore!=1),self.price)
        if sc>.45 and self.free>=12:
            return self.travel(p,chain=True)
        return self.escape()



def make_policy():
    return Policy()
