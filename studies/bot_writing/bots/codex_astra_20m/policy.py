from heapq import heappop, heappush
import math

import numpy as np
from dh_api.constants import BIT_TICKS, BIT_FUEL_PCT, ORE_MASS, profile, SCAN_R

TIER_PRICE = profile("default").tier_price


GLYPHS = 'hctaqn'
MASS = dict(zip(GLYPHS, ORE_MASS))
W, H, STRIDE = 32, 120, 34
YX = np.indices((H, W))
YY, XX = YX
KEELS = ((30,31), (57,), (98,99))
GAPS = list(range(1,10)) + list(range(22,30))
GAP_CONFIGS = [set((a,a+1,b,b+1)) for a in GAPS for b in GAPS if b >= a+8]
FOREVER = 1e8


def loc(x, y):
    return (y+1)*STRIDE+x+1


def search(cost, start, up):
    costs = np.pad(cost, 1, constant_values=FOREVER).ravel().tolist()
    dist = [FOREVER]*len(costs)
    prev = [0]*len(costs)
    dist[start] = 0
    heap = [(0,start)]
    while heap:
        d,i = heappop(heap)
        if d != dist[i]:
            continue
        for v in (STRIDE,1,-1,-STRIDE):
            j = i+v
            nd = d+costs[j]+(up if v == -STRIDE else 0)
            if nd < dist[j]:
                dist[j] = nd
                prev[j] = v
                heappush(heap,(nd,j))
    return dist, prev


class Policy:
    def reset(self, info):
        self.home = False
        self.final = False
        self.finishing = False
        self.trip_dep = 650
        self.deepest = 0
        self.vent = False
        self.last_target = None
        self.stage = 'crust'
        self.had_core = False
        self.farm = False
        self.last_pay=0
        self.poor=False
        self.ever = {}

    def trip_time(self):
        return max(self.trip_dep, 225 + max(0,118-self.deepest)*4.7)

    def act(self, obs):
        s = obs['status']
        x,y = s['pos']
        cr = s['credits']
        tiers = s['tiers']
        items = s['items']
        cargo = s['cargo']
        mass = s['cargo_mass']
        cap = s['cargo_cap']
        tank = s['fuel_cap']
        hull = s['hull']
        fuel = s['fuel']
        calls = s['call_cap']-s['calls_used']
        time = s['tick_budget']-s['tick']
        self.deepest = max(y,self.deepest)
        orelist = obs['ores']
        for ox,oy,g in orelist:
            self.ever[ox,oy]=g
            if 78<=oy<=81:
                self.vent=True
        prices = {g:sum(p)/2 for g,p in s['prices'].items()}
        def buy(item,qty=None):
            a = dict(type='buy',item=item)
            if qty is not None:
                a['qty']=qty
            return a
        def use(item):
            return dict(type='use',item=item)

        if s['at_base']:
            if tiers['shield'] >= 3 and (time < self.trip_time() or calls < 44):
                self.final=True
            self.home=False
            if mass:
                self.last_pay=sum(prices[g]*cargo[g]*max(.4,1-.02*(s['sold_surface'][g]+.5*cargo[g])) for g in GLYPHS)
                return dict(type='sell')
            if tank-fuel >= 5 and cr:
                return buy('refuel',min(tank-fuel,5*cr))
            if s['hull_cap']-hull >= 8 and cr >= 2:
                return buy('repair',min(s['hull_cap']-hull,cr//2))
            def upgrade(line, target, reserve=0):
                t=tiers[line]
                return t < target and cr >= TIER_PRICE[['tank','hull','hold','shield','scanner'].index(line)][t+1]+reserve
            owned=s['bits']['owned']
            if s['tick']==0:
                return buy('hold')
            if 'auger' not in owned and cr>=215:
                return buy('auger')
            if upgrade('hold',2,10):
                return buy('hold')
            if upgrade('scanner',1,20) and 'auger' in owned:
                return buy('scanner')
            self.poor=(tiers['shield']<3 and (s['tick']>900 and self.last_pay<620 or tiers['shield']==1 and cr>=450))
            if upgrade('shield',3,2) and (tiers['shield']>=1 or items['recall'] or cr>1000):
                return buy('shield')
            if 'auger' in owned and upgrade('tank',1,28):
                return buy('tank')
            if self.poor and upgrade('tank',2,38) and cr<450 and not items['recall']:
                return buy('tank')
            if not self.final and not items['recall'] and cr>=230 and 'auger' in owned and not self.poor:
                return buy('recall')
            if upgrade('shield',3,10):
                return buy('shield')
            if tiers['shield']>=3:
                if upgrade('tank',2,40):
                    return buy('tank')
                if tank+150*items['fuel_cell']<590 and cr>=110:
                    return buy('fuel_cell')
                if upgrade('scanner',2,60):
                    return buy('scanner')
                if upgrade('hold',3,100) and not self.vent:
                    return buy('hold')
                if (not items['repair_kit'] and cr>=180 and
                    (tiers['hull']>0 or not upgrade('hull',1,65))):
                    return buy('repair_kit')
                if upgrade('hull',1,65):
                    return buy('hull')
                if upgrade('scanner',4 if not self.vent else 2,120):
                    return buy('scanner')
                if upgrade('hold',4,180) and not self.vent:
                    return buy('hold')
                if 'punch' not in owned and cr>=1050 and not self.vent:
                    return buy('punch')
                if upgrade('tank',3,130) and 'punch' in owned:
                    return buy('tank')
                want_cells=3 if 'punch' in owned or tank<=390 else 2
                if items['fuel_cell']<want_cells and cr>=115:
                    return buy('fuel_cell',min(want_cells-items['fuel_cell'],(cr-5)//110))
            self.stage = ('core' if tiers['shield']>=3 and (items['recall'] or self.final or time<850)
                          else 'crust' if s['tick']<150 and 'auger' not in owned else 'lode')
            if self.stage=='core' and (time<self.trip_time()+80 or calls<42 or not items['recall']):
                self.final=True
            if self.stage=='core':
                lower=any(py>99 and g=='h' for (px,py),g in self.ever.items())
                upper=any(82<=py<=97 and g=='h' for (px,py),g in self.ever.items()) or sum(82<=py<=97 and g=='n' for (px,py),g in self.ever.items())>=5
                reserve=sum(g=='h' for px,py,g in orelist)
                if lower and upper:
                    fringe=any('~' in obs['known_terrain'][iy][max(0,px-4):px+5]
                               for (px,py),g in self.ever.items() if g=='h' and py>82
                               for iy in range(max(82,py-3),min(116,py+4)))
                    upper=not fringe
                self.farm=(self.vent or lower and upper) and reserve <= cap//65 and (s['sold_surface']['h']>0 or cr>2000)
                if self.farm and time<self.trip_time()+215:
                    self.final=True

        if hull <= max(48, s['hull_cap']-68) and items['repair_kit']:
            return use('repair_kit')
        if fuel <= tank-150 and items['fuel_cell'] and fuel<65:
            return use('fuel_cell')

        rows = obs['known_terrain']
        t = np.frombuffer(''.join(rows).encode(),dtype=np.uint8).reshape(H,W)
        unknown = t==ord('~')
        opened = (t==ord('.')) | (t==ord('$')) | (t==ord('_'))
        bit = ['stock','comb','punch','auger'].index(s['bits']['active'])
        ticks = np.where(YY<=17,2.7,np.where(YY<46,3.8,5.5))
        burn = np.where(YY<=17,2.3,np.where(YY<46,3.5,8.0)) * BIT_FUEL_PCT[bit][-1]/100
        for i,g in enumerate(':=#%^&;'):
            j=min(i,5) if i<6 else 0
            v=t==ord(g)
            ticks[v]=BIT_TICKS[bit][j]
            burn[v]=math.ceil(sum(s['burn'][':=#%^&'[j]])/2*BIT_FUEL_PCT[bit][j]/100)
        burn[opened]=1
        ticks[opened]=1
        cost=ticks+burn*(0.7 if fuel+150*items['fuel_cell']<300 else 0.35)
        for band in KEELS:
            known_gap={i for row in band for i,c in enumerate(rows[row]) if c not in '~X'}
            blocked={i for row in band for i,c in enumerate(rows[row]) if c=='X'}
            opts=[a for a in GAP_CONFIGS if known_gap<=a and not blocked&a]
            for i in range(W):
                if not opts: break
                p=sum(i in a for a in opts)/len(opts)
                for row in band:
                    if unknown[row,i]:
                        cost[row,i] += 10*(1-p) if p else FOREVER
        cost[t==ord('X')]=FOREVER
        cost[119]=FOREVER
        if tiers['shield']<3:
            cost[70:]=FOREVER
        reads=np.zeros((H,W),dtype=np.int16)
        for row,cnts in obs['scan_tot'].items():
            reads[int(row)]=cnts
        untested=(reads==0) & ~opened
        cost+= untested * ((YY>=18)&(YY<=69)) * (1.1 if hull>65 else 7)
        for ox,oy,pos,total in obs['hz']:
            if pos*2>=total:
                cost[oy,ox]+=85
        free=cap-mass
        for ox,oy,g in orelist:
            if MASS[g]>free:
                cost[oy,ox]=FOREVER
            else:
                cost[oy,ox]*=0.74
                if self.stage=='core' and g!='h' and (oy<76 or g in 'ct'):
                    cost[oy,ox]+=4
                if self.stage=='lode' and oy<46 and g=='c':
                    cost[oy,ox]+=1.5
        start=loc(x,y)
        dist,prev=search(cost,start,(mass//80)*0.7+(mass//400))
        def route(target):
            i=loc(*target)
            path=[]
            if dist[i]>=FOREVER:
                return []
            while i!=start:
                v=prev[i]
                path.append(({1:'R',-1:'L',STRIDE:'D',-STRIDE:'U'}[v],(i%STRIDE)-1,i//STRIDE-1))
                i-=v
            return path[::-1]
        def move(target, limit=64, new=10):
            path=route(target)
            seq=''
            solid=0
            stepfuel=0
            remaining=free
            for d,px,py in path[:limit]:
                if not opened[py,px]:
                    solid+=1
                    if (untested[py,px] and (18<=py<=69 or hull<50) and not ores.get((px,py))
                            and abs(px-x)+abs(py-y)>3 and solid>=4):
                        if seq: break
                    if untested[py,px] and py>=4 and hull<60 and not ores.get((px,py)) and fuel>10:
                        if seq: break
                        return dict(type='scan')
                    g=ores.get((px,py))
                    if g:
                        if MASS[g]>remaining: break
                        remaining-=MASS[g]
                if not have_recall and self.stage!='core' and target!=base:
                    # On a newly dug route we can always retrace our approach.
                    prospective=(cap-remaining)//80
                    revfuel=len(seq)+1+prospective*(seq.count('D')+(d=='D'))
                    back=homefuel+max(0,prospective-mass//80)*sum(a=='U' for a,b,c in path_home)
                    stepfuel+=burn[py,px]+((cap-remaining)//80 if d=='U' else 0)
                    if total_fuel < back+revfuel+stepfuel+5:
                        if not seq:
                            self.home=True
                            return go_home()
                        break
                seq+=d
                if solid>=new: break
            self.last_target=target
            return dict(type='moves',seq=seq or 'D')
        ores={(ox,oy):g for ox,oy,g in orelist}
        base=min(((i,0) for i in range(12,20)),key=lambda pt:dist[loc(*pt)])
        depot_x=min(range(W),key=lambda i:dist[loc(i,118)])
        depot=(depot_x,119)
        if dist[loc(depot_x,118)]<FOREVER:
            prev[loc(*depot)]=STRIDE
            dist[loc(*depot)]=dist[loc(depot_x,118)]+1
        have_recall=items['recall']>0
        total_fuel=fuel+150*items['fuel_cell']
        if have_recall and total_fuel < 14 and self.stage!='core':
            return use("recall")
        path_home=route(base)
        # Reserve a known return path with no new pickups, accounting for lift.
        safe_home = []
        if not have_recall and self.stage != 'core':
            safety=np.where(opened,1.,np.where(t==ord(';'),3.,FOREVER))
            safety[119]=FOREVER
            fd,fp=search(safety,start,mass//80)
            bi=min((loc(i,0) for i in range(12,20)),key=fd.__getitem__)
            if fd[bi]<FOREVER:
                i=bi
                while i!=start:
                    v=fp[i]
                    safe_home.append(({1:'R',-1:'L',STRIDE:'D',-STRIDE:'U'}[v],(i%STRIDE)-1,i//STRIDE-1))
                    i-=v
                safe_home.reverse()
                path_home=safe_home
        def go_home():
            if safe_home:
                return dict(type='moves',seq=''.join(d for d,px,py in safe_home[:64]))
            return move(base)
        homefuel=sum(burn[py,px]+(mass//80 if d=='U' else 0) for d,px,py in path_home)
        if y>0:
            if not have_recall and self.stage!='core' and total_fuel < homefuel+16+max(6,y*0.45):
                self.home=True
            if self.stage!='core' and hull<43 and mass and not items['repair_kit']:
                self.home=True
        # Time to retrace our tunnels and finish the descent.
        if self.stage=='core' and (calls<25 or time<self.trip_time()+40):
            self.final=True
            self.home=False
        if self.stage=='core' and (total_fuel<22 or hull<42 and not items['repair_kit']) and not self.final and have_recall:
            self.home=True
        if self.stage=='core':
            path=route(depot)
            ft=sum(ticks[py,px]+(mass//400 if d=='U' else 0) for d,px,py in path)
            ff=sum(burn[py,px]+(mass//80 if d=='U' else 0) for d,px,py in path)
            buffer=35+sum(45 for band in KEELS if y<band[0] and not any(c not in '~X' for c in rows[band[0]]))
            if s['at_base']:
                self.trip_dep=65+ft*1.12+buffer
            if self.farm and not self.final and time<self.trip_time()+160 and mass>100 and have_recall:
                self.final=True
                return use('recall')
            if time<ft*1.23+buffer+80 or calls<22:
                self.final=True
            if self.final and have_recall and total_fuel<ff*1.12+25 and time>self.trip_time()+25 and not s['at_base']:
                return use('recall')
            if self.final and (self.finishing or time<ft+buffer or calls<11):
                return move(depot,new=10)
        if self.home and not self.final:
            if have_recall and (homefuel>fuel-18 or not self.poor and (y>55 or mass>300)):
                return use('recall')
            if path_home:
                return go_home()
        radius=SCAN_R[tiers['scanner']]
        scanmask=(XX-x)**2+(YY-y)**2<=radius**2
        deep=(self.stage=='core')
        lode_tiles=sum(46<=py<=69 for px,py in self.ever)
        known_lode=np.count_nonzero(~unknown[46:70])
        num_core=sum(py>=82 for px,py in self.ever)
        likely_vent=self.vent or (num_core==0 and (np.count_nonzero(~unknown[82:])>140 or
                     known_lode>220 and lode_tiles<.085*known_lode))
        if deep and (y>=82 or self.vent):
            self.had_core=True
        # Assess newly visible ground while moving through ore bands.
        useful=scanmask & unknown & (YY>=3)
        if self.stage=='crust': useful &= YY<46
        if self.stage=='lode': useful &= YY<=69
        if deep and y<65: useful &= (YY>=69) | ((YY>=28) & (YY<=32)) | ((YY>=55) & (YY<=59))
        if deep and y>68:
            useful &= (YY>=78) & (YY<=115)
        fresh=np.count_nonzero(useful)
        if fresh>max(13,radius**2*0.6) and fuel>=10 and (not self.final or time>140 and calls>18):
            return dict(type='scan')

        adjusted={g:prices[g]*max(.4,1-.02*(s['sold_surface'][g]+cargo[g])) for g in GLYPHS}
        if deep and (self.final or y>=75):
            adjusted['h']=prices['h']
        # Route estimates from every candidate back to the depot. Reversing an
        # edge charges the terrain of the tile from which the reverse edge exits.
        if deep and not have_recall:
            self.final=True
        if self.final and deep:
            size=(H+2)*STRIDE
            depot_ticks=[FOREVER]*size
            depot_fuel=[FOREVER]*size
            revcost=[FOREVER]*size
            costs=np.pad(cost,1,constant_values=FOREVER).ravel().tolist()
            fticks=np.pad(ticks,1).ravel().tolist()
            fburn=np.pad(burn,1).ravel().tolist()
            queue=[]
            for i in range(W):
                k=loc(i,118)
                depot_ticks[k]=depot_fuel[k]=revcost[k]=1.
                queue.append((1.,k))
            while queue:
                v,k=heappop(queue)
                if revcost[k]!=v:continue
                for step in (1,-1,STRIDE,-STRIDE):
                    j=k+step
                    if costs[j]>=FOREVER:continue
                    up=(step==STRIDE)
                    q=v+costs[k]+up*((mass//80)*.7+mass//400)
                    if q<revcost[j]:
                        revcost[j]=q
                        depot_ticks[j]=depot_ticks[k]+fticks[k]+up*(mass//400)
                        depot_fuel[j]=depot_fuel[k]+fburn[k]+up*(mass//80)
                        heappush(queue,(q,j))
        feasible_cache={}
        def feasible(pt):
            if not self.final or not deep: return True
            if pt not in feasible_cache:
                k=loc(*pt)
                target_path=route(pt)
                need_t=depot_ticks[k]
                need_f=depot_fuel[k]
                for d,px,py in target_path:
                    need_t+=ticks[py,px]+(mass//400 if d=='U' else 0)
                    need_f+=burn[py,px]+(mass//80 if d=='U' else 0)
                feasible_cache[pt]=(need_t*1.10+buffer<time and need_f*1.13+16+(buffer-35)*.4<total_fuel)
            return feasible_cache[pt]
        ore_targets=[]
        for (ox,oy),g in ores.items():
            if MASS[g]>free or oy>=119: continue
            if self.stage=='crust' and oy>40: continue
            distance=dist[loc(ox,oy)]
            if distance>=FOREVER: continue
            if deep and not self.farm and not self.vent and g!='h' and y>=76 and oy<78:
                continue
            if deep and self.farm and not self.final and (g=='h' or oy>76 and g!='n'):
                continue
            ore_targets.append((ox,oy,g,distance))
        best_score=0
        target=None
        for ox,oy,g,distance in ore_targets:
            count=sum(ores.get((ox+dx,oy+dy))==g for dx in range(-2,3) for dy in range(-2,3))
            n=min(free//MASS[g],1+(count-1)*0.70)
            score=adjusted[g]*n/(distance+5.5*n+12)
            if self.stage=='lode' and g in 'anq': score*=1.25
            if deep and g=='h': score*=1.6
            if self.stage=='lode' and oy<46:
                score*=.82 if (not have_recall and adjusted[g]>29) else .23
            if deep and oy<76 and not(self.farm and not self.final or self.vent and self.had_core and not any(gg=='h' for gg in ores.values())): score*=0.008
            if self.final and oy < y-10: score*=0.07
            if self.stage!='core' and not have_recall and oy*2.3+distance*.45>total_fuel*.75:
                score*=.25
            if self.poor and not have_recall and oy<35 and y<40 and (prices[g]>26 or g=='t'):
                score*=1.8
            if score>best_score and feasible((ox,oy)):
                best_score=score
                target=(ox,oy)

        # Candidate scan sites trade access cost against still-hidden vein ground.
        if self.stage=='crust':
            bands=[(3,17,prices['t']*.78,8),(18,44,prices['t']*.86,12)]
        elif self.stage=='lode' or deep and self.farm and not self.final:
            bands=[(46,69,max(130,prices['n']*.8,prices['a']),18)]
            if not have_recall:
                bands += [(3,17,adjusted['t']*.84,8),(18,44,adjusted['t']*.9,12)]
        else:
            bands=[(78,81,prices['h']*(4 if likely_vent else .21),4)]
            if not self.vent:
                bands += [(84,95,prices['h']*(.08 if likely_vent else .80),12),(102,115,prices['h']*(.1 if likely_vent else 1.0),15)]
            if self.vent and self.had_core and not self.final:
                bands += [(46,69,max(100,prices['n']*.6),12)]
        for lo,hi,value,units in bands:
            goal_mass=65 if lo>=78 else (25 if lo>=46 else 16)
            if free<goal_mass: continue
            for sy in range(lo+(hi-lo)//(2 if hi-lo<15 else 4),hi+1,max(6,radius)):
                for sx in range(2,W,4):
                    distance=dist[loc(sx,sy)]
                    if distance>=FOREVER: continue
                    lx,hx=max(0,sx-radius),min(W,sx+radius+1)
                    ly,hy=max(lo,sy-radius),min(hi+1,sy+radius+1)
                    un=unknown[ly:hy,lx:hx]
                    disk=(XX[ly:hy,lx:hx]-sx)**2+(YY[ly:hy,lx:hx]-sy)**2<=radius**2
                    count=np.count_nonzero(un & disk)
                    if count<2: continue
                    n=min(free/goal_mass,units)
                    chance=min(.98,count/((hi-lo+1)*W)*(4.5 if lo==46 else 2.5))
                    if lo in (84,102) and (any(lo<=py<=hi and gg=='h' for (px,py),gg in self.ever.items()) or lo==84 and sum(lo<=py<=hi and gg=='n' for (px,py),gg in self.ever.items())>=4):
                        chance*=.12
                    score=value*n*chance/(distance+16+8*n)
                    if not have_recall and self.stage!='core' and sy*2.6+distance*.48>total_fuel*.72:
                        score*=.15
                    if score>best_score and feasible((sx,sy)):
                        best_score=score
                        target=(sx,sy)
        filled=(mass>=cap*(.93 if self.stage=='crust' else .90))
        payday=sum(adjusted[g]*cargo[g] for g in GLYPHS)
        if self.stage!='core' and y>0 and mass and target and not have_recall:
            if dist[loc(*target)]>32 and payday>=200 and y<25 and not tiers['shield']:
                filled=True
        if self.stage=='lode' and y>0 and mass and target:
            payday=sum(adjusted[g]*cargo[g] for g in GLYPHS)
            if dist[loc(*target)]>60 and payday>=max(210,cap*1.5):
                filled=True
        if deep and not self.final and not self.farm and cargo['h']>=3 and time>self.trip_time()+390:
            remaining_h=sum(g=='h' for _,_,g in orelist)
            upper=any(82<=py<=97 and g=='h' for (px,py),g in self.ever.items()) or sum(82<=py<=97 and g=='n' for (px,py),g in self.ever.items())>=5
            lower=any(py>99 and g=='h' for (px,py),g in self.ever.items())
            if upper and lower and remaining_h<=cap//65:
                filled=True
        if deep and cargo['h'] and free<65:
            filled=True
        if self.poor and self.stage=='lode' and y>0 and mass:
            target_cost=sum(TIER_PRICE[3][tiers['shield']+1:4])+min(180,50+max(0,(tank-fuel)//5))+2*(s['hull_cap']-hull)
            if cr+payday>=target_cost:
                filled=True
        if self.stage=='lode' and tiers['shield']<3 and mass and y>0:
            needed=sum(TIER_PRICE[3][tiers['shield']+1:4])+260+max(0,(tank-fuel)//5)+2*(s['hull_cap']-hull)
            if payday+cr>needed+70 and (have_recall or homefuel<total_fuel-15):
                filled=True
        if self.stage!='crust' and mass>cap*.55 and target and dist[loc(*target)]>100 and y>12:
            filled=True
        if deep and not self.final and (mass or self.vent) and self.had_core:
            if self.vent and not any(g=='h' for g in ores.values()) and y>76 and cargo['h']>0:
                filled=True
        if deep and not have_recall:
            self.final=True
        if deep and y<76 and not self.farm and (not self.vent or not self.had_core):
            filled=False
        if deep and self.final and free<65 and cargo['h']<cap//65 and (y>70 or any(g=='h' for g in ores.values())):
            drop={g:n for g,n in cargo.items() if n and g!='h' and prices[g]/MASS[g]<prices['h']/65}
            if drop and any(g=='h' for g in ores.values()):
                return dict(type='jettison',items=drop)
        if self.final:
            path=route(depot)
            finish_ticks=sum(ticks[py,px]+(mass//400 if d=='U' else 0) for d,px,py in path)
            finish_fuel=sum(burn[py,px]+(mass//80 if d=='U' else 0) for d,px,py in path)
            if filled and cargo['h']>=cap//65 or calls<10:
                self.finishing=True
            if self.finishing or not target:
                return move(depot,new=6)
            if not feasible(target):
                return move(depot,new=7)
        if deep and (filled or not target) and time < self.trip_time()+75:
            self.final=True
            if filled or not target:
                self.finishing=True
                return move(depot)
        if (filled or not target) and not self.final and not s['at_base']:
            self.home=True
            if have_recall and (homefuel>fuel-18 or not self.poor and (y>55 or mass>300)):
                return use('recall')
            return go_home()
        if target==(x,y) and fuel>=4:
            return dict(type='scan')
        if target:
            return move(target,new=8 if self.stage=='crust' else 12)
        return move(depot)

def make_policy():
    return Policy()
