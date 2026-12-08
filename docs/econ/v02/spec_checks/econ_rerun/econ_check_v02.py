"""Reproducible D7 checks. Run with the project venv Python and -B.

Default exits nonzero on ANY failed assertion, including the mathematically
incompatible literal 95% rule for mandatory S1/S2. --gate-exemption is available
only to explicitly select the review's discretionary-purchase interpretation.
No test claims an engine replay, global optimum or proven information ceiling.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
from math import ceil
import numpy as np
import economy_model_v02 as e
from v02_constants import *

CHECKS=[]

def check(name,ok,detail,category='required'):
    CHECKS.append(dict(name=name,pass_=bool(ok),detail=detail,category=category))


def mechanics():
    check('Drill ladder is replaced by four sidegrades',len(BITS)==4 and 'drill' not in UPGRADES,str(list(BITS)))
    fuel_cases=0
    for bit in BITS:
        for ter in TERRAINS:
            lo,hi=TERRAIN[ter][2]
            for burn in range(lo,hi+1):
                pct=BITS[bit][2][TERRAINS.index(ter)]
                assert bit_fuel(bit,ter,burn)==(burn*pct+99)//100
                fuel_cases+=1
    check('Dig fuel ceilings before terrain averaging',True,f'{fuel_cases} bit × terrain × burn cases')
    check('Armour follows D7',ARMOUR_PCT==(100,90,80,70,60),str(ARMOUR_PCT))
    d=e.Sim(*e.rules(0)); c0=d.credits
    assert d.buy_bit('frazil') and d.tick==1 and d.bit=='frazil'
    assert not d.buy_bit('frazil') and not d.switch('stock',at_base=False)
    assert d.switch('stock') and d.tick==4
    assert d.switch('frazil') and d.tick==7 and d.credits==c0-BITS['frazil'][0]
    check('Owned bits, first equip, base-only three-tick switches',True,'first buy 1 tick; two switches 6 ticks; one purchase charged')
    d=e.Sim(*e.rules(0)); d.buy('hull',1); d.buy('tank',1)
    check('Capacity upgrades add no resources',d.fuel==300 and d.hp==100,f'fuel={d.fuel}, hp={d.hp}; caps={d.v("tank")}/{d.v("hull")}')
    check('No resale or salvage',RESALE_PCT==0,'all equipment and unused items excluded from terminal proceeds')
    check('Shield4 gas halving precedes armour',damage(45,4,gas=True,shield_tier=4)==14,'ceil(ceil(45/2) × .60) = 14 hp')
    if Path('SOURCE_MANIFEST.json').exists():   # the frozen-copy manifest is optional
        manifest=json.loads(Path('SOURCE_MANIFEST.json').read_text())
        good=all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==v['sha256'] and hashlib.sha256(Path(v['source']).read_bytes()).hexdigest()==v['sha256'] for n,v in manifest.items())
        check('Originals unchanged and frozen copies identical',good,f'{len(manifest)} SHA-256 comparisons')
    # Mathematical invariants apply independently of the heuristic chooser.
    check('(a) Pure dive cannot afford the gate kit',START_CREDITS<GATE_KIT,f'{START_CREDITS} < {GATE_KIT} cr')
    lock0=min(y for y,L in HEAT_LEVEL.items() if L>=2)
    lock1=min(y for y,L in HEAT_LEVEL.items() if L>=3)
    check('(a) Pure dive is heat-locked above floor',lock0<FLOOR,f'S0 stops before row {lock0}; S1 before {lock1}; Floor={FLOOR}')
    check('(b) No-upgrade shallow farm scores zero',lock0<FLOOR,'no S2 → no arrival → Haul 0, regardless of banked credits')
    kits=e.heat_kits(START_HULL,bit_ticks('stock','vent'),HEAT_RATE[1])
    check('Maximum-roll Stock/S2 crossing remains survivable',kits<=3,f'H0, heat rate 9: {kits} kits (heat before healing)')
    with contextlib.redirect_stdout(io.StringIO()):
        e.old.CHECKS.clear(); e.old.RESULTS.clear()
        e.old.world_value(); e.old.hazard_multipliers()
    for name,ok,detail in e.old.CHECKS: check(name,ok,detail)


def bit_witnesses():
    # Published resource-cost objective: acquisition + tau*ticks + phi*fuel.
    # Work sites are comparative terrain mixes, not full seeded-map episodes.
    specs=[('stock',25,'rock',4.,.2),('frazil',120,'ice',2.,.2),
           ('seam',120,'slab',2.,.2),('metered',240,'core',.2,.2)]
    rows=[]
    for winner,n,ter,tau,phi in specs:
        burn=TERRAIN[ter][2][1]
        costs={b:round(BITS[b][0]+n*(tau*bit_ticks(b,ter)+phi*bit_fuel(b,ter,burn)),8) for b in BITS}
        margin=min(v-costs[winner] for b,v in costs.items() if b!=winner)
        check(f'D7 bit {winner} has a strict terrain witness',margin>0,f'{n} {ter}, burn {burn}, tau={tau}, phi={phi}; margin={margin:.2f} cr')
        rows.append(dict(winner=winner,tiles=n,terrain=ter,burn=burn,tau=tau,phi=phi,costs=costs,margin=margin))
    return rows


def prior_checks():
    results={}
    for name,fog,scan in [('fog_scan',True,True),('fog_noscan',True,False),('full_scan',False,True),('full_noscan',False,False)]:
        s,t,h,p=e.best_run(e.PRIOR_P,e.PRIOR_B,e.PRIOR_X,fog=fog,scan=scan)
        results[name]=dict(haul=h,tick=t,plan=asdict(p),trips=s.trips,log=s.log)
    sh,st,hh,sp=e.best_run(e.PRIOR_P,e.PRIOR_B,e.PRIOR_X,sprint=True)
    results['sprint']=dict(haul=hh,tick=st,plan=asdict(sp),trips=sh.trips,log=sh.log)
    fs,fn,us,un=(results[k]['haul'] for k in ('fog_scan','fog_noscan','full_scan','full_noscan'))
    ht=results['fog_scan']['tick']
    # A Haul plan that overruns the Sprint budget cannot receive an arrival score.
    cross=min(1.15,st/ht)**2 if ht<=SPRINT_TICKS else .25*(st/SPRINT_TICKS)**2
    check('(c) Haul plan scores low on Sprint',cross<=.40,f'{cross:.4f} (upper bound on timeout credit when over Sprint budget)')
    check('(c) Sprint plan scores low on Haul',hh/fs<=.35,f'{hh:.2f}/{fs:.2f} = {hh/fs:.4f}')
    check('(c) Plans have different arrival times',ht>=1.6*st,f'{ht}/{st} = {ht/st:.3f}')
    check('Haul uses its tick budget',.85*HAUL_TICKS<=ht<=HAUL_TICKS,f'{ht}/{HAUL_TICKS}')
    hc=12*results['fog_scan']['trips']+20; sc=12*sh.trips+20
    check('Haul macro-call proxy has 2x headroom',HAUL_CALLS>=2*hc,f'proxy {hc}, cap {HAUL_CALLS}; not a primitive replay')
    check('Sprint budget has headroom',st<=.75*SPRINT_TICKS and SPRINT_CALLS>=1.5*sc,f'{st}/{SPRINT_TICKS} ticks; proxy {sc}/{SPRINT_CALLS} calls')
    check('(d) Fog no-scan loses at least 15%',fn<=.85*fs,f'{fn:.2f}/{fs:.2f} = {fn/fs:.4f}')
    check('(d) Blind discovery alone loses at least 10%',fn<=.90*un,f'{fn:.2f}/{un:.2f} = {fn/un:.4f}')
    check('(d) Full-map hazard scans gain at least 3%',un<=.97*us,f'{un:.2f}/{us:.2f} = {un/us:.4f}')
    check('(d) Fog scan stays below full scan',fs<us,f'{fs:.2f} < {us:.2f}')
    shallow=lambda:[s for s in e.world_sources() if s.y<=45]
    shallow_h=[e.run(e.PRIOR_P,e.PRIOR_B,e.PRIOR_X,p,sources=shallow)[2] for p in (e.Plan(),e.Plan(tank=1),e.Plan(tank=1,hold=1))]
    minimal=[e.run(e.PRIOR_P,e.PRIOR_B,e.PRIOR_X,p)[2] for p in (e.Plan(),e.Plan(tank=1))]
    check('Prior-mean shallow minimal kits stay below 0.25',max(shallow_h)<=.25*fs,f'{max(shallow_h):.2f}/{fs:.2f}; not a universal funding prohibition')
    check('Prior-mean gate/tank1 kit stays below 0.65',max(minimal)<=.65*fs,f'{max(minimal):.2f}/{fs:.2f} = {max(minimal)/fs:.4f}')
    return results


def portfolio():
    # Reuse the original exact-subset experiment with the actual Seam dig costs
    # and new hold2 cap; no obsolete drill tier enters the computation.
    import inspect
    src=inspect.getsource(e.old.vein_portfolio)
    src=src.replace('HOLD, SPEED = UPGRADES["hold"][2][0], UPGRADES["drill"][2][0]', 'HOLD = UPGRADES["hold"][2][0]')
    src=src.replace('0.2 * dig_ticks(25, SPEED) + 0.55 * dig_ticks(40, SPEED) + 0.25 * dig_ticks(60, SPEED)',"sum(p * bit_ticks('seam', t) for t,p in BAND_MIX['lode'].items())")
    env=vars(e.old).copy(); env.update(bit_ticks=bit_ticks, UPGRADES=UPGRADES)
    env['CHECKS']=[]; env['RESULTS']={}
    env['check']=lambda name,ok,detail:check(name,ok,detail)
    exec(src,env)
    with contextlib.redirect_stdout(io.StringIO()): env['vein_portfolio'](np.random.default_rng(20261117))
    return env['RESULTS']


def draw_check(n, fog=True):
    rows=[]
    for seed in range(n):
        P,B,X=e.rules(seed)
        s,t,h,p=e.best_run(P,B,X,fog=fog)
        paired={}
        for line in UPGRADES:
            if s.t[line]<3: continue
            alt=replace(p,**{line:2})
            a,at,ah,ap=e.run(P,B,X,alt,fog=fog)
            paired[line]=dict(haul_with=h,haul_without=ah,delta=h-ah,both_arrive=h>0 and ah>0,
                              receipts_delta=s.receipts-a.receipts,upgrade_delta=s.spent-a.spent,operating_delta=s.operating-a.operating)
            if h>0 and ah>0: assert abs(h-ah-(s.receipts-a.receipts)+(s.spent-a.spent)+(s.operating-a.operating))<1e-6
        used={a['bit'] for a in s.log}
        rows.append(dict(seed=seed,haul=h,tick=t,tiers=s.t,owned=sorted(s.owned),used=sorted(used),active=s.bit,
                         purchases=s.purchases,plan=asdict(p),paired=paired,switches=s.switches,prices=P,burns=B,extra=X))
        if (seed+1)%16==0: print(f'economy {"fog" if fog else "full"} draws {seed+1}/{n}',flush=True)
    arrive=sum(r['haul']>0 for r in rows)
    check('Arrival on at least 97% of rule draws',arrive/n>=.97,f'{arrive}/{n} = {arrive/n:.4f}')
    distinct=len({json.dumps(r['plan'],sort_keys=True) for r in rows})
    check('At least five different best tested plans',distinct>=5,f'{distinct} plans on {n} rule draws')
    counts=Counter(k for r in rows for k,_,_ in r['purchases'])
    mandatory={'shield1','shield2'}
    optional={k:v for k,v in counts.items() if k not in mandatory}
    for l in UPGRADES:
        for k in range(1,5): optional.setdefault(f'{l}{k}',counts[f'{l}{k}']) if f'{l}{k}' not in mandatory else None
    for bit in e.PAID_BITS: optional.setdefault(f'bit:{bit}',0)
    check('D7 discretionary purchases at most 95%',max(optional.values())/n<=.95,f'max {max(optional,key=optional.get)} = {max(optional.values())}/{n} ({max(optional.values())/n:.4f})')
    check('D7 literal ALL purchases at most 95%',max(counts.values())/n<=.95,f'S1={counts["shield1"]}/{n}, S2={counts["shield2"]}/{n}; sequential gate purchases are compulsory','literal_gate')
    paybacks={l:sum(l in r['paired'] and r['paired'][l]['both_arrive'] and r['paired'][l]['delta']>0 for r in rows) for l in UPGRADES}
    check('At least one T3 investment pays on >=10% of draws',max(paybacks.values())/n>=.10,str(paybacks))
    t4=sum(any(v==4 for v in r['tiers'].values()) for r in rows)
    check('T4 is rare but selected (0 < rate <= 15%)',0<t4/n<=.15,f'{t4}/{n} = {t4/n:.4f}')
    tiers={l:{str(k):sum(r['tiers'][l]==k for r in rows) for k in range(5)} for l in UPGRADES}
    bits={b:{metric:sum((b in r[metric]) if metric!='active' else r[metric]==b for r in rows) for metric in ('owned','used','active')} for b in BITS}
    return dict(n=n,arrivals=arrive,mean_haul=float(np.mean([r['haul'] for r in rows])),purchase_counts=dict(counts),tier_counts=tiers,bit_counts=bits,paybacks=paybacks,t4_count=t4,rows=rows)


def gate_checks(n=20000):
    from info_ceiling_v02 import gate_premium
    rng=np.random.default_rng(20261117)
    rows=[]
    for _ in range(n):
        _,b,x=e.draw_rules(rng)
        rows.append(gate_premium(b,x,rng))
    out={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    check('Gate uncertainty: prior insurance loses >=10%',out['prior_lost']>=.10,f"{out['prior_lost']:.4f} on {n} draws")
    check('Max-roll insurance costs >=150 cr above oracle',out['worst']>=150,f"premium {out['worst']:.2f} cr")
    check('Recon beats worst spend and halves prior failure',out['recon_spend']<out['worst_spend'] and out['recon_lost']<.5*out['prior_lost'],f"recon {out['recon_spend']:.2f} vs worst {out['worst_spend']:.2f} cr; loss {out['recon_lost']:.4f} vs prior {out['prior_lost']:.4f}")
    check('Reference gate rig can be made safe within item limits',out['oracle_lost']<=.01 and out['fuel_limit_ok']==1,f"oracle loss {out['oracle_lost']:.5f}; fuel limits {out['fuel_limit_ok']:.5f}")
    return dict(n=n,**out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=128);parser.add_argument('--gate-exemption',action='store_true')
    args=parser.parse_args()
    mechanics(); witnesses=bit_witnesses(); prior=prior_checks(); pf=portfolio(); gate=gate_checks()
    start=len(CHECKS); draws=draw_check(args.draws)
    for c in CHECKS[start:]: c['name']='fog: '+c['name']
    start=len(CHECKS); full_draws=draw_check(args.draws, fog=False)
    for c in CHECKS[start:]: c['name']='full: '+c['name']
    out=dict(checks=CHECKS,gate_exemption=args.gate_exemption,witnesses=witnesses,prior=prior,portfolio=pf,gate=gate,draws=draws,full_draws=full_draws,source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['v02_constants.py','economy_model_v02.py','econ_check_v02.py','info_ceiling_v02.py']})
    Path('economy_results.json').write_text(json.dumps(out,indent=2)+'\n')
    for c in CHECKS: print(f'[{"PASS" if c["pass_"] else "FAIL"}] {c["name"]}: {c["detail"]}')
    failed=[c for c in CHECKS if not c['pass_'] and not(args.gate_exemption and c['category']=='literal_gate')]
    print(f'{len(CHECKS)-sum(not c["pass_"] for c in CHECKS)}/{len(CHECKS)} assertions pass; effective failures={len(failed)}')
    return int(bool(failed))

if __name__=='__main__':raise SystemExit(main())
