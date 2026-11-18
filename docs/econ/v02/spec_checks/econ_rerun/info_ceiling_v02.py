"""D7 adaptation of opus_validity/info_ceiling.py (frozen copy alongside).

Reuses its six information conditions, best-plan hindsight, ratio-of-sums,
recon-premium subtraction and linear hazard sensitivity. These are conditional
model estimates, NOT mathematical ceilings on attainable engine scores.
The gate premium uses one published reference rig, as the original did:
T3 tank, hull T1 armour, Seam punch, S2, R2 assay. No clipped item requirements.
"""
from __future__ import annotations
from dataclasses import asdict
from math import ceil
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import economy_model_v02 as ec
from v02_constants import *


def gate_premium(B,X,rng):
    tank=UPGRADES['tank'][3][0]
    hull=UPGRADES['hull'][1][0]
    bit='seam'
    fresh_core=35+ec.DETOUR
    rate=damage(X['heat_rate'],1)
    gd=damage(X['gas_dmg'],1,gas=True,shield_tier=2)
    cd=damage(X['cave_dmg'],1)
    fn=SCANNER[2][2]/1000
    lam_g=sum(gas_ppm(y,X['gas_mult']) for y in range(82,119))/1e6*(fresh_core/37)*fn
    lam_c=sum(cave_ppm(y,X['cave_mult']) for y in range(82,119))/1e6*(fresh_core/37)*fn
    haz=int(rng.poisson(lam_g))*gd+int(rng.poisson(lam_c))*cd
    expected_haz=lam_g*gd+lam_c*cd
    def need(bv,bc,heat_rate,hazard):
        fuel=(ec.path_len(69)+12*bit_fuel(bit,'vent',bv)+fresh_core*(.6*bit_fuel(bit,'core',bc)+.4*bit_fuel(bit,'slab',B['slab']))
              +2*bit_fuel(bit,'rock',B['rock'])+1)
        cells=max(0,ceil((fuel-tank)/FUEL_CELL_FU))
        kits=ec.heat_kits(hull,bit_ticks(bit,'vent'),heat_rate,ceil(hazard)+20)
        # S3 is a legal fallback if the inherited fixed-rig insurance exceeds kits.
        kit_cost=kits*CONSUMABLES['repair_kit'][0]
        shield_cost=UPGRADES['shield'][3][1]+max(0,ceil((hazard+21-hull)/KIT_HP))*CONSUMABLES['repair_kit'][0]
        extra=min(kit_cost,shield_cost)
        shield3=shield_cost<kit_cost
        if shield3: kits=max(0,ceil((hazard+21-hull)/KIT_HP))
        return cells*CONSUMABLES['fuel_cell'][0]+extra,cells,kits,shield3
    oracle,c0,k0,s0=need(B['vent'],B['core'],rate,haz)
    recon,c1,k1,s1=need(B['vent'],assay_interval(B['core'],*TERRAIN['core'][2],4)[1],rate,expected_haz+gd)
    worst,c2,k2,s2=need(TERRAIN['vent'][2][1],TERRAIN['core'][2][1],damage(HEAT_RATE[1],1),2*damage(GAS_DMG[1],1))
    prior,cp,kp,sp=need(sum(TERRAIN['vent'][2])/2,sum(TERRAIN['core'][2])/2,damage(sum(HEAT_RATE)/2,1),sum(GAS_DMG)/2*.6)
    def lost(c,k,sh):
        required_k=max(0,ceil((haz+21-hull)/KIT_HP)) if sh else ec.heat_kits(hull,bit_ticks(bit,'vent'),rate,haz+20)
        return c<c0 or k<required_k or c>3 or k>3
    # Retains original 120-cr recon abstraction, including detour/scan/heat.
    return dict(recon=recon+ec.old.RECON_COST_CR-oracle,worst=worst-oracle,
                fuel_limit_ok=max(c0,c1,c2)<=3,oracle=oracle,recon_spend=recon+ec.old.RECON_COST_CR,worst_spend=worst,prior_spend=prior,
                prior_lost=lost(cp,kp,sp),recon_lost=lost(c1,k1,s1),oracle_lost=lost(c0,k0,s0))


def replay_clair(P,B,X,original):
    """Constructively imitate an arriving itinerary, removing information costs.

    This is oracle polishing inside the expected-trip abstraction, not an
    engine replay. Preserve purchased equipment and exact cargo/trip choices.
    """
    S=ec.Sim(P,B,X,fog=False,scan=False,belief='true',info='clair')
    S.recall_allowed=True
    buys=iter(original.purchases)
    pending=next(buys,None)
    for event in original.log:
        while pending is not None and pending[1]<=event['tick']:
            name,_,_=pending
            ok=S.buy_bit(name.split(':')[1]) if name.startswith('bit:') else S.buy(name[:-1],int(name[-1]))
            if not ok: raise AssertionError(('oracle purchase replay',name))
            pending=next(buys,None)
        if event.get('final'):
            result=ec.finish(S,HAUL_TICKS,commit=True,cargo_override=event['cargo'])
            if result is None: raise AssertionError('oracle final replay')
            return result[0]
        trip=S.best_trip(HAUL_TICKS,forced=event)
        if trip is None: raise AssertionError('oracle trip replay')
        S.do_trip(trip)
    return 0


def one(seed):
    P,B,X=ec.rules(seed)
    cases={
      'clair':dict(info='clair',fog=False,scan=False,belief='true'),
      'full_true':dict(info='normal',fog=False,scan=True,belief='true'),
      'full_assay':dict(info='normal',fog=False,scan=True,belief='assay'),
      'fog_assay':dict(info='normal',fog=True,scan=True,belief='assay'),
      'full_nohaz':dict(info='nohaz',fog=False,scan=True,belief='assay'),
      'fog_nohaz':dict(info='nohaz',fog=True,scan=True,belief='assay')}
    runs={name:ec.best_run(P,B,X,**kw) for name,kw in cases.items()}
    # Same union of discovered plans in every condition; guards against a weak
    # reference merely missing the other condition's upgrade configuration.
    pool={r[3] for r in runs.values()}
    for name,kw in cases.items():
        for plan in sorted(pool,key=repr):
            r=ec.run(P,B,X,plan,**kw)
            if (r[2],-r[1])>(runs[name][2],-runs[name][1]): runs[name]=r
    cold_clair=runs['clair'][2]
    polished=max([cold_clair]+[replay_clair(P,B,X,r[0]) for r in runs.values() if r[2]>0])
    assert polished+1e-7>=max(r[2] for r in runs.values())
    gp=gate_premium(B,X,np.random.default_rng([7,seed]))
    values={k:r[2] for k,r in runs.items()}; values['clair']=polished
    return dict(seed=seed,**values,cold_clair=cold_clair,gate=gp,
                hull_tiers={k:r[0].t['hull'] for k,r in runs.items()},
                plans={k:asdict(r[3]) for k,r in runs.items()})


def summarize(rows):
    denom=sum(r['clair'] for r in rows)
    def ratio(key,premium=None):
        return sum(max(0,r[key]-(r['gate'][premium] if premium else 0)) if r[key]>0 else 0 for r in rows)/denom
    f,g=ratio('full_assay','recon'),ratio('fog_assay','recon')
    zf,zg=ratio('full_nohaz','recon'),ratio('fog_nohaz','recon')
    table=[dict(condition='Zero hazard premium; assays + recon',full=zf,fog=zg)]
    for frac in (1/3,.5,1.):
        table.append(dict(condition=f'Hazard premium × {frac:.6g}; assays + recon',full=zf-frac*(zf-f),fog=zg-frac*(zg-g)))
    table.append(dict(condition='Model hazard premium; max-roll gate insurance',full=ratio('full_assay','worst'),fog=ratio('fog_assay','worst')))
    return dict(n=len(rows),clair_mean=denom/len(rows),clair_arrivals=sum(r['clair']>0 for r in rows),
                full_true=ratio('full_true'),full_assay=ratio('full_assay'),fog_assay=ratio('fog_assay'),table=table,
                recon_mean=float(np.mean([r['gate']['recon'] for r in rows])),worst_mean=float(np.mean([r['gate']['worst'] for r in rows])),
                fuel_limits_ok=all(r['gate']['fuel_limit_ok'] for r in rows),
                reference_violations={k:sum(r[k]>r['clair']+1e-7 for r in rows) for k in ('full_true','full_assay','fog_assay','full_nohaz','fog_nohaz')})


def main(n=128):
    rows=[]
    for seed in range(n):
        rows.append(one(seed))
        if (seed+1)%16==0:
            print(f'information draws {seed+1}/{n}',flush=True)
            Path('information_partial.json').write_text(json.dumps(dict(summary=summarize(rows),rows=rows),indent=2))
    out=dict(summary=summarize(rows),rows=rows,source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['v02_constants.py','economy_model_v02.py','info_ceiling_v02.py']})
    with open('information_results.json','w') as f: json.dump(out,f,indent=2)
    print(json.dumps(out['summary'],indent=2))
    return out

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 128)
