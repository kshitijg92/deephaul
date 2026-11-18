"""Independent bound arithmetic on the sealed numeric inputs. No engine dependency."""
from collections import Counter
from fractions import Fraction
from itertools import accumulate

import numpy as np

from deephaul.schemas.validate import SchemaError, validate
from .certify import addressed, digest, require


def _opening(profile, start):
    if start is None:
        start = dict(y=profile["spawn"][1], credits=profile["start_credits"], cargo=[0]*6,
                     sold_surface=[0]*6, hold_tier=0, shield_tier=0)
    validate("bound_start", start)
    y, depot = start["y"], profile["depot_row"]
    hold, shield = start["hold_tier"], start["shield_tier"]
    prices = profile["tier_price"][3]
    require(0 <= y <= depot and shield < len(prices) and hold < len(profile["tier_value"][2]),
            "opening outside profile")
    required = max([0]+[level-1 for lo,hi,level in profile["heat_bands"] if max(y+1,lo)<=min(hi,depot)])
    unpaid = prices[shield+1:required+1]
    gate = sum(unpaid) if required < len(prices) and all(p>=0 for p in unpaid) else 0
    return start, gate


def market_bounds(constants, ore_counts, prices, *, start=None):
    """Return market and list bounds. Each DP column is an at-most mass capacity."""
    p = constants["profile"]
    start, gate = _opening(p, start)
    caps, increments = p["tier_value"][2], p["tier_price"][2]
    masses = constants["ore_mass"]
    require(len(ore_counts) == len(prices) == len(masses) == 6
            and all(type(x) is int and x >= 0 for x in (*ore_counts,*prices))
            and min(masses)>0, "invalid ore inputs")
    total = [m+c for m,c in zip(ore_counts,start["cargo"])]
    floor, step = constants["market_floor"], constants["market_step"]
    require(0 <= floor <= 100 and step > 0, "invalid market law")
    linear = (100-floor+step-1)//step
    list_value = sum(n*price for n,price in zip(total,prices))
    limit = max(caps)
    dp = np.zeros(limit+1, dtype=np.int64 if list_value < 2**63 else object)
    for n, price, mass, prior in zip(total,prices,masses,start["sold_surface"]):
        if not n:
            continue
        floor_price = (price*floor)//100
        prefix = list(accumulate((price*(100-step*k)//100 for k in range(linear)),initial=0))

        def revenue(k):
            return prefix[min(linear,k)] + max(0,k-linear)*floor_price

        base = revenue(prior+n)-revenue(prior)
        best = dp + base
        for d in range(1,min(n,limit//mass)+1):
            shift = d*mass
            proceeds = revenue(prior+n-d)-revenue(prior)+revenue(d)
            np.maximum(best[shift:],dp[:-shift]+proceeds,out=best[shift:])
        dp = best
    cash = start["credits"]-gate
    h = start["hold_tier"]
    answers = [cash+int(dp[caps[h]])]
    for t in range(h+1,len(caps)):
        if increments[t] < 0:
            break
        cash -= increments[t]
        answers.append(cash+int(dp[caps[t]]))
    return max(0,max(answers)), max(0,start["credits"]-gate+list_value)


def market_bound(constants, ore_counts, prices, *, start=None):
    return market_bounds(constants,ore_counts,prices,start=start)[0]


def transport_bound(inputs, constants, certificate):
    """Evaluate const + b'y + u'positive(c-A'y), without building a dense A."""
    validate("ub_inputs", inputs)
    lp = inputs["lp"]
    prof = constants["profile"]
    require(lp and inputs["start"] is None and prof["name"] == "default", "outside transport domain")
    require(certificate.keys() == {"inputs_sha","tiers"} and certificate["inputs_sha"] == inputs["inputs_sha"]
            and digest(certificate) == inputs["certificate_sha"], "wrong dual identity")
    require(inputs["inputs_sha"] == digest({k:inputs[k] for k in ("ore_counts","prices","start","lp")}),
            "wrong physical input digest")
    cells = lp["ore_cells"]
    pos = [(y,x) for x,y,_,_ in cells]
    hist = Counter(o for x,y,t,o in cells)
    require(pos == sorted(set(pos)) and all(0<=x<32 and 3<=y<=118 for y,x in pos)
            and len(pos)<=300 and inputs["ore_counts"] == [hist[i] for i in range(1,7)], "wrong ore cells")
    require([lp[k] for k in ("width","height","depot_row","tick_budget","call_cap","gate_cost",
                             "initial_credits","initial_fuel","cell_price","cell_fuel")] ==
            [32,120,119,3000,400,1150,400,300,110,150]
            and lp["hold_caps"] == prof["tier_value"][2]
            and lp["hold_costs"] == list(accumulate(prof["tier_price"][2]))
            and lp["gate_cost"] == _opening(prof,None)[1], "transport constants")
    tiers = certificate["tiers"]
    require(len(tiers)==len(lp["hold_caps"]) and [t["hold_tier"] for t in tiers]==list(range(len(tiers))),
            "incomplete tier certificate")
    trips = [(r, recall) for r in range(3,119) for recall in (False,True)]
    n, k = len(cells), len(trips)
    values = []
    for h, tier in enumerate(tiers):
        raw = tier["multipliers"]
        require(tier.keys()=={"hold_tier","multipliers"} and len(raw)==n+k+3+24
                and all(isinstance(v,list) and len(v)==2 and type(v[0]) is type(v[1]) is int
                        and v[0]>=0 and v[1]>0 for v in raw), "invalid dual")
        dual = [Fraction(a,b) for a,b in raw]
        trip_dual = dual[n:n+k]
        hold, time, fuel = dual[n+k:n+k+3]
        eq = dual[n+k+3:]
        # Equality sign convention: marginal units sold minus allocated chunks = 0.
        market = [a-b for a,b in zip(eq[::2],eq[1::2])]
        cap = lp["hold_caps"][h]
        value = 400-1150-lp["hold_costs"][h]+sum(dual[:n])+hold*cap+time*(3000-119)+fuel*300
        value += 840*max(0,5*fuel-1)
        for (r,recall),mu in zip(trips,trip_dual):
            travel = r+20 if recall else 2*r
            value += 3000*max(0,mu*cap-time*travel-(220 if recall else 0))
        for i, (x,y,t,o) in enumerate(cells):
            mass = constants["ore_mass"][o-1]
            extra_ticks = min(row[t-2] for row in constants["bit_ticks"])-1
            burn = (lp["burn"][t-2]+1)//2
            shared = dual[i]+time*extra_ticks+fuel*burn
            value += max(0,market[2*o-1]-shared-hold*mass)
            for (r,_),mu in zip(trips,trip_dual):
                if y<=r:
                    value += max(0,market[2*o-2]-shared-mu*mass)
        for o,(amount,price) in enumerate(zip(inputs["ore_counts"],inputs["prices"])):
            for j in range(amount):
                unit = price*max(constants["market_floor"],100-j*constants["market_step"])//100
                value += max(0,unit-market[2*o])+max(0,unit-market[2*o+1])
        values.append(value)
    return int(max(0,max(values)))


def audit_slot(row, resets, episodes, root, registered_constants):
    inputs = row["ub_inputs"]
    validate("ub_inputs", inputs)
    require(inputs["constants_hash"] == registered_constants, "unregistered constants")
    constants = addressed(root,"v1",registered_constants)
    require(digest({k: inputs[k] for k in ("ore_counts","prices","start","lp")}) == inputs["inputs_sha"],
            "changed bound inputs")
    expected = {v["job_id"]: run for run in row["planner_runs"] for v in run["replays"].values()}
    require(expected and sorted(expected) == [r["job_id"] for r in resets], "incomplete reset audit")
    for rec in resets:
        run = expected[rec["job_id"]]
        ep = episodes[rec["job_id"]]
        require(rec["logical_ref"] == ep.job["seed_ref"] == row["logical_ref"]
                and rec["config_hash"] == digest(ep.job["config"])
                and rec["initial_state_hash"] == ep.header["initial_state_hash"]
                and rec["checkpoint_parent_sha"] == run["checkpoint_parent_sha"]
                and all(rec[k] == inputs[k] for k in ("inputs_sha","constants_hash","reset_hash","ore_counts","prices","start"))
                and all(rec[k] for k in ("reset_ok","bound_inputs_ok","lineage_ok")), "reset evidence mismatch")
        if ep.job["config"]["variant"] == "fog" and ep.job["config"]["mode"] == "haul":
            require(rec["reset_hash"] == rec["initial_state_hash"], "wrong fog opening")
    market, coarse = market_bounds(constants,inputs["ore_counts"],inputs["prices"],start=inputs["start"])
    require((market,coarse)==(row["ub_market"],row["ub_list"]), "independent market bound mismatch")
    if row["ub_transport"] is not None and inputs["certificate_sha"]:
        try:
            cert = addressed(root,"x1",inputs["certificate_sha"])
            bound = transport_bound(inputs,constants,cert)
            if bound == row["ub_transport"]:
                return min(bound,market)
        except (OSError, KeyError, TypeError, ValueError, SchemaError):
            pass  # Optional certificate is unusable; the independently audited market still holds.
    return market
