"""UB_transport (SPEC §6.4) on the R2c engine of this tree, optionally with a recall cap, certified in exact arithmetic.

  .venv_lp/bin/python tools_dev/dh03/upper_bound_lp.py SEED [SEED ...] [--cap 1] [--json]

**The LP.** For each final hold tier h, the rig is given hold h from the start and its cumulative price is
subtracted once. Variables:
- trips λ_c, for depth r = 1..depot_row-1, returning on foot (τ = 2r) or by recall (τ = r + recall use ticks, at the
  recall price);
- a_ic, the fraction of ore cell i sold at the surface through trip c (only if row(i) <= r);
- d_i, the fraction taken to the depot;
- f, credits spent on fuel;
- s, sequential marginal sales per ore and market at the engine's exact successive unit prices.

Constraints:
- each cell is taken at most once;
- each trip's surface ore fits hold h;
- the depot load fits hold h;
- time: depot_row + Σ τ_c λ_c + Σ_i (t_min(i) - 1) · taken_i <= tick_budget;
- fuel: Σ_i fuel_min(i) · taken_i - REFUEL_FU_PER_CREDIT · f <= initial fuel;
- market totals do not exceed the allocated chunks;
- optionally, Σ recall trips <= cap.

**The inputs come from this tree's engine**, not from the spec's dh-0.2.1 numbers:
- t_min and fuel_min are the minimum over the four bits of `dig_ticks` and `dig_fuel` with the seed's true burn;
- hold caps and prices, shields, item prices and budgets come from the profile and config;
- `upper_bound._resources` gives the start credits minus the mandatory shield gate.

**Why every arriving trajectory maps to a feasible LP point with an objective at least its Haul** (checked on R2c,
2026-11-23):
- every row of vertical movement, including each fallen row, costs at least 1 tick, and recall costs its use ticks;
- ore is collected only by digging its tile, which costs at least t_min ticks (one of them already the move) and at
  least fuel_min. Charges destroy ore, they do not collect it;
- holds only grow, so every excursion's surface load fits the final hold;
- the start tank is the only free fuel. Refuel costs 1 cr per 5 fu and a fuel cell more (110 cr for 150 fu);
- every other cost (lift, travel, bits, hazards, heat, horizontal moves, services, upgrades) is dropped.

**Certificate.**
- For max cᵀx subject to Ax <= b and 0 <= x <= u, any y >= 0 gives cᵀx <= bᵀy + Σ_j u_j · max(0, c_j - (Aᵀy)_j).
- y is HiGHS's dual, clipped at 0, taken as exact binary fractions. The bound is evaluated in Fraction arithmetic,
  so solver error can loosen it but never invalidate it.
- Finite u: 1 for cells and marginal sales; floor((budget - depot_row) / τ_c) for trips; and for f the fuel credits
  needed to dig every cell, ceil((Σ fuel_min - initial fuel) / 5), which no optimal point exceeds.
"""
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE))
from deephaul.core import constants as C, engine  # noqa: E402
from deephaul.core.types import ITEMS, LINES  # noqa: E402
from deephaul.tools import upper_bound as U  # noqa: E402

_HOLD, _RECALL = LINES.index("hold"), ITEMS.index("recall")


def lp_inputs(st):
    prof = C.profile(st.config.profile)
    burn = st.world.rules.burn
    ys, xs = np.nonzero(st.ore)
    cells = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        t, o = int(st.terrain[y, x]), int(st.ore[y, x])
        if not 2 <= t <= 7:
            raise ValueError(f"ore on undiggable terrain {t} at {(x, y)}")
        slot = C.burn_slot(t)
        cells.append(dict(y=y, x=x, ore=o, tmin=min(C.dig_ticks(t, b) for b in range(len(C.BIT_TICKS))),
                          fuel=min(C.dig_fuel(burn[slot], t, b) for b in range(len(C.BIT_TICKS)))))
    counts = [sum(c["ore"] == i for c in cells) for i in range(1, 7)]
    _, prices, _, balance, hold0 = U._resources(prof, counts, list(st.world.rules.price), None)
    assert hold0 == 0 and st.rig.y == prof.spawn[1] == 0
    return dict(prof=prof, cells=cells, counts=counts, prices=list(prices), balance=balance,
                budget=st.config.tick_budget, depot=prof.depot_row, fuel0=st.rig.fuel,
                recall_price=prof.item_price[_RECALL], recall_ticks=C.USE_TICKS[_RECALL])


def build(inp, h, cap):
    prof, cells = inp["prof"], inp["cells"]
    hold_cap = prof.tier_value[_HOLD][h]
    hold_cost = sum(prof.tier_price[_HOLD][1:h + 1])
    T = inp["budget"] - inp["depot"]
    trips = [(r, mode) for r in range(1, inp["depot"]) for mode in ("foot", "recall")]
    tau = [2 * r if m == "foot" else r + inp["recall_ticks"] for r, m in trips]
    cols, c, u = [], [], []

    def col(kind, key, cost, ub):
        cols.append((kind, key)); c.append(cost); u.append(ub)
        return len(cols) - 1

    lam = [col("lam", j, -(inp["recall_price"] if trips[j][1] == "recall" else 0), T // tau[j]) for j in range(len(trips))]
    a = {}
    for i, cl in enumerate(cells):
        for j, (r, _) in enumerate(trips):
            if cl["y"] <= r:
                a[(i, j)] = col("a", (i, j), 0, 1)
    d = [col("d", i, 0, 1) for i in range(len(cells))]
    fuel_need = sum(cl["fuel"] for cl in cells)
    f = col("f", None, -1, max(0, math.ceil((fuel_need - inp["fuel0"]) / C.REFUEL_FU_PER_CREDIT)))
    s = {}
    for o in range(6):
        for m in ("surface", "depot"):
            for k in range(inp["counts"][o]):
                s[(o, m, k)] = col("s", (o, m, k), C.unit_price(inp["prices"][o], k), 1)
    rows, b, R = [], [], []

    def row(entries, rhs):
        R.append(entries); b.append(rhs)

    by_cell = {}
    for (i, j), q in a.items():
        by_cell.setdefault(i, []).append(q)
    for i in range(len(cells)):
        row([(q, 1) for q in by_cell.get(i, [])] + [(d[i], 1)], 1)
    by_trip = {}
    for (i, j), q in a.items():
        by_trip.setdefault(j, []).append((q, C.ORE_MASS[cells[i]["ore"] - 1]))
    for j in range(len(trips)):
        row(by_trip.get(j, []) + [(lam[j], -hold_cap)], 0)
    row([(d[i], C.ORE_MASS[cl["ore"] - 1]) for i, cl in enumerate(cells)], hold_cap)
    row([(lam[j], tau[j]) for j in range(len(trips))]
        + [(q, cells[i]["tmin"] - 1) for (i, j), q in a.items() if cells[i]["tmin"] > 1]
        + [(d[i], cl["tmin"] - 1) for i, cl in enumerate(cells) if cl["tmin"] > 1], T)
    row([(q, cells[i]["fuel"]) for (i, j), q in a.items()] + [(d[i], cl["fuel"]) for i, cl in enumerate(cells)]
        + [(f, -C.REFUEL_FU_PER_CREDIT)], inp["fuel0"])
    for o in range(6):
        row([(s[(o, "surface", k)], 1) for k in range(inp["counts"][o])]
            + [(q, -1) for (i, j), q in a.items() if cells[i]["ore"] == o + 1], 0)
        row([(s[(o, "depot", k)], 1) for k in range(inp["counts"][o])]
            + [(d[i], -1) for i, cl in enumerate(cells) if cl["ore"] == o + 1], 0)
    if cap is not None:
        row([(lam[j], 1) for j in range(len(trips)) if trips[j][1] == "recall"], cap)
    ri, ci, vv = [], [], []
    for r_, ents in enumerate(R):
        for q, v in ents:
            ri.append(r_); ci.append(q); vv.append(v)
    A = sp.csc_matrix((np.array(vv, float), (ri, ci)), shape=(len(R), len(cols)))
    Aint = sp.csc_matrix((np.array(vv, np.int64), (ri, ci)), shape=(len(R), len(cols)))
    return dict(A=A, Aint=Aint, b=b, c=c, u=u, const=inp["balance"] - hold_cost, cols=cols, trips=trips)


def certify(m, y):
    """Exact bound const + bᵀy + Σ u_j max(0, c_j - (Aᵀy)_j) for y >= 0 (any y gives a valid bound)."""
    yq = [Fraction(max(0.0, float(v))) for v in y]
    total = Fraction(m["const"]) + sum(Fraction(bi) * yi for bi, yi in zip(m["b"], yq) if yi)
    A = m["Aint"]
    for j in range(A.shape[1]):
        lo, hi = A.indptr[j], A.indptr[j + 1]
        aty = sum(int(A.data[k]) * yq[A.indices[k]] for k in range(lo, hi))
        red = Fraction(m["c"][j]) - aty
        if red > 0:
            total += m["u"][j] * red
    return total


def transport_bound(st, cap=None):
    inp = lp_inputs(st)
    tiers = []
    for h in range(len(inp["prof"].tier_value[_HOLD])):
        m = build(inp, h, cap)
        res = linprog(-np.array(m["c"], float), A_ub=m["A"], b_ub=np.array(m["b"], float),
                      bounds=list(zip([0] * len(m["u"]), m["u"])), method="highs")
        if res.status != 0:
            raise RuntimeError(f"LP tier {h}: {res.message}")
        primal = m["const"] - res.fun
        cert = certify(m, -res.ineqlin.marginals)
        tiers.append(dict(hold_tier=h, lp_primal=float(primal), certificate=float(cert), cert_exact=cert))
    best = max(t["cert_exact"] for t in tiers)
    return dict(ub=max(0, math.floor(best)), tiers=[{k: v for k, v in t.items() if k != "cert_exact"} for t in tiers],
                n_cells=len(inp["cells"]), counts=inp["counts"])


def opening(seed):
    cfg = engine.make_config(mode="haul", variant="fog")
    return engine.initial_state(engine.generate_world(seed, cfg), cfg)


def main():
    args = sys.argv[1:]
    cap = None
    if "--cap" in args:
        i = args.index("--cap"); cap = int(args[i + 1]); del args[i:i + 2]
    js = "--json" in args
    for a in [x for x in args if x != "--json"]:
        seed = int(a)
        st = opening(seed)
        r = transport_bound(st, cap)
        prof = C.profile(st.config.profile)
        inp = U.bound_inputs(st, fresh_reset=True)
        mk = U.market_bound(prof, inp["ore_counts"], inp["prices"], start=inp["start"])
        out = dict(seed=seed, cap=cap, ub_transport=r["ub"], ub_market=mk, ub=min(mk, r["ub"]), n_cells=r["n_cells"],
                   tiers=r["tiers"])
        print(json.dumps(out) if js else f"{seed}: UB_market {mk:,}  UB_transport(cap={cap}) {r['ub']:,}  "
              f"tiers {[round(t['certificate']) for t in r['tiers']]}", flush=True)


if __name__ == "__main__":
    main()
