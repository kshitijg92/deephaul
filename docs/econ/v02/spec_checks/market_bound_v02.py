"""Spec v0.2 spot-check for SPEC 6.4 check 5: the two-market / final-hold relaxation with the v0.2 hold ladder.

Geometry-only worlds from the frozen v0.1 feasibility helper (no hazards, no engine, no lode-type redraw) and
prices from the published `rules` stream. Demonstrates the bound's size and cost; it is NOT a measured U/P ratio.
Run:  .venv/bin/python -B market_bound_v02.py [n_seeds]
"""
import sys, pathlib, time, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import worldgen_feasibility_v01 as wg
from v02_constants import UPGRADES, ORES, GATE_KIT, START_CREDITS

CAPS = [v for v, _ in UPGRADES["hold"]]
COSTS = list(itertools.accumulate(p for _, p in UPGRADES["hold"]))
MASS = [m for _, m, _ in ORES.values()]
RANGES = [r for _, _, r in ORES.values()]

def F(p, n):                      # integer revenue of n fresh-market sales
    return sum(p * max(40, 100 - 2 * k) // 100 for k in range(n))

def market_bound(counts, prices):
    limit = max(CAPS)
    dp = [None] * (limit + 1); dp[0] = 0
    for N, p, m in zip(counts, prices, MASS):
        rev = [F(p, n) for n in range(N + 1)]
        nxt = [None] * (limit + 1)
        for d in range(min(N, limit // m) + 1):
            val = rev[N - d] + rev[d]
            for prev in range(limit - d * m + 1):
                if dp[prev] is not None:
                    c = dp[prev] + val
                    if nxt[prev + d * m] is None or c > nxt[prev + d * m]:
                        nxt[prev + d * m] = c
        dp = nxt
    by_tier = [START_CREDITS - GATE_KIT - cost + max(x for x in dp[:cap + 1] if x is not None)
               for cap, cost in zip(CAPS, COSTS)]
    return max(0, *by_tier), by_tier

def brute(counts, prices, masses, caps, costs):
    best = 0
    rngs = [range(n + 1) for n in counts]
    for d in itertools.product(*rngs):
        mass = sum(di * mi for di, mi in zip(d, masses))
        rev = sum(F(p, n - di) + F(p, di) for p, n, di in zip(prices, counts, d))
        for cap, cost in zip(caps, costs):
            if mass <= cap:
                best = max(best, START_CREDITS - GATE_KIT - cost + rev)
    return best

def main(n):
    # exhaustive cross-check on small two-ore economies with the production hold ladder
    rng = np.random.default_rng(20261117)
    global MASS
    keep = MASS
    for _ in range(64):
        counts = [int(rng.integers(0, 9)), int(rng.integers(0, 9)), 0, 0, 0, 0]
        prices = [int(rng.integers(lo, hi, endpoint=True)) for lo, hi in RANGES]
        prices[0] *= 40; prices[1] *= 25          # large enough to exceed the gate deduction
        assert market_bound(counts, prices)[0] == brute(counts, prices, MASS, CAPS, COSTS)
    print("exhaustive two-ore cross-checks: 64/64 equal")
    names = list(ORES); out = []; t0 = time.process_time(); list_ub = []
    for seed in range(n):
        for attempt in range(8):
            try:
                t = wg.strata(wg.stream(seed, "terrain", attempt))
                gaps = wg.keel(t, wg.stream(seed, "keel", attempt)); wg.pockets(t, wg.stream(seed, "air", attempt), gaps)
                S = wg.spine(t); ore, vid, info = wg.veins(t, S, wg.stream(seed, "vein", attempt))
                wg.scatter(t, ore, vid, wg.stream(seed, "ore", attempt)); break
            except wg.AttemptFailed:
                continue
        r = wg.stream(seed, "rules")
        prices = [int(r.integers(lo, hi, endpoint=True)) for lo, hi in RANGES]
        counts = [int((ore == i + 1).sum()) for i in range(6)]
        ub, tiers = market_bound(counts, prices)
        out.append(ub); list_ub.append(START_CREDITS - GATE_KIT + sum(c * p for c, p in zip(counts, prices)))
    dt = (time.process_time() - t0) / n
    print(f"hold caps {CAPS} cumulative costs {COSTS}; gate {GATE_KIT}")
    print(f"seeds {n}: UB_market min {min(out)} median {np.median(out):.1f} max {max(out)}; "
          f"UB_list median {np.median(list_ub):.1f}; median reduction {np.median(1 - np.array(out) / np.array(list_ub)):.3%}")
    print(f"CPU per seed incl. geometry: {dt*1000:.1f} ms")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
