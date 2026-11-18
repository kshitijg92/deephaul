"""Spec v0.2 spot-check for SPEC 2.2 step 9.4 (T-031): the COMPLETE surface-to-depot fuel certificate.

Geometry-only (reuses the frozen v0.1 feasibility helper, which is a model, not the worldgen module).
For the spine (stock-cutter ticks == old D0 ticks, so worlds are unchanged), sum
  1 fu for every step ending above row 70,
  1 fu for every open/depot tile at rows >= 70,
  the MAXIMUM published burn for every remaining solid tile at rows >= 70 (stock cutter, 100 %).
Run:  .venv/bin/python -B spine_fuel_certificate.py [n_seeds]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import worldgen_feasibility_v01 as wg
from v0_constants import TERRAIN, FLOOR

def complete_sum(t, S):
    total = solid = above = openb = 0
    for (x, y) in S:
        if (x, y) == (16, 0):
            continue
        if y < 70:
            total += 1; above += 1
        elif y == FLOOR or t[y, x] == wg.OPEN:
            total += 1; openb += 1
        else:
            b = TERRAIN[wg.NAME[t[y, x]]][2][1]
            total += b; solid += b
    return total, solid, above, openb

def main(n):
    rows = []
    for seed in range(n):
        for attempt in range(8):
            try:
                t = wg.strata(wg.stream(seed, "terrain", attempt))
                gaps = wg.keel(t, wg.stream(seed, "keel", attempt))
                wg.pockets(t, wg.stream(seed, "air", attempt), gaps)
                S = wg.spine(t)
                rows.append(complete_sum(t, S))
                break
            except wg.AttemptFailed:
                continue
    a = np.array(rows)
    q = lambda c, p: float(np.percentile(a[:, c], p))
    print(f"seeds {n}; worlds {len(rows)}")
    print(f"complete surface-to-depot sum: min {q(0,0):.0f} median {q(0,50):.0f} p95 {q(0,95):.0f} p99 {q(0,99):.0f} max {q(0,100):.0f}")
    print(f"  solid part rows>=70 at max burn: median {q(1,50):.0f} max {q(1,100):.0f}")
    print(f"  steps above row 70: median {q(2,50):.0f} max {q(2,100):.0f}; open/depot tiles rows>=70: median {q(3,50):.0f} max {q(3,100):.0f}")
    for lim, label in ((750, "T0 tank 300 + 3 cells"), (840, "T1 tank 390 + 3 cells"), (990, "T2 tank 540 + 3 cells")):
        print(f"  seeds with complete sum > {lim} ({label}): {(a[:,0] > lim).sum()} of {len(rows)}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
