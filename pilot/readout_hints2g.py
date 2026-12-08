"""Secondary readings F1-2g, F2-2g, F3-2g: each F arm's two-game mean
(game 1 in R2_<hint>, game 2 in R2_<hint>_rep2) against arm A's two-game mean (Astra high, R2 + R2_rep2), the same
formulas and sign tests as F1-F3 in readout_nov30.py (whose helpers this imports unchanged). Labels need p < 0.05.
Also descriptive: each arm's two-game Haul / UB, arrivals, clock left at arrival, and the game-1 vs game-2 levels.
usage: readout_hints2g.py"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):        # readout_nov30 prints its own readout on import; keep only its helpers
    import readout_nov30 as N

S2 = set(N.R2)
a1, a2 = N.rows("R2", "gpt-6.2-astra", seeds=S2), N.rows("R2_rep2", "gpt-6.2-astra", seeds=S2)
g = {h: (N.rows("R2_" + h, "gpt-6.2-astra", hint=h, seeds=S2), N.rows(f"R2_{h}_rep2", "gpt-6.2-astra", hint=h, seeds=S2))
     for h in ("clock1", "hold1", "fullclock1")}
name = {"clock1": "clock", "hold1": "hold", "fullclock1": "both"}

print("=== R2 hint arms, two-game means (Astra high; none = Astra two-game mean)")
print(f"  none: game 1 {len(a1)} games (arrived {sum(x['outcome'] == 'arrived' for x in a1.values())}), "
      f"game 2 {len(a2)} (arrived {sum(x['outcome'] == 'arrived' for x in a2.values())})")
for h, (x1, x2) in g.items():
    print(f"  {name[h]}: game 1 {len(x1)} games (arrived {sum(x['outcome'] == 'arrived' for x in x1.values())}), "
          f"game 2 {len(x2)} (arrived {sum(x['outcome'] == 'arrived' for x in x2.values())})")
both_games = {h: set(x1) & set(x2) for h, (x1, x2) in g.items()}
for h, s in both_games.items():
    if len(s) < 16:
        print(f"  NOTE {name[h]}: only {len(s)} maps have both games")

cells = {"none": N.avg(N.per_seed(a1, a2))}
ticks = {"none": N.avg(N.per_seed(a1, a2), "ticks")}
for h, (x1, x2) in g.items():
    cells[name[h]] = N.avg(N.per_seed(x1, x2))
    ticks[name[h]] = N.avg(N.per_seed(x1, x2), "ticks")
for k in cells:
    N.level(f"{k} two-game (Haul/UB)", cells[k])
    print(f"  {'':34s} median ticks at termination {median(ticks[k].values()):.0f}")

print("=== Secondary readings (labels need p < 0.05)")
common = set.intersection(*[set(v) for v in cells.values()])
f1 = {s: ((cells["hold"][s] + cells["both"][s]) - (cells["none"][s] + cells["clock"][s])) / 2 for s in common}
f2 = {s: ((ticks["clock"][s] + ticks["both"][s]) - (ticks["none"][s] + ticks["hold"][s])) / 2 for s in common}
z = {s: 0.0 for s in common}


def label(r, pos, neg):
    return (pos if r["diff"] > 0 else neg) if r["p"] < 0.05 else "no clear effect"


F1 = N.sign(f1, z)
print("  " + N.fmt("F1-2g hold-advice main effect (Haul/UB)", F1))
print(f"    label: {label(F1, 'hold advice raises Haul/UB', 'hold advice lowers Haul/UB')}")
F2 = N.sign(f2, z)
print("  " + N.fmt("F2-2g clock-advice main effect (ticks)", F2))
print(f"    label: {label(F2, 'clock advice uses more of the clock', 'clock advice uses less of the clock')}")
F3 = N.sign(cells["both"], cells["none"])
print("  " + N.fmt("F3-2g both vs none (Haul/UB)", F3))
print(f"    label: {label(F3, 'both notes beat none', 'none beats both notes')}")

print("=== Descriptive")
for k, games in (("none", (a1, a2)),) + tuple((name[h], v) for h, v in g.items()):
    for i, x in enumerate(games, 1):
        v = list(x.values())
        arr = [y for y in v if y["outcome"] == "arrived"]
        cl = [y["clock"] for y in arr if y.get("clock") is not None]
        print(f"  {k:5s} game {i}: Haul/UB {mean(y['norm'] for y in v):.3f}, arrived {len(arr)}/{len(v)}, "
              f"median clock left at arrival {100 * median(cl) if cl else float('nan'):.0f}% of 3,000 ticks, median ticks {median(y['ticks'] for y in v):.0f}")
for k in ("clock", "hold", "both"):
    h = [h for h, n in name.items() if n == k][0]
    x1, x2 = g[h]
    s = sorted(set(x1) & set(x2))
    r = N.sign({q: x2[q]["norm"] for q in s}, {q: x1[q]["norm"] for q in s})
    print("  " + N.fmt(f"{k}: game 2 vs game 1 (Haul/UB)", r))
