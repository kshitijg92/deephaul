"""Opus R2 readouts: R2-O1 and R2-O2 and R2-C2.
Row selection, per-seed means, the sign test, labels and the 12-seed rule are readout_r2_codex.py's (imported unchanged;
its own printout is suppressed).
- R2-O1: Opus xhigh against Opus low, game 1 (R2_effort), seeds where both have one.
- R2-O2: Opus xhigh (R2_effort game 1) against Opus high (R2 game 1), same seeds rule.
- R2-C2: Astra high against Opus high, two-game means (R2 + R2_rep2), both arms complete.
Also descriptive: low against high (game 1), levels, arrivals, calls and output tokens per game.
usage: readout_r2_opus.py"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

OP = "claude-opus-5-5"
S = set(C.R2)
low1 = C.per_seed(C.rows("R2_effort", OP, "low", seeds=S, backend="claude"))
xh1 = C.per_seed(C.rows("R2_effort", OP, "xhigh", seeds=S, backend="claude"))
hi1 = C.per_seed(C.rows("R2", OP, seeds=S, backend="claude"))
hi2 = C.per_seed(C.rows("R2", OP, seeds=S, backend="claude"), C.rows("R2_rep2", OP, seeds=S, backend="claude"))
as2 = C.per_seed(C.rows("R2", C.AS, seeds=S, backend="codex"), C.rows("R2_rep2", C.AS, seeds=S, backend="codex"))


def games(d):
    return [g for v in d.values() for g in v]


print("=== Opus on R2: levels")
for lab, d in (("Opus low, game 1", low1), ("Opus high, game 1", hi1), ("Opus xhigh, game 1", xh1), ("Opus high, two-game mean", hi2),
               ("Astra high, two-game mean", as2)):
    C.level(lab, d)
    g = games(d)
    print(f"  {'':40s} median calls {median(x['calls'] for x in g):.0f}, "
          f"median output tokens per game {median(x['tout'] for x in g):,.0f}")

print("=== readings (labels need p < 0.05; at least 12 paired seeds)")
C.reading("R2-O1 Opus xhigh vs low (game 1)", xh1, low1, C.EFF)
C.reading("R2-O2 Opus xhigh vs high (game 1)", xh1, hi1, C.XH)
both = set(k for k, v in hi2.items() if len(v) == 2) & set(k for k, v in as2.items() if len(v) == 2)
print(f"  R2-C2 seeds with two games in both arms: {len(both)}")
C.reading("R2-C2 Astra high vs Opus high (two-game means)", {s: as2[s] for s in both}, {s: hi2[s] for s in both},
          ("Astra ahead", "Opus ahead", "no clear difference"))

print("=== Descriptive (not as a test)")
C.reading("Opus high vs low (game 1)", hi1, low1, C.EFF)   # high first, so the EFF labels read the right way
