"""R2-O2-2g: Opus xhigh two-game mean (R2_effort + R2_effort_rep2) against Opus
high two-game mean (R2 + R2_rep2), two-sided sign test over maps on Haul / UB, labels as R2-O2, p < 0.05, at least 12 maps.
Row selection, per-seed means, the sign test, labels and the 12-seed rule are
readout_r2_codex.py's (imported unchanged; its own printout is suppressed).
Descriptive: the xhigh two-game level; game 2 against game 1; arrivals; invalid moves; output tokens per game;
Opus xhigh two-game against Astra high two-game.
usage: readout_r2_o2_2g.py"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

OP = "claude-opus-5-5"
S = set(C.R2)
xg1 = C.rows("R2_effort", OP, "xhigh", seeds=S, backend="claude")
xg2 = C.rows("R2_effort_rep2", OP, "xhigh", seeds=S, backend="claude")
hg1 = C.rows("R2", OP, seeds=S, backend="claude")
hg2 = C.rows("R2_rep2", OP, seeds=S, backend="claude")
xh2 = C.per_seed(xg1, xg2)
hi2 = C.per_seed(hg1, hg2)
as2 = C.per_seed(C.rows("R2", C.AS, seeds=S, backend="codex"), C.rows("R2_rep2", C.AS, seeds=S, backend="codex"))


def two(d):
    return {s: v for s, v in d.items() if len(v) == 2}


def games(d):
    return [g for v in d.values() for g in v]


print("=== Opus on R2, two-game means: levels")
for lab, d in (("Opus xhigh, game 1", C.per_seed(xg1)), ("Opus xhigh, game 2", C.per_seed(xg2)), ("Opus xhigh, two-game mean", xh2),
               ("Opus high, two-game mean", hi2), ("Astra high, two-game mean", as2)):
    C.level(lab, d)
    g = games(d)
    print(f"  {'':40s} invalid moves {sum(x['invalid'] for x in g)} in {sum(x['calls'] for x in g)} calls; "
          f"median output tokens per game {median(x['tout'] for x in g):,.0f}; median minutes per game {median(x['wall'] for x in g) / 60:.0f}")

print("=== reading (label needs p < 0.05; at least 12 maps with two games in both arms)")
both = set(two(xh2)) & set(two(hi2))
print(f"  maps with two games in both arms: {len(both)}")
C.reading("R2-O2-2g Opus xhigh vs high (two-game means)", {s: xh2[s] for s in both}, {s: hi2[s] for s in both}, C.XH)

print("=== Descriptive (not as tests)")
g12 = set(xg1) & set(xg2)
C.reading("Opus xhigh game 2 vs game 1", {s: [xg2[s]] for s in g12}, {s: [xg1[s]] for s in g12},
          ("game 2 higher", "game 1 higher", "no clear difference"))
bx = set(two(xh2)) & set(two(as2))
C.reading("Opus xhigh vs Astra high (two-game means)", {s: xh2[s] for s in bx}, {s: as2[s] for s in bx},
          ("Opus xhigh ahead", "Astra high ahead", "no clear difference"))
