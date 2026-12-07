"""Descriptive: the four-level R2 effort curve of gpt-6.2-astra on two-game means
(low, medium, xhigh: R2_effort + R2_effort_rep2; high: R2 + R2_rep2), ± SE, arrivals, ticks, calls, output tokens and malformed
probe answers. No sign test is for medium. Helpers from readout_r2_codex.py (imported unchanged).
usage: readout_r2_astra_curve.py"""
import io, sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

S = set(C.R2)
arms = {t: C.per_seed(C.rows("R2_effort", C.AS, t, seeds=S, backend="codex"), C.rows("R2_effort_rep2", C.AS, t, seeds=S, backend="codex"))
        for t in ("low", "medium", "xhigh")}
arms["high"] = C.per_seed(C.rows("R2", C.AS, seeds=S, backend="codex"), C.rows("R2_rep2", C.AS, seeds=S, backend="codex"))
print("=== gpt-6.2-astra on R2, two-game means (descriptive)")
for t in ("low", "medium", "high", "xhigh"):
    d = arms[t]
    C.level(t, d)
    g = [x for v in d.values() for x in v]
    print(f"  {'':40s} median ticks {median(x['ticks'] for x in g):.0f}, median calls {median(x['calls'] for x in g):.0f}, "
          f"invalid {sum(x['invalid'] for x in g)} of {sum(x['calls'] for x in g)} calls")
print("=== game 1 only (the R2-E1/E2 basis), medium added")
for t in ("low", "medium", "xhigh"):
    C.level(t + ", game 1", C.per_seed(C.rows("R2_effort", C.AS, t, seeds=S, backend="codex")))
C.level("high, game 1", C.per_seed(C.rows("R2", C.AS, seeds=S, backend="codex")))
print("=== medium against its neighbours, two-game means (descriptive sign tests, not )")
C.reading("medium vs low", arms["medium"], arms["low"], C.EFF)
C.reading("high vs medium", arms["high"], arms["medium"], C.EFF)
