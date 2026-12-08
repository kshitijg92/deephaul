"""R2-C1, Astra against Fable: two-game means if both arms are complete, otherwise game 1.
Sign test with a 95% bootstrap interval; "Astra ahead" = p < 0.05 and more wins, "Fable ahead" = p < 0.05 and more losses,
otherwise "no clear difference". Helpers from readout_r2_codex.py (imported unchanged).
usage: readout_r2_c1.py"""
import io, sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

S = set(C.R2)
FB = "claude-fable-5-2"
f1, f2 = C.rows("R2", FB, seeds=S, backend="claude"), C.rows("R2_rep2", FB, seeds=S, backend="claude")
a1, a2 = C.rows("R2", C.AS, seeds=S, backend="codex"), C.rows("R2_rep2", C.AS, seeds=S, backend="codex")
both = len(f1) == 16 and len(f2) == 16 and len(a1) == 16 and len(a2) == 16
print(f"=== R2-C1 Astra vs Fable ({'two-game means' if both else 'game 1 (an arm is incomplete)'})")
fb = C.per_seed(f1, f2) if both else C.per_seed(f1)
ast = C.per_seed(a1, a2) if both else C.per_seed(a1)
for lab, d in (("Fable 5.2 high", fb), ("Astra high", ast)):
    C.level(lab, d)
    g = [x for v in d.values() for x in v]
    print(f"  {'':40s} median calls {median(x['calls'] for x in g):.0f}, median output tokens per game {median(x['tout'] for x in g):,.0f}")
for lab, d in (("Fable game 1", C.per_seed(f1)), ("Fable game 2", C.per_seed(f2))):
    C.level(lab, d)
C.reading("R2-C1 Astra vs Fable", ast, fb, ("Astra ahead", "Fable ahead", "no clear difference"))
