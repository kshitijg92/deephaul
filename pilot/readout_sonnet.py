"""Sonnet 5.5 R2 readings.
Row selection, per-seed means, the sign test, labels and the 12-map rule are readout_r2_codex.py's (imported unchanged; its own
printout is suppressed). The bot's rows are read as readout_pplx.py:bot() reads them (copied, unchanged).
Sonnet game 1 (R2), against the comparators' two-game means (R2 + R2_rep2),
and again on Sonnet's two-game mean (suffix -2g):
- SN-O  Sonnet 5.5 high vs Opus 5.5 high
- SN-B  Sonnet vs the scripted bot (R2_bot)
- SN-F  Sonnet vs Fable 5.2 high
Descriptive: Haul / UB, arrivals, clock left at arrival, outcomes, invalid moves, output tokens and minutes per game.
usage: readout_sonnet.py"""
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

D = C.D
S = set(C.R2)
SN, OP, FB = "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"
sn1 = C.rows("R2", SN, seeds=S, backend="claude")
sn2 = C.rows("R2_rep2", SN, seeds=S, backend="claude")
op2 = C.per_seed(C.rows("R2", OP, seeds=S, backend="claude"), C.rows("R2_rep2", OP, seeds=S, backend="claude"))
fb2 = C.per_seed(C.rows("R2", FB, seeds=S, backend="claude"), C.rows("R2_rep2", FB, seeds=S, backend="claude"))


def bot():   # readout_pplx.py:41-47
    b = {}
    for l in open(D / "R2_bot/summary.jsonl"):
        if l.strip():
            r = json.loads(l)
            b[r["seed"]] = [{"norm": r["haul"] / C.A.UB[str(r["seed"])[:7]], "haul": r["haul"]}]
    return b


def two(d):
    return {s: v for s, v in d.items() if len(v) == 2}



def describe(lab, sub, games):
    g = list(games.values())
    if not g:
        print(f"  {lab}: no games"); return
    print(f"  {lab}: outcomes {dict(Counter(x['row']['outcome'] for x in g))}; invalid moves {sum(x['invalid'] for x in g)} "
          f"in {sum(x['calls'] for x in g)} calls; median calls {median(x['calls'] for x in g):.0f}; median output tokens per game "
          f"{median(x['tout'] for x in g):,.0f}; median minutes per game {median(x['wall'] for x in g) / 60:.0f}")


LABELS = {"O": ("Sonnet beats Opus", "Opus beats Sonnet", "no clear difference between Sonnet and Opus"),
          "B": ("Sonnet beats the bot", "the bot beats Sonnet", "no clear difference from the bot"),
          "F": ("Sonnet beats Fable", "Fable beats Sonnet", "no clear difference between Sonnet and Fable")}


def readings(suffix, sn):
    bt = bot()
    C.reading(f"SN-O{suffix} Sonnet vs Opus high (Opus two-game mean)", sn, two(op2), LABELS["O"])
    C.reading(f"SN-B{suffix} Sonnet vs the bot", sn, bt, LABELS["B"])
    C.reading(f"SN-F{suffix} Sonnet vs Fable high (Fable two-game mean)", sn, two(fb2), LABELS["F"])


print("=== Levels (R2, Haul / UB, mean over maps ± SE)")
for lab, d in (("Sonnet 5.5 high, game 1", C.per_seed(sn1)), ("Sonnet 5.5 high, game 2", C.per_seed(sn2)),
               ("Opus 5.5 high, two-game mean", op2), ("Fable 5.2 high, two-game mean", fb2)):
    if d:
        C.level(lab, d)
b = bot()
print(f"  {'the bot':40s} maps {len(b):2d}  Haul/UB {sum(v[0]['norm'] for v in b.values()) / len(b):.3f}")
print(f"  maps: Sonnet game 1 {len(sn1)}, game 2 {len(sn2)}; Opus with two games {len(two(op2))}; Fable with two games {len(two(fb2))}")

print("=== readings, Sonnet game 1 (labels need p < 0.05 and at least 12 maps)")
if len(sn1) == 16:
    readings("", C.per_seed(sn1))
else:
    print(f"  not read: Sonnet game 1 has {len(sn1)} of 16 maps")

print("=== readings, Sonnet two-game mean (-2g)")
if len(sn1) == 16 and len(sn2) == 16:
    readings("-2g", C.per_seed(sn1, sn2))
else:
    print(f"  not read yet: Sonnet game 2 has {len(sn2)} of 16 maps")

print("=== Descriptive (not as tests)")
describe("Sonnet game 1", "R2", sn1)
if sn2:
    describe("Sonnet game 2 so far", "R2_rep2", sn2)
