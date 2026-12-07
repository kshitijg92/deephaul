"""Perplexity strategy-note arms.
Row selection, per-seed means, the sign test, labels and the 12-map rule are readout_r2_codex.py's (imported unchanged; its own
printout is suppressed). The bot's rows are read as readout_pplx.py:bot() reads them (copied, unchanged).
R2_pplx_fullclock1 (hint fullclock1, effort high, backend perplexity_api).
Comparators are two-game means: the same model without the note (R2_pplx + R2_pplx_rep2, effort high) and the bot (R2_bot).
- PX-ND   DeepSeek with the note vs DeepSeek without
- PX-NG   GLM with the note vs GLM without
- PX-NBD  DeepSeek with the note vs the bot
- PX-NBG  GLM with the note vs the bot
Descriptive: levels; ticks used and clock left at arrival; arrivals, destroyed, abandoned; invalid moves; the note effect beside
Astra's (+0.240).
usage: readout_pplx_note.py"""
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

D = C.D
S = set(C.R2)
PB = "perplexity_api"
ARMS = (("DeepSeek", "perplexity/deepseek-v4.1-flash", "ND", "NBD"),
        ("GLM", "perplexity/glm-5.3-flash", "NG", "NBG"))


def bot():   # readout_pplx.py:40-46
    b = {}
    for l in open(D / "R2_bot/summary.jsonl"):
        if l.strip():
            r = json.loads(l)
            b[r["seed"]] = [{"norm": r["haul"] / C.A.UB[str(r["seed"])[:7]], "haul": r["haul"]}]
    return b


def two(d):
    return {s: v for s, v in d.items() if len(v) == 2}


bt = bot()
print(f"=== The bot: maps {len(bt)}, Haul/UB {mean(v[0]['norm'] for v in bt.values()):.3f}")
for name, model, rn, rb in ARMS:
    note = C.rows("R2_pplx_fullclock1", model, "high", hint="fullclock1", seeds=S, backend=PB)
    base = C.per_seed(C.rows("R2_pplx", model, "high", seeds=S, backend=PB), C.rows("R2_pplx_rep2", model, "high", seeds=S, backend=PB))
    print(f"=== {name}: with the note {len(note)} of 16 maps; without the note, maps with two games {len(two(base))}")
    if len(note) < 16:
        print(f"  not read: {name} with the note has {len(note)} of 16 maps")
        continue
    nd = C.per_seed(note)
    m_note = C.level(f"{name} with the note (game 1)", nd)
    m_base = C.level(f"{name} without the note (two-game mean)", two(base))
    g = list(note.values())
    gb = [x for v in two(base).values() for x in v]
    print(f"  outcomes with the note {dict(Counter(x['row']['outcome'] for x in g))}; without (32 games) "
          f"{dict(Counter(x['row']['outcome'] for x in gb))}")
    print(f"  mean ticks used: with the note {mean(x['ticks'] for x in g):.0f}, without {mean(x['ticks'] for x in gb):.0f} "
          f"(Astra's note added about 580)")
    print(f"  invalid moves: with the note {sum(x['invalid'] for x in g)} in {sum(x['calls'] for x in g)} calls; "
          f"without {sum(x['invalid'] for x in gb)} in {sum(x['calls'] for x in gb)}")
    print(f"  note effect on the level: {m_note - m_base:+.3f} (Astra's, two games: +0.240)")
    print(f"--- readings, {name} (labels need p < 0.05 and at least 12 maps)")
    C.reading(f"PX-{rn} {name} with the note vs without", nd, two(base),
              (f"the note helps {name}", f"the note hurts {name}", f"no clear effect of the note on {name}"))
    C.reading(f"PX-{rb} {name} with the note vs the bot", nd, bt,
              (f"{name} with the note beats the bot", f"the bot beats {name} with the note", "no clear difference from the bot"))
