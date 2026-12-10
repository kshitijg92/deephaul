"""Perplexity Orchestrator readings. Row selection, per-seed means, the sign test, the 12-seed
rule and label logic are readout_r2_codex.py's (imported unchanged; its own printout is suppressed). Per-map Haul / UB, two-sided
sign test over maps, labels need p < 0.05.
usage: readout_pplx.py [S|G|B|A|GB|E|E2|E3|E2B|E3B|L|D ...]   (default: every reading whose arms are complete)
- PX-S  DeepSeek R1 game 1, Perplexity (R1pplx) vs OpenRouter pinned DeepInfra fp8 (R1or)
- PX-G  R1 game 1, GLM vs DeepSeek, both on Perplexity
- PX-B  DeepSeek R2 two-game mean (R2_pplx + R2_pplx_rep2) vs the bot (R2_bot)
- PX-A  DeepSeek R2 two-game mean vs Astra high two-game mean (R2 + R2_rep2)
- PX-GB GLM R2 two-game mean vs the bot
- PX-E  DeepSeek R2 game 1, low vs high
- PX-E2, PX-E3  DeepSeek R2 game 1, high vs medium and xhigh vs high; PX-E2b, PX-E3b the same on two-game means
- PX-L  DeepSeek R2 game 1, reasoning tokens per call by effort (per-map medians, token counts only)
- D     the other DeepSeek R2 effort comparisons of results/packet/effort_lines.json (descriptive, no label)
Descriptive: levels, arrivals, outcomes, output and reasoning tokens per call, seconds per call, rate-limit waits, invalid moves."""
import glob
import io
import json
import math
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).parent))
with redirect_stdout(io.StringIO()):
    import readout_r2_codex as C

D = C.D
R1, R2 = set(C.R1), set(C.R2)
DS, GL = "perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash"
DS_OR = "deepseek/deepseek-v4.1-flash"
PB, OB = "perplexity_api", "openrouter_api"


def arm(sub, model, think, seeds, backend):
    return C.per_seed(C.rows(sub, model, think, seeds=seeds, backend=backend))


def two(model, seeds):
    return C.per_seed(C.rows("R2_pplx", model, "high", seeds=seeds, backend=PB), C.rows("R2_pplx_rep2", model, "high", seeds=seeds, backend=PB))


def bot():
    b = {}
    for l in open(D / "R2_bot/summary.jsonl"):
        if l.strip():
            r = json.loads(l)
            b[r["seed"]] = [{"norm": r["haul"] / C.A.UB[str(r["seed"])[:7]], "haul": r["haul"]}]
    return b


def calls(sub, backend, model, games, think="high"):
    """Per-call stats over the selected games' call logs. The effort is in the filename."""
    out = dict(n=0, tout=[], treason=[], dt=[], waited=0, invalid=0, rchars=[])
    for s in games:
        pat = str(D / sub / f"{backend}_{model.replace('/', '_')}_{think}_{s}_fog_dh03.calls.jsonl")
        for f in glob.glob(pat):
            for l in open(f, errors="replace"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                m = r.get("meta") or {}
                u = m.get("usage") or {}
                out["n"] += 1
                out["invalid"] += not r.get("valid", True)
                out["dt"].append(r.get("dt") or 0)
                out["waited"] += m.get("rate_waited_s") or 0
                if u.get("output_tokens") is not None:
                    out["tout"].append(u["output_tokens"])
                if u.get("reasoning_output_tokens") is not None:
                    out["treason"].append(u["reasoning_output_tokens"])
                if m.get("reasoning_chars") is not None:
                    out["rchars"].append(m["reasoning_chars"])
    return out


def describe(lab, d, sub=None, backend=None, model=None, think="high"):
    C.level(lab, d)
    g = [x for v in d.values() for x in v if "outcome" in x]
    if g:
        print(f"  {'':40s} outcomes {dict(Counter(x['outcome'] for x in g))}")
    if sub:
        st = calls(sub, backend, model, list(d), think)
        if st["n"]:
            print(f"  {'':40s} calls {st['n']}, invalid {st['invalid']} ({100 * st['invalid'] / st['n']:.1f}%), "
                  f"median output tokens/call {median(st['tout']):,.0f}, median reasoning tokens/call {median(st['treason']) if st['treason'] else float('nan'):,.0f}, "
                  f"median s/call {median(st['dt']):.0f}, rate-limit waits {st['waited'] / 3600:.1f} h"
                  + (f", reasoning text kept on {sum(c > 0 for c in st['rchars'])} calls" if st["rchars"] else ""))


want = set(a.upper() for a in sys.argv[1:])
LAB = {
    "S": ("Perplexity's serving scores higher", "the pinned DeepInfra serving scores higher", "no clear difference between servers"),
    "G": ("GLM 5.3 Flash beats DeepSeek V4.1 Flash", "DeepSeek V4.1 Flash beats GLM 5.3 Flash", "no clear difference"),
    "B": ("DeepSeek V4.1 Flash beats the bot", "the bot beats DeepSeek V4.1 Flash", "no clear difference from the bot"),
    "A": ("DeepSeek V4.1 Flash beats Astra", "Astra beats DeepSeek V4.1 Flash", "no clear difference from Astra"),
    "GB": ("GLM 5.3 Flash beats the bot", "the bot beats GLM 5.3 Flash", "no clear difference from the bot"),
    "E": ("more effort, better play", "less effort, better play", "no clear effect of effort"),
}


def complete(*arms, n=16, games=1):
    return all(len([s for s, v in a.items() if len(v) >= games]) >= n for a in arms)


ds1 = arm("R1pplx", DS, "high", R1, PB)
or1 = arm("R1or", DS_OR, "high", R1, OB)
gl1 = arm("R1pplx", GL, "high", R1, PB)
print("=== R1, game 1")
describe("DeepSeek V4.1 Flash, Perplexity", ds1, "R1pplx", PB, DS)
describe("DeepSeek V4.1 Flash, OpenRouter DeepInfra fp8", or1, "R1or", OB, DS_OR)
describe("GLM 5.3 Flash, Perplexity", gl1, "R1pplx", PB, GL)
print("=== Readings")
if (not want and complete(ds1, or1)) or "S" in want:
    C.reading("PX-S serving: Perplexity vs DeepInfra (DeepSeek, R1 g1)", ds1, or1, LAB["S"])
if (not want and complete(ds1, gl1)) or "G" in want:
    C.reading("PX-G GLM vs DeepSeek (Perplexity, R1 g1)", gl1, ds1, LAB["G"])
ds2, gl2 = two(DS, R2), two(GL, R2)
as2 = C.per_seed(C.rows("R2", C.AS, seeds=R2, backend="codex"), C.rows("R2_rep2", C.AS, seeds=R2, backend="codex"))
dlow = arm("R2_pplx", DS, "low", R2, PB)
dhi1 = arm("R2_pplx", DS, "high", R2, PB)
if (not want and complete(ds2, games=2)) or "B" in want:
    C.reading("PX-B DeepSeek R2 two-game vs the bot", ds2, bot(), LAB["B"])
if (not want and complete(ds2, games=2)) or "A" in want:
    C.reading("PX-A DeepSeek R2 two-game vs Astra high two-game", ds2, as2, LAB["A"])
if (not want and complete(gl2, games=2)) or "GB" in want:
    C.reading("PX-GB GLM R2 two-game vs the bot", gl2, bot(), LAB["GB"])
if (not want and complete(dlow, dhi1)) or "E" in want:
    C.reading("PX-E DeepSeek R2 game 1, high vs low", dhi1, dlow, LAB["E"])
# DeepSeek medium and xhigh on R2: the same code and rule as PX-E.
dmed = arm("R2_pplx", DS, "medium", R2, PB)
dxh = arm("R2_pplx", DS, "xhigh", R2, PB)


def two_t(think):
    return C.per_seed(C.rows("R2_pplx", DS, think, seeds=R2, backend=PB), C.rows("R2_pplx_rep2", DS, think, seeds=R2, backend=PB))


dhi2, dmed2, dxh2 = two_t("high"), two_t("medium"), two_t("xhigh")
if (not want and complete(dhi1, dmed)) or "E2" in want:
    C.reading("PX-E2 DeepSeek R2 game 1, high vs medium", dhi1, dmed, LAB["E"])
if (not want and complete(dxh, dhi1)) or "E3" in want:
    C.reading("PX-E3 DeepSeek R2 game 1, xhigh vs high", dxh, dhi1, LAB["E"])
if (not want and complete(dhi2, dmed2, games=2)) or "E2B" in want:
    C.reading("PX-E2b DeepSeek R2 two-game, high vs medium", dhi2, dmed2, LAB["E"])
if (not want and complete(dxh2, dhi2, games=2)) or "E3B" in want:
    C.reading("PX-E3b DeepSeek R2 two-game, xhigh vs high", dxh2, dhi2, LAB["E"])


def px_l(name, a, b, hi, lo):
    """PX-L: per-map median reasoning tokens per call (token counts only), two-sided sign test over maps."""
    common = sorted(set(a) & set(b)); w = sum(a[s] > b[s] for s in common); l = sum(a[s] < b[s] for s in common); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    lab = ("not enough games" if len(common) < 12 else (f"{hi} reasons longer than {lo}" if w > l else f"{lo} reasons longer than {hi}")
           if p < 0.05 else "no clear difference in reasoning length")
    print(f"  {name}: {len(common)} maps; {hi} longer on {w}, shorter on {l}, ties {len(common) - n}; p = {p:.3f}; "
          f"median over maps {hi} {median(a[s] for s in common):,.0f}, {lo} {median(b[s] for s in common):,.0f}\n    label: \"{lab}\"")


def rmed(games, think):
    out = {}
    for s in games:
        st = calls("R2_pplx", PB, DS, [s], think)
        if st["treason"]:
            out[s] = median(st["treason"])
    return out


if (not want and complete(dmed, dxh)) or "L" in want:
    L1 = {t: rmed(g, t) for t, g in (("low", dlow), ("medium", dmed), ("high", dhi1), ("xhigh", dxh))}
    px_l("PX-L xhigh vs high (game 1, reasoning tokens per call)", L1["xhigh"], L1["high"], "xhigh", "high")
    px_l("PX-L medium vs low (game 1)", L1["medium"], L1["low"], "medium", "low")
    px_l("PX-L high vs medium (game 1)", L1["high"], L1["medium"], "high", "medium")
if (not want and complete(dlow, dmed, dhi1, dxh) and complete(dmed2, dhi2, dxh2, games=2)) or "D" in want:
    print("=== DeepSeek R2 effort, the other comparisons (descriptive: per-map Haul/UB, two-sided sign test over maps)")
    for name, a, b in (("game 1, medium vs low", dmed, dlow), ("game 1, xhigh vs low", dxh, dlow),
                       ("game 1, xhigh vs medium", dxh, dmed), ("two-game, xhigh vs medium", dxh2, dmed2),
                       ("medium two-game vs low game 1", dmed2, dlow), ("high two-game vs low game 1", dhi2, dlow),
                       ("xhigh two-game vs low game 1", dxh2, dlow)):
        s = C.sign(C.avg(a), C.avg(b))
        print(f"  {name}: {s['n']} maps; wins {s['w']}, losses {s['l']}, ties {s['t']}; p = {s['p']:.4f}; "
              f"mean diff {s['diff']:+.3f} (95% CI {s['lo']:+.3f} to {s['hi']:+.3f})")
print("=== R2 so far (descriptive)")
describe("DeepSeek R2 (games so far; call stats game 1)", ds2, "R2_pplx", PB, DS)
describe("GLM R2 (games so far; call stats game 1)", gl2, "R2_pplx", PB, GL)
describe("DeepSeek R2 game 1, high", dhi1, "R2_pplx", PB, DS)
describe("DeepSeek R2 game 1, low", dlow, "R2_pplx", PB, DS, "low")
describe("DeepSeek R2 game 1, medium", dmed, "R2_pplx", PB, DS, "medium")
describe("DeepSeek R2 game 1, xhigh", dxh, "R2_pplx", PB, DS, "xhigh")
describe("DeepSeek R2 two-game, medium (call stats game 1)", dmed2, "R2_pplx", PB, DS, "medium")
describe("DeepSeek R2 two-game, xhigh (call stats game 1)", dxh2, "R2_pplx", PB, DS, "xhigh")
describe("DeepSeek R2 two-game, high (call stats game 1)", dhi2, "R2_pplx", PB, DS)
