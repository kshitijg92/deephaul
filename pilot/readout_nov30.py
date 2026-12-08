"""Readouts for R2, the advisor arms, the ladder second games and xhigh,
and G2's Kendall tau (gpt-5.5 final at 10/16). Per-game metrics come from arm_table.game. Rows: dh-0.3, fog, not quota-stopped, not a backend failure; the last row per seed counts.
usage: readout_nov30.py"""
import json, math, random, sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).parent))
import arm_table as A

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
D = RUNS_DIR
R1 = list(A.V.SEEDS)
R2 = [int(x) for x in (D / "R2/seeds.txt").read_text().split()]


def rows(sub, model, think="high", hint=None, seeds=None, backend=None):
    last = {}
    f = D / sub / "summary.jsonl"
    if not f.exists():
        return {}
    for l in open(f):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["model"] != model or (backend and r["backend"] != backend) or r.get("think") != think:
            continue
        if r.get("variant") != "fog" or r.get("rules_version") != "dh-0.3" or (r.get("hint") or None) != hint or str(r["outcome"]).startswith("quota"):
            continue
        if seeds is not None and r["seed"] not in seeds:
            continue
        last[r["seed"]] = r
    out = {}
    for s, r in last.items():
        g = A.game(D, sub, r)
        if not g["backend_failure"]:
            g["ticks"] = r["ticks"]
            g["row"] = r
            out[s] = g
    return out


def per_seed(*games):   # mean norm (or ticks) over the available games per seed
    seeds = set().union(*[g.keys() for g in games])
    return {s: [g[s] for g in games if s in g] for s in seeds}


def avg(d, key="norm"):
    return {s: mean(x[key] for x in v) for s, v in d.items() if v}


def sign(a, b):
    common = sorted(set(a) & set(b))
    w = sum(a[s] > b[s] for s in common); l = sum(a[s] < b[s] for s in common); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    diffs = [a[s] - b[s] for s in common]
    rng = random.Random(0)
    bs = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(10000)) if diffs else [0]
    return dict(n=len(common), w=w, l=l, t=len(common) - n, p=p, diff=mean(diffs) if diffs else float("nan"),
                lo=bs[249], hi=bs[9749])


def fmt(lab, s):
    return (f"{lab}: {s['n']} maps; wins {s['w']}, losses {s['l']}, ties {s['t']}; p = {s['p']:.3f}; "
            f"mean diff {s['diff']:+.3f} (95% CI {s['lo']:+.3f} to {s['hi']:+.3f})")


def level(lab, d):
    v = list(d.values())
    m, se = A.ms(v) if v else (float("nan"), float("nan"))
    print(f"  {lab:34s} n={len(v):2d}  Haul/UB {m:.3f} ± {se:.3f}")
    return m


def kendall(xs, ys):
    c = d = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            s = (xs[i] - xs[j]) * (ys[i] - ys[j])
            c += s > 0; d += s < 0
    return (c - d) / (len(xs) * (len(xs) - 1) / 2)


print("=== R2 (16 sealed fresh maps)")
S2 = set(R2)
a1, a2 = rows("R2", "gpt-6.2-astra", seeds=S2), rows("R2_rep2", "gpt-6.2-astra", seeds=S2)
s1, s2 = rows("R2", "gpt-6.2-sol", seeds=S2), rows("R2_rep2", "gpt-6.2-sol", seeds=S2)
astra, sol = avg(per_seed(a1, a2)), avg(per_seed(s1, s2))
bot = {}
for l in open(D / "R2_bot/summary.jsonl"):
    if l.strip():
        r = json.loads(l); bot[r["seed"]] = r["haul"] / A.UB[str(r["seed"])[:7]]
for lab, g in (("Astra g1", a1), ("Astra g2", a2), ("Sol g1", s1), ("Sol g2", s2)):
    print(f"  {lab}: {len(g)} games, arrived {sum(x['outcome'] == 'arrived' for x in g.values())}")
mA = level("Astra, two-game mean", astra); level("Sol, two-game mean", sol); level("scripted bot", bot)
r21 = sign(astra, sol); print("  " + fmt("R2-1 Astra vs Sol", r21))
r22 = sign(astra, bot); print("  " + fmt("R2-2 Astra vs bot", r22))
print(f"  R2-3 Astra R2 level {mA:.3f} vs R1 0.322: {'within' if abs(mA - 0.322) <= 0.10 else 'outside'} ±0.10")

print("=== R2 factorial (Astra high; none = Astra two-game mean)")
ck, hd, bo = (rows("R2_" + h, "gpt-6.2-astra", hint=h, seeds=S2) for h in ("clock1", "hold1", "fullclock1"))
none_t = avg(per_seed(a1, a2), "ticks")
cells = {"none": astra, "clock": avg(per_seed(ck)), "hold": avg(per_seed(hd)), "both": avg(per_seed(bo))}
ticks = {"none": none_t, "clock": avg(per_seed(ck), "ticks"), "hold": avg(per_seed(hd), "ticks"), "both": avg(per_seed(bo), "ticks")}
for k, g in (("clock", ck), ("hold", hd), ("both", bo)):
    print(f"  {k}: {len(g)} games, arrived {sum(x['outcome'] == 'arrived' for x in g.values())}")
for k in cells:
    level(f"{k} (Haul/UB)", cells[k])
    print(f"  {'':34s} median ticks at termination {median(ticks[k].values()):.0f}")
common = set.intersection(*[set(v) for v in cells.values()])
f1 = {s: ((cells["hold"][s] + cells["both"][s]) - (cells["none"][s] + cells["clock"][s])) / 2 for s in common}
f2 = {s: ((ticks["clock"][s] + ticks["both"][s]) - (ticks["none"][s] + ticks["hold"][s])) / 2 for s in common}
z = {s: 0.0 for s in common}
F1 = sign(f1, z); print("  " + fmt("F1 hold-advice main effect (Haul/UB)", F1))
F2 = sign(f2, z); print("  " + fmt("F2 clock-advice main effect (ticks)", F2))
print("  " + fmt("F3 both vs none", sign(cells["both"], cells["none"])))

print("=== Advisor arms (R1; executors high; advisor gpt-6.2-astra high, 6 asks)")
S1 = set(R1)
alone = {m: avg(per_seed(rows("R1gen_cli", m, seeds=S1), rows("R1gen_cli_rep2", m, seeds=S1)))
         for m in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-5.6-sol")}
arms = {"A_sol62": "gpt-6.2-sol", "A_terra61": "gpt-6.1-terra", "A_sol56": "gpt-5.6-sol", "S_sol62": "gpt-6.2-sol"}
adv = {a: rows("R1adv_" + a, m, seeds=S1) for a, m in arms.items()}
advn = {a: avg(per_seed(g)) for a, g in adv.items()}
for a, m in arms.items():
    g = adv[a]
    print(f"  {a}: {len(g)} games, arrived {sum(x['outcome'] == 'arrived' for x in g.values())}")
    level(f"{a} advised", advn[a])
for m in alone:
    level(f"{m} alone (mean of g1, g2)", alone[m])
print("  " + fmt("V1 A_sol62 vs gpt-6.2-sol alone", sign(advn["A_sol62"], alone["gpt-6.2-sol"])))
print("  " + fmt("V2 A_sol62 vs S_sol62 (self-advice)", sign(advn["A_sol62"], advn["S_sol62"])))
print("  " + fmt("V3 A_terra61 vs terra alone", sign(advn["A_terra61"], alone["gpt-6.1-terra"])))
print("  " + fmt("V3 A_sol56 vs 5.6-sol alone", sign(advn["A_sol56"], alone["gpt-5.6-sol"])))
ASTRA = 0.322
for a, m in (("A_sol62", "gpt-6.2-sol"), ("A_terra61", "gpt-6.1-terra"), ("A_sol56", "gpt-5.6-sol")):
    x, b = mean(advn[a].values()), mean(alone[m].values())
    print(f"  V4 recovery {a}: ({x:.3f} - {b:.3f}) / ({ASTRA} - {b:.3f}) = {(x - b) / (ASTRA - b):+.2f}")
for a in arms:
    asks, firsts, all6, early = [], [], 0, []
    tin_a = tout_a = tin_e = tout_e = 0
    for s, g in adv[a].items():
        r = g["row"]; n_ask = r.get("advisor_asks", 0); asks.append(n_ask); all6 += n_ask >= 6
        af = D / ("R1adv_" + a) / f"{r['tag']}.advisor.jsonl"
        ev = [json.loads(l) for l in open(af) if l.strip()] if af.exists() else []
        calls = g["calls"]
        for e in ev:
            early.append(e["i"] <= max(1, 0.1 * calls))
            u = (e.get("meta") or {}).get("usage") or {}
            tin_a += u.get("input_tokens") or 0; tout_a += u.get("output_tokens") or 0
        if ev:
            firsts.append(ev[0]["i"])
        tin_e += g["tin"]; tout_e += g["tout"]
    print(f"  V5 {a}: asks/game mean {mean(asks):.1f} (all 6 in {all6}/{len(asks)} games); first ask at call "
          f"{median(firsts) if firsts else float('nan'):.0f} (median); share of asks in the first 10% of calls "
          f"{(sum(early) / len(early)) if early else float('nan'):.0%}")
    print(f"  V6 {a}: advisor share of input tokens {tin_a / max(1, tin_a + tin_e):.0%}, of output tokens {tout_a / max(1, tout_a + tout_e):.0%}")

print("=== Ladder: two-game means (R1, CLI, high) and Kendall tau vs release order")
ladder = [("gpt-6-astra", "2026-08-27"), ("gpt-6-sol", "2026-09-14"), ("gpt-6.1-sol", "2026-09-27"), ("gpt-6.1-terra", "2026-10-13"),
          ("gpt-6.2-astra", "2026-10-31"), ("gpt-6.2-sol", "2026-11-02")]
two = {}
for m, rel in ladder:
    if m == "gpt-6.2-astra":
        g = per_seed(rows("R1v03", m, seeds=S1, backend="codex"), rows("R1v03_rep2", m, seeds=S1, backend="codex"))
    else:
        g = per_seed(rows("R1gen_cli", m, seeds=S1), rows("R1gen_cli_rep2", m, seeds=S1))
    two[m] = mean(avg(g).values()); print(f"  {m:14s} released {rel}: two-game mean {two[m]:.3f}  ({sum(len(v) for v in g.values())} games)")
print(f"  G2-2 Kendall tau (6.x CLI ladder, two-game means vs release order): {kendall(list(range(len(ladder))), [two[m] for m, _ in ladder]):+.2f}")
g1 = [("gpt-5", "R1gen_api", "openai_api"), ("gpt-5.5", "R1gen_api", "openai_api"), ("gpt-5.6-sol", "R1gen_cli", "codex"),
      ("gpt-6-astra", "R1gen_cli", "codex"), ("gpt-6.2-astra", "R1v03", "codex")]
vals = []
for m, sub, b in g1:
    g = rows(sub, m, seeds=S1, backend=b); vals.append(mean(x["norm"] for x in g.values())); print(f"  G2 {m:14s} game 1: {len(g)} games, {vals[-1]:.3f}")
print(f"  G2 Kendall tau (game 1 vs release order): {kendall(list(range(len(g1))), vals):+.2f}")

print("=== xhigh vs high (R1, game 1 at xhigh vs the high two-game mean)")
for m in ("gpt-6-astra", "gpt-6.2-sol"):
    x = avg(per_seed(rows("R1gen_cli_xhigh", m, think="xhigh", seeds=S1)))
    h = avg(per_seed(rows("R1gen_cli", m, seeds=S1), rows("R1gen_cli_rep2", m, seeds=S1)))
    level(f"{m} xhigh", x); level(f"{m} high (two-game)", h)
    print("  " + fmt(f"E-x {m} xhigh vs high", sign(x, h)))
