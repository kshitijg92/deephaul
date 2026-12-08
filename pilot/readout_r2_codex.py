"""Codex R2 readouts: R2-E1, R2-E2, pooled xhigh vs high (R1 + R2), R2-G, R2-SX, plus the
descriptive R2 effort curve. Row selection, per-seed means and the sign test are copied from readout_nov30.py:17-73;
per-game metrics come from arm_table.game. Rules applied:
- R2-E1, R2-E2 on game 1.
- R2-G, R2-SX on two-game means where both arms have two games.
- Pooled: R1 two-game means (xhigh: R1v03_effort + _rep2; high: R1v03 + R1v03_rep2/R1cli_repeat) and R2 game 1.
- Labels need p < 0.05 (two-sided sign test); a reading needs at least 12 paired seeds.
usage: readout_r2_codex.py"""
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
AS = "gpt-6.2-astra"


def rows(sub, model, think="high", hint=None, seeds=None, backend=None):   # readout_nov30.py:17-40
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
            g["ticks"] = r["ticks"]; g["row"] = r; out[s] = g
    return out


def per_seed(*games):
    seeds = set().union(*[g.keys() for g in games])
    return {s: [g[s] for g in games if s in g] for s in seeds}


def avg(d, key="norm"):
    return {s: mean(x[key] for x in v) for s, v in d.items() if v}


def sign(a, b):   # readout_nov30.py:52-60
    common = sorted(set(a) & set(b))
    w = sum(a[s] > b[s] for s in common); l = sum(a[s] < b[s] for s in common); n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    diffs = [a[s] - b[s] for s in common]
    rng = random.Random(0)
    bs = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(10000)) if diffs else [0]
    return dict(n=len(common), w=w, l=l, t=len(common) - n, p=p, diff=mean(diffs) if diffs else float("nan"), lo=bs[249], hi=bs[9749])


def fmt(lab, s):
    return (f"{lab}: {s['n']} maps; wins {s['w']}, losses {s['l']}, ties {s['t']}; p = {s['p']:.3f}; "
            f"mean diff {s['diff']:+.3f} (95% CI {s['lo']:+.3f} to {s['hi']:+.3f})")


def level(lab, games):   # games: seed -> list of game dicts
    v = list(avg(games).values()); m, se = A.ms(v) if v else (float("nan"), float("nan"))
    flat = [g for gs in games.values() for g in gs]; arr = [g for g in flat if g["row"]["outcome"] == "arrived"]
    left = [1 - g["ticks"] / 3000 for g in arr]
    print(f"  {lab:40s} maps {len(v):2d}  games {len(flat):2d}  Haul/UB {m:.3f} ± {se:.3f}  arrived {len(arr)}/{len(flat)}"
          f"  clock left at arrival {mean(left) * 100 if left else float('nan'):.0f}%")
    return m


def label(s, pos, neg, none):
    if s["n"] < 12:
        return "not enough games"
    return pos if (s["p"] < 0.05 and s["w"] > s["l"]) else neg if (s["p"] < 0.05 and s["l"] > s["w"]) else none


def reading(lab, a, b, labels):
    s = sign(avg(a), avg(b)); h = sign(avg(a, "haul"), avg(b, "haul"))
    print("  " + fmt(lab + " (Haul/UB)", s))
    print(f"    raw Haul: mean diff {h['diff']:+,.0f} (95% CI {h['lo']:+,.0f} to {h['hi']:+,.0f}); same wins/losses by construction: {h['w']}-{h['l']}")
    got = label(s, *labels); print(f"    label: \"{got}\"")
    return got


R2s = set(R2); R1s = set(R1)
low1 = per_seed(rows("R2_effort", AS, "low", seeds=R2s, backend="codex"))
xh1 = per_seed(rows("R2_effort", AS, "xhigh", seeds=R2s, backend="codex"))
hi1 = per_seed(rows("R2", AS, seeds=R2s, backend="codex"))
hi2 = per_seed(rows("R2", AS, seeds=R2s, backend="codex"), rows("R2_rep2", AS, seeds=R2s, backend="codex"))
EFF = ("more effort, better play", "less effort, better play", "no clear effect of effort")
XH = ("xhigh beats high", "high beats xhigh", "no clear difference between xhigh and high")

print("=== R2 effort curve, gpt-6.2-astra, game 1 (descriptive)")
level("low, game 1", low1); level("high, game 1", hi1); level("xhigh, game 1", xh1)
print("=== R2-E1 and R2-E2 (game 1)")
reading("R2-E1 xhigh vs low", xh1, low1, EFF)
reading("R2-E2 xhigh vs high", xh1, hi1, XH)

print("=== Pooled, secondary: xhigh vs high, R1 two-game means + R2 game 1")
r1x = per_seed(rows("R1v03_effort", AS, "xhigh", seeds=R1s, backend="codex"), rows("R1v03_effort_rep2", AS, "xhigh", seeds=R1s, backend="codex"))
rep = rows("R1cli_repeat", AS, seeds=R1s, backend="codex"); r2nd = rows("R1v03_rep2", AS, seeds=R1s, backend="codex")
overlap = sorted(set(rep) & set(r2nd)); second = {**r2nd, **rep}   # seeds 0-3 from R1cli_repeat, 4-15 from R1v03_rep2
r1h = per_seed(rows("R1v03", AS, seeds=R1s, backend="codex"), second)
print(f"  R1 high second games: {len(rep)} from R1cli_repeat, {len(r2nd)} from R1v03_rep2, overlap {len(overlap)} (R1cli_repeat wins)")
level("R1 xhigh, two-game", r1x); level("R1 high, two-game", r1h)
px = {**{("R1", s): v for s, v in r1x.items()}, **{("R2", s): v for s, v in xh1.items()}}
ph = {**{("R1", s): v for s, v in r1h.items()}, **{("R2", s): v for s, v in hi1.items()}}
s = sign(avg(px), avg(ph)); print("  " + fmt("Pooled xhigh vs high", s)); print(f"    label: \"{label(s, *XH)}\"")

print("=== R2-G: gpt-6.2-astra high vs gpt-6-astra high (two-game means)")
g6 = per_seed(rows("R2_gen", "gpt-6-astra", seeds=R2s, backend="codex"), rows("R2_gen_rep2", "gpt-6-astra", seeds=R2s, backend="codex"))
level("gpt-6.2-astra high, two-game", hi2); level("gpt-6-astra high, two-game", g6)
both = [s for s in R2 if len(hi2.get(s, [])) == 2 and len(g6.get(s, [])) == 2]; print(f"  seeds with two games in both arms: {len(both)}")
reading("R2-G 6.2-astra vs 6-astra", {s: hi2[s] for s in both}, {s: g6[s] for s in both},
        ("clear progress across Astra generations", "the older Astra plays better", "no clear difference between Astra generations"))

print("=== R2-SX: gpt-6.2-sol xhigh vs high (two-game means)")
sx = per_seed(rows("R2_effort", "gpt-6.2-sol", "xhigh", seeds=R2s, backend="codex"), rows("R2_effort_rep2", "gpt-6.2-sol", "xhigh", seeds=R2s, backend="codex"))
sh = per_seed(rows("R2", "gpt-6.2-sol", seeds=R2s, backend="codex"), rows("R2_rep2", "gpt-6.2-sol", seeds=R2s, backend="codex"))
level("gpt-6.2-sol xhigh, two-game", sx); level("gpt-6.2-sol high, two-game", sh)
both = [s for s in R2 if len(sx.get(s, [])) == 2 and len(sh.get(s, [])) == 2]; print(f"  seeds with two games in both arms: {len(both)}")
reading("R2-SX sol xhigh vs high", {s: sx[s] for s in both}, {s: sh[s] for s in both}, XH)

print("=== Descriptive only: gpt-6.2-astra game 2 at low and xhigh (not in any test)")
level("low, game 2", per_seed(rows("R2_effort_rep2", AS, "low", seeds=R2s, backend="codex")))
level("xhigh, game 2", per_seed(rows("R2_effort_rep2", AS, "xhigh", seeds=R2s, backend="codex")))
