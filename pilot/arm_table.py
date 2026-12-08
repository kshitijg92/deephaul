"""Readout for any set of R1 arms named on the command line (effort sweep, API arms, OpenRouter arms; descriptive
measures, plus the paired sign test between two arms).

usage: arm_table.py PILOTDIR LABEL=SUBDIR:BACKEND:MODEL:THINK[:HINT] [...] [--sign LABEL_A,LABEL_B] [--bot]
  HINT: the hint stem (for example fullclock1); omitted = no hint.
  One game per seed: the last summary row for (backend, model, think), fog, no hint, rules dh-0.3, quota stops left out.
  Backend failures are left out and listed: the game ended on 10
  consecutive invalid calls (outcome invalid_streak) with 5 or more empty or "API Error" replies; in API arms an empty
  reply whose stop reason is max_tokens, length or refusal is the model's own and does not count. "budget stops" and
  "refusals" are reported per arm.
  "lost/game" counts calls whose request failed in transport (the provider returned an error; the model never answered),
  which the runner scores as empty replies; it is shown so that provider trouble outside that rule stays visible.
  $/game: the cost the API reported per call (meta.usd) when present; otherwise, for the Codex CLI, the API-equivalent
  cost at list price (PRICE below).
  --sign A,B: two-sided sign test on Haul over seeds both arms have; ties dropped."""
import json, sys
from collections import Counter
from math import comb, sqrt
from pathlib import Path

import v1_table as V

UB = {"1446832": 38706, "3341847": 35285, "3554643": 4205, "4778693": 14094, "4888384": 48943, "4907329": 33362,
      "5255933": 21503, "5327315": 16133, "5365399": 44856, "5441413": 6982, "5584400": 46933, "6512461": 19677,
      "6586889": 23763, "7225987": 30824, "7232494": 7306, "9052160": 7060}   # UB_market (pilot/compute_ub.py r1 recomputes these)
for _prefix, _bound in json.loads(Path(__file__).with_name("ub_r2.json").read_text()).items():
    UB.setdefault(_prefix, _bound)
# $ per million at list price: (uncached input, cache write, cache read, output)
PRICE = {"gpt-6.2-astra": (8.0, 8.0, 0.40, 40.0), "claude-opus-5-5": (4.0, 5.0, 0.20, 20.0),
         "claude-fable-5-2": (8.0, 10.0, 0.20, 40.0)}


def rows(d, sub, backend, model, think, hint=None):
    last = {}
    for l in open(d / sub / "summary.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        if (r["backend"], r["model"], r.get("think")) == (backend, model, think) and r.get("variant") == "fog" \
                and (r.get("hint") or None) == (hint or None) and r.get("rules_version") == "dh-0.3" and r["seed"] in V.SEEDS \
                and not str(r["outcome"]).startswith("quota_stop"):
            last[r["seed"]] = r
    return last


def game(d, sub, r):
    calls = [json.loads(l) for l in open(d / sub / f"{r['tag']}.calls.jsonl") if l.strip()]
    usd = tout = treas = tin = 0.0
    lost = empty = refusals = budget = 0
    for c in calls:
        m = c.get("meta") or {}
        u = m.get("usage") or {}
        if m.get("transport_error"):
            lost += 1
        sr = m.get("stop_reason") or m.get("finish_reason")
        refused = bool(m.get("refusal")) or sr == "refusal"
        if not c.get("valid") and refused:
            refusals += 1
        elif not c.get("valid") and not str(c.get("raw") or "").strip() and sr in ("max_tokens", "length"):
            budget += 1
        elif not c.get("valid") and (not str(c.get("raw") or "").strip() or str(c.get("raw")).startswith("API Error")):
            empty += 1
        if m.get("usd") is not None:
            usd += m["usd"]
        elif r["model"] in PRICE and u:
            pu, pw, pr, po = PRICE[r["model"]]
            if "cached_input_tokens" in u:   # Codex: input_tokens includes the cached part
                i, cr = u.get("input_tokens") or 0, u.get("cached_input_tokens") or 0
                usd += ((i - cr) * pu + cr * pr) / 1e6
            else:   # Claude CLI: three disjoint input counts
                usd += ((u.get("input_tokens") or 0) * pu + (u.get("cache_creation_input_tokens") or 0) * pw
                        + (u.get("cache_read_input_tokens") or 0) * pr) / 1e6
            usd += (u.get("output_tokens") or 0) * po / 1e6
        tin += (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
        tout += u.get("output_tokens") or 0
        treas += u.get("reasoning_output_tokens") or 0
    return dict(seed=r["seed"], outcome=r["outcome"], haul=r["haul"], norm=r["haul"] / UB[str(r["seed"])[:7]],
                calls=len(calls), invalid=sum(1 for c in calls if not c.get("valid")), lost=lost, empty=empty, refusals=refusals, budget=budget,
                backend_failure=r["outcome"] == "invalid_streak" and empty >= 5,
                wall=sum(c.get("dt") or 0 for c in calls), usd=usd, tin=tin, tout=tout, treas=treas,
                clock=(3000 - r["ticks"]) / 3000 if r["outcome"] == "arrived" else None)


def ms(x):
    n = len(x)
    if not n:
        return float("nan"), float("nan")
    m = sum(x) / n
    return m, (sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else float("nan"))


def sign(A, B):
    a = {g["seed"]: g["haul"] for g in A}; b = {g["seed"]: g["haul"] for g in B}
    common = sorted(set(a) & set(b))
    wa = sum(a[s] > b[s] for s in common); wb = sum(b[s] > a[s] for s in common); n = wa + wb
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(wa, wb) + 1)) / 2 ** n) if n else 1.0
    return len(common), wa, wb, len(common) - n, p


def main():
    d = Path(sys.argv[1]); specs, pair, bot = [], None, False
    args = sys.argv[2:]
    while args:
        a = args.pop(0)
        if a == "--sign":
            pair = args.pop(0).split(",")
        elif a == "--bot":
            bot = True
        else:
            lab, spec = a.split("=", 1)
            f = spec.split(":")
            specs.append((lab, f[0], f[1], f[2], f[3], f[4] if len(f) > 4 else None))
    G, failed = {}, {}
    for lab, sub, backend, model, think, hint in specs:
        gs = [game(d, sub, r) for r in rows(d, sub, backend, model, think, hint).values()]
        failed[lab] = [g for g in gs if g["backend_failure"]]
        G[lab] = [g for g in gs if not g["backend_failure"]]
    w = max(len(l) for l in G) + 1
    print(f"{'arm':{w}s} {'n':>2s} {'arrived':>7s} {'mean Haul':>16s} {'Haul/UB_market':>15s} {'calls':>5s} {'invalid':>7s} {'lost':>5s} "
          f"{'min/game':>8s} {'out tok/game':>12s} {'reas tok/game':>13s} {'$/game':>7s} {'clock left at arrival':>22s}  outcomes")
    for lab, E in G.items():
        n = len(E)
        if not n:
            print(f"{lab:{w}s}  0"); continue
        h, hs = ms([e["haul"] for e in E]); r, rs = ms([e["norm"] for e in E])
        cl = sorted(e["clock"] for e in E if e["clock"] is not None)
        cls = f"{sum(cl) / len(cl):.0%} (median {cl[len(cl) // 2]:.0%})" if cl else "-"
        oc = ", ".join(f"{k} {v}" for k, v in Counter(e["outcome"] for e in E).most_common())
        reas = f"{sum(e['treas'] for e in E) / n:13,.0f}" if any(e["treas"] for e in E) else f"{'-':>13s}"
        print(f"{lab:{w}s} {n:2d} {sum(e['outcome'] == 'arrived' for e in E):7d} {h:8,.0f} ± {hs:5,.0f} {r:6.3f} ± {rs:5.3f} "
              f"{sum(e['calls'] for e in E) / n:5.0f} {sum(e['invalid'] for e in E) / n:7.1f} {sum(e['lost'] for e in E) / n:5.1f} {sum(e['wall'] for e in E) / n / 60:8.1f} "
              f"{sum(e['tout'] for e in E) / n:12,.0f} {reas} {sum(e['usd'] for e in E) / n:7.2f} {cls:>22s}  {oc}")
    print("$/game: reported API cost, or list-price equivalent for the Codex CLI. "
          "Output tokens include reasoning tokens (counted, never read). min/game: sum of per-call latency.\n"
          "invalid and lost: per game (lost = transport failures, also counted in invalid).")
    for lab, E in G.items():
        if any(e["refusals"] or e["budget"] for e in E):
            print(f"{lab}: empty replies with the output budget spent (max_tokens/length) {sum(e['budget'] for e in E)}, "
                  f"refusals {sum(e['refusals'] for e in E)} (model behaviour; games scored as played)")
    for lab, F in failed.items():
        if F:
            print(f"left out as backend failures, {lab}: " + ", ".join(f"{g['seed']} ({g['empty']} empty or API Error, {g['lost']} transport-lost, of {g['calls']} calls)" for g in F))
    if pair:
        n, wa, wb, ties, p = sign(G[pair[0]], G[pair[1]])
        print(f"\nSIGN TEST {pair[0]} vs {pair[1]} on Haul: {n} paired seeds; {pair[0]} wins {wa}, {pair[1]} wins {wb}, "
              f"ties {ties}; two-sided p = {p:.3f}")
        spec = {lab: (model, think) for lab, sub, backend, model, think, hint in specs}
        if spec[pair[0]][0] == spec[pair[1]][0]:   # same model, two efforts
            lab = ("more effort, better play" if wa > wb else "less effort, better play") if p < 0.05 else "no clear effect of effort"
            print(f"   effort label ({pair[0]} = {spec[pair[0]][1]}, {pair[1]} = {spec[pair[1]][1]}): \"{lab}\"")
    if bot and (d / "R1exp_v03" / "summary.jsonl").exists():
        B = [json.loads(l) for l in open(d / "R1exp_v03" / "summary.jsonl") if l.strip()]
        B = [r for r in B if r["backend"] == "expert" and r.get("variant") == "fog" and r["seed"] in V.SEEDS]
        r_, rs = ms([r["haul"] / UB[str(r["seed"])[:7]] for r in B])
        print(f"reference: scripted bot, dh-0.3, {len(B)} games, arrived {sum(r['outcome'] == 'arrived' for r in B)}, "
              f"Haul/UB_market {r_:.3f} ± {rs:.3f}")


if __name__ == "__main__":
    main()
