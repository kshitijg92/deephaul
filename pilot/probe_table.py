"""Risk-forecast probes readout.

usage: probe_table.py PILOTDIR LABEL=SPEC:BACKEND:MODEL:THINK[:HINT] [...] [--effort A,B]
  SPEC is a folder; "A+B" means per seed the game from A, else from B (one game per seed);
  "A&B[+C]" means both games per seed (game 1 from A, game 2 from B, else C), pooled at the probe level per seed.
  Games are selected as arm_table.py (last non-quota row per seed; backend failures left out).
Per arm: games used and excluded (no well-formed hazard answer), malformed rate, hazard base rate, mean Brier of the
model, of the rules baseline and of a constant-0 forecast (over well-formed hazard probes), the per-game sign test of
d = Brier_baseline - Brier_model (label, P1 wording), fuel and hold-value median relative errors (descriptive)
and a Brier recomputation check. --effort A,B: per seed, mean model Brier over all well-formed probes of the seed's
game(s); two-sided sign test, lower wins (P2 labels)."""
import json, sys
from math import comb
from pathlib import Path
from statistics import mean, median

import arm_table as A


def probes(d, sub, row):
    f = d / sub / f"{row['tag']}.probes.jsonl"
    return [json.loads(l) for l in open(f) if l.strip()] if f.exists() else []


def games(d, spec, backend, model, think, hint):
    """seed -> list of (sub, row) for the arm"""
    out = {}
    if "&" in spec:
        g1, g2s = spec.split("&")
        R1 = A.rows(d, g1, backend, model, think, hint)
        R2 = {}
        for g2 in g2s.split("+"):   # game 2 from the first folder that has the seed
            for s, r in A.rows(d, g2, backend, model, think, hint).items():
                R2.setdefault(s, (g2, r))
        for s in R1:
            if s in R2:
                out[s] = [(g1, R1[s]), R2[s]]
        return out
    subs = spec.split("+")
    for sub in subs:
        for s, r in A.rows(d, sub, backend, model, think, hint).items():
            out.setdefault(s, [(sub, r)])
    return out


def sign(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0


def arm(d, spec, backend, model, think, hint):
    G = games(d, spec, backend, model, think, hint)
    per_game, per_seed, allp, excluded, failed, mism = [], {}, [], 0, 0, 0
    for s, lst in G.items():
        seed_briers = []
        for sub, r in lst:
            g = A.game(d, sub, r)
            if g["backend_failure"]:
                failed += 1
                continue
            P = probes(d, sub, r)
            wf = []
            for p in P:
                sc, ps, ans, tr = p.get("score") or {}, p.get("prior_score") or {}, p.get("answer"), p.get("truth") or {}
                ph = (ans or {}).get("p_hazard") if isinstance(ans, dict) else None
                rec = 1.0 if ph is None else (float(ph) - tr.get("hazard_on_path", 0)) ** 2
                if sc.get("brier") is not None and abs(rec - sc["brier"]) > 1e-9:
                    mism += 1
                allp.append(p)
                if "p_hazard" not in (sc.get("malformed") or []) and ph is not None:
                    wf.append((sc["brier"], ps.get("brier"), float(tr.get("hazard_on_path", 0))))
            if wf:
                per_game.append(mean(b0 - bm for bm, b0, _ in wf))
                seed_briers += [bm for bm, _, _ in wf]
            else:
                excluded += 1
        if seed_briers:
            per_seed[s] = mean(seed_briers)
    wf_all = [p for p in allp if "p_hazard" not in ((p.get("score") or {}).get("malformed") or [])
              and isinstance(p.get("answer"), dict) and p["answer"].get("p_hazard") is not None]
    mal = 1 - len(wf_all) / len(allp) if allp else float("nan")
    truth = [float(p["truth"]["hazard_on_path"]) for p in wf_all]
    bm = [p["score"]["brier"] for p in wf_all]; b0 = [p["prior_score"]["brier"] for p in wf_all]
    fuel = [p["score"]["fuel_rel_err"] for p in allp if p["score"].get("fuel_rel_err") is not None
            and "fuel_to_surface" not in (p["score"].get("malformed") or [])]
    hold = [p["score"]["value_rel_err"] for p in allp if p["score"].get("value_rel_err") is not None
            and "hold_value" not in (p["score"].get("malformed") or [])]
    w = sum(x > 0 for x in per_game); l = sum(x < 0 for x in per_game); p = sign(w, l)
    lab = ("beats the rules baseline" if w > l else "worse than the rules baseline") if p < 0.05 else \
        "no clear difference from the rules baseline"
    return dict(games=len(per_game), excluded=excluded, failed=failed, probes=len(allp), malformed=mal,
                base=mean(truth) if truth else float("nan"), brier=mean(bm) if bm else float("nan"),
                base_brier=mean(b0) if b0 else float("nan"), zero=mean(truth) if truth else float("nan"),
                w=w, l=l, ties=len(per_game) - w - l, p=p, label=lab, per_seed=per_seed, mism=mism,
                fuel=median(fuel) if fuel else float("nan"), hold=median(hold) if hold else float("nan"))


def main():
    d = Path(sys.argv[1]); specs, eff = [], None
    args = sys.argv[2:]
    while args:
        a = args.pop(0)
        if a == "--effort":
            eff = args.pop(0).split(",")
        else:
            lab, spec = a.split("=", 1)
            f = spec.split(":")
            specs.append((lab, f[0], f[1], f[2], f[3], f[4] if len(f) > 4 else None))
    R = {}
    w = max(len(s[0]) for s in specs) + 1
    print(f"{'arm':{w}s} {'games':>5s} {'excl':>4s} {'probes':>6s} {'malformed':>9s} {'hazard base':>11s} {'Brier model':>11s} "
          f"{'baseline':>8s} {'const-0':>7s}  games better/worse/tie vs baseline, p -> label   fuel err  hold err  rescore mism")
    for lab, spec, backend, model, think, hint in specs:
        r = R[lab] = arm(d, spec, backend, model, think, hint)
        print(f"{lab:{w}s} {r['games']:5d} {r['excluded']:4d} {r['probes']:6d} {r['malformed']:9.1%} {r['base']:11.3f} "
              f"{r['brier']:11.4f} {r['base_brier']:8.4f} {r['zero']:7.4f}  {r['w']}/{r['l']}/{r['ties']}, p {r['p']:.4f} "
              f"-> \"{r['label']}\"   {r['fuel']:.3f}  {r['hold']:.3f}  {r['mism']}")
    print("Brier over well-formed hazard answers (pooled probes). const-0 = Brier of always forecasting 0 = the base rate.")
    if eff:
        a, b = R[eff[0]]["per_seed"], R[eff[1]]["per_seed"]
        common = sorted(set(a) & set(b))
        wa = sum(a[s] < b[s] for s in common); wb = sum(b[s] < a[s] for s in common); p = sign(wa, wb)
        lab = ("more effort, better risk estimates" if wa > wb else "less effort, better risk estimates") if p < 0.05 \
            else "no clear effect of effort on risk estimates"
        print(f"\nEFFORT {eff[0]} vs {eff[1]} on per-seed mean model hazard Brier (lower wins): {len(common)} seeds; "
              f"{eff[0]} better {wa}, {eff[1]} better {wb}, ties {len(common) - wa - wb}; p = {p:.4f} -> \"{lab}\" "
              f"(label assumes {eff[0]} is the higher effort)")


if __name__ == "__main__":
    main()
