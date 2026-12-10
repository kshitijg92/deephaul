#!/usr/bin/env python3
"""Build results/packet/headroom.json: how close the best recorded game on each map gets to the map's ceiling (UB_market).
Input: the public dataset's table/games.csv and table/published_table.json (the deephaul-logs dataset).
usage: python3 scripts/build_headroom.py TABLE_DIR [--out results/packet/headroom.json]"""
import csv, json, statistics as st, sys
from pathlib import Path
T = Path(sys.argv[1]); OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("results/packet/headroom.json")
rows = list(csv.DictReader(open(T / "games.csv")))
pub = json.load(open(T / "published_table.json"))
names = {}
for s in pub["setups"]:
    if s.get("display_name"): names[(s.get("round"), s.get("backend"), s.get("model"), s.get("think"), s.get("arm"))] = s["display_name"]
def player(r):
    n = names.get((r["round"], r["path"], r["model"], r["effort"], r["arm"]))
    if n: return n
    if r["path"] == "expert": return "Scripted bot"
    return f'{r["model"]} ({r["effort"]})' + (f', {r["arm"]}' if r["arm"] != "standard" else "")
SETS = {
    "standard": ("every game played with the standard setup in that round (all models, all effort levels, and the scripted bot), "
                 "not the prompt-hint experiments", lambda r: r["arm"] == "standard"),
    "any_recorded": ("every recorded game in that round, including the prompt-hint experiments (same rules, extra advice in the prompt)",
                     lambda r: True),
}
out = {"_about": ("How close the best recorded game on each map gets to that map's ceiling. The ceiling is UB_market, the upper bound "
                  "every published share divides by: computed from the whole map as if every ore chunk could be collected and sold for "
                  "free, counting only the shields every run must buy, the cargo hold, and how prices fall as you sell. No run can beat "
                  "it and none can reach it; the true best possible score lies somewhere between the best recorded game and 100%. "
                  "A game that does not reach the depot scores 0. 'standard' is the main figure; 'any_recorded' adds the prompt-hint "
                  "experiments."),
       "source": f"scripts/build_headroom.py over table/games.csv of the public DeepHaul game-log dataset (deephaul-logs) ({len(rows):,} games)",
       "rounds": []}
for rnd, label in (("R2", "Round 2"), ("R1", "Round 1")):
    block = {"round": label}
    for key, (desc, keep) in SETS.items():
        best = {}
        for r in rows:
            if r["round"] != rnd or not r["haul_over_ub"] or not keep(r): continue
            v = float(r["haul_over_ub"])
            if r["map"] not in best or v > best[r["map"]]["share"]:
                best[r["map"]] = {"map": int(r["map"]), "share": round(v, 4), "haul": int(float(r["haul"])), "ceiling": int(float(r["ub_market"])),
                                  "player": player(r), "game": int(r["game"]) if r["game"] else None}
        vals = [b["share"] for b in best.values()]
        block[key] = {"games_counted": desc, "maps": len(best), "best_share_mean": round(st.mean(vals), 4),
                      "best_share_min": min(vals), "best_share_max": max(vals),
                      "per_map": sorted(best.values(), key=lambda b: b["map"])}
    out["rounds"].append(block)
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
for b in out["rounds"]:
    print(b["round"], {k: (b[k]["maps"], b[k]["best_share_mean"], b[k]["best_share_min"], b[k]["best_share_max"]) for k in SETS})
