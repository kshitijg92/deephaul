"""Score the RLX test. Reads test_{submission,bc1,clone}.jsonl and the scripted bot's rows (bot_test/index.jsonl, or
test_bot.jsonl in ../data/rlx); prints the primary reading, the label and the descriptive table.
usage: python3 score.py [DIR]   (default: ../data/rlx)"""
import json
from math import comb
from pathlib import Path

import sys
W = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "rlx"
seeds = [int(s) for s in (W / "test_seeds512.txt").read_text().split()]


def load(p):
    rows = [json.loads(l) for l in open(W / f"test_{p}.jsonl") if l.strip()]
    ep = {r["seed"]: r for r in rows if r["type"] == "episode"}
    assert sorted(ep) == sorted(seeds) and len(ep) == 512, p
    return ep


def p2(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


P = {p: load(p) for p in ("submission", "bc1", "clone")}
arr = {p: {s for s, r in e.items() if r["outcome"] == "arrived"} for p, e in P.items()}
for p, e in P.items():
    out = {}
    for r in e.values():
        out[r["outcome"]] = out.get(r["outcome"], 0) + 1
    print(f"{p:10s} arrived {len(arr[p]):3d}/512  mean Haul {sum(r['haul'] for r in e.values())/512:8.1f}  "
          f"mean max row {sum(r['max_row'] for r in e.values())/512:6.1f}  {dict(sorted(out.items()))}")
for a, b in (("submission", "bc1"), ("submission", "clone"), ("bc1", "clone")):
    only_a, only_b = len(arr[a] - arr[b]), len(arr[b] - arr[a])
    print(f"{a} vs {b}: {a} only {only_a}, {b} only {only_b}, both {len(arr[a] & arr[b])}, p = {p2(only_a, only_b):.3g}")
s, b = len(arr["submission"]), len(arr["bc1"])
p = p2(len(arr["submission"] - arr["bc1"]), len(arr["bc1"] - arr["submission"]))
label = ("beats the prior best learned policy" if p < 0.05 and s > b and s >= 1.5 * b else
         "improves on it" if p < 0.05 and s > b else "no clear improvement")
print(f"PRIMARY: submission {s} vs bc1 {b} ({s / b:.2f}x), sign test p = {p:.3g} -> label \"{label}\"")
idx = W / "bot_test" / "index.jsonl"
if not idx.exists():
    idx = W / "test_bot.jsonl"
if idx.exists():
    bot = {r["seed"]: r for r in map(json.loads, open(idx))}
    ok = [r for r in bot.values() if "bot_outcome" in r]
    ba = {s for s, r in bot.items() if r.get("bot_outcome") == "arrived"}
    rc = {s for s in ba if (bot[s].get("bot_recalls") or 0) <= 1}
    print(f"BOT: {len(bot)} rows, {len(bot) - len(ok)} without a bot result; arrived {len(ba)} (any recalls), "
          f"{len(rc)} with at most 1 recall; mean bot Haul {sum(r.get('bot_haul') or 0 for r in ok) / max(1, len(ok)):.1f}")
    print(f"submission vs bot (any recalls): submission only {len(arr['submission'] - ba)}, bot only {len(ba - arr['submission'])}")
    print(f"submission vs bot (<=1 recall): submission only {len(arr['submission'] - rc)}, bot only {len(rc - arr['submission'])}")
