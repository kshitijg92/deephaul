"""Recompute every number in this study's README tables from the files in data/, and optionally re-play bots.

usage: python studies/bot_writing/recheck.py              # tables, checks, and a comparison with README.md
       python studies/bot_writing/recheck.py --replay 3   # also re-play 3 bots on 2 Round 2 maps each (needs bubblewrap)

Inputs: data/*.jsonl (one row per game), data/sessions.csv, bots/*/policy.py, and from the repository
results/published_table.json (UB_market per map, and the leaderboard rows of the models playing live).
Exit code 0 when every table line printed is in README.md and every check passes.
"""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"

LIVE = {  # author model -> leaderboard setup (Round 2, high effort, no hint)
    "Claude Fable 5.2": "Claude Fable 5.2 · high · Claude CLI",
    "Claude Opus 5.5": "Claude Opus 5.5 · high · Claude CLI",
    "Claude Sonnet 5.5": "Claude Sonnet 5.5 · high · Claude CLI",
    "GPT-6.2 Astra": "GPT-6.2 Astra · high · Codex CLI",
    "GPT-6.2 Sol": "GPT-6.2 Sol · high · Codex CLI",
    "DeepSeek V4.1 Flash": "perplexity/deepseek-v4.1-flash · high · Perplexity API",
}
REPLAY_BOTS = ["codex_sol_a", "deepseek41f_clocktool_e", "fable52_clocktool_b", "codex_astra_20m", "opus55_clocktool_a"]
SAME = ("outcome", "haul", "ticks", "calls", "stall_at", "recalls_used", "receipt_errors")


def load(name):
    return [json.loads(line) for line in open(DATA / name)]


def ms(xs):
    n = len(xs)
    m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else 0.0
    return m, se


def f3(m, se):
    return f"{m:.3f} ± {se:.3f}"


def fh(m, se):
    return f"{m:,.0f} ± {se:,.0f}"


def by_label(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["label"]].append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=0, help="re-play this many bots (up to 5) on 2 Round 2 maps each")
    a = ap.parse_args()

    pub = json.loads((ROOT / "results" / "published_table.json").read_text())
    ub = {rnd: {m["seed"]: m["ub_market"] for m in pub["map_sets"][rnd]} for rnd in ("R1", "R2")}
    live = {s["display_name"]: s for s in pub["setups"] if s["round"] == "R2"}
    sessions = list(csv.DictReader(open(DATA / "sessions.csv")))
    labels = [s["label"] for s in sessions]
    b = by_label(load("b_r2.jsonl"))
    r1 = by_label(load("a_r1.jsonl"))
    bot = [r for r in load("scripted_bot.jsonl") if r["config"] == "acceptance"]
    bot_b = {str(r["seed"]): r for r in bot if r["mode"] == "b_r2"}
    bot_r1 = [r for r in bot if r["mode"] == "a_r1"]
    checks = []
    lines = []

    def check(name, ok):
        checks.append((name, ok))

    # every Round 2 row carries the published UB of its map
    rows_ub = [r for rs in b.values() for r in rs]
    check("every Round 2 row's UB equals results/published_table.json",
          all(r["ub"] == ub["R2"][str(r["seed"])] and abs(r["norm"] - r["haul"] / r["ub"]) < 1e-12 for r in rows_ub))
    check("16 Round 2 maps and 16 R1 maps for every bot",
          all(len(b[x]) == 16 and len(r1[x]) == 16 for x in labels + ["starter"]))

    def stats(label):
        g = b[label]
        norm = [r["norm"] for r in g]
        stall = [0.0 if r["stall_at"] is not None else r["norm"] for r in g]
        h1 = [r["haul"] for r in r1[label]]
        s = dict(b=ms(norm), b_arr=sum(r["outcome"] == "arrived" for r in g),
                 b_haul=sum(r["haul"] for r in g) / 16,
                 stall=ms(stall), stall_arr=sum(r["outcome"] == "arrived" and r["stall_at"] is None for r in g),
                 r1=ms(h1), r1_arr=sum(r["outcome"] == "arrived" for r in r1[label]),
                 refused=sum(r["receipt_errors"].get("recall_limit", 0) for r in g))
        w = sum(r["haul"] > bot_b[str(r["seed"])]["haul"] for r in g)
        l_ = sum(r["haul"] < bot_b[str(r["seed"])]["haul"] for r in g)
        s["vs_bot"] = (w, l_)
        return s

    lines.append("| Author model | Bot | Condition | Minutes worked | Round 2: Haul ÷ UB | Arrived | With stall rule | "
                 "Refused recalls | vs scripted bot (W/L) | R1, dh-0.2.1: mean Haul | Arrived |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    S = {}
    for s in sessions:
        x = S[s["label"]] = stats(s["label"])
        lines.append(f"| {s['author']} | `{s['label']}` | {s['condition']} | {float(s['minutes_worked']):.1f} of {s['budget_min']} | "
                     f"{f3(*x['b'])} | {x['b_arr']} | {f3(*x['stall'])} | {x['refused']:,} | {x['vs_bot'][0]} / {x['vs_bot'][1]} | "
                     f"{fh(*x['r1'])} | {x['r1_arr']} |")
    x = stats("starter")
    lines.append(f"| reference | starter bot, untouched | – | – | {f3(*x['b'])} | {x['b_arr']} | {f3(*x['stall'])} | {x['refused']} | "
                 f"{x['vs_bot'][0]} / {x['vs_bot'][1]} | {fh(*x['r1'])} | {x['r1_arr']} |")
    bn = [bot_b[k]["haul"] / ub["R2"][k] for k in bot_b]
    bh = [r["haul"] for r in bot_r1]
    lines.append(f"| reference | scripted bot | – | – | {f3(*ms(bn))} | {sum(r['outcome'] == 'arrived' for r in bot_b.values())} | "
                 f"{f3(*ms(bn))} | – | – | {fh(*ms(bh))} | {sum(r['outcome'] == 'arrived' for r in bot_r1)} |")
    lines.append("")

    # per author model: best bot and mean bot on Round 2
    lines.append("| Author model | Bots | Best bot on Round 2 | Mean bot on Round 2 | Same model playing live (Round 2) |")
    lines.append("|---|---:|---|---:|---:|")
    order, mean_of = [], {}
    for s in sessions:
        if s["author"] not in order:
            order.append(s["author"])
    for author in order:
        mine = [s["label"] for s in sessions if s["author"] == author]
        best = max(mine, key=lambda k: S[k]["b"][0])
        per_map = defaultdict(list)
        for k in mine:
            for r in b[k]:
                per_map[r["seed"]].append(r["norm"])
        mean_bot = ms([sum(v) / len(v) for v in per_map.values()])
        mean_of[author] = mean_bot[0]
        lv = live.get(LIVE.get(author, ""), None)
        lv_s = (f"{f3(lv['haul_over_ub']['mean'], lv['haul_over_ub']['se'])} ({lv['n_arrived']} of {lv['n_games']} arrived)"
                if lv else "not on the leaderboard")
        lines.append(f"| {author} | {len(mine)} | `{best}` {f3(*S[best]['b'])}, {S[best]['b_arr']} of 16 | {f3(*mean_bot)} | {lv_s} |")
    lines.append("")

    # consistency checks over the included rows
    def same_rows(x, y):
        kx = {(r["label"], r["seed"]): r for r in x}
        ky = {(r["label"], r["seed"]): r for r in y}
        keys = set(kx) & set(ky)
        n = sum(all(kx[k].get(f) == ky[k].get(f) for f in ("outcome", "haul", "ticks", "calls")) for k in keys)
        bots = {lab for lab, _ in kx}
        return n, len(kx), f"{len(bots - {'starter'})} bots and the starter" if "starter" in bots else f"{len(bots)} bots"

    rep = same_rows(load("b_r2.jsonl"), load("b_r2_rep2.jsonl"))
    nat = same_rows(load("b_r2.jsonl"), load("b_r2_native.jsonl"))
    brg = same_rows(load("a_r1.jsonl"), load("bridge_r1.jsonl"))
    lines.append(f"Round 2 played a second time, identical games: {rep[0]} of {rep[1]} ({rep[2]})")
    lines.append(f"Round 2 with the other adapter (dh-0.3 wire format and library), identical games: {nat[0]} of {nat[1]} ({nat[2]})")
    lines.append(f"R1 on the dh-0.3 engine with rules dh-0.2.1 against the original scorer, identical games: {brg[0]} of {brg[1]} ({brg[2]})")
    stalled = [r for rs in b.values() for r in rs if r["stall_at"] is not None and r["label"] != "starter"]
    lines.append(f"Bot games the stall rule would have ended: {len(stalled)}; of those, arrived when left to run: "
                 f"{sum(r['outcome'] == 'arrived' for r in stalled)}")
    above = [k for k in labels if S[k]["b"][0] > ms(bn)[0]]
    lines.append(f"Bots with a Round 2 mean above the scripted bot's {ms(bn)[0]:.3f}: {len(above)} of {len(labels)}")
    for k in labels:
        if S[k]["b_arr"] == 0:
            oc = Counter(r["outcome"] for r in b[k])
            lines.append(f"`{k}` on Round 2, no arrival: " + ", ".join(f"{o} {n}" for o, n in sorted(oc.items())))
    for k in labels:
        if S[k]["refused"] >= 1000:
            cap = sum(r["outcome"] == "call_cap" for r in b[k])
            lines.append(f"`{k}`: {S[k]['refused']:,} refused recall purchases on Round 2; {cap} of 16 games ended at the 400-call cap")
    changed = [k for k in labels if abs(S[k]["stall"][0] - S[k]["b"][0]) > 1e-12]
    lines.append("Scores changed by the stall rule: " + "; ".join(f"`{k}` {S[k]['b'][0]:.3f} to {S[k]['stall'][0]:.3f}" for k in changed))
    for author in order:
        lv = live.get(LIVE.get(author, ""), None)
        if lv:
            mine = [s["label"] for s in sessions if s["author"] == author]
            best = max(S[k]["b"][0] for k in mine)
            lines.append(f"{author}: best bot {'above' if best > lv['haul_over_ub']['mean'] else 'below'} live play, "
                         f"mean bot {'above' if mean_of[author] > lv['haul_over_ub']['mean'] else 'below'} live play")
    errs = sum(r["runner_errors"] for rs in b.values() for r in rs)
    lines.append(f"Bot crashes inside act() over all Round 2 games: {errs}")
    check("second play identical", rep[0] == rep[1])
    check("other adapter identical", nat[0] == nat[1])
    check("R1 bridge identical", brg[0] == brg[1])
    for s in sessions:
        p = HERE / "bots" / s["label"] / "policy.py"
        check(f"bots/{s['label']}/policy.py is the scored file (sha256)",
              hashlib.sha256(p.read_bytes()).hexdigest() == s["policy_sha256"])

    print("\n".join(lines))

    if a.replay:
        print()
        for label in REPLAY_BOTS[:a.replay]:
            seeds = [r["seed"] for r in b[label][:2]]
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [sys.executable, "-B", str(HERE / "score" / "play_bot.py"), str(HERE / "bots" / label), tmp, label,
                       "--root", str(ROOT), "--rules", "dh-0.3", "--seeds", ",".join(map(str, seeds)),
                       "--api", str(HERE / "bots" / "dh_api"), "--adapter", "legacy", "--no-calls",
                       "--ub", str(ROOT / "pilot" / "ub_r2.json")]
                p = subprocess.run(cmd, capture_output=True, text=True)
                got = [json.loads(x) for x in Path(tmp, "summary.jsonl").read_text().splitlines()] if p.returncode == 0 else []
            for seed, logged in zip(seeds, b[label][:2]):
                g = next((r for r in got if r["seed"] == seed), None)
                ok = g is not None and all(g.get(f) == logged.get(f) for f in SAME)
                print(f"replay {label} on {seed}: {'same game' if ok else 'DIFFERENT'} "
                      f"(logged {logged['outcome']} Haul {logged['haul']} ticks {logged['ticks']}; "
                      f"now {g['outcome'] + ' Haul ' + str(g['haul']) + ' ticks ' + str(g['ticks']) if g else 'no row: ' + p.stderr[-300:]})")
                check(f"replay {label} {seed}", ok)

    readme = (HERE / "README.md").read_text()
    missing = [ln for ln in lines if ln.startswith("|") and ln not in readme]
    check("every table line above is in README.md", not missing)
    print()
    for name, ok in checks:
        if not ok or name.startswith(("every", "16", "second", "other", "R1", "replay")):
            print(("ok    " if ok else "FAIL  ") + name)
    print(f"ok    {sum(ok for n, ok in checks if n.startswith('bots/'))} of {len(sessions)} bot files match their sha256")
    for ln in missing[:5]:
        print("not in README:", ln)
    bad = [n for n, ok in checks if not ok]
    print("ALL CHECKS PASS" if not bad else f"{len(bad)} CHECK(S) FAILED")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
