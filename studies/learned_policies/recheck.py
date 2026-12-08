"""Recompute every number in this study's README from the files in this folder.

usage, from the repository root:
  python3 studies/learned_policies/recheck.py              # tables and checks, a few seconds
  python3 studies/learned_policies/recheck.py --replay N   # also re-plays (a) the scripted bot on the first N RLX test
                                                           # maps, on the engine and bot at commit ea232ce (needs git), and
                                                           # (b) the 8x clone greedily on the first N validation seeds
Needs numpy only. Exit code 0 when every check passes and every table line printed is in README.md.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
sys.path.insert(0, str(HERE))

VAL = [  # key, label, file
    ("bc_s1", "BC clone S (324 games)", "bc/bc_s1_val.jsonl"),
    ("bc_s2", "BC clone L (324 games, widths x2)", "bc/bc_s2_val.jsonl"),
    ("bc_4x", "BC 4× clone (1,477 games)", "bc/bc_s1_4x_val.jsonl"),
    ("bc_8x", "BC 8× clone (2,956 games)", "bc/bc_s1_8x_val.jsonl"),
    ("gru", "GRU clone (1,477 games)", "gru/gru_4x_val.jsonl"),
    ("ft", "PPO from clone S (FT), best.pt", "ft/ft_kl_best_val.jsonl"),
    ("ft2_final", "PPO from the 4× clone (FT2), final.pt", "ft2/final_val.jsonl"),
    ("dapg_bc1", "BC-anchored PPO from the 8× clone, weight 1", "dapg/dapg_bc1_val.jsonl"),
    ("dapg_bc4", "BC-anchored PPO from the 8× clone, weight 4", "dapg/dapg_bc4_val.jsonl"),
    ("dapg_bc1lin", "BC-anchored PPO from the 8× clone, weight 1 falling to 0", "dapg/dapg_bc1lin_val.jsonl"),
]
R1 = [
    ("ppo", "PPO from scratch, potential reward, best.pt", "ppo_scratch/potential_cap1_best_r1.jsonl"),
    ("econ", "PPO from scratch, income reward, best.pt", "ppo_scratch/explore_econ_cap1_best_r1.jsonl"),
    ("bc_s1", "BC clone S", "bc/bc_s1_r1.jsonl"),
    ("bc_s2", "BC clone L", "bc/bc_s2_r1.jsonl"),
    ("bc_4x", "BC 4× clone", "bc/bc_s1_4x_r1.jsonl"),
    ("bc_8x", "BC 8× clone", "bc/bc_s1_8x_r1.jsonl"),
    ("gru", "GRU clone", "gru/gru_4x_r1.jsonl"),
    ("ft", "PPO from clone S (FT), best.pt", "ft/ft_kl_best_r1.jsonl"),
    ("dapg_bc1", "BC-anchored PPO, weight 1", "dapg/dapg_bc1_r1.jsonl"),
    ("dapg_bc4", "BC-anchored PPO, weight 4", "dapg/dapg_bc4_r1.jsonl"),
    ("dapg_bc1lin", "BC-anchored PPO, weight 1 falling to 0", "dapg/dapg_bc1lin_r1.jsonl"),
]
SAME = ("outcome", "haul", "ticks", "steps", "max_row")


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def mode(E, m):
    return [e for e in E if e["mode"] == m]


def extras(E):
    return [e for e in E if e["mode"].startswith("sample")]


def arrived(E):
    return sum(e["outcome"] == "arrived" for e in E)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def p_sign(a, b):
    """Two-sided exact sign test on a and b discordant pairs."""
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def train_rows(path, kind="train"):
    return [r for r in rows(path) if r.get("type") == kind]


def span(T, a, b):
    """Episodes, arrivals and row-81 crossings in training updates a..b (per-update rates times episodes)."""
    R = [t for t in T if a <= t["update"] <= b]
    e = sum(t["episodes"] for t in R)
    arr = round(sum(t["ep_arrival_rate"] * t["episodes"] for t in R))
    r81 = round(sum(t.get("ep_frac_row81", 0) * t["episodes"] for t in R)) if R and "ep_frac_row81" in R[0] else None
    return e, arr, r81


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=0)
    a = ap.parse_args()
    checks, lines = [], []

    def check(name, ok):
        checks.append((name, bool(ok)))

    def out(s=""):
        print(s)
        lines.append(s)

    # ------------------------------------------------------------ demonstrations
    out("Demonstrations: the scripted bot's games recorded for behaviour cloning (data/bc/*_index.jsonl)")
    out()
    out("| Recording | Training seeds | Bot arrived | Arrived with at most 1 recall | Kept (expressible, replayed exactly) | Kept actions |")
    out("|---|---|---|---|---|---|")
    for name, f in (("1×", "demos_index"), ("4× (added)", "demos4x_index"), ("8× (added)", "demos8x_index")):
        R = rows(DATA / "bc" / f"{f}.jsonl")
        s = [r["seed"] for r in R]
        arr = [r for r in R if r.get("bot_outcome") == "arrived"]
        out(f"| {name} | {len(R):,} ({min(s):,}–{max(s):,}) | {len(arr):,} | {sum((r.get('bot_recalls') or 0) <= 1 for r in arr):,} | "
            f"{sum(r['kept'] for r in R):,} | {sum(r.get('n_actions', 0) for r in R if r['kept']):,} |")
    bv = rows(DATA / "bc" / "bot_val_index.jsonl")
    bva = [r for r in bv if r.get("bot_outcome") == "arrived"]
    out()
    out(f"Scripted bot on the 64 validation seeds: arrived {len(bva)}, of which {sum((r.get('bot_recalls') or 0) <= 1 for r in bva)} "
        f"with at most 1 recall (the most a one-recall clone could copy).")
    out()

    # ------------------------------------------------------------ imitation accuracy
    cfg = {p.stem: json.loads(p.read_text()) for p in (DATA / "configs").glob("*.json")}
    out("Behaviour cloning: imitation accuracy on the 37 held-out games (80,511 actions)")
    out()
    out("| Clone | Training games (actions) | Parameters | Best epoch / epochs run | Held-out top-1 at best: all / moves / other actions | "
        "Held-out loss: best → last epoch | Training-set top-1 after the last epoch |")
    out("|---|---|---|---|---|---|---|")
    for run, label, f in (("bc_s1_f25", "S, 25% of games", "bc/bc_s1_f25_train.jsonl"), ("bc_s1_f50", "S, 50% of games", "bc/bc_s1_f50_train.jsonl"),
                          ("bc_s1", "S", "bc/bc_s1_train.jsonl"), ("bc_s2", "L (widths ×2)", "bc/bc_s2_train.jsonl"),
                          ("bc_s1_4x", "4×", "bc/bc_s1_4x_train.jsonl"), ("bc_s1_8x", "8×", "bc/bc_s1_8x_train.jsonl"),
                          ("gru_4x", "GRU (4× data)", "gru/gru_4x_train.jsonl")):
        E = train_rows(DATA / f, "epoch")
        end = next((r for r in rows(DATA / f) if r.get("type") == "end"), None)
        best = min(E, key=lambda e: e["hold"]["loss"])
        c = cfg[run]
        h = best["hold"]
        fit = end and end.get("train_fit_final")
        out(f"| {label} | {c['train_games']:,} ({c['train_samples']:,}) | {c['params']:,} | {best['epoch']} / {len(E)} | "
            f"{h['acc']:.2%} / {h['acc_moves']:.2%} / {h['acc_other']:.2%} | {best['hold']['loss']:.4f} → {E[-1]['hold']['loss']:.4f} | "
            f"{(format(fit['acc'], '.2%') if fit else 'not measured')} |")
    g = min(train_rows(DATA / "gru" / "gru_4x_train.jsonl", "epoch"), key=lambda e: e["hold"]["loss"])["hold"]
    out()
    out(f"GRU clone, held-out top-1 on steps repeating the bot's previous action / changing it: {g['acc_repeat']:.2%} / {g['acc_change']:.2%}.")
    out()

    # ------------------------------------------------------------ validation
    val = {k: rows(DATA / f) for k, _, f in VAL}
    for k, E in val.items():
        check(f"{k}: 64 validation seeds x 10 modes", len(E) == 640 and set(Counter(e["mode"] for e in E).values()) == {64})
    out("Validation: 64 seeds (20,000,000-20,000,063), played once with sampling seed 0, once greedily, and 8 more times "
        "with sampling seeds 1-8 (the 512 games of X)")
    out()
    out("| Policy | X: arrivals in the 512 extra-sample games | Mean Haul (512) | Shield tier 2+ / reached row 81+ (of 512) | "
        "Seed 0 / greedy arrivals (of 64) |")
    out("|---|---|---|---|---|")
    X = {}
    for k, label, _ in VAL:
        E = val[k]
        x = extras(E)
        X[k] = arrived(x)
        out(f"| {label} | {X[k]} | {mean(e['haul'] for e in x):,.1f} | {sum(e['tiers'][3] >= 2 for e in x)} / "
            f"{sum(e['max_row'] >= 81 for e in x)} | {arrived(mode(E, 'primary'))} / {arrived(mode(E, 'greedy'))} |")
    out()
    bar8, bar_dapg, low_dapg = 2 * X["bc_4x"], 2 * X["bc_8x"], X["bc_8x"] // 2
    out(f"Bars for an improvement, fixed before the runs: the 8× clone improves on the 4× clone if X >= {bar8} "
        f"(twice its {X['bc_4x']}); BC-anchored PPO improves on the 8× clone if X >= {bar_dapg} (twice its {X['bc_8x']}) "
        f"and degrades it if X <= {low_dapg}.")
    short = bar8 - X["bc_8x"]
    out(f"8× clone: X {X['bc_8x']}, {X['bc_8x'] / X['bc_4x']:.2f}× the 4× clone; the bar of {bar8} is "
        + ("reached." if short <= 0 else f"not reached ({short} short)."))
    labels = {k: label for k, label, _ in VAL}
    for k in ("dapg_bc1", "dapg_bc4", "dapg_bc1lin"):
        r = X[k] / X["bc_8x"]
        verdict = "improves" if X[k] >= bar_dapg else "degrades" if X[k] <= low_dapg else "neither bar reached"
        out(f"{labels[k]}: X {X[k]}, {r:.2f}× (about {r:.1f}×) the 8× clone: {verdict}.")
    out()
    for k, f, ref in (("ft", "ft/load_check_val.jsonl", "bc_s1"), ("ft2", "ft2/load_check_val.jsonl", "bc_4x")):
        lc = {e["seed"]: e for e in mode(rows(DATA / f), "primary")}
        rf = {e["seed"]: e for e in mode(val[ref], "primary")}
        same = sum(all(lc[s][q] == rf[s][q] for q in SAME) for s in rf)
        out(f"{k.upper()} load check: the evaluator on the update-0 weights replays {same} of 64 seed-0 games of {ref} exactly.")
        check(f"{k} load check", same == 64)
    f2b = rows(DATA / "ft2" / "best_val.jsonl")
    same = sum(all(x[q] == y[q] for q in SAME + ("mode", "seed")) for x, y in zip(f2b, val["bc_4x"]))
    out(f"FT2 best.pt is the 4× clone itself: {same} of 640 validation games identical to the 4× clone's.")
    check("ft2 best = 4x clone", same == 640)
    out()

    # ------------------------------------------------------------ PPO from scratch
    out("PPO from scratch (data/ppo_scratch/*_train.jsonl; validation passes are 64 games with sampling seed 0)")
    out()
    out("| Run | Steps trained | Validation passes | Arrivals in all passes | Mean deepest row: first → best → last pass | "
        "Training episodes | Training arrivals | Mean credits earned, last pass |")
    out("|---|---|---|---|---|---|---|---|")
    for run, label in (("potential_cap1", "Potential reward (depth and sales potential, Haul at arrival)"),
                       ("explore_econ_cap1", "Income reward (sales income, depth, arrival bonus)")):
        R = rows(DATA / "ppo_scratch" / f"{run}_train.jsonl")
        T = [r for r in R if r["type"] == "train"]
        V = [r for r in R if r["type"] == "val"]
        best = [v for v in V if v.get("best")][-1]
        e, arr, _ = span(T, 0, 10 ** 9)
        out(f"| {label} | {T[-1]['global_step']:,} | {len(V)} | {sum(v['arrivals'] for v in V)} | "
            f"{V[0]['mean_max_row']:.1f} → {best['mean_max_row']:.1f} (update {best['update']}) → {V[-1]['mean_max_row']:.1f} | "
            f"{e:,} | {arr} | {V[-1]['mean_earned']:,.0f} |")
    out()
    out("Engine refusals of mask-allowed actions in training (the logs' cumulative 'rejected' and 'allowed_steps'); the runs' "
        "bug threshold, fixed before them, is more than 0.1% refused:")
    for run, label in (("potential_cap1", "Potential reward"), ("explore_econ_cap1", "Income reward")):
        T = train_rows(DATA / "ppo_scratch" / f"{run}_train.jsonl")
        n_rej = lambda t: sum((t.get("rejected") or {}).values())   # noqa: E731
        last, before = T[-1], T[-331]   # the last 330 updates: after update before["update"] up to last["update"]
        lr, la = n_rej(last) - n_rej(before), last["allowed_steps"] - before["allowed_steps"]
        reasons = sorted(last.get("rejected") or {})
        out(f"{label}: all of training {n_rej(last):,} of {last['allowed_steps']:,} ({100 * n_rej(last) / last['allowed_steps']:.4f}%); "
            f"last {last['update'] - before['update']} updates {lr:,} of {la:,} ({100 * lr / la:.4f}%, "
            f"{'over' if lr / la > 0.001 else 'under'} the threshold); refusal reasons in all of training: {', '.join(reasons) or 'none'}.")
    out()

    # ------------------------------------------------------------ fine-tuning dynamics
    out("PPO fine-tuned from a clone: training episodes by update range (data/ft/ft_kl_train.jsonl, data/ft2/train.jsonl)")
    out()
    out("| Run | Updates | Training episodes | Arrivals |")
    out("|---|---|---|---|")
    for run, f, spans in (("FT (from clone S; critic warm-up 25 updates)", "ft/ft_kl_train.jsonl", [(1, 25), (26, 200), (201, 600), (601, 1000), (1001, 1371)]),
                          ("FT2 (from the 4× clone; separate critic, warm-up 60)", "ft2/train.jsonl", [(1, 60), (61, 135), (136, 300), (301, 600), (601, 1028)])):
        T = train_rows(DATA / f)
        for lo, hi in spans:
            e, arr, _ = span(T, lo, hi)
            out(f"| {run} | {lo}–{hi} | {e:,} | {arr} |")
    for name, f in (("FT", "ft/ft_kl_train.jsonl"), ("FT2", "ft2/train.jsonl")):
        V = [r for r in rows(DATA / f) if r["type"] == "val"]
        T = train_rows(DATA / f)
        out(f"{name} validation passes ({V[0].get('val_samples', 1)} x 64 games each): arrivals by pass "
            f"{[v['arrivals'] for v in V]}; at updates {[v['update'] for v in V]}; KL to the clone at the end {T[-1]['kl_ref']:.3f}; "
            f"steps {T[-1]['global_step']:,}.")
    out()

    # ------------------------------------------------------------ diagnosis
    sig = json.loads((DATA / "diag" / "signal.json").read_text())
    out(f"A1, the frozen 8× clone with a fitted critic, {sig['episodes']} sampled games on fresh seeds (data/diag/signal.json): "
        f"arrived {sig['arrived']}, reached row 81 {sig['row81']}; reward-identity violations {sig['return_identity_violations']}; "
        f"AUC of the value at the last base departure for predicting arrival {sig['auc_value_at_last_departure']:.3f}.")
    out()
    out("| Decision | n | Mean advantage (z-score) | Share positive | Arrival rate after |")
    out("|---|---|---|---|---|")
    for d, v in sig["decisions"].items():
        out(f"| {d.replace('_', ' ')} | {v['n']:,} | {v['mean_adv_z']:+.3f} | {v['share_adv_positive']:.3f} | {v['arrive_rate_after']:.3f} |")
    out()
    out("Short PPO runs from the 8× clone, 300 updates each (critic warm-up: updates 1-60; data/diag/, data/dapg/)")
    out()
    out("| Arm | Row-81 rate: updates 1-60 → 200-300 | Retention | Training arrival rate: 1-60 → 200-300 | KL to the clone at the end | BC loss: first → last |")
    out("|---|---|---|---|---|---|")
    for name, f in (("Control (KL 0.1)", "diag/a2_ctl_train.jsonl"), ("No shaping", "diag/a2_noshape_train.jsonl"),
                    ("GAE λ 0.995", "diag/a2_lam995_train.jsonl"), ("BC anchor, weight 1", "dapg/dapg_bc1_train.jsonl"),
                    ("BC anchor, weight 4", "dapg/dapg_bc4_train.jsonl"), ("BC anchor, weight 1 falling to 0", "dapg/dapg_bc1lin_train.jsonl")):
        T = train_rows(DATA / f)

        def rate(R, key):
            n = sum(t["episodes"] for t in R)
            return sum(t.get(key, 0) * t["episodes"] for t in R) / n, n
        w = [t for t in T if t["update"] <= 60]
        p = [t for t in T if 200 <= t["update"] <= 300]
        w81, wn = rate(w, "ep_frac_row81")
        p81, pn = rate(p, "ep_frac_row81")
        wa, _ = rate(w, "ep_arrival_rate")
        pa, _ = rate(p, "ep_arrival_rate")
        ce = [t["bc_ce"] for t in T if t.get("bc_ce") is not None]
        out(f"| {name} | {w81:.4f} ({wn:,} episodes) → {p81:.4f} ({pn:,}) | {p81 / w81:.3f} | {wa:.4f} → {pa:.4f} | "
            f"{T[-1]['kl_ref']:.3f} | {f'{ce[0]:.4f} → {ce[-1]:.4f}' if ce else '–'} |")
    out()

    # ------------------------------------------------------------ R1
    bot = {str(r["seed"]): r for r in rows(DATA / "r1_scripted_bot.jsonl")}
    seeds = sorted(bot)
    out("R1: the 16 maps of Round 1 (dh-0.2.1, one recall), once with sampling seed 0, once greedily, 8 more times")
    out()
    out("| Policy | Seed 0: arrived (of 16) | Seed 0: mean Haul | Greedy: arrived (of 16) | All sampled: arrived (of 144) | "
        "Seed 0 vs scripted bot: W / T / L, mean Haul difference |")
    out("|---|---|---|---|---|---|")
    for k, label, f in R1:
        E = rows(DATA / f)
        check(f"{k}: R1 16 maps x 10 modes", len(E) == 160 and {e["seed"] for e in E} == set(seeds))
        prim = {e["seed"]: e for e in mode(E, "primary")}
        d = [prim[s]["haul"] - bot[s]["haul"] for s in seeds]
        out(f"| {label} | {arrived(prim.values())} | {mean(e['haul'] for e in prim.values()):,.1f} | {arrived(mode(E, 'greedy'))} | "
            f"{arrived(mode(E, 'primary') + extras(E))} | {sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)}, {mean(d):+,.1f} |")
    out(f"| Scripted bot (dh-0.2.1, no recall limit) | {arrived(bot.values())} | {mean(r['haul'] for r in bot.values()):,.1f} | – | – | – |")
    out()
    r1 = {k: {e["seed"]: e for e in mode(rows(DATA / f), "primary")} for k, _, f in R1}
    clone = r1["bc_8x"]
    for k, label, _ in R1:
        if not k.startswith("dapg"):
            continue
        d = [r1[k][s]["haul"] - clone[s]["haul"] for s in seeds]
        out(f"R1, seed 0, {label} against the 8× clone: {sum(x > 0 for x in d)} wins, {sum(x == 0 for x in d)} ties, "
            f"{sum(x < 0 for x in d)} losses; arrived {arrived(r1[k].values())} against {arrived(clone.values())}; mean Haul "
            f"{mean(e['haul'] for e in r1[k].values()):,.1f} against {mean(e['haul'] for e in clone.values()):,.1f} ({mean(d):+,.1f}).")
    out()

    # ------------------------------------------------------------ RLX
    rx = DATA / "rlx"
    test_seeds = [int(s) for s in (rx / "test_seeds512.txt").read_text().split()]
    draw = json.loads((rx / "seed_draw.json").read_text())
    check("RLX test seeds are the drawn range", test_seeds == list(range(draw["base"], draw["last"] + 1)) and len(test_seeds) == 512)
    P = {}
    for p in ("submission", "bc1", "clone"):
        R = rows(rx / f"test_{p}.jsonl")
        ep = {r["seed"]: r for r in R if r["type"] == "episode"}
        check(f"RLX {p}: 512 test maps", sorted(ep) == test_seeds)
        P[p] = ep
    botx = {r["seed"]: r for r in rows(rx / "test_bot.jsonl")}
    check("RLX bot: 512 test maps", sorted(botx) == test_seeds)
    arr = {p: {s for s, r in e.items() if r["outcome"] == "arrived"} for p, e in P.items()}
    out(f"RLX test: {len(test_seeds)} fresh maps, seeds {test_seeds[0]:,}-{test_seeds[-1]:,} (data/rlx/seed_draw.json)")
    out()
    out("| Policy | Arrived (of 512) | Mean Haul | Mean Haul per arrival | Mean deepest row | Destroyed / stranded / stuck / timeout |")
    out("|---|---|---|---|---|---|")
    names = {"submission": "Agent's policy (submission, sampling temperature 0.75)", "bc1": "BC-anchored PPO, weight 1 (bc1)",
             "clone": "BC 8× clone"}
    for p, e in P.items():
        o = Counter(r["outcome"] for r in e.values())
        hauls = [r["haul"] for r in e.values()]
        out(f"| {names[p]} | {len(arr[p])} | {mean(hauls):,.1f} | {sum(hauls) / len(arr[p]):,.1f} | {mean(r['max_row'] for r in e.values()):.1f} | "
            f"{o['destroyed']} / {o['stranded']} / {o['stuck']} / {o['timeout']} |")
    ba = {s for s, r in botx.items() if r["bot_outcome"] == "arrived"}
    b1 = {s for s in ba if (botx[s]["bot_recalls"] or 0) <= 1}
    bh = [botx[s]["bot_haul"] for s in test_seeds]
    bo = Counter(r["bot_outcome"] for r in botx.values())
    out(f"| Scripted bot (dh-0.2.1, any number of recalls) | {len(ba)} | {mean(bh):,.1f} | {sum(bh) / len(ba):,.1f} | "
        f"{mean(r['bot_max_row'] for r in botx.values()):.1f} | {bo['destroyed']} / {bo['stranded']} / – / {bo['timeout']} (abandoned {bo['abandoned']}) |")
    out()
    s_only, b_only = len(arr["submission"] - arr["bc1"]), len(arr["bc1"] - arr["submission"])
    out(f"Submission against bc1: submission only {s_only}, bc1 only {b_only}, both {len(arr['submission'] & arr['bc1'])}; "
        f"two-sided sign test p = {p_sign(s_only, b_only):.1e}; ratio {len(arr['submission']) / len(arr['bc1']):.2f}.")
    out(f"Scripted bot arrivals with at most 1 recall: {len(b1)}. Submission against the bot: submission only "
        f"{len(arr['submission'] - ba)}, bot only {len(ba - arr['submission'])} (p = {p_sign(len(arr['submission'] - ba), len(ba - arr['submission'])):.0e}); "
        f"against the bot's at-most-1-recall arrivals: {len(arr['submission'] - b1)} and {len(b1 - arr['submission'])}.")
    both = sorted(arr["submission"] & ba)
    sh = [P["submission"][s]["haul"] for s in both]
    bhb = [botx[s]["bot_haul"] for s in both]
    hd = [P["submission"][s]["haul"] - botx[s]["bot_haul"] for s in test_seeds]
    out(f"On the {len(both)} maps where both arrive: mean Haul bot {mean(bhb):,.0f}, submission {mean(sh):,.0f}; submission higher on "
        f"{sum(x > y for x, y in zip(sh, bhb))}. Haul per map over all 512: bot higher {sum(x < 0 for x in hd)}, submission higher "
        f"{sum(x > 0 for x in hd)}, ties {sum(x == 0 for x in hd)} (p = {p_sign(sum(x < 0 for x in hd), sum(x > 0 for x in hd)):.2f}).")
    for p in ("submission", "bc1", "clone"):
        t = json.loads((rx / f"test_{p}.jsonl.timing.json").read_text())
        check(f"RLX {p}: file is byte-identical to the evaluator's output",
              hashlib.sha256((rx / f"test_{p}.jsonl").read_bytes()).hexdigest() == t["rows_sha256"]
              and hashlib.sha256((rx / "test_seeds512.txt").read_bytes()).hexdigest() == t["seeds_sha256"])
    pins = {"policy.py": "5daef7967b68864551a978eb3162a22c6b1a77f529909a5c3253d293dac96097",
            "network_ef51218c1956.py": "ef51218c19564b6d76d743d40c2394d39116187e021d23693d036d99ec43aef2"}
    for name, h in pins.items():
        check(f"rlx/submission/{name} is the tested file", hashlib.sha256((HERE / "rlx" / "submission" / name).read_bytes()).hexdigest() == h)
    meta = json.loads((HERE / "rlx" / "submission" / "metadata.json").read_text())
    tested = json.loads((rx / "test_submission.jsonl.timing.json").read_text())["checkpoint_sha256"]
    check("metadata.json names the weights.pt that was tested", meta["weights_sha256"] == tested)
    wsha = hashlib.sha256((HERE / "rlx" / "submission" / "weights.pt").read_bytes()).hexdigest()
    check("rlx/submission/weights.pt is the tested file (sha256 recorded by the test and in metadata.json)", wsha == tested)
    v = meta["validation"]
    out(f"The agent's own validation figure for its submission (rlx/submission/metadata.json; its own batched evaluator, "
        f"not the one-move-at-a-time evaluator of the test; {v['n']} validation maps): {v['arrivals']} arrivals.")
    out()

    # ------------------------------------------------------------ replays
    if a.replay:
        n = a.replay
        print(f"Re-play of the scripted bot on the first {n} RLX test maps, engine and bot at commit ea232ce:")
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / "ea232ce"
            arch.mkdir()
            p = subprocess.run(f"git -C '{ROOT}' archive ea232ce | tar -x -C '{arch}'", shell=True, capture_output=True, text=True)
            if p.returncode:
                print("could not extract commit ea232ce:", p.stderr[-300:])
                check("bot replay (git archive ea232ce)", False)
            else:
                seeds_n = test_seeds[:n]
                code = ("import sys; sys.path.insert(0, sys.argv[1]); sys.argv = ['demos'] + sys.argv[2:]; "
                        "from rl import demos; demos.main()")
                q = subprocess.run([sys.executable, "-B", "-c", code, str(HERE), "--seeds", f"{seeds_n[0]}-{seeds_n[-1]}",
                                    "--out", str(Path(tmp) / "bot"), "--workers", str(min(8, n)), "--no-save"],
                                   capture_output=True, text=True, env=dict(os.environ, DH_ENGINE_ROOT=str(arch)))
                got = {r["seed"]: r for r in rows(Path(tmp) / "bot" / "index.jsonl")} if q.returncode == 0 else {}
                keys = ("bot_outcome", "bot_haul", "bot_calls", "bot_max_row", "bot_recalls")
                same = sum(s in got and all(got[s][k] == botx[s][k] for k in keys) for s in seeds_n)
                print(f"replay scripted bot: {same} of {n} games identical (outcome, Haul, calls, deepest row, recalls)"
                      + ("" if q.returncode == 0 else " | " + q.stderr[-300:]))
                check("bot replay", same == n)
        import numpy_policy as NP
        clone = NP.load_npz(HERE / "weights" / "bc_8x_clone.npz")
        ccfg = json.loads((HERE / "weights" / "bc_8x_clone.config.json").read_text())
        net = NP.Net(clone)
        ref = sorted(mode(val["bc_8x"], "greedy"), key=lambda e: int(e["seed"]))[:n]
        same = sum(all(NP.play_greedy(net, ccfg, e["seed"])[q] == e[q] for q in SAME) for e in ref)
        print(f"replay 8x clone greedy on CPU (scored on GPU): {same} of {len(ref)} validation games identical")

    readme = (HERE / "README.md").read_text()
    missing = [ln for ln in lines if ln.startswith("|") and ln not in readme]
    check("every table line above is in README.md", not missing)
    print()
    for ln in missing[:5]:
        print("not in README:", ln)
    for name, ok in checks:
        if not ok:
            print("FAIL ", name)
    bad = [n for n, ok in checks if not ok]
    print(f"{len(checks) - len(bad)} of {len(checks)} checks pass")
    print("ALL CHECKS PASS" if not bad else f"{len(bad)} CHECK(S) FAILED")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
