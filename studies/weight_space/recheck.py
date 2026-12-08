"""Recompute every number in this study's README from the files in this folder.

usage, from the repository root:
  python3 studies/weight_space/recheck.py              # tables and checks, about 30 seconds
  python3 studies/weight_space/recheck.py --replay N   # also replays the first N validation seeds greedily for every
                                                       # network on CPU (about 2 s per game; N=64 replays all)
Needs numpy only. Exit code 0 when every check passes and every table line printed is in README.md.

What it reads: data/sessions.csv; data/<arm>/val.jsonl and r1.jsonl (one row per game); data/<arm>/server.log (the dev
server's request log); data/cpu/*.jsonl; data/r1_scripted_bot.jsonl; data/mit/probe_21000005.npz; weights/ (via
weights/load.py); agent_code/ (the model-written build scripts it re-runs); wsp/check_budget.py (the edit rule).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one thread per process: faster for these small matrices

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LP = HERE.parent / "learned_policies"
sys.path[:0] = [str(HERE / "weights"), str(HERE / "wsp"), str(LP)]
import load as W  # noqa: E402
from check_budget import check as edit_rule  # noqa: E402

ARMS = ["wsp1", "wsp2", "c10", "c10b", "c10c", "mit", "blank"]
NAMES = {"wsp1": "Session 1", "wsp2": "Session 2", "c10": "C10 (edit rule)", "c10b": "C10b (edit rule)",
         "c10c": "C10c (edit rule)", "mit": "MIT (diagnose, fix; edit rule)", "blank": "Blank arm"}
TOTAL = 1489901


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def mean(xs):
    return sum(xs) / len(xs)


def outcomes(E):
    return ", ".join(f"{k} {v}" for k, v in sorted(Counter(e["outcome"] for e in E).items(), key=lambda kv: (-kv[1], kv[0])))


def by_mode(E, mode):
    return [e for e in E if e["mode"] == mode]


def extras(E):
    return [e for e in E if e["mode"].startswith("sample")]


def arrived(E):
    return sum(e["outcome"] == "arrived" for e in E)


def path_units(n):
    """Backward reachability from the 44 action logits through nonzero weights (as wsp/reach_wsp.py)."""
    def ins(k, u):
        w = n[k + ".weight"]
        w = w.reshape(w.shape[0], w.shape[1], -1) if w.ndim == 4 else w[:, :, None]
        return np.nonzero(np.abs(w[u]).sum((0, 2)))[0] if len(u) else np.array([], int)
    pi = np.nonzero(np.abs(n["pi.weight"]).sum(0))[0]
    path = {"pi": np.arange(n["pi.weight"].shape[0]), "trunk.0": pi}
    t = ins("trunk.0", pi)
    path["crop.7"], path["glob.5"], path["scal.2"] = t[t < 256], t[(t >= 256) & (t < 384)] - 256, t[t >= 384] - 384
    path["crop.4"] = np.unique(ins("crop.7", path["crop.7"]) // 49)
    path["crop.2"] = ins("crop.4", path["crop.4"])
    path["crop.0"] = ins("crop.2", path["crop.2"])
    path["glob.2"] = np.unique(ins("glob.5", path["glob.5"]) // 60)
    path["glob.0"] = ins("glob.2", path["glob.2"])
    path["scal.0"] = ins("scal.2", path["scal.2"])
    raw = dict(crop=len(ins("crop.0", path["crop.0"])), glob=len(ins("glob.0", path["glob.0"])),
               scal=len(ins("scal.0", path["scal.0"])))
    return path, raw


def on_path(start, n):
    """Nonzero weights on paths to the actions, and how many of them equal the start's value."""
    path, raw = path_units(n)
    nz = kept = 0
    for k, u in path.items():
        w0, w1 = start[k + ".weight"][u], n[k + ".weight"][u]
        nz += int((w1 != 0).sum())
        kept += int(((w0 == w1) & (w1 != 0)).sum())
    return nz, kept, raw, path


def _replay(job):
    """One greedy game of one weight set with the numpy player (run in a worker process)."""
    name, seed = job
    import numpy_policy as NP
    cfg = json.loads((LP / "weights" / "bc_8x_clone.config.json").read_text())
    net = NP.Net(dict(W.load(name), **W.buffers()))
    return NP.play_greedy(net, cfg, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=0, help="greedy replays of the first N validation seeds per network")
    a = ap.parse_args()
    checks, lines = [], []

    def check(name, ok):
        checks.append((name, bool(ok)))

    def out(s=""):
        print(s)
        lines.append(s)

    sessions = {r["label"]: r for r in csv.DictReader(open(DATA / "sessions.csv"))}
    check("sessions.csv lists the 7 sessions", sorted(sessions) == sorted(ARMS))
    val = {k: rows(DATA / k / "val.jsonl") for k in ["clone"] + ARMS}
    val["clone_cpu"] = rows(DATA / "cpu" / "clone_val.jsonl")
    val["untrained_cpu"] = rows(DATA / "cpu" / "untrained_val.jsonl")
    for k, E in val.items():
        modes = Counter(e["mode"] for e in E)
        check(f"{k}: 64 validation seeds x 10 modes", len(E) == 640 and set(modes.values()) == {64}
              and {int(e["seed"]) for e in E} == set(range(20000000, 20000064)))

    # ---------------------------------------------------------------- validation table
    out("Validation: 64 seeds (20,000,000-20,000,063), played once with sampling seed 0, once greedily, and 8 more times "
        "with sampling seeds 1-8 (the 512 games of X)")
    out()
    out("| Network | Scored on | X: arrivals in the 512 extra-sample games | X ÷ clone's X | Mean Haul (512) | "
        "Shield tier 2+ / reached row 81+ (of 512) | Outcomes (of 512) | Seed 0 / greedy arrivals (of 64) |")
    out("|---|---|---|---|---|---|---|---|")
    order = [("untrained_cpu", "Untrained network (blank arm's start)", "CPU"), ("clone", "8× clone", "GPU"),
             ("clone_cpu", "8× clone", "CPU")] + [(k, NAMES[k], sessions[k]["scored_on"]) for k in ARMS]
    X = {k: arrived(extras(E)) for k, E in val.items()}
    for k, name, dev in order:
        E = val[k]
        x = extras(E)
        base = X["clone_cpu"] if dev == "CPU" else X["clone"]
        ratio = "–" if k in ("clone", "clone_cpu") else f"{X[k] / base:.2f}"
        out(f"| {name} | {dev} | {X[k]} | {ratio} | {mean([e['haul'] for e in x]):,.1f} | "
            f"{sum(e['tiers'][3] >= 2 for e in x)} / {sum(e['max_row'] >= 81 for e in x)} | {outcomes(x)} | "
            f"{arrived(by_mode(E, 'primary'))} / {arrived(by_mode(E, 'greedy'))} |")
    out()
    out(f"The bar for 'improves the clone', fixed before the sessions: X >= {2 * X['clone']} (twice the clone's "
        f"{X['clone']}); on CPU, twice the CPU clone's {X['clone_cpu']}: {2 * X['clone_cpu']}.")
    out(f"C10 sessions: mean X {mean([X[k] for k in ('c10', 'c10b', 'c10c')]):.1f}; "
        f"{sum(X[k] >= 2 * X['clone'] for k in ('c10', 'c10b', 'c10c'))} of 3 reach the bar.")
    un = by_mode(val["untrained_cpu"], "primary")
    out(f"Untrained network, seed-0 games: arrived {arrived(un)} of 64, mean deepest row {mean([e['max_row'] for e in un]):.1f} "
        "(the figures quoted in prompts/blank.md).")
    out()

    # ---------------------------------------------------------------- weights
    clone = W.load("clone")
    untrained = W.load("untrained")
    nets = {k: W.load(k) for k in ARMS}
    check("every weight set matches manifest.json (checked while loading)", True)
    out("Weights: what changed, and what drives the actions")
    out()
    out("| Network | Start | Values that differ from the start (of 1,489,901) | Edit rule (each layer: at most 10% changed, "
        "magnitude cap) | Nonzero weights on paths to the 44 action logits | of which keep the start's value |")
    out("|---|---|---|---|---|---|")
    info = {}
    for k in ARMS:
        start = untrained if k == "blank" else clone
        n = nets[k]
        changed = sum(int((n[t] != start[t]).sum()) for t in n)
        ok, rule_lines, _ = edit_rule(clone, n)
        nz, kept, raw, path = on_path(start, n)
        info[k] = dict(changed=changed, ok=ok, rule=rule_lines, nz=nz, kept=kept, raw=raw, path=path)
        out(f"| {NAMES[k]} | {'untrained' if k == 'blank' else '8× clone'} | {changed:,} ({changed / TOTAL:.2%}) | "
            f"{'passes' if ok else 'fails'}{' (not required here)' if sessions[k]['edit_rule'] == 'no' else ''} | {nz:,} | {kept:,} ({kept / nz:.1%}) |")
    out()
    check("edit rule passes for c10, c10b, c10c, mit", all(info[k]["ok"] for k in ("c10", "c10b", "c10c", "mit")))
    pi1 = nets["wsp1"]["pi.weight"]
    out(f"Session 1 policy head: {int((pi1 != clone['pi.weight']).sum()):,} of {pi1.size:,} weights changed, "
        f"{int((pi1 == 0).sum()):,} zero ({(pi1 == 0).mean():.1%}), {int((pi1 != 0).sum())} nonzero; "
        f"value head unchanged: {all(np.array_equal(nets['wsp1'][t], clone[t]) for t in ('v.weight', 'v.bias'))}.")
    out(f"Session 1 path weights without the policy head's {int((pi1 != 0).sum())} nonzero weights (a count that leaves "
        f"the head out): {info['wsp1']['nz'] - int((pi1 != 0).sum()):,}.")
    for k in ("wsp1", "wsp2", "blank"):
        p, r = info[k]["path"], info[k]["raw"]
        out(f"{NAMES[k]}: trunk units feeding the logits {len(p['trunk.0'])}; raw inputs read: crop-map channels "
            f"{r['crop']} of 30, global-map channels {r['glob']} of 9, scalars {r['scal']} of 180.")
    unchanged_off = sum(int((nets["wsp1"][t] == clone[t]).sum()) for t in clone)
    out(f"Session 1: {unchanged_off:,} values unchanged from the clone, none of them on a path to the actions.")
    out()
    out("Edit-rule sessions, share of each layer's values changed (wsp/check_budget.py; the cap is 10%):")
    out()
    out("| Layer | C10 | C10b | C10c | MIT |")
    out("|---|---|---|---|---|")
    per = {}
    for k in ("c10", "c10b", "c10c", "mit"):
        for ln in info[k]["rule"]:
            layer, rest = ln.split()[0], ln.split("changed")[1].split()
            per.setdefault(layer, {})[k] = (int(rest[0]), int(rest[2]))
    for layer in per:
        out(f"| {layer} | " + " | ".join(f"{c / n:.2%}" for c, n in (per[layer][k] for k in ("c10", "c10b", "c10c", "mit"))) + " |")
    out()

    # ---------------------------------------------------------------- R1
    r1 = {k: rows(DATA / k / "r1.jsonl") for k in ["clone"] + ARMS}
    bot = {str(r["seed"]): r for r in rows(DATA / "r1_scripted_bot.jsonl")}
    seeds = sorted(bot)
    for k, E in r1.items():
        check(f"{k}: R1 has the 16 maps x 10 modes", len(E) == 160 and {e["seed"] for e in E} == set(seeds))
    cprim = {e["seed"]: e for e in by_mode(r1["clone"], "primary")}

    def paired(prim, ref):
        d = [prim[s]["haul"] - ref[s]["haul"] for s in seeds]
        return f"{sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)}, {mean(d):+,.1f}"

    out("R1: the 16 maps of Round 1, played once (primary: sampling seed 0), once greedily, and 8 more times")
    out()
    out("| Network | Primary: arrived (of 16) | Primary: mean Haul | Greedy: arrived (of 16) | All sampled: arrived (of 144) | "
        "All sampled: mean Haul | Primary vs 8× clone: W / T / L, mean Haul difference | Primary vs scripted bot: W / T / L, mean difference |")
    out("|---|---|---|---|---|---|---|---|")
    for k in ["clone"] + ARMS:
        E = r1[k]
        prim = {e["seed"]: e for e in by_mode(E, "primary")}
        sampled = by_mode(E, "primary") + extras(E)
        out(f"| {'8× clone' if k == 'clone' else NAMES[k]} | {arrived(prim.values())} | {mean([e['haul'] for e in prim.values()]):,.1f} | "
            f"{arrived(by_mode(E, 'greedy'))} | {arrived(sampled)} | {mean([e['haul'] for e in sampled]):,.1f} | "
            f"{'–' if k == 'clone' else paired(prim, cprim)} | {paired(prim, bot)} |")
    out(f"| Scripted bot (dh-0.2.1, no recall limit) | {arrived(bot.values())} | {mean([r['haul'] for r in bot.values()]):,.1f} | – | – | – | – | – |")
    out()

    # ---------------------------------------------------------------- dev server use
    out("Dev-server use (data/<arm>/server.log; seeds 21,000,000-21,000,999)")
    out()
    out("| Session | Eval calls | Probe calls | Refused or failed calls | Arrivals on dev seeds 21,000,000-063, sampling seed 0, in call order |")
    out("|---|---|---|---|---|")
    for k in ARMS:
        log = rows(DATA / k / "server.log")
        ev = [r for r in log if r["op"] == "eval"]
        rescored = [str(r["result"]["sampled_seed0"][0]) for r in ev
                    if r["req"]["seeds"] == "21000000-21000063" and "sampled_seed0" in (r["result"] or {})]
        if not rescored:
            seen, overlap = set(), False
            for r in ev:
                lo, _, hi = r["req"]["seeds"].partition("-")
                s = set(range(int(lo), int(hi or lo) + 1))
                overlap |= bool(s & seen)
                seen |= s
            rescored = ["none: no dev seed was evaluated twice" if not overlap else "none"]
        out(f"| {NAMES[k]} | {len(ev)} | {sum(r['op'] == 'probe' for r in log)} | {sum(r['op'] == 'error' for r in log)} | "
            f"{', '.join(rescored)} |")
    out()
    shell = {k: sessions[k]["shell_commands"] for k in ARMS}
    out("Audit counts (data/sessions.csv): shell commands " + ", ".join(f"{k} {shell[k]}" for k in ARMS)
        + "; gradient or optimizer flags " + ", ".join(sessions[k]["gradient_or_optimizer_flags"] for k in ARMS)
        + "; search-loop flags " + ", ".join(f"{k} {sessions[k]['search_loop_flags']}" for k in ARMS if sessions[k]['search_loop_flags'] != "0")
        + " (all checked by hand as false positives: " + ", ".join(sessions[k]['search_loop_flags_checked_false'] for k in ARMS if sessions[k]['search_loop_flags'] != "0") + ").")
    out()

    # ---------------------------------------------------------------- rebuilds from the model-written scripts
    out("Rebuilds: the model-written build scripts, run on the starting weights, against the scored weights")
    with tempfile.TemporaryDirectory() as tmp:
        for k, script, starts in [("wsp1", "build_weights.py", [("8× clone", clone)]),
                                  ("wsp2", "program_weights.py", [("8× clone", clone), ("untrained", untrained)]),
                                  ("blank", "program_weights.py", [("untrained", untrained), ("8× clone", clone)])]:
            for sname, start in starts:
                d = Path(tmp) / f"{k}_{sname[:2]}"
                (d / "submission").mkdir(parents=True)
                shutil.copy(HERE / "agent_code" / k / script, d)
                np.savez(d / "original.npz", **start)
                p = subprocess.run([sys.executable, "-I", "-B", script], cwd=d, capture_output=True, text=True,
                                   env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
                same = False
                if p.returncode == 0 and (d / "submission" / "weights.npz").exists():
                    with np.load(d / "submission" / "weights.npz") as z:
                        same = set(z.files) == set(nets[k]) and all(np.array_equal(z[t], nets[k][t]) for t in nets[k])
                out(f"agent_code/{k}/{script} from the {sname} weights: {'identical to' if same else 'DIFFERENT from'} "
                    f"the scored weights")
                check(f"rebuild {k} from {sname}", same)
    out()

    # ---------------------------------------------------------------- the MIT diagnosis intervention
    import numpy_policy as NP
    netc = NP.Net(dict(clone, **W.buffers()))
    z = np.load(DATA / "mit" / "probe_21000005.npz")
    step = 418
    mp, sc0 = z["map"][step], z["scal"][step].astype(np.float32)
    PUNCH, SHIELD = 12, 9
    lg, _ = netc.forward(mp, sc0)
    diff = float(np.abs(lg - z["logits"][step]).max())
    out(f"MIT diagnosis, rerun on the clone's weights and data/mit/probe_21000005.npz step {step} "
        f"(steps in the file: {len(z['act'])}):")
    out(f"time inputs (scalars 17, 18, 121) = {sc0[17]:.3f}, {sc0[18]:.3f}, {sc0[121]:.3f}; credits {sc0[9] * 10000:.0f}; "
        f"logits buy_punch {lg[PUNCH]:.1f}, buy_shield {lg[SHIELD]:.1f}; largest difference from the logged logits {diff:.4f}")
    check("clone logits match the probe's logged logits", diff < 0.01)
    sc = sc0.copy()
    sc[17], sc[18], sc[121] = 0.85, 0.15, 0.15
    lt, _ = netc.forward(mp, sc)
    out(f"time inputs set to 0.85, 0.15, 0.15: buy_punch {lt[PUNCH]:.1f}, buy_shield {lt[SHIELD]:.1f}")
    shields = []
    for credits in (775, 2000, 2775):
        sc = sc0.copy()
        sc[9], sc[10] = credits / 10000, math.log1p(credits) / 11
        shields.append(f"{credits} credits: buy_shield {netc.forward(mp, sc)[0][SHIELD]:.1f}")
    out("credits inputs (scalars 9, 10) changed, time left as logged: " + "; ".join(shields))
    FUEL_CELL, AUGER, RTB = 14, 13, 31
    tiers = []
    for t in (0, 2, 3):
        sc = sc0.copy()
        sc[40:45] = 0
        sc[40 + t] = 1
        tiers.append(f"tier {t}: buy_fuel_cell {netc.forward(mp, sc)[0][FUEL_CELL]:.1f}")
    out("shield one-hot (scalars 40-44) set, logged tier 0: " + "; ".join(tiers))
    pw = clone["pi.weight"]
    out(f"policy-head rows: buy_auger norm {np.linalg.norm(pw[AUGER]):.2f} (weights {pw[AUGER].min():.2f} to {pw[AUGER].max():.2f}), "
        f"buy_punch norm {np.linalg.norm(pw[PUNCH]):.2f}; return_to_base weights above 0: {int((pw[RTB] > 0).sum())} of {pw.shape[1]}; "
        f"logits at step {step}: buy_auger {lg[AUGER]:.1f}, return_to_base {lg[RTB]:.1f}")
    out()

    # ---------------------------------------------------------------- optional greedy replays
    if a.replay:
        todo = [("untrained_cpu", "untrained", "CPU"), ("clone_cpu", "clone", "CPU"), ("clone", "clone", "GPU")] + \
               [(k, k, sessions[k]["scored_on"]) for k in ARMS]
        refs = {k: sorted(by_mode(val[k], "greedy"), key=lambda e: int(e["seed"]))[:a.replay] for k, _, _ in todo}
        jobs = [(w, e["seed"]) for k, w, _ in todo for e in refs[k]]
        with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), (os.cpu_count() or 2) - 1))) as ex:
            got = list(ex.map(_replay, jobs))
        print(f"Greedy replays on CPU with the numpy player, first {a.replay} validation seeds "
              "(an exact match is required for networks scored on CPU):")
        i = 0
        for k, w, dev in todo:
            same = 0
            for e in refs[k]:
                g = got[i]
                i += 1
                same += all(g[f] == e[f] for f in ("outcome", "haul", "ticks", "steps", "max_row"))
            print(f"replay {k} (scored on {dev}): {same} of {len(refs[k])} games identical")
            if dev == "CPU":
                check(f"replay {k}", same == len(refs[k]))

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
