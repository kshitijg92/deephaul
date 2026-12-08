"""Chart data for the write-up, computed with the readout code (arm_table, two_game_table, probe_table).

usage: make_chart_data.py OUT.json
Every number is computed here from the raw logs; nothing is typed in. Fable's second games are incomplete, so f_cap
uses game 1 (16 seeds) and its partial two-game value is marked as such."""
import json, sys
from pathlib import Path
from statistics import mean

import arm_table as A
import two_game_table as T
import probe_table as PT

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
D = RUNS_DIR
CODEX, OPUS, FABLE = "gpt-6.2-astra", "claude-opus-5-5", "claude-fable-5-2"


def one(sub, backend, model, think, hint=None):
    gs = [A.game(D, sub, r) for r in A.rows(D, sub, backend, model, think, hint).values()]
    gs = [g for g in gs if not g["backend_failure"]]
    m, se = A.ms([g["norm"] for g in gs])
    clock = [g["clock"] for g in gs if g["clock"] is not None]
    return dict(n=len(gs), haul_ub=m, se=se, arrived=sum(g["outcome"] == "arrived" for g in gs),
                usd_per_game=mean(g["usd"] for g in gs) if gs else None, clock_left=clock,
                per_seed={str(g["seed"]): g["norm"] for g in gs})


def two(g1, g2s, backend, model, think, hint=None):
    P, n1, n2 = T.arm(D, g1, g2s, backend, model, think, hint)
    m = [(a["norm"] + b["norm"]) / 2 for a, b in P.values()]
    mm, se = A.ms(m)
    clock = [g["clock"] for pair in P.values() for g in pair if g["clock"] is not None]
    return dict(seeds_with_two_games=len(P), haul_ub=mm, se=se,
                m_run=mean(abs(a["norm"] - b["norm"]) for a, b in P.values()) if P else None, clock_left=clock)


def exam(path):
    if not Path(path).is_file():
        return None   # no replay-exam records in DH_RUNS (the dataset has them in logs/replay_exam/)
    R = [json.loads(l) for l in open(path) if l.strip()]
    out = {}
    for s, conds in (("S1", ("C", "M", "T")), ("S2", ("C", "I"))):
        X = [r for r in R if r["stratum"] == s and r["outcome"] is not None]
        tags = sorted({r["tag"] for r in X})
        rates = {}
        for c in conds:
            per = [mean(r["outcome"] for r in X if r["tag"] == t and r["cond"] == c) for t in tags
                   if any(r["tag"] == t and r["cond"] == c for r in X)]
            rates[c] = mean(per) if per else None
        out[s] = dict(states=len(tags), rate=rates)
    return out


def probes(spec, backend, model, think, hint=None):
    r = PT.arm(D, spec, backend, model, think, hint)
    return {k: r[k] for k in ("games", "malformed", "brier", "base_brier", "zero", "w", "l", "ties", "p", "label")}


def timeline(sub, row):
    calls = [json.loads(l) for l in open(D / sub / f"{row['tag']}.calls.jsonl") if l.strip()]
    ev = []
    for c in calls:
        a = c.get("action") or {}
        t = a.get("type") or "invalid"
        if t in ("moves", "move_to", "return_to_base"):
            kind = "move"
        elif t in ("sell", "buy", "switch_bit"):
            kind = "trade"
        elif t == "use" and a.get("item") == "recall":
            kind = "recall"
        else:
            kind = {"scan": "scan", "use": "item", "jettison": "jettison", "end_run": "end"}.get(t, "other" if t != "invalid" else "invalid")
        ev.append(dict(call=c["i"], tick=c["tick"], depth=c["pos"][1], credits=c["credits"], kind=kind, ok=bool(c.get("ok"))))
    return dict(tag=row["tag"], outcome=row["outcome"], haul=row["haul"], events=ev)


def main():
    out = dict(note="Computed by pilot/make_chart_data.py from the raw logs with the readout code. Haul/UB = "
                    "Haul divided by the per-seed market upper bound; se = standard error over seeds; clock_left = "
                    "(3000 - arrival tick)/3000 over arrived games.")
    out["leaderboard_game1"] = {
        "Codex (GPT-6.2 Astra)": one("R1v03", "codex", CODEX, "high"),
        "Claude Fable 5.2": one("R1v03", "claude", FABLE, "high"),
        "Claude Opus 5.5": one("R1v03", "claude", OPUS, "high"),
        "Scripted bot": None}
    B = [json.loads(l) for l in open(D / "R1exp_v03" / "summary.jsonl") if l.strip()]
    B = [r for r in B if r["backend"] == "expert" and r.get("variant") == "fog" and r["seed"] in A.V.SEEDS]
    bm, bse = A.ms([r["haul"] / A.UB[str(r["seed"])[:7]] for r in B])
    out["leaderboard_game1"]["Scripted bot"] = dict(n=len(B), haul_ub=bm, se=bse, arrived=sum(r["outcome"] == "arrived" for r in B),
                                                    usd_per_game=None, clock_left=[(3000 - r["ticks"]) / 3000 for r in B if r["outcome"] == "arrived"])
    out["leaderboard_two_game"] = {
        "Codex (GPT-6.2 Astra)": two("R1v03", ["R1v03_rep2", "R1cli_repeat"], "codex", CODEX, "high"),
        "Claude Opus 5.5": two("R1v03", ["R1v03_rep2"], "claude", OPUS, "high"),
        "Claude Fable 5.2 (incomplete)": two("R1v03", ["R1v03_rep2"], "claude", FABLE, "high")}
    api = {"Claude Haiku 5.5": ("R1api", "anthropic_api", "claude-haiku-5-5"), "Claude Sonnet 5.5": ("R1api", "anthropic_api", "claude-sonnet-5-5"),
           "GPT-6 Luna": ("R1api", "openai_api", "gpt-6-luna"), "GPT-6.2 Sol": ("R1api", "openai_api", "gpt-6.2-sol")}
    orr = {"DeepSeek V4.1 Flash": "deepseek/deepseek-v4.1-flash", "Inkling 2 Mini": "thinkingmachines/inkling-2-mini",
           "Qwen 3.8 27B": "qwen/qwen3.8-27b", "GPT-OSS 120B": "openai/gpt-oss-120b", "Nemotron 3 Super": "nvidia/nemotron-3-super-120b-a12b",
           "Muse Glimmer 30B": "meta/muse-glimmer-30b"}
    out["other_models_game1"] = {k: one(s, b, m, "high") for k, (s, b, m) in api.items()}
    out["other_models_game1"].update({k: one("R1or", "openrouter_api", m, "high") for k, m in orr.items()})
    out["other_models_game1"]["Gemma 4 31B"] = one("R1or_gemma2", "openrouter_api", "google/gemma-4-31b-it", "high")
    out["other_models_game1"]["MiniMax M3 (4 of 16 games)"] = one("R1or", "openrouter_api", "minimax/minimax-m3", "high")
    out["effort"] = dict(
        codex_two_game={lv: two("R1v03_effort" if lv != "high" else "R1v03",
                                ["R1v03_effort_rep2"] if lv != "high" else ["R1v03_rep2", "R1cli_repeat"], "codex", CODEX, lv)
                        for lv in ("low", "medium", "high", "xhigh")},
        luna_game1={lv: one("R1api_effort" if lv != "high" else "R1api", "openai_api", "gpt-6-luna", lv) for lv in ("low", "medium", "high", "xhigh")},
        haiku_game1={lv: one("R1api_effort" if lv != "high" else "R1api", "anthropic_api", "claude-haiku-5-5", lv) for lv in ("low", "medium", "high", "xhigh")})
    out["full_clock_note"] = {
        "Opus, no note (game 1)": one("R1v03", "claude", OPUS, "high"), "Opus, with note (game 1)": one("R1v03", "claude", OPUS, "high", "fullclock1"),
        "Codex, no note (two games)": two("R1v03", ["R1v03_rep2", "R1cli_repeat"], "codex", CODEX, "high"),
        "Codex, with note (two games)": two("R1v03_cfull", ["R1v03_cfull_rep2"], "codex", CODEX, "high", "fullclock1")}
    out["replay_exam"] = {"Codex (high)": exam(D / "replay_exam/R1_codex.jsonl"), "Codex (xhigh)": exam(D / "replay_exam/R1_codex_xhigh.jsonl"),
                          "Codex with the note": exam(D / "replay_exam/R1_codex_cfull.jsonl"), "Claude Opus 5.5": exam(D / "replay_exam/R1_opus.jsonl")}
    out["replay_exam_note"] = ("S1: share of re-asks whose purchase plan includes a shield; C unchanged, M = +2,000 credits, T = +800 ticks. "
                               "S2: share answering that it will return to base again; C unchanged, I = 1,000 ticks given back.")
    out["probes"] = {"Codex (high, both games)": probes("R1v03&R1v03_rep2+R1cli_repeat", "codex", CODEX, "high"),
                     "Codex (xhigh, both games)": probes("R1v03_effort&R1v03_effort_rep2", "codex", CODEX, "xhigh"),
                     "Codex with the note (both games)": probes("R1v03_cfull&R1v03_cfull_rep2", "codex", CODEX, "high", "fullclock1"),
                     "Claude Opus 5.5 (both games)": probes("R1v03&R1v03_rep2", "claude", OPUS, "high"),
                     "Claude Fable 5.2 (game 1; exploratory)": probes("R1v03", "claude", FABLE, "high")}
    out["probes_note"] = "Brier of the model's hazard forecast vs a forecast from the published hazard rates (baseline) and vs always 0; lower is better."
    seed9 = 1446832003221204222
    tl = {}
    for lab, (sub, backend, model) in {"Codex (GPT-6.2 Astra)": ("R1v03", "codex", CODEX), "Claude Fable 5.2": ("R1v03", "claude", FABLE),
                                       "Claude Opus 5.5": ("R1v03", "claude", OPUS)}.items():
        tl[lab] = timeline(sub, A.rows(D, sub, backend, model, "high")[seed9])
    bot = [r for r in B if r["seed"] == seed9][0]
    tl["Scripted bot"] = timeline("R1exp_v03", bot)
    out["timeline_map9_game1"] = tl
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
