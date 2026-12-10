#!/usr/bin/env python3
"""Build results/packet/cost_per_score.json: what each setup's games cost at list prices, against its score.

    python scripts/build_cost_per_score.py --data DATA            rewrite results/packet/cost_per_score.json
    python scripts/build_cost_per_score.py --data DATA --check    compare a rebuild with the committed file, and
                                                                  reproduce the costs results/packet/figures.json prints

DATA is a copy of the log dataset (the folder that holds logs/). Read-only on everything else; no model is called.

Cost of one game: each call's logged token counts priced at list prices, summed.
  * Codex and OpenAI-style counts: (input - cached) * input rate + cached * cache-read rate + output * output rate;
  * Claude-style counts:           input * input rate + cache reads * cache-read rate + output * output rate
                                   + one-hour cache writes * 2 * input rate + five-minute cache writes * 1.25 * input rate
                                   (a cache write with no recorded type is priced as five-minute, the default);
  output tokens include reasoning tokens, so reasoning is priced once, as output; $ per million tokens. This is the
  cost method of results/packet/figures.json (speed_cost.cost_basis) and pilot/arm_table.py game(), with cache writes
  priced by their recorded type.
Prices: pilot/arm_table.py PRICE (Claude Fable 5.2, Claude Opus 5.5, GPT-6.2 Astra), pilot/api_backends.py PRICE
(Claude Sonnet 5.5), figures.json speed_cost.price_table (GPT-6.2 Sol, GPT-6 Astra) and LIST_PRICES below
(GLM 5.3 Flash, DeepSeek V4.1 Flash: list prices as of 2026-12-09, from the pages named there). GPT-6 Luna and
Claude Haiku 5.5 have only a spend-limit entry in pilot/api_backends.py (cached input at the full input rate, no
source), so their cost fields stay empty.
Score: mean share (Haul / the map's UB_market, games averaged within a map, mean over the 16 maps, one standard error
over maps), with the selection of the readouts (pilot/readout_r2_codex.py): the last summary row per map for the
setting, fog, rules dh-0.3, games cut short by the run's stop left out, backend failures left out. Every score row
must equal the one in figures.json (rank) or effort_lines.json.

A call-log line is projected lexically (results/packet/watch_r2/build_tools/projjson.py): only the fields in
CALL_FIELDS are decoded. Reply text, notes and reasoning text are stepped over; the reply is only classified (empty,
"API Error" or other) from its undecoded span.
"""
import argparse
import ast
import json
import statistics
import sys
from math import sqrt
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "results/packet/watch_r2/build_tools"))
import projjson  # noqa: E402

PACKET = REPO / "results/packet"
OUT = PACKET / "cost_per_score.json"
GENERATED = "2026-12-09"
NEAR_ZERO = 0.01           # a mean share below one hundredth of the ceiling
LOGS = None                # DATA/logs, set in main()

# ---- the only call-log fields that are ever decoded -----------------------------------------------------------------
TOKEN_FIELDS = {
    "input_tokens": True, "output_tokens": True,
    "cached_input_tokens": True, "reasoning_output_tokens": True, "cache_write_input_tokens": True,   # Codex / OpenAI style
    "cache_creation_input_tokens": True, "cache_read_input_tokens": True,                              # Claude style
    "cache_creation": {"ephemeral_1h_input_tokens": True, "ephemeral_5m_input_tokens": True},
    "output_tokens_details": {"thinking_tokens": True},                                                # a count, not text
}
CALL_FIELDS = {"valid": True, "dt": True,
               "meta": {"usd": True, "cost": True, "stop_reason": True, "finish_reason": True, "usage": TOKEN_FIELDS}}


def _span(line, key):
    """Undecoded text span of a top-level key's value, or None."""
    s, i = line, projjson._ws(line, 0)
    if s[i] != "{":
        return None
    i = projjson._ws(s, i + 1)
    while s[i] != "}":
        k, i = projjson.DECODER.raw_decode(s, i)
        i = projjson._ws(s, i)
        i = projjson._ws(s, i + 1)          # the colon
        j = projjson._skip(s, i)
        if k == key:
            return s[i:j]
        i = projjson._ws(s, j)
        if s[i] == ",":
            i = projjson._ws(s, i + 1)
    return None


def _raw_class(line):
    """'empty', 'api_error' or 'text' for the reply, from the undecoded span (arm_table.game's tests on raw)."""
    sp = _span(line, "raw")
    if sp is None or sp in ("null", '""'):
        return "empty"
    body = sp[1:-1]
    for esc in ("\\n", "\\t", "\\r", " "):
        body = body.replace(esc, "")
    if not body:
        return "empty"
    return "api_error" if sp.startswith('"API Error') else "text"


def _flag(line, key):
    """True if meta.<key> is present and truthy, judged from its undecoded span."""
    m = _span(line, "meta")
    if not m or m[0] != "{":
        return False
    sp = _span(m, key)
    return sp is not None and sp not in ("null", "false", '""', "0", "[]", "{}")


def read_calls(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            r = projjson.project(line, CALL_FIELDS)
            r["meta"] = r.get("meta") or {}
            r["raw_class"] = _raw_class(line)
            r["refusal"] = _flag(line, "refusal")
            out.append(r)
    return out


# ---- constants taken from the repo source (parsed, never imported or executed) --------------------------------------
def _literal(pyfile, name):
    tree = ast.parse(Path(pyfile).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value), node.lineno, node.end_lineno
    raise SystemExit(f"{name} not found in {pyfile}")


def load_repo_constants():
    arm_price, a0, a1 = _literal(REPO / "pilot/arm_table.py", "PRICE")
    api_price, b0, b1 = _literal(REPO / "pilot/api_backends.py", "PRICE")
    ub, _, _ = _literal(REPO / "pilot/arm_table.py", "UB")
    for k, v in json.loads((REPO / "pilot/ub_r2.json").read_text()).items():
        ub.setdefault(k, v)
    r1, _, _ = _literal(REPO / "pilot/v1_table.py", "SEEDS")
    r2 = [int(x) for x in (REPO / "results/round2/seeds.txt").read_text().split()]
    return dict(arm_price=arm_price, arm_lines=(a0, a1), api_price=api_price, api_lines=(b0, b1), UB=ub, R1=r1, R2=r2)


K = load_repo_constants()
R1, R2 = set(K["R1"]), set(K["R2"])
FIG = json.loads((PACKET / "figures.json").read_text())
_PT = FIG["speed_cost"]["price_table"]

# ---- the price table ------------------------------------------------------------------------------------------------
# (uncached input, five-minute cache write, cache read, output), $ per million tokens
RATES = {
    "claude-fable-5-2": tuple(K["arm_price"]["claude-fable-5-2"]),
    "claude-opus-5-5": tuple(K["arm_price"]["claude-opus-5-5"]),
    "gpt-6.2-astra": tuple(K["arm_price"]["gpt-6.2-astra"]),
    "claude-sonnet-5-5": tuple(K["api_price"]["claude-sonnet-5-5"]),
    "gpt-6.2-sol": tuple(_PT["rows"]["GPT-6.2 Sol"]),
    "gpt-6-astra": tuple(_PT["rows"]["GPT-6 Astra"]),
}
# cross-checks between the files that carry the same entry
for _m in ("claude-fable-5-2", "claude-opus-5-5", "gpt-6.2-astra"):
    assert tuple(K["api_price"][_m]) == RATES[_m], _m
for _name, _m in (("Claude Fable 5.2", "claude-fable-5-2"), ("Claude Opus 5.5", "claude-opus-5-5"), ("GPT-6.2 Astra", "gpt-6.2-astra"),
                  ("Claude Sonnet 5.5", "claude-sonnet-5-5")):
    assert tuple(_PT["rows"][_name]) == RATES[_m], _name

# Entries of pilot/api_backends.py PRICE that are not list prices: the spend limit's entries for two models (no source;
# the cache-read slot repeats the input rate), and the $0 the two Perplexity models were played at.
GUARD_ONLY = {m: tuple(K["api_price"][m]) for m in ("gpt-6-luna", "claude-haiku-5-5")}
PROMO_ZERO = {m: tuple(K["api_price"][m]) for m in ("perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash")}
assert all(v == (0.0, 0.0, 0.0, 0.0) for v in PROMO_ZERO.values())
for _m, _r in GUARD_ONLY.items():
    assert _r[2] == _r[0], _m

DISPLAY = {"claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5",
           "claude-haiku-5-5": "Claude Haiku 5.5", "gpt-6.2-astra": "GPT-6.2 Astra", "gpt-6.2-sol": "GPT-6.2 Sol",
           "gpt-6-astra": "GPT-6 Astra", "gpt-6-luna": "GPT-6 Luna", "perplexity/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
           "perplexity/glm-5.3-flash": "GLM 5.3 Flash"}
VIA = {"codex": ("CLI", "Codex CLI"), "claude": ("CLI", "Claude Code"), "perplexity_api": ("API", "Perplexity API"),
       "openai_api": ("API", "OpenAI API"), "anthropic_api": ("API", "Anthropic API"), "openrouter_api": ("API", "OpenRouter API")}

AS, SOL, A6 = "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra"
FB, OP, SN, HK, LU = "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "gpt-6-luna"
DS, GL = "perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash"

# ---- two list prices that are not in the results packet: the Perplexity models were played at $0 ----------------------
# List prices as of 2026-12-09, from the pages named in `source`. Same slots as RATES; neither page lists a cache-write
# rate (None), and these games logged no cache-write tokens (asserted in main()).
LIST_PRICES = {
    GL: dict(
        rates=(0.15, None, 0.03, 0.50),
        price_basis="post-promotion list price (Perplexity)",
        source="https://docs.perplexity.ai/docs/orchestrator/models, read 2026-12-09",
        date="2026-12-09",
        quote=("After that date [December 15, 2026], the model costs $0.15 per million input tokens, $0.50 per million output tokens, "
               "and $0.03 per million cache-read tokens."),
        reasoning="The page's Billing section says reasoning tokens are billed at the output rate.",
        note=("Output tokens here include reasoning tokens. No cache-write rate is listed and these games logged no cache-write "
              "tokens. The games themselves were played at $0, before December 15, 2026."),
        row_note=("The provider's price for this model was $0 when these games were played. The cost shown is the same tokens at the "
                  "price the provider publishes for after December 15, 2026."),
    ),
    DS: dict(
        rates=(0.30, None, 0.006, 1.20),
        price_basis="model maker's API list price (DeepSeek); played via Perplexity",
        source="https://api-docs.deepseek.com/quick_start/pricing, read 2026-12-09, model `deepseek-flash` (version DeepSeek-V4.1-Flash-1017)",
        date="2026-12-09",
        quote=None,
        reasoning=("The page does not state how thinking tokens are charged; they are priced as output here, as Perplexity's page "
                   "does for its models."),
        note=("Standard (peak) rates: input is the cache-miss rate and cached input is the cache-hit rate. Peak rates are used because "
              "off-peak rates are half. Perplexity's page lists only a $0 price for this model and no later price, so the model "
              "maker's own API price is used. The games were played via Perplexity at $0, and the cached-input share is the one "
              "logged there. These games logged no cache-write tokens."),
        row_note=("The provider's price for this model was $0 when these games were played, and it publishes no later price for it. "
                  "The cost shown is the same tokens at the model maker's own API list price (standard rates), with the cached-input "
                  "share as the provider logged it; thinking tokens are priced as output."),
    ),
}
for _m, _e in LIST_PRICES.items():
    assert _m in PROMO_ZERO and _m not in RATES, _m
    RATES[_m] = _e["rates"]
DEFAULT_BASIS = "API list price"
PRICE_BASIS = {m: e["price_basis"] for m, e in LIST_PRICES.items()}


# ---- rows: which games make up each row ----------------------------------------------------------------------------
# Folder maps are the readout scripts' own (pilot/readout_r2_codex.py, readout_r2_astra_curve.py, readout_r2_opus.py,
# readout_r2_o2_2g.py, readout_r2_c1.py, readout_sonnet.py, readout_pplx.py, readout_nov30.py, make_chart_data.py).
# A slot is one game per map; folders inside a slot are merged, the later folder winning (Round 1 Astra high takes
# game 2 from R1cli_repeat on four maps and from R1v03_rep2 on the other twelve).
def spec(id, model, think, backend, slots, rnd, leaderboard=False, effort_line=False, hint=None):
    return dict(id=id, model=model, think=think, backend=backend, slots=slots, round=rnd, leaderboard=leaderboard,
                effort_line=effort_line, hint=hint)


G12 = [["R2"], ["R2_rep2"]]
E12 = [["R2_effort"], ["R2_effort_rep2"]]
P12 = [["R2_pplx"], ["R2_pplx_rep2"]]
# the Round 2 leaderboard (figures.json rank.rows = findings.json leaderboard.rows) and every level of effort_lines.json
ROWS = [
    spec("fable_high", FB, "high", "claude", G12, 2, leaderboard=True),
    spec("astra_high", AS, "high", "codex", G12, 2, leaderboard=True, effort_line=True),
    spec("sol_high", SOL, "high", "codex", G12, 2, leaderboard=True, effort_line=True),
    spec("astra6_high", A6, "high", "codex", [["R2_gen"], ["R2_gen_rep2"]], 2, leaderboard=True),
    spec("deepseek_high", DS, "high", "perplexity_api", P12, 2, leaderboard=True, effort_line=True),
    spec("opus_high", OP, "high", "claude", G12, 2, leaderboard=True, effort_line=True),
    spec("glm_high", GL, "high", "perplexity_api", P12, 2, leaderboard=True),
    spec("sonnet_high", SN, "high", "claude", G12, 2, leaderboard=True),
    spec("astra_low", AS, "low", "codex", E12, 2, effort_line=True),
    spec("astra_medium", AS, "medium", "codex", E12, 2, effort_line=True),
    spec("astra_xhigh", AS, "xhigh", "codex", E12, 2, effort_line=True),
    spec("opus_low", OP, "low", "claude", [["R2_effort"]], 2, effort_line=True),
    spec("opus_xhigh", OP, "xhigh", "claude", E12, 2, effort_line=True),
    spec("sol_xhigh", SOL, "xhigh", "codex", E12, 2, effort_line=True),
    spec("deepseek_low", DS, "low", "perplexity_api", [["R2_pplx"]], 2, effort_line=True),
    spec("deepseek_medium", DS, "medium", "perplexity_api", P12, 2, effort_line=True),
    spec("deepseek_xhigh", DS, "xhigh", "perplexity_api", P12, 2, effort_line=True),
    spec("r1_astra_low", AS, "low", "codex", [["R1v03_effort"], ["R1v03_effort_rep2"]], 1, effort_line=True),
    spec("r1_astra_medium", AS, "medium", "codex", [["R1v03_effort"], ["R1v03_effort_rep2"]], 1, effort_line=True),
    spec("r1_astra_high", AS, "high", "codex", [["R1v03"], ["R1v03_rep2", "R1cli_repeat"]], 1, effort_line=True),
    spec("r1_astra_xhigh", AS, "xhigh", "codex", [["R1v03_effort"], ["R1v03_effort_rep2"]], 1, effort_line=True),
    spec("r1_sol_high", SOL, "high", "codex", [["R1gen_cli"], ["R1gen_cli_rep2"]], 1, effort_line=True),
    spec("r1_sol_xhigh", SOL, "xhigh", "codex", [["R1gen_cli_xhigh"]], 1, effort_line=True),
    spec("r1_astra6_high", A6, "high", "codex", [["R1gen_cli"], ["R1gen_cli_rep2"]], 1, effort_line=True),
    spec("r1_astra6_xhigh", A6, "xhigh", "codex", [["R1gen_cli_xhigh"]], 1, effort_line=True),
] + [spec(f"r1_luna_{t}", LU, t, "openai_api", [["R1api" if t == "high" else "R1api_effort"]], 1, effort_line=True)
     for t in ("low", "medium", "high", "xhigh")] \
  + [spec(f"r1_haiku_{t}", HK, t, "anthropic_api", [["R1api" if t == "high" else "R1api_effort"]], 1, effort_line=True)
     for t in ("low", "medium", "high", "xhigh")]

# arms whose cost figures.json prints but that are not rows here (the advice-note arms and the Round 1 Claude Code
# arms of speed_cost.cost_basis): used by --check only
CHECK_ONLY = [
    spec("astra_hold", AS, "high", "codex", [["R2_hold1"], ["R2_hold1_rep2"]], 2, hint="hold1"),
    spec("astra_clock", AS, "high", "codex", [["R2_clock1"], ["R2_clock1_rep2"]], 2, hint="clock1"),
    spec("astra_both", AS, "high", "codex", [["R2_fullclock1"], ["R2_fullclock1_rep2"]], 2, hint="fullclock1"),
    spec("r1_fable_high", FB, "high", "claude", [["R1v03"], ["R1v03_rep2"]], 1),
    spec("r1_opus_high", OP, "high", "claude", [["R1v03"], ["R1v03_rep2"]], 1),
    spec("r1_opus_both", OP, "high", "claude", [["R1v03"]], 1, hint="fullclock1"),
]
OPENROUTER_R1 = {"DeepSeek V4.1 Flash": ("R1or", "deepseek/deepseek-v4.1-flash"), "Gemma 4 31B": ("R1or_gemma2", "google/gemma-4-31b-it"),
                 "Inkling 2 Mini": ("R1or", "thinkingmachines/inkling-2-mini"), "Qwen 3.8 27B": ("R1or", "qwen/qwen3.8-27b"),
                 "GPT-OSS 120B": ("R1or", "openai/gpt-oss-120b"), "Nemotron 3 Super": ("R1or", "nvidia/nemotron-3-super-120b-a12b"),
                 "Muse Glimmer 30B": ("R1or", "meta/muse-glimmer-30b"), "MiniMax M3": ("R1or", "minimax/minimax-m3")}


# ---- the selection and the cost of one game -------------------------------------------------------------------------
def summary_rows(sub):
    f = LOGS / sub / "summary.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]


def select(sub, model, think="high", hint=None, seeds=None, backend=None):
    """Last summary row per seed for the arm: fog, rules dh-0.3, the stated hint, games cut short by the run's stop
    (outcome quota_stop) left out, as pilot/readout_r2_codex.py does."""
    last = {}
    for r in summary_rows(sub):
        if r["model"] != model or (backend and r["backend"] != backend) or r.get("think") != think:
            continue
        if r.get("variant") != "fog" or r.get("rules_version") != "dh-0.3" or (r.get("hint") or None) != hint \
                or str(r["outcome"]).startswith("quota"):
            continue
        if seeds is not None and r["seed"] not in seeds:
            continue
        last[r["seed"]] = r
    return last


def price_call(tokens, rates):
    """List-price cost of one call's logged tokens. rates = (input, 5-minute cache write, cache read, output) per million.
    Returns (usd, usd if every Claude cache write were priced at the 5-minute rate)."""
    pu, pw, pr, po = rates
    out = (tokens.get("output_tokens") or 0) * po
    if "cached_input_tokens" in tokens:                     # Codex / OpenAI style: input_tokens includes the cached part
        i, cr = tokens.get("input_tokens") or 0, tokens.get("cached_input_tokens") or 0
        usd = ((i - cr) * pu + cr * pr + out) / 1e6
        return usd, usd
    cw = tokens.get("cache_creation_input_tokens") or 0     # Claude style: three disjoint input counts
    cc = tokens.get("cache_creation") or {}
    w1h, w5m = cc.get("ephemeral_1h_input_tokens") or 0, cc.get("ephemeral_5m_input_tokens") or 0
    untyped = cw - w1h - w5m                                # no type recorded: the 5-minute rate (the default cache)
    base = (tokens.get("input_tokens") or 0) * pu + (tokens.get("cache_read_input_tokens") or 0) * pr + out
    return (base + w1h * 2.0 * pu + (w5m + untyped) * pw) / 1e6, (base + cw * pw) / 1e6


def game(sub, row, UB, rates):
    """One game's score and cost.  rates None = no price entry (cost stays None unless the calls logged their own)."""
    calls = read_calls(LOGS / sub / f"{row['tag']}.calls.jsonl")
    empty = 0
    tok = dict(input_uncached=0, cache_read=0, cache_write_1h=0, cache_write_5m=0, cache_write_untyped=0, output=0,
               reasoning=0, codex_cache_write_field=0)
    usd_logged = usd_tokens = usd_tokens_125 = cc_report = 0.0
    cc = dict(calls=0, equal_1h_rate=0)
    n_logged = n_tok = n_cc = 0
    for c in calls:
        m = c["meta"]
        u = m.get("usage") or {}
        sr = m.get("stop_reason") or m.get("finish_reason")
        refused = c["refusal"] or sr == "refusal"
        if not c.get("valid") and not refused and not (c["raw_class"] == "empty" and sr in ("max_tokens", "length")) \
                and c["raw_class"] in ("empty", "api_error"):
            empty += 1
        if m.get("usd") is not None:
            usd_logged += m["usd"]; n_logged += 1
        if m.get("cost") is not None:
            cc_report += m["cost"]; n_cc += 1
        if u:
            n_tok += 1
            if "cached_input_tokens" in u:
                i, cr = u.get("input_tokens") or 0, u.get("cached_input_tokens") or 0
                tok["input_uncached"] += i - cr; tok["cache_read"] += cr
                tok["reasoning"] += u.get("reasoning_output_tokens") or 0
                tok["codex_cache_write_field"] += u.get("cache_write_input_tokens") or 0
            else:
                cw_types = u.get("cache_creation") or {}
                w1h, w5m = cw_types.get("ephemeral_1h_input_tokens") or 0, cw_types.get("ephemeral_5m_input_tokens") or 0
                tok["input_uncached"] += u.get("input_tokens") or 0
                tok["cache_read"] += u.get("cache_read_input_tokens") or 0
                tok["cache_write_1h"] += w1h; tok["cache_write_5m"] += w5m
                tok["cache_write_untyped"] += (u.get("cache_creation_input_tokens") or 0) - w1h - w5m
                tok["reasoning"] += (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            tok["output"] += u.get("output_tokens") or 0
            if rates is not None:
                a, b = price_call(u, rates)
                usd_tokens += a; usd_tokens_125 += b
                if m.get("cost") is not None:           # Claude Code's own per-call report, against the tokens at list
                    cc["calls"] += 1
                    cc["equal_1h_rate"] += abs(a - m["cost"]) < 0.0005
    seed = row["seed"]
    return dict(seed=seed, sub=sub, tag=row["tag"], outcome=row["outcome"], haul=row["haul"], ticks=row["ticks"],
                norm=row["haul"] / UB[str(seed)[:7]], calls=len(calls), calls_in_summary=row["calls"],
                calls_file_is_own=len(calls) == row["calls"],
                backend_failure=row["outcome"] == "invalid_streak" and empty >= 5, tok=tok,
                usd_logged=usd_logged if n_logged else None,
                usd_tokens=usd_tokens if (rates is not None and n_tok) else None,
                usd_tokens_125=usd_tokens_125 if rates is not None else None,
                cc_report=cc_report if n_cc else None, n_calls_with_tokens=n_tok, cc_fit=cc)


def ms(x):
    n = len(x)
    if not n:
        return float("nan"), float("nan")
    m = sum(x) / n
    return m, (sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n) if n > 1 else float("nan"))


def level(games_by_seed):
    """Mean share over maps (games averaged within a map first) and its standard error over maps."""
    return ms([sum(g["norm"] for g in gs) / len(gs) for gs in games_by_seed.values() if gs])


_CACHE = {}


def play(s):
    """All games of a row: {seed: [game, ...]} in slot order, backend failures left out (returned separately)."""
    if s["id"] in _CACHE:
        return _CACHE[s["id"]]
    seeds = R2 if s["round"] == 2 else R1
    rates = RATES.get(s["model"]) or GUARD_ONLY.get(s["model"])
    out, failed = {}, []
    for slot_no, slot in enumerate(s["slots"], 1):
        sel = {}
        for sub in slot:
            sel.update({seed: (sub, r) for seed, r in select(sub, s["model"], s["think"], s["hint"], seeds, s["backend"]).items()})
        for seed, (sub, r) in sel.items():
            g = game(sub, r, K["UB"], rates)
            g["slot"] = slot_no
            (failed if g["backend_failure"] else out.setdefault(seed, [])).append(g)
    _CACHE[s["id"]] = (out, failed)
    return out, failed


def bot_games():
    out = {}
    for r in summary_rows("R2_bot"):
        if r["backend"] == "expert" and r.get("variant") == "fog" and r["seed"] in R2:
            out[r["seed"]] = [dict(seed=r["seed"], sub="R2_bot", tag=r["tag"], outcome=r["outcome"], haul=r["haul"],
                                   norm=r["haul"] / K["UB"][str(r["seed"])[:7]], slot=1)]
    return out


def cost_of(g, basis="list"):
    """The game's cost: 'list' (tokens at list prices), 'cc' (Claude Code's own report), 'logged' (an API's logged cost)."""
    return {"list": g["usd_tokens"], "cc": g["cc_report"], "logged": g["usd_logged"]}[basis]


def stats(games, basis="list"):
    """Mean, median and total cost over the games whose calls file is their own, and $ per 1,000 credits banked."""
    own = [g for g in games if g["calls_file_is_own"] and cost_of(g, basis) is not None]
    if not own:
        return None
    c = [cost_of(g, basis) for g in own]
    haul = sum(g["haul"] for g in own)
    return dict(n=len(own), mean=sum(c) / len(c), median=statistics.median(c), total=sum(c),
                per_1000_haul=(sum(c) / haul * 1000) if haul else None)


def flat(d, slot=None):
    return [g for v in d.values() for g in v if slot is None or g["slot"] == slot]


def r4(x):
    return None if x is None else round(x, 4)


def r2(x):
    return None if x is None else round(x, 2)


# ---- the published score rows this file must agree with ---------------------------------------------------------------
def published_scores():
    """id -> (mean, se, games, arrived, decimals) from figures.json rank (4 decimals) and effort_lines.json (3 decimals)."""
    pub = {}
    rank = FIG["rank"]
    for key in ("rows", "rows_other_settings"):
        for r in rank[key]:
            pub[r["id"]] = dict(mean=r["mean"], se=r["se"], games=r["games"], arrived=r["arrived"], dec=4, where=f"figures.json rank.{key}")
    pub["bot"] = dict(mean=rank["reference"]["value"], se=rank["reference"]["se"], games=rank["reference"]["games"],
                      arrived=rank["reference"]["arrived"], dec=4, where="figures.json rank.reference")
    eff = json.loads((PACKET / "effort_lines.json").read_text())
    short = {"GPT-6.2 Astra": "astra", "Claude Opus 5.5": "opus", "GPT-6.2 Sol": "sol", "DeepSeek V4.1 Flash": "deepseek",
             "GPT-6 Luna": "luna", "Claude Haiku 5.5": "haiku", "GPT-6 Astra": "astra6"}
    listed = []
    for rnd, prefix in (("round2", ""), ("round1", "r1_")):
        for m in eff[rnd]:
            for lv in m["levels"]:
                rid = f"{prefix}{short[m['model']]}_{lv['level']}"
                listed.append(rid)
                e = dict(mean=lv["mean"], se=lv["se"], games=lv["games"], arrived=lv["arrived"], dec=3, where=f"effort_lines.json {rnd}")
                pub.setdefault(rid, e)
                pub[rid]["effort_line"] = e
    return pub, listed


def frontier(rows):
    """ids of rows such that no other row in the set is both cheaper and higher-scoring (unrounded means)."""
    return [r["id"] for r in rows if not any(o["_usd"] < r["_usd"] and o["_share"] > r["_share"] for o in rows if o is not r)]


def build():
    pub, effort_ids = published_scores()
    ids = [s["id"] for s in ROWS]
    missing_rows = sorted(set(effort_ids) - set(ids)), sorted(i for i in pub if i not in ids and i != "bot")
    assert not missing_rows[0] and not missing_rows[1], f"rows of the packet not covered: {missing_rows}"
    assert sorted(r["id"] for r in FIG["rank"]["rows"]) == sorted(s["id"] for s in ROWS if s["leaderboard"]), \
        "leaderboard rows differ from figures.json rank.rows"
    findings = json.loads((PACKET / "findings.json").read_text())
    assert sorted(r["name"] for r in findings["leaderboard"]["rows"]) == \
        sorted([r["name"] for r in FIG["rank"]["rows"]] + ["Scripted bot"]), "findings.json leaderboard differs"

    rows, score_checks, log = [], [], []
    for s in ROWS:
        d, failed = play(s)
        gs = flat(d)
        mean, se = level(d)
        arrived = sum(g["outcome"] == "arrived" for g in gs)
        via, via_detail = VIA[s["backend"]]
        model = DISPLAY[s["model"]]
        priced = s["model"] in RATES
        promo = s["model"] in PROMO_ZERO
        st = stats(gs, "list") if priced else None
        if s["model"] in LIST_PRICES:       # what the two list prices assume about these logs
            assert all(g["tok"]["cache_write_1h"] + g["tok"]["cache_write_5m"] + g["tok"]["cache_write_untyped"]
                       + g["tok"]["codex_cache_write_field"] == 0 for g in gs), "cache-write tokens logged, and no cache-write rate listed"
            assert all(g["tok"]["reasoning"] <= g["tok"]["output"] for g in gs), "reasoning tokens are not inside output tokens"
            assert all(g["usd_logged"] == 0 for g in gs), "these games were not played at $0"
        tok_games = [g for g in gs if g["calls_file_is_own"]]
        tok = {k: round(sum(g["tok"][k] for g in tok_games) / len(tok_games)) for k in
               ("input_uncached", "cache_read", "cache_write_1h", "cache_write_5m", "cache_write_untyped", "output", "reasoning")}
        row = dict(
            id=s["id"], label=f"{model} ({s['think']})", model=model, effort=s["think"],
            map_set="Round 2" if s["round"] == 2 else "Round 1",
            on_leaderboard=s["leaderboard"], in_effort_lines=s["effort_line"],
            played_via=via, played_via_detail=via_detail,
            usd_is_notional=(via == "CLI" or promo) if st else None,
            free_promo=promo,
            price_table_entry=model if priced else None,
            price_basis=PRICE_BASIS.get(s["model"], DEFAULT_BASIS) if priced else None,
            n_games=len(gs), n_maps=len(d), games_per_map=max(len(v) for v in d.values()),
            n_games_with_cost=st["n"] if st else 0,
            mean_share=r4(mean), se=r4(se), arrived=arrived,
            usd_per_game_mean=r2(st["mean"]) if st else None, usd_per_game_median=r2(st["median"]) if st else None,
            usd_total=r2(st["total"]) if st else None,
            tokens_per_game_mean=dict(input_uncached=tok["input_uncached"], cached_input=tok["cache_read"],
                                      cache_write=tok["cache_write_1h"] + tok["cache_write_5m"] + tok["cache_write_untyped"],
                                      output_including_reasoning=tok["output"]),
        )
        row["_usd"], row["_share"], row["_se"], row["_round"], row["_spec"] = (st["mean"] if st else None), mean, se, s["round"], s
        rows.append(row)
        p = pub[s["id"]]
        ok = (round(mean, p["dec"]) == round(p["mean"], p["dec"]) and round(se, p["dec"]) == round(p["se"], p["dec"])
              and len(gs) == p["games"] and arrived == p["arrived"])
        e = p.get("effort_line")
        ok_e = e is None or (round(mean, 3) == e["mean"] and round(se, 3) == e["se"] and len(gs) == e["games"] and arrived == e["arrived"])
        score_checks.append((s["id"], ok and ok_e))
        log.append(f"{s['id']:16s} games {len(gs):2d} (cost on {st['n'] if st else 0:2d}) share {mean:.4f} ± {se:.4f} arrived {arrived:2d}"
                   f"  published {p['mean']} ± {p['se']} [{p['where']}] {'OK' if ok and ok_e else 'DIFFERS'}"
                   + (f"  $ {st['mean']:.2f} a game" if st else "  $ none")
                   + (f"  backend failures left out {len(failed)}" if failed else ""))

    # the scripted bot: a leaderboard row with no model calls
    b = bot_games()
    bm, bse = level(b)
    bg = flat(b)
    p = pub["bot"]
    okb = round(bm, 3) == round(p["mean"], 3) and round(bse, 4) == p["se"] and len(bg) == p["games"] \
        and sum(g["outcome"] == "arrived" for g in bg) == p["arrived"]
    score_checks.append(("bot", okb))
    log.append(f"{'bot':16s} games {len(bg):2d} share {bm:.4f} ± {bse:.4f}  published {p['mean']} ± {p['se']} [{p['where']}] "
               f"{'OK' if okb else 'DIFFERS'}")
    assert all(ok for _, ok in score_checks), [i for i, ok in score_checks if not ok]
    log.append(f"score rows equal to the published rows: {sum(ok for _, ok in score_checks)} of {len(score_checks)}")

    # ---- derived columns and the frontier ---------------------------------------------------------------------------------
    r2_priced = [r for r in rows if r["_round"] == 2 and r["_usd"] is not None]
    r1_priced = [r for r in rows if r["_round"] == 1 and r["_usd"] is not None]
    lead_priced = [r for r in r2_priced if r["on_leaderboard"]]
    on_all = set(frontier(r2_priced)) | set(frontier(r1_priced))
    on_lead = set(frontier(lead_priced))
    for r in rows:
        share, usd, se = r["_share"], r["_usd"], r["_se"]
        reasons = []
        if share < NEAR_ZERO:
            reasons.append("mean share below 0.01")
        if share <= 2 * se or share == 0:
            reasons.append("mean share within two standard errors of zero")
        r["score_near_zero"] = bool(reasons)
        r["score_near_zero_reason"] = "; ".join(reasons) or None
        if usd is None:
            r["share_per_usd"] = r["usd_per_0_01_share"] = None
            r["on_frontier"] = r["on_frontier_among_leaderboard_rows"] = None
            r["ratios_mislead"] = None
        else:
            r["share_per_usd"] = round(share / usd, 5)
            r["usd_per_0_01_share"] = round(usd / (share * 100), 2) if share > 0 else None
            r["on_frontier"] = r["id"] in on_all
            r["on_frontier_among_leaderboard_rows"] = (r["id"] in on_lead) if r["on_leaderboard"] else None
            r["ratios_mislead"] = bool(reasons)
        r["frontier_set"] = None if usd is None else ("Round 2 rows with a cost" if r["_round"] == 2 else "Round 1 rows with a cost")
        r["below_scripted_bot"] = (share < bm) if r["_round"] == 2 else None        # the bot played the Round 2 maps only
        notes = []
        if r["n_games_with_cost"] and r["n_games_with_cost"] != r["n_games"]:
            notes.append(f"Cost is over {r['n_games_with_cost']} of {r['n_games']} games: one game's call log is not its own and is "
                         "left out of cost, as in the results packet. The score is over all games.")
        if r["usd_is_notional"] and r["played_via"] == "CLI":
            notes.append("Played through a command-line client; the cost is the same tokens priced at API list rates.")
        if r["free_promo"]:
            notes.append(LIST_PRICES[r["_spec"]["model"]]["row_note"])
        if r["_spec"]["model"] in GUARD_ONLY and r["_usd"] is None:
            notes.append("No verified list price is recorded for this model, so the cost fields are empty.")
        if r["id"] == "sol_xhigh":
            notes.append("The results packet printed no cost for this row; it is priced here with the GPT-6.2 Sol rates the packet records.")
        if r["on_frontier"] and r["below_scripted_bot"]:
            notes.append(f"On the frontier only because the scripted bot ({bm:.3f} at $0) is left out of it: this row scores below the bot.")
        if r["ratios_mislead"]:
            notes.append("Score is near zero: share per dollar and dollars per 0.01 share are noise here. Do not rank or chart them.")
        r["notes"] = notes

    bot_row = dict(
        id="bot", label="Scripted bot", model="Scripted bot", effort=None, map_set="Round 2", on_leaderboard=True, in_effort_lines=False,
        played_via="script", played_via_detail="scripted player, no model calls", usd_is_notional=False, free_promo=False,
        price_table_entry=None, price_basis=None, n_games=len(bg), n_maps=len(b), games_per_map=1, n_games_with_cost=len(bg),
        mean_share=r4(bm), se=r4(bse), arrived=sum(g["outcome"] == "arrived" for g in bg),
        usd_per_game_mean=0.0, usd_per_game_median=0.0, usd_total=0.0,
        tokens_per_game_mean=dict(input_uncached=0, cached_input=0, cache_write=0, output_including_reasoning=0),
        score_near_zero=False, score_near_zero_reason=None, share_per_usd=None, usd_per_0_01_share=None,
        on_frontier=None, on_frontier_among_leaderboard_rows=None, ratios_mislead=None, frontier_set=None, below_scripted_bot=None,
        notes=["A script, not a model: it makes no model calls, so it costs $0 in tokens. It is a reference line, not a point on "
               "the cost axis, and it is left out of the frontier."])

    def order(r):
        return (0 if r["map_set"] == "Round 2" else 1, 0 if r["on_leaderboard"] else 1, -r["mean_share"])
    public_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows] + [bot_row]
    public_rows.sort(key=order)

    def fr(ids_on, pool):
        return [dict(id=r["id"], label=r["label"], usd_per_game_mean=r["usd_per_game_mean"], mean_share=r["mean_share"], se=r["se"],
                     price_basis=r["price_basis"], score_near_zero=r["score_near_zero"], below_scripted_bot=r["_share"] < bm)
                for r in sorted(pool, key=lambda x: x["_usd"]) if r["id"] in ids_on]
    frontier_main = fr(set(frontier(r2_priced)), r2_priced)
    frontier_lead = fr(on_lead, lead_priced)
    frontier_r1 = fr(set(frontier(r1_priced)), r1_priced)

    # ---- the price table ---------------------------------------------------------------------------------------------------
    sonnet = [g for g in flat(play(next(s for s in ROWS if s["id"] == "sonnet_high"))[0])]
    sn_fit = (sum(g["cc_fit"]["equal_1h_rate"] for g in sonnet), sum(g["cc_fit"]["calls"] for g in sonnet))
    assert sn_fit[0] == sn_fit[1], f"Claude Sonnet 5.5: {sn_fit[0]} of {sn_fit[1]} calls equal the client's reported cost"

    def entry(mid, source, date, date_is, note=None):
        pu, pw, pr, po = RATES[mid]
        claude = mid.startswith("claude")
        e = dict(model_id=mid, unit="$ per million tokens",
                 rates=dict(input=pu, cached_input=pr, cache_write_5m=pw if claude else None, cache_write_1h=2 * pu if claude else None, output=po),
                 source=source, date=date, date_is=date_is, price_basis=DEFAULT_BASIS)
        if note:
            e["note"] = note
        return e
    al, bl = K["arm_lines"], K["api_lines"]
    claude_src = f"Anthropic API reference, as recorded in pilot/arm_table.py:{al[0]}-{al[1]}"
    w1h = ("A one-hour cache write is priced at 2 times the input rate and a five-minute write at 1.25 times (results packet, "
           "figures.json speed_cost.cost_basis, 2026-12-06). Every cache write in these games is logged as a one-hour write.")
    openai_src = ("OpenAI pricing page (developers.openai.com/api/docs/pricing), Standard tier, short context, as recorded in the "
                  "results packet (figures.json speed_cost.price_table.openai_source)")
    no_write = "No cache-write charge. Output tokens include reasoning tokens."
    price_table = {
        "Claude Fable 5.2": entry("claude-fable-5-2", claude_src, "2026-11-24", "the date the rates were recorded", w1h),
        "Claude Opus 5.5": entry("claude-opus-5-5", claude_src, "2026-11-24", "the date the rates were recorded", w1h),
        "Claude Sonnet 5.5": entry("claude-sonnet-5-5", f"pilot/api_backends.py:{bl[0]}-{bl[1]} (PRICE table); the same rates reproduce the cost "
                                   f"the command-line client itself reported, on {sn_fit[0]:,} of {sn_fit[1]:,} calls of these games",
                                   "2026-12-06", "the date the rates were confirmed against the client's reported cost", w1h),
        "GPT-6.2 Astra": entry("gpt-6.2-astra", "Third-party summaries of OpenAI's Standard tier (2026-11-24); the "
                               "results packet records the same rates from the OpenAI pricing page (developers.openai.com/api/docs/pricing), "
                               "Standard tier, short context (figures.json speed_cost.price_table.openai_source)",
                               "2026-12-06", "the date the pricing page was read", no_write),
        "GPT-6.2 Sol": entry("gpt-6.2-sol", openai_src, "2026-12-06", "the date the pricing page was read", no_write),
        "GPT-6 Astra": entry("gpt-6-astra", openai_src, "2026-12-06", "the date the pricing page was read", no_write),
    }
    for mid, e in LIST_PRICES.items():
        pu, _, pr, po = e["rates"]
        pt = dict(model_id=mid, unit="$ per million tokens",
                  rates=dict(input=pu, cached_input=pr, cache_write_5m=None, cache_write_1h=None, output=po),
                  source=e["source"], date=e["date"], date_is="the date the page was read", price_basis=e["price_basis"])
        if e["quote"]:
            pt["quote"] = e["quote"]
        pt["note"] = e["reasoning"] + " " + e["note"]
        price_table[DISPLAY[mid]] = pt
    missing = [dict(model=DISPLAY[m], rows=[r["id"] for r in rows if r["_spec"]["model"] == m],
                    needed="A sourced, dated list price, in particular the cached-input rate.") for m in (LU, HK)]

    near_zero_priced = [r["label"] for r in public_rows if r["ratios_mislead"]]
    close = [r for r in r2_priced if r["free_promo"] and not r["score_near_zero"]]       # the low-cost rows whose order is not settled
    ds_games = [g for r in rows if r["_spec"]["model"] == DS for g in flat(play(r["_spec"])[0])]
    ds_reasoning = sum(g["tok"]["reasoning"] for g in ds_games) / sum(g["tok"]["output"] for g in ds_games)
    near_zero_all = [f"{r['label']}{'' if r['map_set'] == 'Round 2' else ' [Round 1]'}" for r in public_rows if r["score_near_zero"]]
    doc = {
        "_about": ("Each call's logged tokens are priced at public API list prices and summed per game: uncached input, cached input, "
                   "cache writes by their recorded type, and output including reasoning; this is the cost method of the results packet, "
                   "and it reproduces every cost that packet prints, to the cent. "
                   "Score is the mean share (Haul divided by the map's upper bound, two games averaged within a map, mean over the 16 maps, "
                   "with one standard error over maps), recomputed from the same logs with the readouts' selection rule. "
                   "A model with no sourced, dated list price has empty cost fields and is listed under missing_prices; no price is estimated, "
                   "and price_basis says which kind of list price each row uses."),
        "generated": GENERATED,
        "price_table": price_table,
        "rows": public_rows,
        "frontier": frontier_main,
        "frontier_among_leaderboard_rows": frontier_lead,
        "frontier_round1": frontier_r1,
        "missing_prices": missing,
        "notes": [
            "Cost is a list-price equivalent: the tokens a game used, priced at public per-token prices. It is a finding about the play.",
            "usd_is_notional is true where the cost shown is not what the games were charged: rows played through a command-line client, "
            "and free_promo rows. Their tokens are priced at list rates.",
            "free_promo is true where the provider's price was $0 when the games were played. Those rows are priced at a list price all the "
            "same, and price_basis says which one.",
            "price_basis: most rows use the API list price of the model they played. GLM 5.3 Flash uses the price its provider publishes for "
            "after December 15, 2026. DeepSeek V4.1 Flash uses its maker's own API list price, because the provider that served these games "
            "publishes no later price for it. Both are list prices as of 2026-12-09, the date their pages were read, and are not in the "
            "results packet.",
            "DeepSeek V4.1 Flash: the price page does not state how thinking tokens are charged. They are priced as output here, as "
            f"Perplexity's page does for its models. About {round(ds_reasoning * 100)} in every 100 of this model's output tokens are thinking tokens.",
            "share_per_usd = mean share divided by mean $ per game. usd_per_0_01_share = mean $ per game for each 0.01 of mean share.",
            "on_frontier: no other row in frontier_set is both cheaper and higher-scoring, by means only. frontier lists the Round 2 rows "
            "(leaderboard rows and other effort levels together); frontier_among_leaderboard_rows uses the leaderboard rows alone.",
            "The frontier ignores uncertainty. With 16 maps, neighbouring scores are often not separable: GPT-6.2 Astra (xhigh) against "
            "Claude Fable 5.2 (high) is 8 maps each.",
            f"Frontier rows that score below the scripted bot ({bm:.3f} at $0): " + "; ".join(x["label"] for x in frontier_main if x["below_scripted_bot"])
            + ". They are on the frontier only because the bot is left out of it. Of these, "
            + "; ".join(x["label"] for x in frontier_main if x["score_near_zero"]) + " scores near zero and is there only as the cheapest row.",
            "below_scripted_bot is true for a Round 2 row whose mean share is under the scripted bot's; it is empty for Round 1 rows.",
            "The scores of " + "; ".join(r["label"] for r in close) + f" are close ({min(r['_share'] for r in close):.3f} to "
            f"{max(r['_share'] for r in close):.3f}, each with a standard error of {min(r['_se'] for r in close):.3f} to "
            f"{max(r['_se'] for r in close):.3f}), so which of them is on the frontier is not settled.",
            "score_near_zero marks a mean share below 0.01 or within two standard errors of zero. Where ratios_mislead is true the two "
            "ratios are noise and must not be ranked or charted: " + "; ".join(near_zero_priced) + ".",
            "Rows with a near-zero score: " + "; ".join(near_zero_all) + ".",
            "Round 1 rows are on the 16 development maps and are not leaderboard rows; never put them on one frontier with Round 2 rows.",
            "The scripted bot makes no model calls: $0, a reference line at its score rather than a point on the cost axis.",
            "GPT-6.2 Astra (low): cost is over 31 of its 32 games; the score is over all 32.",
            "Medians and totals are over the games that have a cost. Dollar figures are rounded to the cent after averaging.",
        ],
    }
    return doc, log


# ---- --check: the costs figures.json prints, reproduced from the logs --------------------------------------------------
def check_figures(doc):
    """Every cost figures.json prints (speed_cost rows, cost_basis and price_table; open_weight.round1_openrouter), and
    the row costs of cost_per_score.json against it. Returns the list of (where, printed, recomputed, same)."""
    out = []
    spec_of = {s["id"]: s for s in ROWS + CHECK_ONLY}
    sc = FIG["speed_cost"]

    def add(where, printed, recomputed):
        out.append((where, printed, recomputed, printed == recomputed))
    for r in sc["rows"]:
        where = f"figures.json speed_cost.rows[{r['id']}]"
        if r["usd_per_game"] is None:
            continue                       # no cost printed (the two Perplexity models, Sol xhigh)
        gs = flat(play(spec_of[r["id"]])[0])
        st = stats(gs)
        add(f"{where}.usd_per_game", r["usd_per_game"], round(st["mean"], 2))
        add(f"{where}.usd_per_1000_haul", r["usd_per_1000_haul"], round(st["per_1000_haul"], 2))
        add(f"{where}.games_with_times_and_cost", r["games_with_times_and_cost"], st["n"])
        if "cache_write_tokens" in r:
            add(f"{where}.cache_write_tokens", r["cache_write_tokens"],
                dict(one_hour=sum(g["tok"]["cache_write_1h"] for g in gs),
                     five_minute=sum(g["tok"]["cache_write_5m"] + g["tok"]["cache_write_untyped"] for g in gs)))
    cc_ids = ("fable_high", "opus_high", "opus_xhigh", "opus_low", "sonnet_high", "r1_fable_high", "r1_opus_high", "r1_opus_both")
    cc_games = [g for rid in cc_ids for g in flat(play(spec_of[rid])[0])]
    r2cc = [g for rid in cc_ids[:5] for g in flat(play(spec_of[rid])[0])]
    basis = " ".join(sc["cost_basis"].values())
    for phrase in (     # each recomputed phrase must appear word for word in the cost_basis text
            f"The {len(cc_games)} Claude Code games used here",
            f"{sum(g['tok']['cache_write_1h'] for g in cc_games):,} cache-write tokens as one-hour writes and "
            f"{sum(g['tok']['cache_write_5m'] + g['tok']['cache_write_untyped'] for g in cc_games)} as five-minute",
            f"{sum(g['cc_fit']['equal_1h_rate'] for g in r2cc):,} of {sum(g['cc_fit']['calls'] for g in r2cc):,} Round 2 calls",
            f"${sum(g['usd_tokens'] for g in cc_games):,.2f} and ${sum(g['cc_report'] for g in cc_games):,.2f}"):
        add("figures.json speed_cost.cost_basis", phrase if phrase in basis else "(not in the text)", phrase)
    name_to_id = {v: k for k, v in DISPLAY.items()}
    for name, rates in sc["price_table"]["rows"].items():
        add(f"figures.json speed_cost.price_table.rows[{name}]", tuple(rates), RATES[name_to_id[name]])
    for r in FIG["open_weight"]["round1_openrouter"]:
        sub, model = OPENROUTER_R1[r["model"]]
        gs = [g for g in (game(sub, x, K["UB"], None) for x in select(sub, model, "high", None, R1, "openrouter_api").values())
              if not g["backend_failure"]]
        add(f"figures.json open_weight.round1_openrouter[{r['model']}].usd_per_game", r["usd_per_game"],
            round(sum(g["usd_logged"] for g in gs) / len(gs), 2))
    printed = {r["id"]: r["usd_per_game"] for r in sc["rows"]}
    for row in doc["rows"]:
        if printed.get(row["id"]) is not None:
            add(f"cost_per_score.json rows[{row['id']}].usd_per_game_mean against figures.json", printed[row["id"]], row["usd_per_game_mean"])
    return out


def leaves(o, p="$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{p}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}[{i}]")
    else:
        yield p, o


def main():
    global LOGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="a copy of the log dataset (the folder that holds logs/)")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output file (default {OUT.relative_to(REPO)})")
    ap.add_argument("--check", action="store_true", help="compare a rebuild with the file in --out instead of writing it, and "
                                                         "reproduce the costs figures.json prints")
    args = ap.parse_args()
    LOGS = args.data / "logs"
    assert [int(x) for x in (LOGS / "R2/seeds.txt").read_text().split()] == K["R2"], "the dataset's Round 2 seeds differ"
    doc, log = build()
    print("\n".join(log))
    if not args.check:
        args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {args.out} ({len(doc['rows'])} rows)")
        return 0
    figs = check_figures(doc)
    bad_f = [c for c in figs if not c[3]]
    print(f"\nfigures.json: {len(figs)} printed cost values reproduced from the logs, {len(bad_f)} differ")
    for where, printed, recomputed, _ in bad_f:
        print(f"  {where}: printed {printed!r}, recomputed {recomputed!r}")
    old = dict(leaves(json.loads(args.out.read_text())))
    new = dict(leaves(doc))
    diff = sorted(k for k in old.keys() | new.keys() if old.get(k, ...) != new.get(k, ...))
    print(f"{args.out.name}: {len(new)} values rebuilt, {len(old)} in the file, {len(diff)} differ")
    for k in diff:
        print(f"  {k}: file {old.get(k, '(missing)')!r}, rebuilt {new.get(k, '(missing)')!r}")
    return 1 if diff or bad_f else 0


if __name__ == "__main__":
    sys.exit(main())
