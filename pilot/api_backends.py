"""Direct API backends for run_pilot.py.

  anthropic_api: Claude Messages API (official anthropic SDK), streaming, the system prompt cached (5-minute
                 ephemeral), effort from --think (default high), thinking as the model's default with nothing
                 requested or logged beyond token counts. No server-side fallback: another model must never answer
                 for the model under test; a refusal is logged and the reply counts as invalid.
  openai_api:    OpenAI Responses API (official openai SDK), reasoning effort from --think, store=False.
Keys come only from <main working tree>/.secrets/api.env (or the file named by DH_API_KEYS) (DH_ANTHROPIC_API_KEY, DH_OPENAI_API_KEY); the standard
environment variable names are deliberately not used, so the Claude Code and Codex CLIs never pick them up.

Spend guard: every call appends its estimated cost (list prices below) to runs_build/pilot/api_ledger.jsonl of the main
working tree (runs_dir(); so runs from a linked git worktree share it). Before
each call the provider's ledger total is compared with its cap (DH_API_CAP_<PROVIDER>, in dollars; no cap when unset),
and at the cap the call returns a quota stop, which ends the game as a quota stop. A model without a price entry cannot run. Runs need .venv_api (the SDKs), not .venv."""
import functools
import json
import os
import subprocess
import time
from pathlib import Path



@functools.lru_cache(maxsize=None)
def main_worktree():
    """The main working tree of this checkout. In a linked worktree (made by git worktree add) this is the tree the
    worktree was added from, so the spend ledger and the keys are the same for every
    worktree. Refuses to guess when git cannot tell (for example a
    worktree of a bare repo): set DH_RUNS (and DH_API_KEYS) or DH_API_LEDGER then. Called on first use of the
    ledger or the keys, never at import, so importing this module always works."""
    here = Path(__file__).resolve().parents[1]
    if (here / ".git").is_dir():
        return here
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True, timeout=30, env=env).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        common = ""
    if common and Path(common).name == ".git":
        return Path(common).parent
    if (here / ".git").exists():
        raise SystemExit(f"{here} is a linked git worktree whose main working tree git cannot name; set DH_RUNS or "
                         "DH_API_LEDGER (and DH_API_KEYS) so that the spend ledger is shared")
    return here   # not a git checkout (an exported copy): its own folder


def runs_dir():
    """Pilot run folder for the shared state (spend ledger): DH_RUNS, else the main working tree's
    runs_build/pilot."""
    return Path(os.environ.get("DH_RUNS") or main_worktree() / "runs_build" / "pilot")


def keys_file():
    """The keys file: DH_API_KEYS, else the main working tree's .secrets/api.env."""
    return Path(os.environ.get("DH_API_KEYS") or main_worktree() / ".secrets" / "api.env")


def ledger_file():
    """The spend ledger: DH_API_LEDGER, else api_ledger.jsonl in runs_dir()."""
    return Path(os.environ.get("DH_API_LEDGER") or runs_dir() / "api_ledger.jsonl")


def __getattr__(name):
    """KEYS and LEDGER, as before, but resolved when they are read, not at import."""
    if name == "KEYS":
        return keys_file()
    if name == "LEDGER":
        return ledger_file()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Spend caps in dollars per provider (DH_API_CAP_<PROVIDER>); a provider without a cap is not limited.
CAP = {p: float(os.environ[f"DH_API_CAP_{p.upper()}"]) for p in ("anthropic", "openai", "openrouter", "perplexity")
       if os.environ.get(f"DH_API_CAP_{p.upper()}")}
NO_CAP = float("inf")
# OpenRouter arms: each model is pinned to one upstream provider and precision,
# with fallbacks off, so every call in an arm is served the same way. (provider slug, allowed quantizations or None)
OR_PIN = {
    "deepseek/deepseek-v4.1-flash": ("deepinfra", ["fp8"]), "openai/gpt-oss-120b": ("crusoe", ["bf16"]),
    "qwen/qwen3.8-27b": ("deepinfra", ["fp8"]), "minimax/minimax-m3": ("parasail", ["fp8"]),
    "nvidia/nemotron-3-super-120b-a12b": ("deepinfra", ["bf16"]),
    "google/gemma-4-31b-it": ("crusoe", ["bf16"]),   # Novita's endpoint gone (404); same precision
    "z-ai/glm-5.3": ("novita", ["fp8"]), "deepseek/deepseek-v4-pro-0813": ("deepinfra", ["fp8"]),
    "moonshotai/kimi-k2.6": ("crusoe", ["bf16"]),
    # the two models that failed on the local GPU, served properly. Inkling 2 Mini's official
    # weights are mixed NVFP4/MXFP8, so its fp4 endpoint is the released precision.
    "thinkingmachines/inkling-2-mini": ("deepinfra", ["fp4"]), "meta/muse-glimmer-30b": ("modelrun", ["bf16"]),
}
# $ per million tokens: (uncached input, cache write, cache read, output). Where a cached or cache-write rate is not
# verified, the full input rate is used, which overstates spend (safe for a guard).
PRICE = {
    # Claude from the Anthropic API reference; OpenAI from the official
    # pricing page (Standard tier, short context); OpenAI has no cache-write charge, so that slot repeats the input rate.
    "claude-sonnet-5": (2.0, 2.5, 0.20, 10.0), "claude-sonnet-4-6": (3.0, 3.75, 0.30, 15.0), "claude-haiku-4-5-20251001": (1.0, 1.25, 0.10, 5.0),
    "gpt-5": (1.25, 1.25, 0.125, 10.0), "gpt-5.2": (1.75, 1.75, 0.175, 14.0), "gpt-5.4": (2.5, 2.5, 0.25, 15.0),
    "gpt-5.5": (5.0, 5.0, 0.50, 30.0),
    "claude-opus-5-5": (4.0, 5.0, 0.20, 20.0), "claude-fable-5-2": (8.0, 10.0, 0.20, 40.0),
    "claude-sonnet-5-5": (2.0, 2.5, 0.10, 10.0), "claude-haiku-5-5": (0.10, 0.125, 0.10, 0.50),
    "gpt-6.2-astra": (8.0, 8.0, 0.40, 40.0), "gpt-6.2-sol": (2.0, 2.0, 2.0, 10.0), "gpt-6-luna": (0.10, 0.10, 0.10, 0.50),
    # Perplexity Orchestrator (docs.perplexity.ai/docs/orchestrator/models, read 2026-12-02): $0 through Dec 15, 2026.
    "perplexity/deepseek-v4.1-flash": (0.0, 0.0, 0.0, 0.0), "perplexity/glm-5.3-flash": (0.0, 0.0, 0.0, 0.0),
}


def _key(name):
    keys = keys_file()
    for line in keys.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() == name and v.strip():
            return v.strip()
    raise SystemExit(f"{name} missing from {keys}")


def _spent(provider, model=None):
    ledger = ledger_file()
    if not ledger.exists():
        return 0.0
    return sum(r["usd"] for r in map(json.loads, open(ledger))
               if r.get("provider") == provider and (model is None or r.get("model") == model))


def _log(provider, model, usage, usd, extra):
    ledger = ledger_file()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as f:
        f.write(json.dumps(dict(t=time.strftime("%F %T"), provider=provider, model=model, usage=usage, usd=round(usd, 6),
                                tag=os.environ.get("DH_API_TAG"), **extra)) + "\n")


def _price(model):
    if model not in PRICE:
        raise SystemExit(f"no price entry for {model}: add one to api_backends.PRICE before running it")
    return PRICE[model]


# Older Claude models: Sonnet 4.6 runs thinking-off unless asked, so it gets adaptive thinking plus
# effort as the 5.x models play; Haiku 4.5 predates the effort setting and adaptive thinking, so it gets extended thinking
# with a fixed 16,000-token budget. Models not listed keep the original request exactly.
OLDER_CLAUDE = {"claude-sonnet-4-6": {"thinking": {"type": "adaptive"}},
                "claude-haiku-4-5-20251001": {"thinking": {"type": "enabled", "budget_tokens": 16000}, "no_effort": True}}


def anthropic_backend(args):
    import anthropic
    pu, pw, pr, po = _price(args.model)
    client = anthropic.Anthropic(api_key=_key("DH_ANTHROPIC_API_KEY"), max_retries=4)

    def invoke(system, user, obs, config):
        if _spent("anthropic") >= CAP.get("anthropic", NO_CAP):
            return "", {"quota_stop": f"api_budget anthropic {CAP['anthropic']}"}
        extra = dict(OLDER_CLAUDE.get(args.model, {}))
        if not extra.pop("no_effort", False):
            extra["output_config"] = {"effort": args.think or "high"}
        with client.messages.stream(model=args.model, max_tokens=64000,
                                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                    messages=[{"role": "user", "content": user}], **extra) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        usage = dict(input_tokens=u.input_tokens, cache_creation_input_tokens=u.cache_creation_input_tokens or 0,
                     cache_read_input_tokens=u.cache_read_input_tokens or 0, output_tokens=u.output_tokens)
        usd = (usage["input_tokens"] * pu + usage["cache_creation_input_tokens"] * pw + usage["cache_read_input_tokens"] * pr
               + usage["output_tokens"] * po) / 1e6
        meta = dict(usage=usage, usd=round(usd, 6), stop_reason=msg.stop_reason, model_reported=msg.model,
                    request_id=getattr(msg, "_request_id", None), effort_reported=args.think or "high")
        if msg.stop_reason == "refusal":
            meta["refusal"] = str(getattr(msg, "stop_details", None))[:300]
        _log("anthropic", args.model, usage, usd, dict(request_id=meta["request_id"], stop_reason=msg.stop_reason))
        return text, meta
    return invoke


def openai_backend(args):
    from openai import OpenAI
    pu, pw, pr, po = _price(args.model)
    ledger = "openai"
    client = OpenAI(api_key=_key("DH_OPENAI_API_KEY"), max_retries=4)

    def invoke(system, user, obs, config):
        if _spent(ledger) >= CAP.get(ledger, NO_CAP):
            return "", {"quota_stop": f"api_budget {ledger} {CAP[ledger]}"}
        r = client.responses.create(model=args.model, instructions=system, input=user,
                                    reasoning={"effort": args.think or "high"}, store=False,
                                    prompt_cache_key=os.environ.get("DH_API_TAG") or args.model)
        u = r.usage
        cached = (u.input_tokens_details.cached_tokens if u.input_tokens_details else 0) or 0
        reas = (u.output_tokens_details.reasoning_tokens if u.output_tokens_details else 0) or 0
        usage = dict(input_tokens=u.input_tokens, cached_input_tokens=cached, output_tokens=u.output_tokens,
                     reasoning_output_tokens=reas)   # input_tokens includes cached; output_tokens includes reasoning
        usd = ((u.input_tokens - cached) * pu + cached * pr + u.output_tokens * po) / 1e6
        meta = dict(usage=usage, usd=round(usd, 6), status=r.status, model_reported=r.model, response_id=r.id,
                    effort_reported=args.think or "high")
        _log(ledger, args.model, usage, usd, dict(response_id=r.id, status=r.status))
        return r.output_text or "", meta
    return invoke


def openrouter_backend(args):
    """OpenRouter chat completions via the openai SDK (OpenAI-compatible endpoint; for non-Anthropic models only).
    Pinned provider and precision, no fallbacks; reasoning effort from --think with the reasoning text excluded from
    the response (it is never received or logged); OpenRouter's reported cost goes to the ledger. A per-model cap
    (DH_API_MODEL_CAP, dollars; none when unset) stops one arm without touching the others."""
    from openai import OpenAI
    if args.model not in OR_PIN:
        raise SystemExit(f"no provider pin for {args.model}: add one to api_backends.OR_PIN before running it")
    prov, quants = OR_PIN[args.model]
    model_cap = float(os.environ.get("DH_API_MODEL_CAP") or NO_CAP)
    client = OpenAI(api_key=_key("DH_OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1", max_retries=4)
    routing = {"order": [prov], "allow_fallbacks": False}
    if quants:
        routing["quantizations"] = quants

    def invoke(system, user, obs, config):
        if _spent("openrouter") >= CAP.get("openrouter", NO_CAP):
            return "", {"quota_stop": f"api_budget openrouter {CAP['openrouter']}"}
        if _spent("openrouter", args.model) >= model_cap:
            return "", {"quota_stop": f"api_budget model {args.model} {model_cap}"}
        import openai as _oa
        for attempt in range(8):   # provider rate limits (429) are waited out here, so they never count as the model's reply
            try:
                r = client.chat.completions.create(
                    model=args.model, max_tokens=64000,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra_body={"provider": routing, "reasoning": {"effort": args.think or "high", "exclude": True},
                                "usage": {"include": True}})
                break
            except _oa.RateLimitError:
                if attempt == 7:
                    raise
                time.sleep(min(300, 20 * 2 ** attempt))
        u = r.usage
        ux = (u.model_extra or {}) if u is not None else {}
        cached = ((u.prompt_tokens_details.cached_tokens if getattr(u, "prompt_tokens_details", None) else 0) or 0) if u else 0
        reas = ((u.completion_tokens_details.reasoning_tokens if getattr(u, "completion_tokens_details", None) else 0) or 0) if u else 0
        usage = dict(input_tokens=u.prompt_tokens if u else 0, cached_input_tokens=cached,
                     output_tokens=u.completion_tokens if u else 0, reasoning_output_tokens=reas)
        usd = float(ux.get("cost") or 0.0)
        served = (r.model_extra or {}).get("provider")
        finish = r.choices[0].finish_reason if r.choices else None
        text = (r.choices[0].message.content or "") if r.choices else ""
        meta = dict(usage=usage, usd=round(usd, 6), served_provider=served, finish_reason=finish, model_reported=r.model,
                    response_id=r.id, effort_reported=args.think or "high", pinned=prov)
        _log("openrouter", args.model, usage, usd, dict(response_id=r.id, served_provider=served, stop_reason=finish))
        return text, meta
    return invoke


# Perplexity Orchestrator.
PPLX_MODELS = ("perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash")


def perplexity_backend(args):
    """Perplexity Orchestrator chat completions via the openai SDK (OpenAI-compatible; base URL from the quickstart).
    The model is named directly (never perplexity/auto), so per the routing docs no other model answers; Perplexity may
    retry on another deployment of the same model and reports no provider, so these arms are labelled by server and never
    pooled with the pinned OpenRouter arms. No tools and nothing but the game's system and user messages are sent. Every
    call checks the response's model field; a different model is a backend failure. Reasoning effort from --think. The
    API returns these open-weight models' reasoning text in plain text (message.reasoning_content); it is kept in the
    call log as meta.reasoning_text. This applies to open-weight models served in the open only; closed models' hidden thinking is never stored. Rate limits
    return 429 with Retry-After, which is honoured, so a limit never counts as the model's reply. Calls stop at
    any ledger charge above DH_API_CAP_PERPLEXITY."""
    from openai import OpenAI
    import openai as _oa
    if args.model not in PPLX_MODELS:
        raise SystemExit(f"{args.model} is not a Perplexity model {PPLX_MODELS}")
    price = _price(args.model)
    client = OpenAI(api_key=_key("DH_PERPLEXITY_API_KEY"), base_url="https://api.perplexity.ai/orchestrator/v1",
                    max_retries=2, timeout=1800)

    def invoke(system, user, obs, config):
        if _spent("perplexity") >= CAP.get("perplexity", NO_CAP):
            return "", {"quota_stop": f"api_budget perplexity {CAP['perplexity']}"}
        waited = 0
        while True:   # 429s are waited out (up to 75 minutes per call) and never reach the game
            try:
                r = client.chat.completions.create(
                    model=args.model, max_tokens=64000, reasoning_effort=args.think or "high",
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                break
            except _oa.RateLimitError as e:
                ra = 60.0
                try:
                    ra = float(e.response.headers.get("retry-after") or 60)
                except Exception:   # noqa: BLE001
                    pass
                ra = min(max(ra, 5.0), 600.0)
                if waited + ra > 4500:
                    raise
                time.sleep(ra); waited += ra
        if r.model != args.model:
            raise RuntimeError(f"perplexity answered with model {r.model!r}, not {args.model!r}")
        msg = r.choices[0].message if r.choices else None
        rtext = (msg.model_extra or {}).get("reasoning_content") if msg is not None else None
        rtext = rtext if isinstance(rtext, str) else None   # open-weight reasoning, returned in plain text: kept
        extra_keys = sorted(k for k in (r.model_extra or {}) if k in ("citations", "search_results", "images", "related_questions"))
        if extra_keys:
            raise RuntimeError(f"perplexity response carries search fields {extra_keys}: not a plain model call")
        u = r.usage
        cached = ((u.prompt_tokens_details.cached_tokens if getattr(u, "prompt_tokens_details", None) else 0) or 0) if u else 0
        reas = ((u.completion_tokens_details.reasoning_tokens if getattr(u, "completion_tokens_details", None) else 0) or 0) if u else 0
        usage = dict(input_tokens=u.prompt_tokens if u else 0, cached_input_tokens=cached,
                     output_tokens=u.completion_tokens if u else 0, reasoning_output_tokens=reas)
        usd = ((usage["input_tokens"] - cached) * price[0] + cached * price[2] + usage["output_tokens"] * price[3]) / 1e6
        ux = (u.model_extra or {}) if u is not None else {}
        if isinstance(ux.get("cost"), (int, float)):
            usd = max(usd, float(ux["cost"]))
        elif isinstance(ux.get("cost"), dict) and isinstance(ux["cost"].get("total_cost"), (int, float)):
            usd = max(usd, float(ux["cost"]["total_cost"]))
        finish = r.choices[0].finish_reason if r.choices else None
        text = (msg.content or "") if msg is not None else ""
        meta = dict(usage=usage, usd=round(usd, 6), finish_reason=finish, model_reported=r.model, response_id=r.id,
                    effort_reported=args.think or "high", server="perplexity", rate_waited_s=round(waited),
                    reasoning_text=rtext, reasoning_chars=len(rtext or ""))
        _log("perplexity", args.model, usage, usd, dict(response_id=r.id, stop_reason=finish, rate_waited_s=round(waited)))
        return text, meta
    return invoke


# Optional local module, not part of this repository: when pilot/local_backends.py exists, its install_api() may add
# prices, caps and backends for this machine.
try:
    import local_backends as _local
except ImportError:
    _local = None
if _local is not None and hasattr(_local, "install_api"):
    import sys as _sys
    _local.install_api(_sys.modules[__name__])
