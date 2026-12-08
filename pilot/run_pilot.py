"""DeepHaul exploratory LLM pilot. NEVER SCORED.

In-process engine (the core is identical to frozen R2c2). Each prompt comes from the
harness's build_prompt, with the step/actions templates and pilot/RULES_pilot.md
(the regenerated RULES.md plus the R2c province and sealed-ore paragraph). Replies are parsed
with the harness's parse_envelope. An invalid reply is a counted bad_action call, as on the server.

usage: run_pilot.py BACKEND MODEL SEED VARIANT OUTDIR [--max-calls N] [--num-ctx N] [--think X] [--rules V]
  BACKEND: expert (the fc546ec acceptance config, fed through the text path), ollama, llamacpp, claude, codex
  --rules: dh-0.2.1 (default; the pilot prompt, byte-identical, on the current engine: not the engine at tag
  dh-0.2.1; the published games used dh-0.3) or dh-0.3 (pilot/RULES_dh03.md and
  pilot/step_dh03.txt: named rejection reasons, the goal sentence in ROLE, one recall use per game) or
  dh-0.3-loop (pilot/RULES_dh03loop.md and pilot/step_dh03.txt: dh-0.3's harness, recall uncapped as in dh-0.2.1)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/B2")]
from deephaul.core import engine  # noqa: E402
from deephaul.core.constants import RULES_VERSIONS  # noqa: E402
from deephaul.core.canon import canon  # noqa: E402
from deephaul.core.parse import parse_envelope  # noqa: E402
from deephaul.core.wire import enrich_observation, public_reply  # noqa: E402
from deephaul.harness.prompts import TEMPLATES, build_prompt  # noqa: E402
from deephaul.harness.reasons import PHRASES, reply_reason  # noqa: E402
import deephaul.harness.prompts as _prompts  # noqa: E402

# Pilot deviation: the frozen probe request never tells the player what the
# three questions mean (SPEC 5.4 defines them only for the scorer). Codex read fuel_to_surface as "after walking seq".
# Wording 2 states the SPEC 5.4 definitions. Probe records carry probe_wording so the two versions stay separable.
PROBE_WORDING = 2
_prompts.PROBE_REQUEST = (
    b"Return one JSON object with fuel_to_surface (fu), p_hazard (probability) and hold_value (cr). "
    b"This is a forecast question, not a turn: nothing is executed and no call is counted, so reply with that object only. "
    b"fuel_to_surface: the fuel you would burn returning from where you are now to the base zone at the surface "
    b"(0 if you are already there). p_hazard: the probability that tracing seq one step at a time from where you are now "
    b"enters a tile holding a gas or cave hazard. hold_value: the credits your current hold would fetch if sold at the surface now.")

TMPL = (TEMPLATES / "step.txt").read_bytes()
ACTS = (TEMPLATES / "actions.txt").read_bytes()
RULES = (ROOT / "pilot" / "RULES_pilot.md").read_bytes()
DH03_TMPL = ROOT / "pilot" / "step_dh03.txt"
DH03_RULES = {"dh-0.3": ROOT / "pilot" / "RULES_dh03.md", "dh-0.3-loop": ROOT / "pilot" / "RULES_dh03loop.md"}
TAG_SUFFIX = {"dh-0.3": "_dh03", "dh-0.3-loop": "_dh03loop"}
QUOTA_STOP_PCT = float(os.environ.get("DH_QUOTA_STOP_PCT", "85"))  # end the game as a quota stop when a rate-limit window the CLI reports reaches this percentage (SPEC 4.7)
LOGINS = {"claude": Path.home() / ".claude", "codex": Path.home() / ".codex"}   # where the CLI credentials are copied from
EXTRA_BACKENDS = {}   # name -> factory(args); filled by the optional local module (see the end of this file)
STALL_CALLS = 25       # end an episode after this many consecutive calls with tick and position unchanged


# ---------------------------------------------------------------- backends
def expert_backend(args):
    import b2_support as S
    tmp = Path(tempfile.mkdtemp(prefix="pilot_api_"))
    api = S.build_api(tmp / "api")
    ctx = S.expert_modules(api)
    expert = ctx.__enter__()
    cfg = expert.ExpertConfig.from_dict(S.config_by_name(expert, args.model))
    policy = expert.ExpertPolicy(cfg)
    state = {"reset": False}

    def invoke(system, user, obs, config):
        if not state["reset"]:
            policy.reset(S.episode_info(config))
            state["reset"] = True
        return json.dumps({"action": policy.act(obs)}), {}
    return invoke


def ollama_backend(args):
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")   # OLLAMA_URL overrides the endpoint

    def invoke(system, user, obs, config):
        body = {"model": args.model, "stream": False, "keep_alive": "60m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"num_ctx": args.num_ctx, "num_predict": args.max_out}}
        if args.think is not None:
            body["think"] = {"true": True, "false": False}.get(args.think, args.think)
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.loads(r.read())
        msg = res.get("message", {})
        meta = {k: res.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")}
        meta["thinking_chars"] = len(msg.get("thinking") or "")   # length only: hidden reasoning is never stored
        return msg.get("content") or "", meta
    return invoke

def quota_stop(vendor, used):
    """used: {window name: percent used}, as the CLI reports it after a call. Returns the highest percentage when it
    reaches QUOTA_STOP_PCT (the game then ends as a quota stop), else None."""
    top = max(used.values(), default=0)
    return top if top >= QUOTA_STOP_PCT else None


def llamacpp_backend(args):
    """llama-server's OpenAI-compatible endpoint (for models Ollama 0.30 cannot load, e.g. Inkling 2 Mini's looped
    layout). The server owns the context size (-c); --num-ctx is not sent. LLAMACPP_URL overrides the endpoint."""
    url = os.environ.get("LLAMACPP_URL", "http://127.0.0.1:8080/v1/chat/completions")

    def invoke(system, user, obs, config):
        body = {"model": args.model, "stream": False, "max_tokens": args.max_out,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if args.think is not None:
            body["chat_template_kwargs"] = {"enable_thinking": {"true": True, "false": False}.get(args.think, args.think)}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.loads(r.read())
        ch = (res.get("choices") or [{}])[0]
        msg = ch.get("message", {})
        usage, tm = res.get("usage") or {}, res.get("timings") or {}
        think = msg.get("reasoning_content") or ""
        meta = {"prompt_eval_count": usage.get("prompt_tokens"), "eval_count": usage.get("completion_tokens"),
                "done_reason": ch.get("finish_reason"), "prompt_ms": tm.get("prompt_ms"),
                "predicted_ms": tm.get("predicted_ms"), "thinking_chars": len(think)}   # length only, never the text
        return msg.get("content") or "", meta
    return invoke


def claude_backend(args):
    """Isolated claude -p call: fresh HOME and CLAUDE_CONFIG_DIR
    holding only a credential copy, random empty cwd, env -i, no tools/MCP/settings/session.
    Never lets the copy refresh a token: calls only while the live credential has >= 20 min left,
    and checks afterwards that the copy is byte-identical (no rotation)."""
    cred = Path(LOGINS["claude"]) / ".credentials.json"
    cli = shutil.which("claude")
    base = Path(os.environ.get("PILOT_TMP") or tempfile.gettempdir())

    def invoke(system, user, obs, config):
        while True:
            data = cred.read_bytes()
            exp = json.loads(data).get("claudeAiOauth", {}).get("expiresAt", 0) / 1000
            if exp - time.time() > 1200:
                break
            time.sleep(60)
        r = Path(tempfile.mkdtemp(prefix="dhp.", dir=base))
        try:
            for d in ("home", "cc", "w"):
                (r / d).mkdir()
            cred_copy = json.loads(data)
            cred_copy.get("claudeAiOauth", {}).pop("refreshToken", None)      # no rotation is possible
            data = json.dumps(cred_copy).encode()
            (r / "cc" / ".credentials.json").write_bytes(data)
            os.chmod(r / "cc" / ".credentials.json", 0o600)
            (r / "sys.txt").write_text(system)
            env = {"HOME": str(r / "home"), "CLAUDE_CONFIG_DIR": str(r / "cc"), "PATH": os.path.dirname(cli) + ":/usr/bin:/bin",
                   "TERM": "dumb", "LANG": "C.UTF-8", "DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                   "DISABLE_TELEMETRY": "1", "ENABLE_CLAUDEAI_MCP_SERVERS": "false", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                   "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS": "1",
                   "CLAUDE_CODE_DISABLE_ORG_MEMORY": "1"}
            cmd = [cli, "-p", "--model", args.model, "--system-prompt", system, "--tools", "", "--permission-mode", "dontAsk",
                   "--safe-mode", "--setting-sources", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                   "--disable-slash-commands", "--settings", '{"disableAllHooks":true,"autoMemoryEnabled":false}',
                   "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
            if args.think:
                cmd += ["--effort", args.think]
            p = subprocess.run(cmd, input=user.encode(), cwd=r / "w", env=env, capture_output=True, timeout=900)
            if (r / "cc" / ".credentials.json").read_bytes() != data:
                raise SystemExit("credential copy changed (token rotation) - stopping the pilot")
            text, meta = "", {"rc": p.returncode}
            for line in p.stdout.decode(errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "system" and ev.get("subtype") == "init":
                    if ev.get("tools") or ev.get("mcp_servers") or ev.get("skills") or ev.get("slash_commands"):
                        raise SystemExit("isolation check failed: init lists tools/MCP/skills/commands")
                    meta["init_model"] = ev.get("model")
                if ev.get("type") == "assistant" and any(b.get("type") == "tool_use" for b in ev.get("message", {}).get("content", [])):
                    raise SystemExit("isolation check failed: tool_use in stream")
                if ev.get("type") == "result":
                    text = ev.get("result") or ""
                    meta.update(usage=ev.get("usage"), cost=ev.get("total_cost_usd"), models=list((ev.get("modelUsage") or {}).keys()),
                                num_turns=ev.get("num_turns"), stop=ev.get("stop_reason"))
                elif ev.get("type") == "rate_limit_event":
                    meta["rate"] = ev.get("rate_limit_info")
                    wins = (meta["rate"] or {}).get("unifiedWindows") or {}
                    stop = quota_stop("claude", {k: 100 * ((w or {}).get("utilization") or 0)
                                                 for k, w in wins.items() if isinstance(w, dict)})
                    if stop is not None:
                        meta["quota_stop"] = stop
            if not text:
                meta["stderr"] = p.stderr.decode(errors="replace")[-800:]
            return text, meta
        finally:
            shutil.rmtree(r, ignore_errors=True)
    return invoke


CODEX_DISABLE = ("shell_tool unified_exec code_mode_host apps plugins remote_plugin recommended_plugins hooks memories "
                 "view_image image_generation browser_use browser_use_external in_app_browser computer_use multi_agent "
                 "multi_agent_v2 goals skill_search tool_suggest skill_mcp_dependency_install sleep_tool "
                 "workspace_dependencies shell_snapshot tool_call_mcp_elicitation fast_mode").split()


def codex_backend(args):
    """Isolated codex exec: fresh HOME and CODEX_HOME holding an
    auth.json copy WITHOUT the refresh token (no rotation possible), read-only sandbox, every tool disabled."""
    cli = shutil.which("codex")
    base = Path(os.environ.get("PILOT_TMP") or tempfile.gettempdir())
    auth = json.loads((Path(LOGINS["codex"]) / "auth.json").read_text())
    if "tokens" in auth:
        auth["tokens"]["refresh_token"] = ""      # blanked, not removed: codex rejects auth.json without the key

    def invoke(system, user, obs, config):
        r = Path(tempfile.mkdtemp(prefix="dhx.", dir=base))
        try:
            for d in ("home", "codex", "w"):
                (r / d).mkdir()
            (r / "codex" / "auth.json").write_text(json.dumps(auth))
            os.chmod(r / "codex" / "auth.json", 0o600)
            (r / "system.txt").write_text(system)
            env = {"HOME": str(r / "home"), "CODEX_HOME": str(r / "codex"),
                   "PATH": os.path.dirname(cli) + ":/usr/bin:/bin", "TERM": "dumb", "LANG": "C.UTF-8"}
            cmd = [cli, "exec", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-C", str(r / "w"),
                   "-m", args.model, "-c", f'model_reasoning_effort="{args.think or "medium"}"', "-c", 'model_reasoning_summary="none"',
                   "-s", "read-only", "-c", 'approval_policy="never"', "-c", f'model_instructions_file="{r / "system.txt"}"',
                   "-c", "include_permissions_instructions=false", "-c", "include_apps_instructions=false",
                   "-c", "include_collaboration_mode_instructions=false", "-c", "include_environment_context=false",
                   "-c", "include_environment_context_time=false", "-c", "project_doc_max_bytes=0", "-c", "project_root_markers=[]",
                   "-c", "mcp_servers={}", "-c", 'web_search="disabled"', "-c", 'history.persistence="none"',
                   "-c", "check_for_update_on_startup=false", "-c", "agents.enabled=false", "-c", "skills.bundled.enabled=false"]
            for feat in CODEX_DISABLE:
                cmd += ["--disable", feat]
            cmd += ["--json", "--color", "never", "-o", str(r / "last.txt"), "-"]
            p = subprocess.run(cmd, input=user.encode(), cwd=r / "w", env=env, capture_output=True, timeout=1200)
            err = p.stderr.decode(errors="replace")
            meta = {"rc": p.returncode}
            if "codex_core::tools::router" in err:
                # Pilot: the model tried to call a tool. Every tool is disabled and the sandbox is read-only, so nothing
                # can run; keep the evidence and let the reply be parsed as usual (no reply counts as invalid).
                iso = base / "codex_tool_attempts"
                iso.mkdir(exist_ok=True)
                (iso / f"{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.txt").write_text(err[-40000:])
                k = err.find("codex_core::tools::router")
                meta["tool_attempt"] = err[max(0, k - 300):k + 900]
            for line in p.stdout.decode(errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "turn.completed":
                    meta["usage"] = ev.get("usage")
                elif ev.get("type") in ("turn.failed", "error"):
                    meta["error"] = str(ev)[:400]
                elif ev.get("type") == "item.completed" and (ev.get("item") or {}).get("type") in ("command_execution", "file_change", "mcp_tool_call", "web_search"):
                    (base / "codex_tool_attempts").mkdir(exist_ok=True)
                    (base / "codex_tool_attempts" / f"EXECUTED_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(line)
                    raise SystemExit(f"isolation check failed: codex item executed: {line[:300]}")
            for sess in (r / "codex" / "sessions").rglob("*.jsonl") if (r / "codex" / "sessions").exists() else []:
                for line in sess.read_text().splitlines():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    pl = ev.get("payload") or {}
                    if ev.get("type") == "turn_context":
                        meta["model_reported"], meta["effort_reported"] = pl.get("model"), pl.get("effort")
                    if pl.get("type") == "token_count" and pl.get("rate_limits"):
                        meta["rate"] = pl.get("rate_limits")
                        stop = quota_stop("codex", {k: (w or {}).get("used_percent") or 0
                                                    for k, w in (meta["rate"] or {}).items() if isinstance(w, dict)})
                        if stop is not None:
                            meta["quota_stop"] = stop
            text = (r / "last.txt").read_text() if (r / "last.txt").exists() else ""
            if not text:
                meta["stderr"] = err[-800:]
            return text, meta
        finally:
            shutil.rmtree(r, ignore_errors=True)
    return invoke


# ---------------------------------------------------------------- rules versions
def _api_backend(name):
    """Direct API backends (pilot/api_backends.py); the SDKs are imported only when one is used."""
    def factory(args):
        import api_backends
        return getattr(api_backends, name)(args)
    return factory


def notes_max_of(hint) -> int:
    """Memory arm: a hint file named notes<N>.txt raises the notes limit to N (2000 otherwise)."""
    stem = Path(hint).stem if hint else ""
    return int(stem[5:]) if stem.startswith("notes") and stem[5:].isdigit() else 2000


def apply_notes_max(n: int) -> None:
    """Raise the notes limit to n everywhere the harness enforces it: the constant (prompt builder, reason check),
    the envelope schema's maxLength (cached schema dict) and the named-reason phrase."""
    import deephaul.core.constants as CC
    import deephaul.schemas.validate as SV
    CC.NOTES_MAX = n
    SV._load("envelope")["properties"]["notes"]["maxLength"] = n
    PHRASES["notes_long"] = f"notes exceed {n} Unicode code points"


def prompt_assets(rules_version, hint=None):
    """(template, rules) bytes. dh-0.2.1 is the pilot pair; a hint is appended verbatim (hint arm)."""
    if rules_version == "dh-0.2.1":
        tmpl, rules = TMPL, RULES
    else:
        tmpl, rules = DH03_TMPL.read_bytes(), DH03_RULES[rules_version].read_bytes()
    if hint:
        n = notes_max_of(hint)
        if n != 2000:   # memory arm: the rules sentence states the raised limit (and the hint repeats it)
            old = b"Optional model notes have a maximum of 2000 Unicode code points."
            assert rules.count(old) == 1, "notes sentence not found in the rules"
            rules = rules.replace(old, b"Optional model notes have a maximum of %d Unicode code points." % n)
        if Path(hint).stem.startswith("nonotes"):   # no-notes arm: the rules sentence says notes are disabled
            old = b"Optional model notes have a maximum of 2000 Unicode code points."
            assert rules.count(old) == 1, "notes sentence not found in the rules"
            rules = rules.replace(old, b"Optional model notes have a maximum of 2000 Unicode code points; in this run "
                                       b"they are discarded and never shown to you.")
        rules = rules + b"\n\n" + Path(hint).read_bytes()
    return tmpl, rules


def receipt(full, parsed, raw, cfg):
    """The public receipt the player sees. dh-0.3 adds the named cause of a rejected reply."""
    pub = public_reply(full)
    if cfg.rules_version != "dh-0.2.1" and not parsed["valid"]:
        try:
            reason = reply_reason(raw, cfg)
        except Exception:       # naming the cause must never end a game
            reason = None
        pub = {**pub, "reason": reason or PHRASES["other"]}
    return pub


# ---------------------------------------------------------------- loop
BACKEND_NAMES = ("expert", "ollama", "llamacpp", "claude", "codex", "anthropic_api", "openai_api", "openrouter_api",
                 "perplexity_api")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hint", default=None, help="text file appended to the rules in the system prompt (hint arm)")
    ap.add_argument("backend", choices=BACKEND_NAMES + tuple(EXTRA_BACKENDS))
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("variant", choices=("fog", "full"))
    ap.add_argument("outdir")
    ap.add_argument("--max-calls", type=int, default=400)
    ap.add_argument("--num-ctx", type=int, default=20480)
    ap.add_argument("--max-out", type=int, default=6000)
    ap.add_argument("--think", default=None)
    ap.add_argument("--probes", type=int, default=1, help="1: calibration probe every 20 calls (harness schedule)")
    ap.add_argument("--rules", choices=RULES_VERSIONS, default="dh-0.2.1",
                    help="rules version: dh-0.2.1 (default, pilot prompt), dh-0.3 (the published games) or dh-0.3-loop")
    args = ap.parse_args()
    assert 9000 <= args.seed <= 9999 or args.seed >= 2 ** 40, "pilot seeds are 9000-9999 or fresh 64-bit seeds"
    probing = args.probes and args.backend != "expert"
    if probing:   # the probe helpers import the public dh_api package
        api = Path(tempfile.mkdtemp(prefix="pilot_api_")) / "api"
        subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(api)], cwd=ROOT, check=True)
        sys.path.insert(0, str(api))
        from deephaul.harness import probes as PR
    invoke = {"expert": expert_backend, "ollama": ollama_backend, "llamacpp": llamacpp_backend, "claude": claude_backend,
              "codex": codex_backend, "anthropic_api": _api_backend("anthropic_backend"),
              "openai_api": _api_backend("openai_backend"), "openrouter_api": _api_backend("openrouter_backend"),
              "perplexity_api": _api_backend("perplexity_backend"), **EXTRA_BACKENDS}[args.backend](args)
    tag = f"{args.backend}_{args.model.replace('/', '_').replace(':', '-')}_{args.think or 'default'}_{args.seed}_{args.variant}"
    tmpl, rules = prompt_assets(args.rules, args.hint)
    if args.hint:   # hint arm: the rules text gets the hint appended verbatim; everything else is unchanged
        tag += "_hint-" + Path(args.hint).stem
    dh03 = args.rules != "dh-0.2.1"
    if dh03:
        tag += TAG_SUFFIX[args.rules]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    calls_f = open(out / f"{tag}.calls.jsonl", "w")
    probe_f = open(out / f"{tag}.probes.jsonl", "w") if probing else None
    if dh03:
        state = engine.reset(args.seed, engine.make_config(variant=args.variant, rules_version=args.rules))
    else:
        state = engine.reset(args.seed, engine.make_config(variant=args.variant))
    cfg = state.config
    obs = enrich_observation(engine.observe(state), None)
    notes, history = "", []
    journal_arm = bool(args.hint) and Path(args.hint).stem.startswith("journal")
    notes_max = notes_max_of(args.hint)
    no_notes = bool(args.hint) and Path(args.hint).stem.startswith("nonotes")   # notes accepted, never fed back
    if notes_max != 2000:
        apply_notes_max(notes_max)
    t0 = time.time()
    n = invalid = stall = 0
    stop_reason = None
    tok_in = tok_out = 0
    sys_sha = None
    while state.outcome == "running" and n < args.max_calls:
        system, user = build_prompt(tmpl, rules, ACTS, notes, history, obs, cfg)
        sys_sha = sys_sha or __import__("hashlib").sha256(system).hexdigest()[:16]
        t = time.time()
        try:
            raw, meta = invoke(system.decode(), user.decode(), obs, cfg)
        except Exception as e:  # a transport failure is logged and retried once, then counts as invalid
            meta = {"transport_error": repr(e)[:300]}
            try:
                raw, meta2 = invoke(system.decode(), user.decode(), obs, cfg)
                meta.update(meta2)
            except Exception as e2:
                raw, meta["transport_error2"] = "", repr(e2)[:300]
        dt = time.time() - t
        parsed = parse_envelope(raw, cfg)
        action = parsed["action"] if parsed["valid"] else None
        if parsed["valid"] and parsed["notes"] is not None and not no_notes:
            notes = parsed["notes"]
        before = state
        state, full = engine.step(state, action)
        stall = stall + 1 if (state.tick, state.rig.x, state.rig.y) == (before.tick, before.rig.x, before.rig.y) else 0
        pub = receipt(full, parsed, raw, cfg)
        history.append(pub)
        obs = enrich_observation(engine.observe(state), pub)
        n += 1
        invalid += not parsed["valid"]
        if args.backend in ("ollama", "llamacpp"):
            tok_in += meta.get("prompt_eval_count") or 0
            tok_out += meta.get("eval_count") or 0
        rig = state.rig
        rec = dict(i=n, tick=state.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
                   cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=state.outcome, valid=parsed["valid"],
                   action=action, error=pub.get("error"), ok=pub.get("ok"), dt=round(dt, 2),
                   sys_bytes=len(system), user_bytes=len(user), raw=raw if journal_arm else raw[-3000:], notes=notes[:notes_max],
                   meta=meta)
        if no_notes:
            rec["notes_written"] = parsed["notes"] if parsed["valid"] else None
        if journal_arm:   # journal arm (hint journal*): the free text before the final envelope, logged only, never fed back
            k = raw.rfind('"action"')
            j = raw.rfind("{", 0, k) if k >= 0 else -1
            rec["journal"] = (raw[:j] if j >= 0 else raw).strip()
        if dh03:
            rec["reason"] = pub.get("reason")
        calls_f.write(json.dumps(rec) + "\n")
        calls_f.flush()
        if probing and PR.due(before.tick, state.tick, state.calls, state.outcome == "running", "step"):
            seq = PR.choose_seq(obs)
            payload = PR.build_payload(seq)
            psys, puser = build_prompt(tmpl, rules, ACTS, notes, history, obs, cfg, payload)
            try:
                praw, pmeta = invoke(psys.decode(), puser.decode(), obs, cfg)
            except Exception as e:
                praw, pmeta = "", {"transport_error": repr(e)[:300]}
            k = praw.rfind("{")
            answer = None
            while k >= 0 and answer is None:   # lenient: the last parseable JSON object holding at least one answer
                cand = PR.parse_answer(praw[k:praw.rfind("}") + 1]) if "}" in praw[k:] else None
                answer = cand if cand and any(v is not None for v in cand.values()) else None
                k = praw.rfind("{", 0, k)
            truth = engine.probe_truth(state, seq)
            prior = PR.prior_forecast(obs, payload)
            probe_f.write(json.dumps(dict(i=n, tick=state.tick, probe_wording=PROBE_WORDING, seq=seq, answer=answer, prior=prior, truth=truth,
                                          score=PR.score(answer, truth), prior_score=PR.score(prior, truth),
                                          raw=praw[-1500:], meta=pmeta), default=str) + "\n")
            probe_f.flush()
            if pmeta.get("quota_stop"):
                meta["quota_stop"] = pmeta["quota_stop"]
        del before
        if meta.get("quota_stop"):
            stop_reason = f"quota_stop {meta['quota_stop']}"
            break
        if stall >= STALL_CALLS and state.outcome == "running":
            stop_reason = "stalled"
            break
    calls_f.close()
    summary = dict(tag=tag, backend=args.backend, model=args.model, think=args.think, seed=args.seed,
                   hint=Path(args.hint).stem if args.hint else None,
                   variant=args.variant, outcome=stop_reason or state.outcome, haul=engine.haul(state), ticks=state.tick,
                   calls=state.calls, invalid=invalid, max_y=None, wall_s=round(time.time() - t0),
                   tok_in=tok_in, tok_out=tok_out, rules_sha=__import__("hashlib").sha256(rules).hexdigest()[:16],
                   exploratory=True)
    if dh03:
        summary.update(rules_version=args.rules, tmpl_sha=__import__("hashlib").sha256(tmpl).hexdigest()[:16],
                       sys_sha=sys_sha, recalls_used=getattr(state, "recalls_used", None))   # None: no cap
    ys = [json.loads(l)["pos"][1] for l in open(out / f"{tag}.calls.jsonl")]
    summary["max_y"] = max(ys) if ys else 0
    with open(out / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))


# Optional local module, not part of this repository: when pilot/local_backends.py exists, its install() may add entries
# to EXTRA_BACKENDS and change LOGINS or quota_stop for this machine.
try:
    import local_backends as _local  # noqa: E402
except ImportError:
    _local = None
if _local is not None and hasattr(_local, "install"):
    _local.install(sys.modules[__name__])


if __name__ == "__main__":
    main()
