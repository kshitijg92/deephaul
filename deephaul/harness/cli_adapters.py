"""Pinned launch descriptions and offline acceptance of captured CLI results."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
import re
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from deephaul.core.canon import canon, strict_loads
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate

from .budget import atomic_write, digest, locked, utc

MODELS = {"claude": "claude-fable-5-2", "codex": "gpt-6.2-astra"}
EFFORTS = dict(claude=("low", "medium", "high", "xhigh", "max"),
               codex=("none", "minimal", "low", "medium", "high", "xhigh", "max"))
DISABLED = """shell_tool unified_exec code_mode_host apps plugins remote_plugin recommended_plugins
hooks memories view_image image_generation browser_use browser_use_external in_app_browser
computer_use multi_agent multi_agent_v2 goals skill_search tool_suggest skill_mcp_dependency_install
sleep_tool workspace_dependencies shell_snapshot tool_call_mcp_elicitation fast_mode""".split()
CLAUDE_ENV = dict(DISABLE_AUTOUPDATER="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                  DISABLE_TELEMETRY="1", ENABLE_CLAUDEAI_MCP_SERVERS="false",
                  CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_CLAUDE_MDS="1",
                  CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS="1", CLAUDE_CODE_DISABLE_ORG_MEMORY="1")
BUILTINS = {"cc-plugin-agents-md", "cc-plugin-privacy", "cc-plugin-plugin-authoring"}


def command(vendor, root, system, *, effort, model=None):
    """Actual argv after shell quoting in REPORT §2. Preserve the system part's final LF."""
    if vendor not in MODELS or effort not in EFFORTS[vendor]:
        raise ValueError("unknown vendor or effort")
    model = model or MODELS[vendor]
    if model != MODELS[vendor]:
        raise ValueError("unregistered model")
    if vendor == "claude":
        return ["claude", "-p", "--model", model, "--effort", effort, "--system-prompt", system.decode(),
                "--tools", "", "--permission-mode", "dontAsk", "--safe-mode", "--setting-sources", "",
                "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
                "--settings", '{"disableAllHooks":true,"autoMemoryEnabled":false}',
                "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
    argv = ["codex", "exec", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
            "-C", str(root / "w"), "-m", model, "-c", f"model_reasoning_effort={effort}",
            "-c", "model_reasoning_summary=none", "-s", "read-only", "-c", "approval_policy=never"]
    for override in (f"model_instructions_file={root / 'system.txt'}", "include_permissions_instructions=false",
                     "include_apps_instructions=false", "include_collaboration_mode_instructions=false",
                     "include_environment_context=false", "include_environment_context_time=false",
                     "project_doc_max_bytes=0", "project_root_markers=[]", "mcp_servers={}", "web_search=disabled",
                     "history.persistence=none", "check_for_update_on_startup=false", "agents.enabled=false",
                     "skills.bundled.enabled=false"):
        argv.extend(("-c", override))
    for feature in DISABLED:
        argv.extend(("--disable", feature))
    return argv + ["--json", "--color", "never", "-o", str(root / "last.txt"), "-"]


@dataclass
class Launch:
    argv: list
    env: dict
    cwd: Path
    stdin: Path
    stdout: Path
    stderr: Path
    close_fds: bool = True
    cred_rewritten: bool = False


@contextmanager
def prepare_call(vendor, system, user, *, effort, credential_root, cli_path, temp_root=Path("/tmp")):
    """Materialize a disposable launch for inspection or an injected offline transport."""
    config_dir, variable, filename = {
        "claude": ("cc", "CLAUDE_CONFIG_DIR", ".credentials.json"),
        "codex": ("codex", "CODEX_HOME", "auth.json")
    }[vendor]
    base = Path(temp_root).resolve()
    if base.is_relative_to(Path.home()) or any(
            (p / ".git").is_file() or (p / ".git" / "HEAD").exists() for p in (base, *base.parents)):
        raise ValueError("private temporary root must be outside homes and repositories")
    master = Path(credential_root) / vendor / filename
    with TemporaryDirectory(dir=base, prefix="dhh.") as name:
        root = Path(name)
        home, cwd, config = root / "home", root / "w", root / config_dir
        for path in (home, cwd, config):
            path.mkdir(mode=0o700)
        with locked(master.with_suffix(".lock")):
            original = master.read_bytes()
            atomic_write(config / filename, original)
        atomic_write(root / "system.txt", system)
        atomic_write(root / "user.txt", user)
        env = {"HOME": str(home), variable: str(config), "PATH": cli_path, "TERM": "dumb", "LANG": "C.UTF-8"}
        if vendor == "claude":
            env.update(CLAUDE_ENV)
        launch = Launch(command(vendor, root, system, effort=effort), env, cwd,
                        root / "user.txt", root / "out.jsonl", root / "err.txt")
        try:
            yield launch
        finally:
            updated = (config / filename).read_bytes()
            if updated != original:
                with locked(master.with_suffix(".lock")):
                    current = master.read_bytes()
                    if current not in (original, updated):
                        raise ValueError("concurrent credential refresh conflict")
                    atomic_write(master, updated)
                launch.cred_rewritten = True


@dataclass(frozen=True)
class Capture:
    stdout: bytes
    stderr: bytes
    exit_code: int | None
    latency_ms: int
    last_message: bytes | None = None
    session: bytes = b""
    transport_error: str | None = None
    cred_rewritten: bool = False


@dataclass(frozen=True)
class AttemptResult:
    outcome: str
    raw: str | None
    model_reported: str | None
    stdout_sha: str | None
    exit_code: int | None
    latency_ms: int
    tokens: dict | None
    overhead_tokens: int | None
    quota: dict | None
    evidence: dict
    tool_attempts: int = 0
    cred_rewritten: bool = False
    delivered_system: bytes | None = None
    delivered_user: bytes | None = None


def smoke_baseline(samples):
    """Freeze the exact median for both short and cached-long framing controls."""
    if not {"short", "cached_long"} <= {s["framing"] for s in samples}:
        raise ValueError("missing smoke framing")
    identity = {(s["counter"], s["counter_sha"], s["usage_formula"]) for s in samples}
    if len(identity) != 1:
        raise ValueError("mixed smoke counters")
    return median([Decimal(s["input_tokens"] - s["prompt_tokens"]) for s in samples])


def timeout_seconds(latencies):
    if len(latencies) < 2:
        raise ValueError("smoke measurements required")
    return max(600, 2 * quantiles(latencies, n=100, method="inclusive")[98])


def _lines(data):
    rows = [strict_loads(line) for line in data.splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid event")
    return rows


def _window(pct, reset):
    return dict(used_pct=pct, reset_utc=None if reset is None else utc(datetime.fromtimestamp(int(reset), UTC)))


def _has_tool(node):
    if isinstance(node, dict):
        return node.get("type") == "tool_use" or any(_has_tool(v) for v in node.values())
    return isinstance(node, list) and any(_has_tool(v) for v in node)


def assess(vendor, capture, *, effort, prompt_tokens, baseline, delivered_system, delivered_user):
    """Read only the vendor final-message channel. Capture failures are uncounted attempts."""
    model = MODELS[vendor]
    if effort not in EFFORTS[vendor]:
        raise ValueError("unregistered effort")
    checks = {}
    observations = {}
    quota = dict(five_hour=None, seven_day=None)
    tokens = raw = reported = overhead = None
    tools = 0
    outcome = capture.transport_error
    if outcome not in (None, "quota", "crash", "timeout", "transport"):
        raise ValueError("unknown transport disposition")
    try:
        rows = _lines(capture.stdout)
        stderr = capture.stderr.decode()
        if vendor == "claude":
            for row in rows:
                if row.get("type") == "rate_limit_event":
                    info = row["rate_limit_info"]
                    for name, w in info.get("unifiedWindows", {}).items():
                        if name in quota:
                            quota[name] = _window(w["utilization"] * 100, w.get("resetsAt"))
                    if info["status"] == "rejected":
                        outcome = "quota"
                        if info.get("resetsAt") is not None:
                            observations["refusal_reset_utc"] = _window(0, info["resetsAt"])["reset_utc"]
            init, = [r for r in rows if r.get("type") == "system" and r.get("subtype") == "init"]
            reported = init["model"]
            observations["init_counts"] = {k:len(init[k]) for k in ("tools", "mcp_servers", "skills", "slash_commands")}
            observations["plugins"] = [p["name"] for p in init["plugins"] if p["name"] in BUILTINS]
            checks["empty_context"] = all(init.get(k) == [] for k in ("tools", "mcp_servers", "skills", "slash_commands"))
            checks["builtin_plugins"] = all(p["name"] in BUILTINS and p["path"] == "builtin" for p in init["plugins"])
            checks["effort"] = "unknown --effort value" not in stderr.lower()
            tools = sum(_has_tool(row) for row in rows)
            result, = [r for r in rows if r.get("type") == "result"]
            observations.update(model_usage=list(result["modelUsage"]), stop_reason=result["stop_reason"],
                                num_turns=result["num_turns"], is_error=result["is_error"],
                                cost_usd=result.get("total_cost_usd"))
            checks["single_model"] = list(result["modelUsage"]) == [model]
            checks["turn"] = result["num_turns"] == 1 and result["is_error"] is False
            checks["end_turn"] = result["stop_reason"] == "end_turn"
            raw = result["result"]
            usage = result["usage"]
            observations["input_usage"] = {k: usage[k] for k in
                ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
            cached = usage["cache_read_input_tokens"]
            tokens = {"in": usage["input_tokens"] + usage["cache_creation_input_tokens"] + cached,
                      "cached_in": cached, "out": usage.get("output_tokens"),
                      "reasoning": usage.get("output_tokens_details", {}).get("thinking_tokens")}
        else:
            for event in rows:
                if event.get("type") in ("error", "turn.failed"):
                    error = event.get("error", event)
                    if isinstance(error, dict) and (error.get("code") in (429, "rate_limit_exceeded",
                            "usage_limit_reached") or re.search(r"\b(?:429 Too Many Requests|usage limit reached)\b",
                            str(error.get("message", "")), re.I)):
                        outcome = "quota"
            session = _lines(capture.session)
            contexts = [r["payload"] for r in session if r.get("type") == "turn_context"]
            if not contexts:
                raise ValueError("missing turn_context")
            reported = contexts[-1]["model"]
            observations["turn_context"] = [dict(model=c["model"], effort=c["effort"]) for c in contexts]
            checks["single_model"] = all(c["model"] == model for c in contexts)
            checks["effort"] = all(c["effort"] == effort for c in contexts)
            for event in session:
                msg = event.get("payload", {})
                if msg.get("type") == "token_count" and (limits := msg.get("rate_limits")):
                    for window in (limits.get("primary"), limits.get("secondary")):
                        if window and window.get("window_minutes") in (300, 10080):
                            key = "five_hour" if window["window_minutes"] == 300 else "seven_day"
                            quota[key] = _window(window["used_percent"], window.get("resets_at"))
                    if limits.get("rate_limit_reached_type"):
                        outcome = "quota"
            tools = sum("codex_core::tools::router" in line for line in stderr.splitlines())
            completed, = [r for r in rows if r.get("type") == "turn.completed"]
            checks["turn"] = all(r["type"] not in ("turn.failed", "error") for r in rows)
            checks["item_errors"] = all(r["item"].get("message", "").startswith(
                "Code Mode is unavailable because code-mode host is disabled")
                for r in rows if r["type"] == "item.completed" and r["item"]["type"] == "error")
            raw = capture.last_message.decode() if capture.last_message is not None else None
            usage = completed["usage"]
            tokens = {"in": usage["input_tokens"], "cached_in": usage.get("cached_input_tokens"),
                      "out": usage.get("output_tokens"), "reasoning": usage.get("reasoning_output_tokens")}
        validate("tokens", tokens)
        validate("quota", quota)
        overhead = tokens["in"] - prompt_tokens
        checks["quota"] = all(quota.values()) if vendor == "claude" else any(quota.values())
        checks["overhead"] = baseline is not None and 20 * abs(overhead - baseline) <= baseline
        checks["delivered"] = isinstance(raw, str) and delivered_system is not None and delivered_user is not None
    except UnicodeError:
        outcome = outcome or "transport"
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, OverflowError):
        checks["required_evidence"] = False
    except SchemaError:
        tokens = None
        quota = None
        checks["required_evidence"] = False
    if not outcome:
        if tools:
            outcome = "tool_attempt"
        elif capture.exit_code != 0:
            outcome = "crash"
        elif reported is not None and (reported != model or checks.get("single_model") is False):
            outcome = "model_changed"
        elif checks.get("end_turn") is False:
            outcome = "refusal"
        elif not all(checks.values()):
            outcome = "acceptance"
        else:
            outcome = "ok"
    evidence = dict(observations, checks=checks, prompt_tokens=prompt_tokens,
                    baseline=None if baseline is None else str(baseline), model_reported=reported, effort=effort, tokens=tokens,
                    overhead_tokens=overhead, quota=quota, tool_attempts=tools, outcome=outcome,
                    stderr_sha=digest(capture.stderr), final_sha=digest(raw.encode()) if isinstance(raw, str) else None)
    return AttemptResult(outcome, raw, reported, digest(capture.stdout), capture.exit_code,
                         capture.latency_ms, tokens, overhead, quota, evidence, tools,
                         capture.cred_rewritten, delivered_system, delivered_user)



def recorded_invoker(vendor, *, effort, credential_root, cli_path, baseline, count_prompt, read_capture):
    """Bind an offline recording to the exact disposable launch and registered token counter.

    read_capture(plan) returns (Capture, delivered_system_bytes, delivered_user_bytes).
    Unknown delivery is represented by None, including for an interrupted transport.
    """
    def invoke(system, user):
        with prepare_call(vendor, system, user, effort=effort, credential_root=credential_root,
                          cli_path=cli_path) as plan:
            capture, delivered_system, delivered_user = read_capture(plan)
        result = assess(vendor, capture, effort=effort, prompt_tokens=count_prompt(system, user),
                        baseline=baseline, delivered_system=delivered_system, delivered_user=delivered_user)
        return replace(result, cred_rewritten=plan.cred_rewritten)
    return invoke


def live_invoker(vendor, *, live=False, a7_released=False, launch, **settings):
    """Bind the dedicated OS-user launcher only after the initial A7 release.

    launch receives the disposable Launch and returns capture and delivered bytes.
    The phase supervisor owns the account, process timeout and canary controls.
    """
    if live is not True or a7_released is not True:
        raise ValueError("live invocation requires explicit enablement and initial A7 release")
    return recorded_invoker(vendor, read_capture=launch, **settings)


def canary_hits(channels, captures):
    """Report only channel names whose planted token has an eight-byte hit."""
    hits = []
    for name, token in sorted(channels.items()):
        if not re.fullmatch("[0-9a-fA-F]{32}", token):
            raise ValueError("invalid canary token")
        fragments = [token[i:i+8].encode() for i in range(25)]
        if any(fragment in data for fragment in fragments for data in captures):
            hits.append(name)
    return hits


def verify_prompt_render(data, *, system, user, tools_sha):
    """Check the recorded, model-visible Codex debug render against the launcher pin."""
    tools, dev, message = strict_loads(data)
    if (tools["type"] != "additional_tools" or tools["role"] != "developer" or
            digest(canon(tools["tools"])) != tools_sha):
        raise ValueError("unexpected Codex tool schemas")
    namespace, = tools["tools"]
    names = [t["name"] for t in namespace["tools"]]
    if (namespace["name"] != "functions" or len(names) != 5 or set(names) !=
            {"exec", "wait", "request_user_input", "request_user_input_async", "send_message_to_user_async"}):
        raise ValueError("unexpected Codex tool set")
    for row, role, data in ((dev, "developer", system), (message, "user", user)):
        if (row["type"] != "message" or row["role"] != role
                or row["content"] != [dict(type="input_text", text=data.decode())]):
            raise ValueError("unexpected model-visible prompt")

def preflight(job, *, released, calibrate, canary, enabled, journal):
    """Injected V1 canary supervisor and offline measured calibration, after A7 release."""
    from .run import archive, blocked
    if not released(job["inputs"]["a7"], job["inputs"]["release"]):
        return blocked("a7_hold")
    measured = calibrate(journal)
    if not measured or measured.get("accepted") is False:
        return blocked("preflight_failed")
    report = canary(enabled, journal)
    if not enabled or not report or any(not r["passed"] for r in report["bindings"]):
        return blocked("preflight_failed")
    if {r["launcher_key"] for r in report["bindings"]} != set(enabled):
        return blocked("preflight_failed")
    bindings = report["bindings"]
    if bindings != sorted(bindings, key=lambda r: (r["canary_run_id"], r["launcher_key"])):
        raise ValueError("unordered V1 report")
    for binding in bindings:
        validate("canary_binding", binding)
    base = Path(job["run_dir"])
    entries = [dict(name=k, **archive(base, "preflight", canon(value)))
               for k, value in sorted(dict(calibration=measured, canary=report).items())]
    index = dict(schema="deephaul.phase_evidence/0.2", kind="preflight", files=entries)
    validate("phase_evidence", index)
    return dict(status="ok", reason=None, outputs=dict(preflight=archive(base, "indices", canon(index))), next="none")


def main(argv=None, *, supervisor=None):
    from .run import blocked, phase_entry
    return phase_entry("preflight", supervisor or (lambda job: blocked("preflight_failed")), argv)


if __name__ == "__main__":
    raise SystemExit(main())
