from dataclasses import replace
from decimal import Decimal
import json
import os
from pathlib import Path
import shlex

import pytest

from deephaul.core.canon import canon
from deephaul.core.types import Config
from deephaul.testing import fixtures
from deephaul.harness import cli_adapters as cli
from deephaul.harness.budget import digest
from deephaul.harness.prompts import build_prompt, TEMPLATES
from deephaul.harness.step_loop import action_submission

# The harness-spike records (REPORT.md, raw/): the tests that
# read them skip when its REPORT.md is absent (a leftover raw/ folder of local-only files does not count); set
# DH_HARNESS_SPIKE to run them.
SPIKE = Path(os.environ.get("DH_HARNESS_SPIKE") or "docs/harness_spike")
needs_spike = pytest.mark.skipif(not (SPIKE / "REPORT.md").is_file(), reason="needs the harness-spike records (DH_HARNESS_SPIKE)")
TEMPLATE = (TEMPLATES / "step.txt").read_bytes()


def test_t11_exact_blocks_and_no_probe_leak():
    notes = "🧊{request}\n"
    replies = [dict(kind="result", marker=i) for i in range(14)]
    obs = fixtures.recorded_observations()[0]
    args = (TEMPLATE, b"rules\n", b"{notes}\n", notes)
    tail = (obs, Config())
    system, user = build_prompt(*args, replies, *tail)
    assert system == (b'ROLE\nYou control a drilling rig in DeepHaul. Reply with one JSON object only.'
                      b'\n\nRULES\nrules\n\n\nACTIONS\n{notes}\n\n')
    assert user == (b"NOTES\n" + notes.encode() + b"\n\nHISTORY\n" + b"\n".join(map(canon, replies[2:])) +
                    b'\n\nCONFIG\n{"action_set":"macro","obs_format":"ascii_json"}\n\nOBSERVATION\n' + canon(obs) +
                    b'\n\nREQUEST\nReturn one JSON object with the key "action" (required) and the key "notes" (optional).\n')
    polluted = [dict(rec="probe", truth="secret"), *replies, dict(rec="probe", raw="private")]
    assert build_prompt(*args, polluted, *tail) == (system, user)
    ps, pu = build_prompt(*args, replies, *tail, probe={"seq": "D"})
    assert ps == system and pu.startswith(user.split(b"\n\nREQUEST")[0] + b'\n\nPROBE\n{"seq":"D"}\n')
    assert b"truth" not in pu and pu.endswith(b"hold_value (cr).\n")


@pytest.mark.parametrize("case", fixtures.corpus("action"), ids=lambda c:c["id"])
def test_corpus_submission(case):
    raw = canon(dict(action=case["input"], notes="")).decode()
    p = action_submission("e-00000001", 1, dict(raw=raw), "keep", Config())
    valid = case["expected"]["valid"]
    assert p["provenance"]["raw"] == raw and p["provenance"]["valid"] is valid
    assert p["provenance"]["notes_sha"] == digest(b"" if valid else b"keep")
    assert p["action"] == (case["input"] if valid else None)


PARSER = json.loads(Path("deephaul/testing/fixtures/parser_examples.json").read_bytes())


@pytest.mark.parametrize("case", PARSER, ids=lambda c:c["id"])
def test_counted_parser_preserves_raw(case):
    result = action_submission("e-00000001", 1, dict(raw=case["input"]), "old", Config())
    expected = case["expected"]
    assert result["provenance"]["valid"] == expected["valid"]
    assert result["action"] == expected["action"]
    assert result["provenance"]["notes_sha"] == digest(
        ("old" if expected["notes"] is None else expected["notes"]).encode())


@needs_spike
@pytest.mark.parametrize("vendor,effort", [("claude", "high"), ("codex", "max")])
def test_argv_against_report_and_disposable_layout(tmp_path, vendor, effort, monkeypatch):
    """Parse the two published shell *descriptions* as text. Never start either CLI."""
    report = (SPIKE / "REPORT.md").read_text()
    master = tmp_path / "login" / vendor
    master.mkdir(parents=True)
    filename = ".credentials.json" if vendor == "claude" else "auth.json"
    (master / filename).write_bytes(b"dummy")
    monkeypatch.setenv("HARNESS_CANARY", "secret")
    roots = []
    for num in range(2):
        with cli.prepare_call(vendor, b"System\n", b"User\n", effort=effort,
                              credential_root=master.parent, cli_path="/registered/bin") as plan:
            root = plan.cwd.parent
            roots.append(root)
            code = report.split("### 2." + ("1 Claude Code" if vendor == "claude" else "2 Codex"), 1)[1]
            flags = code.split("\n" + vendor + " ", 1)[1].split('  < "$R/user.txt"', 1)[0]
            flags = flags.replace('$(cat "$R/system.txt")', "System\n").replace("$R", str(root)).replace("\\\n", "")
            assert plan.argv == [vendor, *shlex.split(flags)]
            assert "HARNESS_CANARY" not in plan.env and plan.close_fds
            assert [p.name for p in plan.cwd.iterdir()] == []
            assert Path(plan.env["HOME"]).parent == root and plan.stdin.read_bytes() == b"User\n"
            config = Path(plan.env["CLAUDE_CONFIG_DIR" if vendor == "claude" else "CODEX_HOME"])
            assert sorted(config.iterdir()) == [config / filename]
            assert (config / filename).stat().st_mode & 0o777 == 0o600
            if num == 0:
                (config / filename).write_bytes(b"rotated")
            else:
                assert (config / filename).read_bytes() == b"rotated"
        assert not root.exists()
        assert plan.cred_rewritten == (num == 0)
    assert roots[0] != roots[1]


@pytest.fixture
def captured(request):
    vendor = request.param
    name = "c_e2e_split_v2" if vendor == "claude" else "x_e2e_split_v2"
    if not (SPIKE / "REPORT.md").is_file():
        pytest.skip("needs the harness-spike records (DH_HARNESS_SPIKE)")
    p = SPIKE / "raw" / name
    stdout = p.with_suffix(".stdout").read_bytes()
    cap = cli.Capture(stdout, p.with_suffix(".stderr").read_bytes(), 0, 150)
    if vendor == "claude":
        effort = "high"
        usage = json.loads(stdout.splitlines()[-1])["usage"]
        total = sum(usage[k] for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    else:
        meta = json.loads(p.with_suffix(".meta.json").read_bytes())["fresh_home"]["codex_session_meta"]
        session = [dict(type=r["type"], payload=dict(r, type=r.get("ptype"))) for r in meta]
        cap = replace(cap, session=b"\n".join(map(canon, session)), last_message=p.with_suffix(".last").read_bytes())
        effort = next(r["effort"] for r in meta if "effort" in r)
        total = json.loads(stdout.splitlines()[-1])["usage"]["input_tokens"]
    return vendor, cap, dict(effort=effort, baseline=Decimal("100.0"), prompt_tokens=total-100,
                             delivered_system=b"S\n", delivered_user=b"U\n")


@pytest.mark.parametrize("captured", ["claude", "codex"], indirect=True)
def test_recorded_acceptance(captured):
    vendor, cap, kwargs = captured
    result = cli.assess(vendor, cap, **kwargs)
    assert result.outcome == "ok" and result.model_reported == cli.MODELS[vendor]
    assert result.stdout_sha == digest(cap.stdout) and result.quota["seven_day"]
    expected = (cap.last_message.decode() if cap.last_message else json.loads(cap.stdout.splitlines()[-1])["result"])
    assert result.raw == expected
    for diff, expected in [(5, "ok"), (-5, "ok"), (6, "acceptance"), (-6, "acceptance")]:
        assert cli.assess(vendor, cap, **(kwargs | dict(prompt_tokens=kwargs["prompt_tokens"] + diff))).outcome == expected
    assert cli.assess(vendor, cap, **(kwargs | dict(baseline=None))).outcome == "acceptance"
    assert cli.assess(vendor, replace(cap, stdout=b"\xff"), **kwargs).outcome == "transport"


@pytest.mark.parametrize("captured", ["claude"], indirect=True)
@pytest.mark.parametrize("change,outcome", [("tool", "tool_attempt"), ("skills", "acceptance"),
    ("modelUsage", "model_changed"), ("model", "model_changed"), ("stop_reason", "refusal"),
    ("num_turns", "acceptance"), ("effort", "acceptance"), ("usage", "acceptance"), ("quota", "quota")])
def test_claude_rejects(captured, change, outcome):
    vendor, cap, kwargs = captured
    rows = [json.loads(line) for line in cap.stdout.splitlines()]
    init = next(r for r in rows if r.get("subtype") == "init")
    if change == "tool":
        rows.append(dict(type="assistant", message=dict(content=[dict(type="tool_use")])))
    elif change == "effort":
        cap = replace(cap, stderr=b"Unknown --effort value")
    elif change in init:
        init[change] = ["other"] if change == "skills" else "other"
    elif change == "quota":
        next(r for r in rows if r["type"] == "rate_limit_event")["rate_limit_info"]["status"] = "rejected"
    else:
        rows[-1][change] = {"fallback": {}} if change == "modelUsage" else ("refusal" if change == "stop_reason" else 2)
    assert cli.assess(vendor, replace(cap, stdout=b"\n".join(map(canon, rows))), **kwargs).outcome == outcome


@pytest.mark.parametrize("captured", ["codex"], indirect=True)
def test_codex_hidden_evidence_and_last_message(captured):
    vendor, cap, kwargs = captured
    for bad, expected in [(replace(cap, stderr=b"codex_core::tools::router"), "tool_attempt"),
                          (replace(cap, session=b""), "acceptance"),
                          (replace(cap, stdout=cap.stdout+b'{"type":"turn.failed"}\n'), "acceptance"),
                          (replace(cap, last_message=None), "acceptance"),
                          (replace(cap, last_message=b"\xff"), "transport"),
                          (replace(cap, exit_code=1), "crash")]:
        assert cli.assess(vendor, bad, **kwargs).outcome == expected
    assert cli.assess(vendor, replace(cap, last_message=b" { } \n"), **kwargs).raw == " { } \n"
    with pytest.raises(ValueError):
        cli.command("codex", Path("/tmp/r"), b"x", effort="ultra")


def test_exact_baseline_and_common_timeout():
    cases = [dict(input_tokens=110, prompt_tokens=10, counter="c", counter_sha="7"*64,
                  usage_formula="cache-inclusive", framing="short")]
    with pytest.raises(ValueError):
        cli.smoke_baseline(cases)
    assert cli.smoke_baseline(cases+[dict(cases[0], input_tokens=111, framing="cached_long")]) == Decimal("100.5")
    assert cli.timeout_seconds([1, 20, 100]) == 600
    assert cli.timeout_seconds([499, 500]) > 998


@needs_spike
def test_static_canary_render_exact_tools_and_messages():
    data = (SPIKE/"raw/pi/freshauth_iso.json").read_bytes()
    frame = json.loads(data)
    args = dict(system=frame[1]["content"][0]["text"].encode(), user=b"hello",
                tools_sha=digest(canon(frame[0]["tools"])))
    cli.verify_prompt_render(data, **args)
    frame[0]["tools"][0]["tools"][0]["description"] += " changed"
    with pytest.raises(ValueError):
        cli.verify_prompt_render(canon(frame), **args)
    with pytest.raises(ValueError):
        cli.verify_prompt_render(data, **(args | dict(system=b"different")))
    channels = {"memory":"0123456789abcdef0123456789abcdef", "environment":"f"*32}
    assert cli.canary_hits(channels, [b"output: 6789abcd!"]) == ["memory"]
    assert cli.canary_hits(channels, [b"output: 6789abc!"]) == []


@pytest.mark.parametrize("captured", ["codex"], indirect=True)
def test_rate_refusal_without_completion_or_session(captured):
    vendor, cap, kwargs = captured
    failed = replace(cap, stdout=b'{"type":"turn.failed","error":{"code":"usage_limit_reached"}}',
                     last_message=None,session=b"", exit_code=1)
    assert cli.assess(vendor, failed, **kwargs).outcome == "quota"


@pytest.mark.parametrize("captured", ["codex"], indirect=True)
def test_offline_invoker_uses_registered_framing(tmp_path,captured):
    vendor, capture, opts = captured
    config = tmp_path/vendor
    config.mkdir()
    (config/"auth.json").write_bytes(b"dummy")
    def replay(plan):
        assert plan.stdin.read_bytes() == b"U\n"
        return capture, (plan.cwd.parent/"system.txt").read_bytes(), plan.stdin.read_bytes()
    invoke = cli.recorded_invoker(vendor, effort=opts["effort"], credential_root=tmp_path, cli_path="/dev/null",
                                  baseline=opts["baseline"], count_prompt=lambda s,u:opts["prompt_tokens"],
                                  read_capture=replay)
    assert invoke(b"S\n",b"U\n").outcome == "ok"
