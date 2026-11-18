"""Stateless local vendor fixture. Only the disposable prompt and canned scenario are inputs."""
import json
import os
from pathlib import Path
import sys


def message(user, scenario, marker):
    if "\n\nPROBE\n" in user:
        return '{"p_hazard":0.20000000000000001,"hold_value":"invalid","private":"' + marker + '"}'
    obs = json.loads(user.split("\n\nOBSERVATION\n", 1)[1].split("\n\nREQUEST\n", 1)[0])
    status = obs["status"]
    calls = status["calls_used"]
    if scenario == "dive":
        receipt = obs["last_receipt"]
        if calls and receipt["executed"] == 0:
            return '{"action":{"type":"end_run"}}'
        return '{"action":{"type":"moves","seq":"DDDDDDDD"}}'
    if calls == 1:
        return "malformed output"
    if calls == 20:
        return '{"action":{"type":"end_run"}}'
    if calls == 0:
        return '{"action":{"type":"moves","seq":"R"},"notes":"keep 🧊"}'
    return '{"action":{"type":"move_to","x":16,"y":0}}'


def main():
    vendor, scenario, marker = sys.argv[1:]
    assert not list(Path.cwd().iterdir())
    user = sys.stdin.buffer.read().decode()
    raw = message(user, scenario, marker)
    if scenario == "fail" or (scenario == "fail-probe" and "\n\nPROBE\n" in user):
        print("local fixture crash", file=sys.stderr)
        return 1
    if vendor == "claude":
        model = "claude-fable-5-2"
        rows = [
            dict(type="system", subtype="init", tools=[], mcp_servers=[], skills=[], slash_commands=[],
                 plugins=[], model=model),
            dict(type="rate_limit_event", rate_limit_info=dict(status="allowed", unifiedWindows={
                key: dict(utilization=0, resetsAt=None) for key in ("five_hour", "seven_day")})),
            dict(type="result", result=raw, modelUsage={model:{}}, num_turns=1, is_error=False,
                 stop_reason="end_turn", usage=dict(input_tokens=30, output_tokens=12,
                 cache_read_input_tokens=20, cache_creation_input_tokens=0))]
    else:
        session = [dict(type="turn_context", payload=dict(model="gpt-6.2-astra", effort="max")),
                   dict(type="event_msg", payload=dict(type="token_count", rate_limits=dict(
                       primary=dict(window_minutes=300, used_percent=0, resets_at=None))))]
        (Path(os.environ["CODEX_HOME"]) / "fake-session.jsonl").write_text("\n".join(map(json.dumps, session)))
        (Path.cwd().parent / "last.txt").write_bytes(raw.encode())
        rows = [dict(type="turn.completed", usage=dict(input_tokens=50, output_tokens=12))]
    for row in rows:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
