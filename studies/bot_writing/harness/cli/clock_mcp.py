"""Minimal stdio MCP server with one tool, `curr_time`, mirroring the Codex harness's built-in `clock__curr_time`
("Return the current time in UTC."). Used by run_author_full.sh with CLOCKTOOL=1 to test whether an advertised clock tool,
with the task text unchanged, changes how long a Claude authoring session works. Standard library only; newline-delimited
JSON-RPC 2.0 over stdin/stdout (the MCP stdio transport)."""
import json
import sys
from datetime import datetime, timezone

TOOL = {"name": "curr_time", "description": "Return the current time in UTC.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}}


def reply(i, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": i, "result": result}) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    method, i = msg.get("method"), msg.get("id")
    if i is None:          # notifications (e.g. notifications/initialized) need no reply
        continue
    if method == "initialize":
        reply(i, {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "clock", "version": "1.0"}})
    elif method == "tools/list":
        reply(i, {"tools": [TOOL]})
    elif method == "tools/call":
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        reply(i, {"content": [{"type": "text", "text": json.dumps({"current_time": now})}]})
    elif method == "ping":
        reply(i, {})
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "method not found"}}) + "\n")
        sys.stdout.flush()
