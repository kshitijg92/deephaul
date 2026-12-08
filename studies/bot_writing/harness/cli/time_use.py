"""How much of its work time each authoring session used.
usage: time_use.py AUTHOR_DIR [LABEL ...]   (default: every session dir under AUTHOR_DIR that has run.log)
Reads run.log (start, part exits, nudges) and session.jsonl (Claude stream-json or Codex exec json) and prints, per session:
budget, minutes to the first reply, minutes to the last reply, nudges, tool calls, calls that ran `date`, and (Codex only)
calls of a clock tool: Codex's built-in `clock__curr_time` (counted from the rollout in the sandbox HOME) or the
MCP `mcp__clock__curr_time` given to Claude with CLOCKTOOL=1."""
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

DATE = re.compile(r"(^|[;&|(\s'\"])date(\s|$|[;&|)'\"])")


def clock(line):
    return datetime.strptime(line.rsplit(" ", 1)[1], "%H:%M:%S")


def minutes(a, b):
    d = b - a
    return (d + timedelta(days=1) if d.total_seconds() < 0 else d).total_seconds() / 60


def commands(path):
    out = []
    for line in path.open(errors="replace"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "assistant":   # Claude stream-json
            out += [c.get("name", "") + " " + json.dumps(c.get("input", {})) for c in e["message"].get("content", []) if c.get("type") == "tool_use"]
        elif e.get("type") == "item.completed" and e.get("item", {}).get("type") == "command_execution":   # Codex exec
            out.append(e["item"].get("command", ""))
    return out


def row(d):
    log = (d / "run.log").read_text().splitlines()
    start = next(l for l in log if l.startswith("start"))
    budget = int(re.search(r"minutes=(\d+)", start).group(1))
    model = re.search(r"model=(\S+)", start).group(1)
    exits = [l for l in log if re.match(r"session (part )?exit", l)]
    if not exits:
        return None
    t0 = clock(start)
    cmds = commands(d / "session.jsonl") if (d / "session.jsonl").exists() else []
    return dict(label=d.name, model=model, budget=budget, first=round(minutes(t0, clock(exits[0])), 1),
                last=round(minutes(t0, clock(exits[-1])), 1), nudges=sum(bool(re.match(r"nudge \d", l)) for l in log),
                clock="clock=1" in start, tools=len(cmds), date=sum(bool(DATE.search(c)) for c in cmds),
                clocktool=sum(f.read_text(errors="replace").count("tools.clock__curr_time") for f in d.glob("home/.codex/sessions/**/rollout*.jsonl"))
                + sum(c.startswith("mcp__clock__curr_time") for c in cmds))


if __name__ == "__main__":
    base = Path(sys.argv[1])
    dirs = [base / n for n in sys.argv[2:]] or sorted(p for p in base.iterdir() if (p / "run.log").exists() and not p.name.startswith("_"))
    print(f"{'session':18} {'model':18} {'budget':>6} {'first':>6} {'last':>6} {'nudges':>6} {'clock':>5} {'tools':>5} {'date':>4} {'clocktool':>9}")
    for d in dirs:
        r = row(d)
        if r:
            print(f"{r['label']:18} {r['model']:18} {r['budget']:6} {r['first']:6} {r['last']:6} {r['nudges']:6} {str(r['clock']):>5} {r['tools']:5} {r['date']:4} {r['clocktool']:9}")
