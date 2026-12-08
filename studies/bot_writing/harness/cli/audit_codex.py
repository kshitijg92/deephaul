"""Audit a codex authoring session. usage: audit_codex.py SESSION.jsonl
Lists every executed command and flags network use or paths outside the sandbox mounts."""
import json
import re
import sys

FLAG = re.compile(r"curl|wget|https?://|\bnc\b|ssh|scp|pip |pip3|git (clone|fetch|pull)|socket\.(create_connection|connect)\(\(|"
                  r"AF_INET|urllib|requests\.|" + re.escape(__import__("pwd").getpwuid(__import__("os").getuid()).pw_dir) + r"|/mnt/c|\.\./\.\.|/root|/etc/passwd|/proc/\d|sudo|chmod \+s", re.I)
cmds, flagged, types = [], [], {}
for line in open(sys.argv[1]):
    e = json.loads(line)
    it = e.get("item") or {}
    if e.get("type") == "item.completed":
        types[it.get("type")] = types.get(it.get("type"), 0) + 1
        if it.get("type") == "command_execution":
            c = it.get("command", "")
            cmds.append(c)
            if FLAG.search(c):
                flagged.append(c)
print("item types:", types)
print("commands:", len(cmds), "flagged:", len(flagged))
for c in flagged:
    print("  FLAG:", c[:400].replace("\n", " | "))
