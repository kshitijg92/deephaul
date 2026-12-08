"""File tools of the authoring harness. Runs INSIDE the jail (mounted read-only at /opt/harness/fileop.py), so every
path is resolved in the jail's own mount namespace: a path or symlink can never reach a file outside the jail.

stdin: one JSON request; stdout: one JSON reply {"ok": bool, "output": str}.
  {"op": "read",  "path": P, "offset": 1-based first line (default 1), "limit": max lines (default 2000)}
  {"op": "write", "path": P, "content": TEXT}                      parent directories are created
  {"op": "edit",  "path": P, "old_string": A, "new_string": B, "replace_all": false}   exact replacement
Relative paths are relative to /work (the working directory). Standard library only.

Only regular files are read or replaced: a FIFO (would block), a device (/dev/zero never ends), a socket or a directory
is refused with an error text, and so is a file longer than MAX_FILE_BYTES (the whole file is held in memory).
"""
import json
import os
import stat
import sys

MAX_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_CHARS = 60000
MAX_FILE_BYTES = 32 << 20
KINDS = ((stat.S_ISDIR, "a directory"), (stat.S_ISFIFO, "a FIFO"), (stat.S_ISSOCK, "a socket"),
         (stat.S_ISCHR, "a character device"), (stat.S_ISBLK, "a block device"))


def kind(mode):
    return next((name for test, name in KINDS if test(mode)), "not a regular file")


def load(path, errors):
    """The text of a regular file of at most MAX_FILE_BYTES. O_NONBLOCK: opening a FIFO returns at once."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path} is {kind(st.st_mode)}, not a regular file; this tool reads regular files only")
        data = bytearray()
        while len(data) <= MAX_FILE_BYTES:       # the size is not trusted: files in /proc report 0
            chunk = os.read(fd, min(1 << 20, MAX_FILE_BYTES + 1 - len(data)))
            if not chunk:
                break
            data += chunk
    finally:
        os.close(fd)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{path} is longer than {MAX_FILE_BYTES} bytes; this tool handles files up to that size "
                         "(use bash: head, tail, sed -n, grep)")
    return data.decode("utf-8", errors=errors)


def check_target(path):
    """A file that is written must be new or a regular file."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{path} is {kind(st.st_mode)}, not a regular file; this tool writes regular files only")


def read(req):
    path = req["path"]
    offset = max(1, int(req.get("offset") or 1))
    limit = max(1, min(int(req.get("limit") or MAX_LINES), MAX_LINES))
    lines = load(path, "replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    total = len(lines)
    chunk = lines[offset - 1: offset - 1 + limit]
    out, used, shown = [], 0, 0
    for line in chunk:
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + f" [... line cut by the harness: {len(line) - MAX_LINE_CHARS} more characters ...]"
        if used + len(line) + 1 > MAX_CHARS:
            break
        out.append(line)
        used += len(line) + 1
        shown += 1
    text = "\n".join(out)
    last = offset - 1 + shown
    if total == 0:
        text = "[the file is empty]"
    elif offset > total:
        text = f"[the file has {total} lines; offset {offset} is past the end]"
    elif last < total or offset > 1:
        text += f"\n[... showing lines {offset}-{last} of {total}; use offset and limit to read other parts ...]"
    return text


def write(req):
    path, content = req["path"], req["content"]
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    check_target(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    return f"wrote {len(content.encode('utf-8'))} bytes ({content.count(chr(10)) + (1 if content and not content.endswith(chr(10)) else 0)} lines) to {path}"


def edit(req):
    path, old, new = req["path"], req["old_string"], req["new_string"]
    if old == "":
        raise ValueError("old_string is empty")
    if old == new:
        raise ValueError("old_string and new_string are identical")
    text = load(path, "strict")
    n = text.count(old)
    if n == 0:
        raise ValueError("old_string was not found in the file (it must match exactly, including whitespace)")
    if n > 1 and not req.get("replace_all"):
        raise ValueError(f"old_string occurs {n} times; make it unique with more context or set replace_all to true")
    text = text.replace(old, new) if req.get("replace_all") else text.replace(old, new, 1)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return f"replaced {n if req.get('replace_all') else 1} occurrence(s) in {path}"


def main():
    try:
        req = json.loads(sys.stdin.read())
        out = {"read": read, "write": write, "edit": edit}[req["op"]](req)
        reply = dict(ok=True, output=out)
    except Exception as e:   # noqa: BLE001  (every failure is reported to the model as text)
        reply = dict(ok=False, output=f"error: {type(e).__name__}: {e}")
    sys.stdout.write(json.dumps(reply))


if __name__ == "__main__":
    main()
