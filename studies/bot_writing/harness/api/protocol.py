"""Tools, prompts, the two tool-call protocols (native / plain text) and context compaction.

The same five tools are offered to every model. The clock tool carries the name and description of Codex's
built-in `clock__curr_time` and of pilot/author/clock_mcp.py (`curr_time` on the MCP server `clock`, shown to Claude as
`mcp__clock__curr_time`): "Return the current time in UTC.", no arguments, result {"current_time": "YYYY-MM-DD HH:MM:SS UTC"}.

Nothing in the prompts mentions time, the budget, the clock or strategy: the task text is the pilot's TASK.md, unchanged.
"""
import json
import re
from datetime import datetime, timezone

CLOCK_TOOL = "clock__curr_time"
CLOCK_DESCRIPTION = "Return the current time in UTC."
BASH_TIMEOUT_S = 120
FILE_CAP_MB = 512        # largest file a jailed process can write (RLIMIT_FSIZE)
WORK_CAP_MB = 2048       # /work and /tmp together; passing it ends the session as invalid (disk_cap)

TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": ("Run one shell command in the sandbox with bash -c; the working directory is /work. Returns "
                        "stdout and stderr together, then the exit code when it is not 0. A command is stopped after "
                        f"{BASH_TIMEOUT_S} seconds. Each call starts a new shell: files persist, but environment "
                        "variables, the working directory and background processes do not carry over to the next call. "
                        "Long output is cut in the middle with a marker. "
                        f"Disk space is limited: no file can be larger than {FILE_CAP_MB} MB, and /work and /tmp together "
                        f"can hold at most {WORK_CAP_MB // 1024} GB; the session ends at once if that total is passed."),
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}},
                       "required": ["command"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": ("Read a text file. Relative paths are relative to /work. Returns up to 2000 lines; use offset "
                        "(1-based first line) and limit to read other parts of a long file."),
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File to read."},
            "offset": {"type": "integer", "description": "First line to return, counting from 1."},
            "limit": {"type": "integer", "description": "Maximum number of lines to return."}},
            "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": ("Create or overwrite a text file with the given content. Relative paths are relative to /work. "
                        "Missing parent directories are created."),
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File to write."},
            "content": {"type": "string", "description": "The complete new content of the file."}},
            "required": ["path", "content"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": ("Replace an exact string in a text file. old_string must match the file exactly, including "
                        "whitespace, and must occur once unless replace_all is true."),
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File to edit."},
            "old_string": {"type": "string", "description": "The exact text to replace."},
            "new_string": {"type": "string", "description": "The text to put in its place."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)."}},
            "required": ["path", "old_string", "new_string"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": CLOCK_TOOL,
        "description": CLOCK_DESCRIPTION,
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
_PARAMS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

SYSTEM_NATIVE = (
    "You are a coding agent working alone in a Linux sandbox. Your working directory is /work. Use the tools to carry "
    "out the task in the user's message. Nobody is available to answer questions, so do not ask for confirmation. "
    "The session ends as soon as you send a reply that contains no tool call; that reply is your final answer.")

SYSTEM_TEXT = SYSTEM_NATIVE + """

To call a tool, write one block in exactly this form and then stop writing:

<tool_call>
<name>TOOL_NAME</name>
<ARGUMENT_NAME>
value
</ARGUMENT_NAME>
</tool_call>

Rules for tool calls:
- One tool call per reply. Text before the block is allowed; anything after </tool_call> is ignored.
- Each argument is written between its own opening and closing tag. The value is taken literally (no escaping, no
  quotes, no JSON); one line break right after the opening tag and one right before the closing tag are dropped.
- The result arrives in the next message inside <tool_result> ... </tool_result>. Never write a <tool_result> yourself.

Tools:
{TOOL_LIST}"""

# Fixed harness messages (never coaching, never about time). They are counted and logged.
MSG_TRUNCATED = ("Your previous reply was cut off at the output limit before it contained a complete tool call. "
                 "Continue from where you stopped.")
MSG_EMPTY = ("Your previous reply was empty: no text and no tool call. Continue, or reply with your final summary "
             "if you are done.")
ELIDED = "[removed by the harness to save context; run the command again or read the file again if you need it]"
DROPPED_NOTE = "[the harness removed the oldest messages of this session to fit the model's context window]"


def clock_now(t=None):
    """The clock tool's result, byte for byte the format of clock_mcp.py. t: the time to show (seconds since the epoch;
    the harness passes session time); default: now."""
    now = (datetime.fromtimestamp(t, timezone.utc) if t is not None else datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M:%S UTC")
    return json.dumps({"current_time": now})


def text_tool_list():
    out = []
    for t in TOOLS:
        f = t["function"]
        props = f["parameters"]["properties"]
        req = set(f["parameters"].get("required", []))
        args = ", ".join(f"{k} ({v['type']}{'' if k in req else ', optional'})" for k, v in props.items()) or "no arguments"
        out.append(f"- {f['name']}: {f['description']} Arguments: {args}.")
    return "\n".join(out)


def system_prompt(protocol):
    return SYSTEM_NATIVE if protocol == "native" else SYSTEM_TEXT.replace("{TOOL_LIST}", text_tool_list())


# ------------------------------------------------------------------------------------------------ argument checks
def check_args(name, args):
    """Return (clean_args, None) or (None, error text for the model)."""
    if name not in _PARAMS:
        return None, f"error: unknown tool {name!r}. The tools are: {', '.join(TOOL_NAMES)}."
    if not isinstance(args, dict):
        return None, "error: the tool arguments must be a JSON object."
    spec = _PARAMS[name]
    props = spec["properties"]
    clean = {}
    for k, v in args.items():
        if k not in props:
            return None, f"error: {name} takes no argument named {k!r}. Its arguments are: {', '.join(props) or 'none'}."
        kind = props[k]["type"]
        if kind == "string":
            if not isinstance(v, str):
                return None, f"error: argument {k!r} of {name} must be a string."
        elif kind == "integer":
            if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
                v = int(v)
            if isinstance(v, bool) or not isinstance(v, int):
                return None, f"error: argument {k!r} of {name} must be an integer."
        elif kind == "boolean":
            if isinstance(v, str) and v.strip().lower() in ("true", "false"):
                v = v.strip().lower() == "true"
            if not isinstance(v, bool):
                return None, f"error: argument {k!r} of {name} must be true or false."
        clean[k] = v
    for k in spec.get("required", []):
        if k not in clean:
            return None, f"error: {name} needs the argument {k!r}."
    return clean, None


# ------------------------------------------------------------------------------------------------ native protocol
def parse_native(message):
    """message: the assistant message of a chat completion. Returns a list of calls
    [{id, name, args | None, error | None, raw}]. A call whose arguments are not valid JSON keeps args=None and an error."""
    calls = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw = fn.get("arguments")
        cid = tc.get("id") or f"call_{i}"
        if isinstance(raw, dict):
            args, err = raw, None
        else:
            try:
                args = json.loads(raw) if (raw or "").strip() else {}
                err = None
            except ValueError:
                args, err = None, ("error: the arguments of this tool call were not valid JSON "
                                   "(the reply may have been cut off). Nothing was run.")
        if err is None:
            args, err = check_args(name, args)
        calls.append(dict(id=cid, name=name, args=args, error=err, raw=raw if isinstance(raw, str) else json.dumps(raw)))
    return calls


def assistant_native(message, *, echo_reasoning=False):
    """The assistant message as it is sent back in the history."""
    out = {"role": "assistant", "content": content_text(message.get("content")) or ""}
    if message.get("tool_calls"):
        out["tool_calls"] = [{"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": (tc.get("function") or {}).get("name") or "",
                                           "arguments": _args_text((tc.get("function") or {}).get("arguments"))}}
                             for i, tc in enumerate(message["tool_calls"])]
    if echo_reasoning and isinstance(message.get("reasoning_content"), str):
        out["reasoning_content"] = message["reasoning_content"]
    return out


def _args_text(raw):
    """Arguments as they go back into the history: always valid JSON (a cut-off argument string becomes {})."""
    if not isinstance(raw, str):
        return json.dumps(raw if raw is not None else {})
    try:
        json.loads(raw if raw.strip() else "{}")
    except ValueError:
        return "{}"
    return raw if raw.strip() else "{}"


def content_text(content):
    """Visible text of a message: a string, or the text parts of a content list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for c in content if isinstance(content, list) else []:
        if isinstance(c, dict) and c.get("type") == "text":
            parts.append(c.get("text") or "")
    return "".join(parts)


# ------------------------------------------------------------------------------------------------ text protocol
_BLOCK_OPEN = "<tool_call>"
_BLOCK_CLOSE = "</tool_call>"


def parse_text(content):
    """Plain-text protocol. Returns (calls, kept_text, cut_off):
    calls       [] (no block: a final answer) or one call {id, name, args, error, raw}
    kept_text   the reply up to and including the first block (what goes into the history)
    cut_off     True when a <tool_call> was opened but never closed (reply cut off; `stop` strings also end here)."""
    start = content.find(_BLOCK_OPEN)
    if start < 0:
        return [], content, False
    end = content.find(_BLOCK_CLOSE, start)
    body = content[start + len(_BLOCK_OPEN): end if end >= 0 else len(content)]
    kept = content[: (end + len(_BLOCK_CLOSE)) if end >= 0 else len(content)]
    m = re.search(r"<name>\s*([A-Za-z0-9_\-]+)\s*</name>", body)
    if not m:
        if end < 0:
            return [], kept, True
        return [dict(id="call_text", name="", args=None, raw=body,
                     error="error: the tool call has no <name>TOOL_NAME</name> line. Nothing was run.")], kept, False
    name = m.group(1)
    args, missing_close = {}, False
    for key in (_PARAMS.get(name) or {"properties": {}})["properties"]:
        o = body.find(f"<{key}>")
        if o < 0:
            continue
        c = body.rfind(f"</{key}>")
        if c < o:
            missing_close = True
            continue
        val = body[o + len(key) + 2: c]
        if val.startswith("\r\n"):
            val = val[2:]
        elif val.startswith("\n"):
            val = val[1:]
        if val.endswith("\r\n"):
            val = val[:-2]
        elif val.endswith("\n"):
            val = val[:-1]
        args[key] = val
    if end < 0 and (missing_close or not _complete(name, args)):
        return [], kept, True               # cut off inside the block: do not run a half-written call
    if end < 0:
        kept += "\n" + _BLOCK_CLOSE         # a `stop` string ended the reply right before the closing tag
    clean, err = check_args(name, args)
    return [dict(id="call_text", name=name, args=clean, error=err, raw=body)], kept, False


def _complete(name, args):
    spec = _PARAMS.get(name)
    return spec is not None and all(k in args for k in spec.get("required", []))


def text_result(name, output):
    return f"<tool_result name=\"{name}\">\n{output}\n</tool_result>"


# ------------------------------------------------------------------------------------------------ compaction
def estimate_tokens(messages, chars_per_token=3.5):
    n = 0
    for m in messages:
        n += len(m.get("content") or "") + 12
        for tc in m.get("tool_calls") or []:
            n += len(tc["function"].get("arguments") or "") + len(tc["function"].get("name") or "") + 12
        n += len(m.get("reasoning_content") or "")
    return int(n / chars_per_token)


def compact(messages, target_tokens, *, keep_last=8, chars_per_token=3.5):
    """Shrink the history in place, oldest first, until its estimate is at most target_tokens. Deterministic; no model
    call. Step 1: replace old tool outputs (and the long arguments of old tool calls, for example a whole file in
    write_file) with a one-line placeholder. Step 2, only if still too large: drop the oldest whole exchanges.
    The system prompt, the task message and the last keep_last messages are never touched. Returns a summary dict."""
    stats = dict(elided_results=0, elided_args=0, dropped_messages=0, before=estimate_tokens(messages, chars_per_token))
    first = 2 if messages and messages[0]["role"] == "system" else 1        # system + task, or task alone
    limit = max(first, len(messages) - keep_last)

    def size():
        return estimate_tokens(messages, chars_per_token)

    for i in range(first, limit):
        if size() <= target_tokens:
            break
        m = messages[i]
        if m["role"] == "tool" and m.get("content") != ELIDED and len(m.get("content") or "") > len(ELIDED):
            m["content"] = ELIDED
            stats["elided_results"] += 1
        elif m["role"] == "user" and (m.get("content") or "").startswith("<tool_result") and ELIDED not in m["content"] \
                and len(m["content"]) > len(ELIDED) + 60:
            head = m["content"].split("\n", 1)[0]
            m["content"] = f"{head}\n{ELIDED}\n</tool_result>"
            stats["elided_results"] += 1
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                raw = tc["function"].get("arguments") or ""
                if len(raw) > 400:
                    try:
                        args = json.loads(raw)
                    except ValueError:
                        args = None
                    if isinstance(args, dict):
                        for k, v in args.items():
                            if isinstance(v, str) and len(v) > 200:
                                args[k] = f"[{len(v)} characters removed by the harness to save context]"
                        tc["function"]["arguments"] = json.dumps(args)
                    else:
                        tc["function"]["arguments"] = "{}"
                    stats["elided_args"] += 1
            if not m.get("tool_calls") and _BLOCK_OPEN in (m.get("content") or "") and len(m["content"]) > 600:
                cut = m["content"].find(_BLOCK_OPEN)
                name = re.search(r"<name>\s*([A-Za-z0-9_\-]+)\s*</name>", m["content"][cut:])
                m["content"] = (m["content"][:cut] + f"{_BLOCK_OPEN}\n<name>{name.group(1) if name else ''}</name>\n"
                                f"[arguments removed by the harness to save context]\n{_BLOCK_CLOSE}")
                stats["elided_args"] += 1
    # Step 2: drop whole exchanges (an assistant message and the results that answer it), oldest first.
    while size() > target_tokens and len(messages) - first > keep_last:
        j = first
        if messages[j]["role"] == "user" and messages[j].get("content") == DROPPED_NOTE:
            j += 1
        if j >= len(messages) - keep_last:
            break
        k = j + 1
        while k < len(messages) - keep_last and messages[k]["role"] != "assistant":
            k += 1
        stats["dropped_messages"] += k - j
        del messages[j:k]
        if not (messages[first]["role"] == "user" and messages[first].get("content") == DROPPED_NOTE):
            messages.insert(first, {"role": "user", "content": DROPPED_NOTE})
    # Never leave a tool result without the assistant call it answers (the API rejects an orphan).
    while len(messages) > first + 1 and messages[first + (1 if messages[first].get("content") == DROPPED_NOTE else 0)]["role"] == "tool":
        del messages[first + (1 if messages[first].get("content") == DROPPED_NOTE else 0)]
        stats["dropped_messages"] += 1
    stats["after"] = size()
    return stats
