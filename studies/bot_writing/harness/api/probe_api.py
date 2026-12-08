#!/usr/bin/env python3
"""Capability probe: what does this model's endpoint accept? Run once per model before the first session.

usage: DH_PERPLEXITY_API_KEY=... probe_api.py MODEL [EFFORT] [--api-base URL] [--out FILE] [--ceiling-seconds S]

At most 7 small requests (no benchmark text is sent: no task, no rules, no seed):
  1 plain       a one-line question, no tools: model name echoed? usage fields? reasoning field? rate-limit headers?
  2 native      the five tools offered, a question the clock tool answers: does the reply carry a tool call?
  3 round trip  the tool result sent back: accepted, and answered in text?
                (if refused: once more with reasoning_content echoed in the history)
  4 text        the plain-text fallback protocol with the stop string: is the call written in the agreed form?
                (if refused: once more without `stop`)
  5 text round  the tool result sent back as a user message
The whole probe ends within --ceiling-seconds (default 600) of real time, waits included: a 429 is not an outage,
so without this bound an endpoint that answers 429 for ever would hold the probe for ever. Calls that
would start after the ceiling fail at once (wall_time_ceiling). The waits are reported (api_waits).
It prints one JSON report and one line with the flags to give run_author_api.py. It writes no file unless --out is
given. Reply text is shown cut to 120 characters; reasoning text is never shown, only its field name and length.
The key is handled as in the harness: read from the environment, removed from it, sent only to the API host or a
loopback mock, redacted from every string printed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_client as AC     # noqa: E402
import jail as J            # noqa: E402
import protocol as PR       # noqa: E402

QUESTION = "What is the current time in UTC? Find out with the clock tool, then answer with the time in one sentence."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("effort", nargs="?", default="high")
    ap.add_argument("--api-base", default=AC.DEFAULT_BASE)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ceiling-seconds", type=float, default=600.0)
    a = ap.parse_args()
    core = J.no_core_dumps()            # before the key is read: no core dump of this process (jail.py, "Core dumps")
    if not core["ok"]:
        raise SystemExit(J.NO_CORE_TEXT)
    key = AC.take_key()
    red = AC.Redactor(key)
    kind = AC.check_base(a.api_base)
    if kind == "perplexity" and a.model not in AC.PPLX_MODELS:
        raise SystemExit(f"on the real API only {AC.PPLX_MODELS} are allowed")
    retries = []
    client = AC.Client(a.api_base, key, a.model, redactor=red, log=retries.append, call_timeout=300, outage_limit=120)
    report = dict(model=a.model, effort=a.effort, base=a.api_base, t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), steps={})
    ceiling = AC.rawclock.now() + a.ceiling_seconds     # the whole probe, waits included (raw clock)

    def call(name, payload):
        """One request. Returns the assistant message or None; records what came back under report['steps'][name]."""
        row = dict(ok=False)
        report["steps"][name] = row
        try:
            resp, info = client.complete(payload, deadline=AC.rawclock.now() + 300, ceiling=ceiling,
                                         ceiling_text=f"{a.ceiling_seconds:g} s (the probe's limit)")
        except AC.SessionInvalid as e:
            row.update(error=e.reason, detail=red.clean(str(e.detail))[:300])
            return None
        except AC.ContextTooLong as e:
            row.update(error="context_too_long", detail=red.clean(str(e))[:300])
            return None
        except AC.DeadlinePassed:
            row.update(error="no answer within 300 s")
            return None
        msg = resp["choices"][0].get("message") or {}
        usage = resp.get("usage") or {}
        rfields = {k: len(v) for k, v in msg.items() if "reason" in k.lower() or "think" in k.lower() if isinstance(v, str)}
        row.update(ok=True, seconds=info["dt_s"], attempts=info["attempts"], finish_reason=resp["choices"][0].get("finish_reason"),
                   text=red.clean(PR.content_text(msg.get("content")) or "")[:120],
                   tool_calls=[(tc.get("function") or {}).get("name") for tc in msg.get("tool_calls") or []],
                   reasoning_fields_and_lengths=rfields, usage_fields=sorted(usage), usage=AC.usage_of(resp),
                   cost_field=usage.get("cost"), rate_headers=info["rate_headers"], response_keys=sorted(resp))
        return msg

    base = dict(model=a.model, max_tokens=a.max_tokens, reasoning_effort=a.effort)
    S = report["steps"]

    # 1 plain
    call("1_plain", dict(base, messages=[{"role": "user", "content": "Reply with the single word READY."}]))

    # 2 + 3 native tools
    native_ok, echo_needed = False, False
    msgs = [{"role": "system", "content": PR.system_prompt("native")}, {"role": "user", "content": QUESTION}]
    m = call("2_native_tools", dict(base, messages=msgs, tools=PR.TOOLS))
    if m is not None:
        calls = PR.parse_native(m)
        S["2_native_tools"]["clock_call"] = bool(calls) and calls[0]["name"] == PR.CLOCK_TOOL and calls[0]["error"] is None
        if S["2_native_tools"]["clock_call"]:
            now = PR.clock_now()
            for echo in (False, True):
                hist = msgs + [PR.assistant_native(m, echo_reasoning=echo)] + \
                    [{"role": "tool", "tool_call_id": c["id"], "content": now if c["name"] == PR.CLOCK_TOOL else "error: not run in the probe"} for c in calls]
                name = "3_native_round_trip" + ("_with_reasoning_echo" if echo else "")
                m2 = call(name, dict(base, messages=hist, tools=PR.TOOLS))
                if m2 is not None:
                    S[name]["answers_with_the_time"] = now[18:28] in (PR.content_text(m2.get("content")) or "")
                    native_ok, echo_needed = True, echo
                    break
                if not (isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]):
                    break       # nothing to echo: a second try would be the same request

    # 4 + 5 text protocol
    text_ok, stop_ok = False, True
    tmsgs = [{"role": "system", "content": PR.system_prompt("text")}, {"role": "user", "content": QUESTION}]
    for stop in (True, False):
        name = "4_text_protocol" + ("" if stop else "_without_stop")
        m = call(name, dict(base, messages=tmsgs, **({"stop": ["</tool_call>"]} if stop else {})))
        if m is None:
            stop_ok = False
            continue
        stop_ok = stop
        calls, kept, cut = PR.parse_text(PR.content_text(m.get("content")) or "")
        S[name]["clock_call"] = bool(calls) and calls[0]["name"] == PR.CLOCK_TOOL and calls[0]["error"] is None
        if S[name]["clock_call"]:
            now = PR.clock_now()
            hist = tmsgs + [{"role": "assistant", "content": kept}, {"role": "user", "content": PR.text_result(PR.CLOCK_TOOL, now)}]
            m2 = call("5_text_round_trip", dict(base, messages=hist, **({"stop": ["</tool_call>"]} if stop else {})))
            if m2 is not None:
                S["5_text_round_trip"]["answers_with_the_time"] = now[18:28] in (PR.content_text(m2.get("content")) or "")
                text_ok = True
        break

    flags = None
    if native_ok:
        flags = "--protocol native" + (" --echo-reasoning" if echo_needed else "")
    elif text_ok:
        flags = "--protocol text" + ("" if stop_ok else " --no-text-stop")
    report["api_retries"] = [dict(r, detail=red.clean(str(r.get("detail", "")))[:200]) for r in retries]
    report["api_waits"] = dict(client.waits)
    report["native_tools_work"], report["text_protocol_works"] = native_ok, text_ok
    report["recommended_flags"] = flags
    text = red.clean(json.dumps(report, indent=1))
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print("\nRECOMMENDED: " + (f"run_author_api.py {a.model} {a.effort} LABEL 60 {flags}" if flags else
                              "neither protocol completed a tool round trip: do not start a session; read the errors above"))
    return 0 if flags else 1


if __name__ == "__main__":
    sys.exit(main())
