"""Chat-completions client for the authoring harness: standard library only, key hygiene, retries, outage accounting.

Key hygiene
- The key is read once from the environment variable DH_PERPLEXITY_API_KEY of the outer process and removed from
  os.environ at once, so no child process (dev server, bwrap, evaluation) can inherit it.
- The copy the kernel shows in /proc/<pid>/environ (the process's initial environment block, which os.environ.pop
  does not touch) is overwritten in place at the same moment (take_key), so another process of the same user that
  reads that file finds no key.
- It exists only in this process's memory and in the Authorization header of requests to the API host.
- It is sent only to https://api.perplexity.ai or, for tests, to a mock on the loopback interface. Any other base URL
  is refused.
- No redirect is ever followed. urllib's default opener answers a 301/302/303/307/308 by sending the same request,
  Authorization header included, to whatever host the Location header names. The
  client's opener has no redirect step: any 3xx is an error (the session is invalid, api_error_3xx) and the request
  is not sent anywhere else.
- Every string that reaches a log goes through Redactor.clean, which replaces the key by "[REDACTED]".

Waits and the session clock. Every wait between two attempts (a 429's
Retry-After, or the backoff after a failed attempt) is recorded (self.waits). The session does not count them: its
clock is the raw clock minus these waits (run_author_api.py), so complete() moves its deadline later by each wait
it makes. A wait is not cut short by the session's budget (the budget is paused during it); it is cut by the
wall-time ceiling (complete(..., ceiling=...)): when the ceiling passes, the session is invalid (wall_time_ceiling).

Outage rule: failed attempts other than 429 (HTTP 408/409/425/5xx,
connection errors, timeouts, unreadable bodies) and the backoff waits after them are an outage. A 429 and its wait
are not: the endpoint is answering, it asks the session to slow down. A session is invalid (api_outage) when one
outage, or all outages together, exceed OUTAGE_LIMIT_S (600 s). An outage lasts from its first failed attempt to the
next success; 429s in between neither end it nor add to it. A 429's Retry-After is honoured (1 to 600 s).
The rule fires when the limit is crossed: a backoff wait is never longer than what is left of the allowance, so the
session is not kept waiting through a backoff that can no longer save it.

All times are on the raw monotonic clock (rawclock.py). A socket timeout is a kernel timer on CLOCK_MONOTONIC, which
can run faster than the raw clock (4% on the build machine): a timeout set to "what is left of the budget" then fires
BEFORE the deadline and would be booked as a failed call. So each attempt runs in a worker thread and the caller
waits for it on the raw clock: it is abandoned exactly at the session's deadline (not an API fault) or at
call_timeout raw seconds (a timeout, retried); the socket's own timeout is only a backstop behind that.
"""
import ctypes
import http.client
import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import rawclock

DEFAULT_BASE = "https://api.perplexity.ai/orchestrator/v1"
KEY_ENV = "DH_PERPLEXITY_API_KEY"
PPLX_MODELS = ("perplexity/deepseek-v4.1-flash", "perplexity/glm-5.3-flash")    # pilot/api_backends.py PPLX_MODELS
PPLX_PROMO_END = 1797321600     # 2026-12-15 00:00 PST (pilot/api_backends.py): no call starts after this
SEARCH_FIELDS = ("citations", "search_results", "images", "related_questions")
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
OUTAGE_LIMIT_S = 600.0
CONTEXT_HINTS = ("context length", "context_length", "maximum context", "context window", "too many tokens",
                 "prompt is too long", "input is too long", "reduce the length", "max_tokens is too large")


class SessionInvalid(Exception):
    """The session cannot be scored (backend failure, outage, wrong model, ...)."""
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


class ContextTooLong(Exception):
    pass


class DeadlinePassed(Exception):
    pass


class _Abandoned(Exception):
    """The session's deadline passed while an attempt was in flight."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Takes the place of urllib's redirect handler and follows nothing: a 3xx answer falls through to the default
    error handler and is raised as HTTPError. The key therefore goes to the configured host only."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

    def http_error_302(self, req, fp, code, msg, headers):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class Redactor:
    def __init__(self, secret):
        self._s = secret or ""

    def clean(self, text):
        if not isinstance(text, str):
            text = str(text)
        return text.replace(self._s, "[REDACTED]") if len(self._s) >= 6 else text


def scrub_initial_environ(name):
    """Overwrite the value of `name` in the process's initial environment block, the memory /proc/<pid>/environ
    shows. os.environ.pop (unsetenv) only drops the pointer to the string; the string itself stays where the kernel
    put it at exec. Returns True when a value was found and overwritten. Call it BEFORE os.environ.pop."""
    try:
        libc = ctypes.CDLL(None)
        libc.getenv.argtypes, libc.getenv.restype = [ctypes.c_char_p], ctypes.c_void_p
        libc.strlen.argtypes, libc.strlen.restype = [ctypes.c_void_p], ctypes.c_size_t
        addr = libc.getenv(name.encode())
        if not addr:
            return False
        ctypes.memset(addr, ord("x"), libc.strlen(addr))
        return True
    except Exception:       # noqa: BLE001  (never fatal: the key is still removed from os.environ)
        return False


def key_in_proc_environ(key, pid="self"):
    """True when /proc/<pid>/environ still shows the key (None when the file cannot be read)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return key.encode() in f.read()
    except OSError:
        return None


def take_key():
    """Read the key from the environment, overwrite it in the initial environment block and remove it from
    os.environ. Returns the key (never log it)."""
    key = os.environ.get(KEY_ENV, "")
    scrub_initial_environ(KEY_ENV)
    os.environ.pop(KEY_ENV, None)
    if not key.strip():
        raise SystemExit(f"{KEY_ENV} is not set in the environment of this process")
    return key.strip()


def check_base(base):
    """Only the Perplexity host over https, or a loopback mock over http, may receive the key."""
    u = urllib.parse.urlsplit(base)
    host = u.hostname or ""
    if u.scheme == "https" and host == "api.perplexity.ai":
        return "perplexity"
    if u.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return "mock"
    raise SystemExit(f"refusing API base {base!r}: only https://api.perplexity.ai or a loopback mock is allowed")


class Client:
    def __init__(self, base, key, model, *, redactor, log, call_timeout=600.0, outage_limit=OUTAGE_LIMIT_S,
                 now=rawclock.now, sleep=time.sleep):
        self.base = base.rstrip("/")
        self.kind = check_base(self.base)
        self._key = key
        self.model = model
        self.red = redactor
        self.log = log                      # log(event_dict): writes one retry/error event
        self.call_timeout = call_timeout
        self.outage_limit = outage_limit
        self.now, self.sleep = now, sleep
        self.retries = 0                    # failed attempts that were retried
        self.outage_total = 0.0             # seconds counted in finished outages (failed non-429 attempts and their backoff)
        self.outage_longest = 0.0
        self.outage_count = 0
        self._outage_cur = None             # seconds counted so far in the outage in progress (None: no outage)
        self.rate_limit_waits = 0.0         # seconds spent waiting on 429s (not an outage)
        # every wait between two attempts: the session clock does not count them (module text)
        self.waits = dict(count=0, total_s=0.0, longest_s=0.0, rate_limit_count=0, rate_limit_s=0.0, backoff_count=0, backoff_s=0.0)
        self._ssl = ssl.create_default_context() if self.kind == "perplexity" else None
        # the opener of every request: no redirect handler (NoRedirect), certificate checks for the real host
        self._opener = urllib.request.build_opener(NoRedirect(), *(
            [urllib.request.HTTPSHandler(context=self._ssl)] if self._ssl is not None else []))

    # -- one HTTP attempt ---------------------------------------------------------------------------------------
    def _post(self, payload, timeout):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + "/chat/completions", data=data, method="POST", headers={
            "Authorization": "Bearer " + self._key, "Content-Type": "application/json", "Accept": "application/json",
            "User-Agent": "dh-author-harness/1.0"})
        with self._opener.open(req, timeout=timeout) as r:
            body = r.read()
            headers = {k.lower(): v for k, v in r.headers.items()}
        return json.loads(body.decode("utf-8")), headers

    def _attempt(self, payload, t_att, deadline):
        """One HTTP attempt, waited for on the clock self.now. Returns _post's result or raises its exception.
        Raises _Abandoned when `deadline` passes first and TimeoutError when call_timeout passes first; the worker
        thread is then left to its socket's backstop timeout and its result, if any, is dropped."""
        box = {}

        def work():
            try:
                box["ok"] = self._post(payload, self.call_timeout * 1.25 + 5)
            except BaseException as e:      # noqa: BLE001  (handed to the caller's thread)
                box["err"] = e
        th = threading.Thread(target=work, name="api-call", daemon=True)
        th.start()
        end = min(deadline, t_att + self.call_timeout)
        while th.is_alive():
            left = end - self.now()
            if left <= 0:
                break
            th.join(min(left, 0.25))
        if "ok" in box:
            return box["ok"]
        if "err" in box:
            raise box["err"]
        if self.now() >= deadline:
            raise _Abandoned()
        raise TimeoutError(f"timed out after {self.call_timeout:.0f} s")

    @property
    def waited_s(self):
        """Seconds spent in waits between attempts so far (the session clock leaves them out)."""
        return self.waits["total_s"]

    def outage_now(self):
        """Seconds counted in the outage in progress (0 when there is none)."""
        return self._outage_cur or 0.0

    def _check_outage(self, extra=0.0):
        cur = self.outage_now() + extra
        if cur > self.outage_limit or self.outage_total + cur > self.outage_limit:
            self._close_outage()
            raise SessionInvalid("api_outage", f"API unavailable for more than {self.outage_limit:.0f} s "
                                 f"(longest stretch {self.outage_longest:.0f} s, total {self.outage_total:.0f} s; "
                                 f"waits on rate limits, which do not count, {self.rate_limit_waits:.0f} s)")

    def _close_outage(self):
        if self._outage_cur is not None:
            d = self._outage_cur
            self.outage_total += d
            self.outage_longest = max(self.outage_longest, d)
            self.outage_count += 1
            self._outage_cur = None

    def _wait(self, nap, rate_limited):
        """Sleep between two attempts and record it. Returns the seconds it really took (raw clock)."""
        t = self.now()
        end = t + nap
        while True:                 # on the raw clock: a kernel sleep runs on CLOCK_MONOTONIC (4% fast here) and would
            left = end - self.now()     # retry before the time a Retry-After asked for
            if left <= 0:
                break
            self.sleep(left)
        took = self.now() - t
        w = self.waits
        w["count"] += 1
        w["total_s"] += took
        w["longest_s"] = max(w["longest_s"], took)
        key = "rate_limit" if rate_limited else "backoff"
        w[key + "_count"] += 1
        w[key + "_s"] += took
        if rate_limited:
            self.rate_limit_waits += took
        return took

    @staticmethod
    def _ceiling_passed(ceiling_s_text):
        return SessionInvalid("wall_time_ceiling", f"the session's wall time passed its ceiling of {ceiling_s_text}")

    # -- one logical call: retried until it succeeds, the outage limit is passed, or the deadline is reached ----
    def complete(self, payload, *, deadline, ceiling=None, ceiling_text=""):
        """Returns (response_json, info). Raises SessionInvalid, ContextTooLong or DeadlinePassed.
        `deadline` is on the clock self.now (the raw monotonic clock by default: neither a step of the wall clock
        nor the slewing of CLOCK_MONOTONIC may move the session's end). It is the end of the session's budget as it
        stands when the call starts, and it moves later by every wait made here (the session clock is paused during
        waits). `ceiling` (same clock, never moved) is the session's wall-time ceiling: SessionInvalid
        ("wall_time_ceiling") when it passes during an attempt or a wait."""
        attempt, backoff = 0, 2.0
        t_first, paused = self.now(), 0.0
        ceiling = float("inf") if ceiling is None else ceiling
        while True:
            if self.kind == "perplexity" and time.time() >= PPLX_PROMO_END:      # a calendar date: wall clock
                raise SessionInvalid("promo_ended", "no call starts after 2026-12-15 00:00 PST")
            if self.now() >= ceiling:
                self._close_outage()
                raise self._ceiling_passed(ceiling_text)
            left = deadline - self.now()
            if left <= 0:
                self._close_outage()
                raise DeadlinePassed()
            attempt += 1
            t_att = self.now()
            wait, kind, status, detail = None, None, None, ""
            try:
                resp, headers = self._attempt(payload, t_att, min(deadline, ceiling))
                self._validate(resp)
                self._close_outage()
                return resp, dict(attempts=attempt, dt_s=round(self.now() - t_att, 3), waited_s=round(t_att - t_first, 3),
                                  paused_s=round(paused, 3),
                                  rate_headers={k: v for k, v in headers.items() if "ratelimit" in k or k == "retry-after"})
            except urllib.error.HTTPError as e:
                status = e.code
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:   # noqa: BLE001
                    body = ""
                detail = self.red.clean(body[:600])
                if status in TRANSIENT:
                    kind = "rate_limit" if status == 429 else "http_transient"
                    if status == 429:
                        try:
                            wait = float(e.headers.get("retry-after") or 30)
                        except (TypeError, ValueError):
                            wait = 30.0
                        wait = min(max(wait, 1.0), 600.0)
                elif status == 400 and any(h in body.lower() for h in CONTEXT_HINTS):
                    raise ContextTooLong(detail) from None
                elif 300 <= status < 400:       # never followed: the key is for one host only
                    where = self.red.clean(str(e.headers.get("location") or "")[:200])
                    raise SessionInvalid(f"api_error_{status}", f"the API answered with a redirect to {where!r}; redirects are "
                                         f"never followed and the request was not sent anywhere else. {detail}"[:800]) from None
                else:
                    raise SessionInvalid(f"api_error_{status}", detail) from None
            except SessionInvalid:
                raise
            except _Abandoned:                # the budget (or the ceiling) ended while this attempt was in flight: not an API fault
                self._close_outage()
                if self.now() >= ceiling:
                    raise self._ceiling_passed(ceiling_text) from None
                raise DeadlinePassed() from None
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, ssl.SSLError, OSError,
                    http.client.HTTPException) as e:
                kind, detail = "timeout" if "timed out" in str(e).lower() else "connection", self.red.clean(repr(e)[:300])
            except (ValueError, UnicodeDecodeError) as e:      # a 200 whose body is not JSON
                kind, detail = "bad_body", self.red.clean(repr(e)[:300])
            # a failed attempt
            if self.now() >= deadline:        # the budget ended while this attempt was in flight: not an API fault
                self._close_outage()
                raise DeadlinePassed()
            if self.now() >= ceiling:
                self._close_outage()
                raise self._ceiling_passed(ceiling_text)
            self.retries += 1
            rate_limited = wait is not None
            if not rate_limited:            # an outage starts with a failed attempt that is not a 429; 429s neither start nor end it
                if self._outage_cur is None:
                    self._outage_cur = 0.0
                self._outage_cur += self.now() - t_att
                wait, backoff = backoff, min(backoff * 2, 30.0)
            self._check_outage(extra=0.0)
            # The wait is not cut by the budget (the session clock is paused during it) but by the ceiling, and a
            # backoff (an outage) also by what is left of the outage allowance (plus a moment, so that the check
            # after the wait sees the limit crossed).
            cap = ceiling - self.now() + 0.05
            if not rate_limited:
                cap = min(cap, self.outage_limit - self.outage_total - self.outage_now() + 0.05)
            nap = max(0.0, min(wait, cap))
            self.log(dict(event="api_retry", attempt=attempt, kind=kind, status=status, wait_s=round(nap, 1),
                          asked_wait_s=round(wait, 1), outage_s=round(self.outage_now(), 1), paused=True, detail=detail))
            took = self._wait(nap, rate_limited)
            paused += took
            deadline += took            # the session clock did not run during the wait
            if not rate_limited:
                self._outage_cur += took
            self._check_outage()

    def _validate(self, resp):
        if not isinstance(resp, dict) or not isinstance(resp.get("choices"), list) or not resp["choices"]:
            raise ValueError("no choices in the response")
        if resp.get("model") != self.model:
            raise SessionInvalid("wrong_model", f"the API answered with model {resp.get('model')!r}, not {self.model!r}")
        extra = sorted(k for k in resp if k in SEARCH_FIELDS)
        if extra:
            raise SessionInvalid("search_fields", f"the response carries search fields {extra}: not a plain model call")

    def stats(self):
        return dict(retries=self.retries, outages=self.outage_count, outage_total_s=round(self.outage_total, 1),
                    outage_longest_s=round(self.outage_longest, 1), rate_limit_wait_s=round(self.rate_limit_waits, 1),
                    waits={k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.waits.items()})


def usage_of(resp):
    u = resp.get("usage") or {}
    ptd = u.get("prompt_tokens_details") or {}
    ctd = u.get("completion_tokens_details") or {}
    cost = u.get("cost")
    if isinstance(cost, dict):
        cost = cost.get("total_cost")
    return dict(prompt_tokens=u.get("prompt_tokens") or 0, completion_tokens=u.get("completion_tokens") or 0,
                reasoning_tokens=ctd.get("reasoning_tokens") or 0, cached_tokens=ptd.get("cached_tokens") or 0,
                cost_usd=float(cost) if isinstance(cost, (int, float)) else None)
