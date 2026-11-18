"""Isolated entry point. bundle.py prepends C0's exact codec and public action schema."""
import ctypes
import errno
import importlib.util
import os
from pathlib import Path
import re
import signal
import sys


class _CPUTimeout(BaseException):
    pass


def _expired(signum, frame):
    raise _CPUTimeout()


def _matches(rule, value):
    """The public action schema uses objects, integers, strings, bools and literals."""
    if "$ref" in rule:
        return _matches(_PLAN_ID, value)
    if "const" in rule:
        return type(value) is type(rule["const"]) and value == rule["const"]
    if "enum" in rule:
        return value in rule["enum"]
    if rule["type"] == "object":
        return (isinstance(value, dict)
                and rule.get("minProperties", 0) <= len(value) <= rule.get("maxProperties", len(value))
                and value.keys() >= set(rule.get("required", ()))
                and all(k in rule["properties"] and _matches(rule["properties"][k], v)
                        for k, v in value.items()))
    if rule["type"] == "integer":
        return type(value) is int and value >= rule.get("minimum", value)
    if rule["type"] == "string":
        return isinstance(value, str) and ("pattern" not in rule or re.fullmatch(rule["pattern"], value))
    if rule["type"] == "boolean":
        return type(value) is bool
    raise ValueError("unsupported public action schema")


def _load_policy(path):
    spec = importlib.util.spec_from_file_location("policy", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["policy"] = module
    spec.loader.exec_module(module)
    return module.make_policy()


def _result(i, result=None, error=None):
    return request_canon({"id": i, "result": result, "error": error}) + b"\n"


def _invoke(i, method, params, state, entry):
    signal.signal(signal.SIGPROF, _expired)
    signal.setitimer(signal.ITIMER_PROF, 2)
    try:
        if method == "reset":
            info = params["info"]
            state["size"] = (info["width"], info["height"])
            policy = state["policy"] = _load_policy(entry)
            policy.reset(info)
            capable = callable(getattr(policy, "answer_probe", None))
            print(f"DH_ANSWER_PROBE {int(capable)}", file=sys.stderr, flush=True)
            result = None
        elif method == "act":
            result = state["policy"].act(params["obs"])
        else:
            answer = getattr(state["policy"], "answer_probe", None)
            result = None if answer is None else answer(params["obs"], params["probe"])

        try:
            value = strict_loads(request_canon(result))
            if method == "probe" and not isinstance(value, dict):
                value = None
            if method == "act" and value is not None:
                if not any(_matches(rule, value) for rule in _ACTIONS):
                    return _result(i, error="bad_json")
                if value["type"] == "move_to" and "x" in value:
                    w, h = state["size"]
                    if value["x"] >= w or value["y"] >= h:
                        return _result(i, error="bad_json")
            return _result(i, value)
        except (TypeError, ValueError, ArithmeticError, RecursionError):
            return _result(i, error="bad_json")
    except _CPUTimeout:
        return _result(i, error="timeout")
    except Exception:
        return _result(i, error="exception")
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, signal.SIG_IGN)


def _probe(i, params, state, entry):
    """Only the persistent process reads requests. Reap the fork before acknowledging."""
    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.setpgid(0, 0)
            os.close(3)
            os.close(4)
            os.close(read_fd)
            with os.fdopen(write_fd, "wb") as output:
                output.write(_invoke(i, "probe", params, state, entry))
        finally:
            os._exit(0)
    os.close(write_fd)

    timed_out = False

    def discard():
        try:
            os.killpg(child, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def cancel(signum, frame):
        # The child can exit at the same instant as the supervisor deadline.
        # Leave the read/wait cleanup in one place and make cancellation idempotent.
        nonlocal timed_out
        timed_out = True
        discard()

    signal.signal(signal.SIGUSR1, cancel)
    try:
        with os.fdopen(read_fd, "rb") as answer:
            data = answer.readline()
        _, status = os.waitpid(child, 0)
    finally:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        discard()
    if timed_out:
        return _result(i, error="timeout")
    return data if data and status == 0 else _result(i, error="crash")


def _deny_sockets():
    # Network namespaces separate IP/Unix endpoints. Deny socket creation for
    # every address family as well, including host-specific device transports.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("cannot create socket restrictions")
    try:
        for name in (b"socket", b"socketpair", b"socketcall", b"io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
                raise RuntimeError("cannot restrict socket creation")
        if lib.seccomp_load(ctx):
            raise RuntimeError("cannot install socket restrictions")
    finally:
        lib.seccomp_release(ctx)


def main():
    root = Path(__file__).resolve().parent
    entry = Path(sys.argv[1]).resolve()
    if entry != root / "submission" / "policy.py" or not sys.flags.isolated:
        raise SystemExit("expected isolated, installed policy entry point")
    sys.path[:0] = [str(entry.parent), str(root)]
    sys.dont_write_bytecode = True
    _deny_sockets()
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    print("DH_RUNNER_READY", file=sys.stderr, flush=True)
    state = {}
    with os.fdopen(3, "rb", closefd=False) as requests, os.fdopen(4, "wb", closefd=False) as replies:
        for raw in requests:
            i = 0
            try:
                frame = strict_loads(raw)
                i = frame["id"]
                method = frame["method"]
                params = frame["params"]
                fields = {"reset": {"info"}, "act": {"obs"}, "probe": {"obs", "probe"}}
                if (not raw.endswith(b"\n") or type(i) is not int or set(frame) != {"id", "method", "params"} or
                        method not in fields or set(params) != fields[method]):
                    raise ValueError("invalid runner request")
                reply = (_probe(i, params, state, entry) if method == "probe" else
                         _invoke(i, method, params, state, entry))
            except (KeyError, TypeError, ValueError, ArithmeticError, RecursionError):
                reply = _result(i if type(i) is int else 0, error="bad_json")
            sys.stdout.flush()
            sys.stderr.flush()
            replies.write(reply)
            replies.flush()


if __name__ == "__main__":
    main()
