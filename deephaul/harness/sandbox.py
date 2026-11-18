"""Trusted CPU-policy supervisor, private metrics, and controller probe delivery."""
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time

import numpy

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.schemas.validate import SchemaError, validate
from .bundle import bundle_digest


WALL_SECONDS = 5
EPISODE_CPU_NS = 600_000_000_000
MEMORY_BYTES = 2 << 30
_KEY_FIELDS = {
    "rules": {"rules"}, "rules+hazards": {"rules", "hazards"},
    "map": {"map", "hazards"}, "singleton": {"rules", "hazards", "map"},
}


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    _sync_dir(path.parent.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            _sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def _episode_path(directory, episode_id):
    if not re.fullmatch("e-[0-9a-f]{8}", episode_id):
        raise ValueError("invalid episode id")
    return directory / (episode_id + ".json")


def verify_registration(row, start, *, bundle_sha, launcher_key, canary, started_utc):
    """Verify the externally committed JobRow and the actual launcher's frozen key."""
    validate("job_row", row)
    validate("rpc_episode_start_request", dict(jsonrpc="2.0", id=1, method="episode.start", params=start))
    for key in ("job_id", "agent", "config", "seed_ref"):
        if canon(start[key]) != canon(row[key]):
            raise ValueError(f"registered start mismatch: {key}")
    agent, grant = row["agent"], row["grant"]
    kind = agent["kind"]
    if row["agent_tag"] != "sha256:" + sha256(canon(agent)).hexdigest():
        raise ValueError("agent tag mismatch")
    if kind not in {"controller", "script", "frp", "diagnostic"}:
        raise ValueError("expected a CPU policy")
    random = kind == "script" and agent["name"] == "random"
    expected_grant = "random" if random else "diagnostic" if kind == "diagnostic" else "ordinary"
    if expected_grant != grant["kind"]:
        raise ValueError("wrong policy grant")
    if random:
        if (row["seed_ref"].startswith("fixture:") or start.get("baseline_rollout") != row["rollout"]
                or agent["rollout"] != row["rollout"] or grant["rollout"] != row["rollout"]):
            raise ValueError("random rollout mismatch")
    elif "baseline_rollout" in start or row["rollout"] is not None:
        raise ValueError("unexpected random rollout")
    if kind == "diagnostic":
        base = "expert" if grant["projection"] in ("rules", "rules+hazards") else "frp"
        if (grant["bundle_sha"] != bundle_sha or grant["projection"] != agent["oracle"]
                or base != agent["base"]):
            raise ValueError("diagnostic projection or bundle mismatch")
    if kind in {"controller", "frp"}:
        key = "policy_sha256" if kind == "controller" else "bundle_sha256"
        if agent[key] != bundle_sha:
            raise ValueError("registered CPU bundle mismatch")
    if launcher_key is not None:
        validate("launcher_key", launcher_key)
        if launcher_key["bundle_sha"] != bundle_sha:
            raise ValueError("launcher belongs to another bundle")
    digest = None if launcher_key is None else sha256(canon(launcher_key)).hexdigest()
    if digest != row["launcher_key"]:
        raise ValueError("launcher key mismatch")
    live = row["seed_ref"].startswith("heldout:") and (kind in {"controller", "frp"} or agent.get("base") == "frp")
    if row["canary_run_id"] is not None or live:
        if canary is None or digest is None:
            raise ValueError("missing registered canary")
        validate("canary_binding", canary)
        age = datetime.fromisoformat(started_utc) - datetime.fromisoformat(canary["completed_utc"])
        if (canary["launcher_key"] != digest or canary["canary_run_id"] != row["canary_run_id"]
                or not canary["passed"] or not timedelta(0) <= age <= timedelta(days=7)):
            raise ValueError("invalid or expired canary")
    elif canary is not None:
        raise ValueError("unexpected canary")


@lru_cache(maxsize=1)
def _runtime_mounts():
    """Resolve native dependencies of trusted Python and NumPy, never submitted binaries."""
    exe = Path(sys.executable).resolve()
    stdlib = Path(sysconfig.get_path("stdlib"))
    packages = Path(numpy.__file__).resolve().parent.parent
    site = Path("/usr/local/lib") / stdlib.name / "dist-packages"
    mounts = {exe: exe, stdlib: stdlib, site / "numpy": packages / "numpy"}
    objects = [exe, *sorted((stdlib / "lib-dynload").glob("*.so")),
               *sorted((packages / "numpy").rglob("*.so"))]
    if (packages / "numpy.libs").is_dir():
        mounts[site / "numpy.libs"] = packages / "numpy.libs"
    listing = subprocess.run(["/usr/bin/ldd", *map(str, objects)], check=True, capture_output=True,
                             env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}).stdout.decode()
    for name in re.findall(r"(?:=> |^\s*)(/\S+) \(0x[0-9a-f]+\)", listing, re.M):
        lib = Path(name)
        if not lib.resolve().is_relative_to(packages):
            mounts[lib] = lib.resolve()
    archlib = Path("/usr/lib") / sysconfig.get_config_var("MULTIARCH")
    mounts[archlib / "libseccomp.so.2"] = (archlib / "libseccomp.so.2").resolve()
    for device in ("/dev/null", "/dev/urandom"):
        mounts[Path(device)] = Path(device)
    return tuple(sorted(mounts.items()))


def namespace_args(root, *, authoring=False, submission=None):
    """OS namespace template shared by the policy runner and offline authoring controls."""
    root = Path(root).resolve()
    # Enter an empty network namespace without bringing up a loopback interface.
    args = ["/usr/bin/unshare", "--user", "--map-current-user", "--net",
            "/usr/bin/bwrap", "--unshare-user", "--disable-userns", "--unshare-pid",
            "--unshare-ipc", "--unshare-uts", "--as-pid-1", "--die-with-parent",
            "--cap-drop", "ALL", "--clearenv", "--setenv", "LANG", "C.UTF-8",
            "--setenv", "HOME", "/tmp/home", "--setenv", "OPENBLAS_NUM_THREADS", "1"]
    for dst, src in _runtime_mounts():
        args.extend(("--ro-bind", str(src), str(dst)))
    members = ["dh_api", "RULES.md", "API.md", "policy_runner.py", "submission"]
    if authoring:
        members.append("dev_client.py")
        args.extend(("--setenv", "CLAUDE_CONFIG_DIR", "/tmp/claude",
                     "--setenv", "CODEX_HOME", "/tmp/codex"))
    for name in members:
        mount = "--bind" if authoring and name == "submission" else "--ro-bind"
        source = root / name
        if authoring and name == "submission" and submission is not None:
            source = Path(submission).resolve()
        args.extend((mount, str(source), "/opt/dh/" + name))
    args.extend(("--size", str(MEMORY_BYTES), "--tmpfs", "/tmp", "--dir", "/tmp/home"))
    if authoring:
        args.extend(("--dir", "/tmp/claude", "--dir", "/tmp/codex"))
    return args + ["--dir", "/tmp/work", "--chdir", "/tmp/work", "--remount-ro", "/",
                   "--", str(Path(sys.executable).resolve()), "-I"]


# Popen closes all unrelated descriptors before running this trusted trampoline.
# It also avoids changing fd 3/4 in the multithreaded harness process.
_PIPE_SETUP = """
import fcntl, os, sys
a, b = [fcntl.fcntl(int(i), fcntl.F_DUPFD_CLOEXEC, 5) for i in sys.argv[1:3]]
for i in sys.argv[1:3]:
    os.close(int(i))
os.dup2(a, 3)
os.dup2(b, 4)
"""
_TRAMPOLINE = _PIPE_SETUP + """
import resource
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.execv(sys.argv[3], sys.argv[3:])
"""


def _sample(pid):
    """Host /proc process tree. Account reaped child CPU without double counting."""
    total = rss = peak = 0
    tick_ns = 1_000_000_000 // os.sysconf('SC_CLK_TCK')
    stack = [pid]
    seen = set()
    while stack:
        proc = stack.pop()
        if proc in seen:
            continue
        seen.add(proc)
        base = Path("/proc") / str(proc)
        try:
            fields = (base / "stat").read_text().rsplit(")", 1)[1].split()
            # Fields 14..17, user/system and reaped child user/system.
            try:
                # Linux encodes a process CPU clock in a clockid_t (CPUCLOCK_SCHED).
                own = time.clock_gettime_ns((~proc << 3) | 2)
            except (OSError, ValueError):
                own = sum(map(int, fields[11:13])) * tick_ns
            total += own + sum(map(int, fields[13:15])) * tick_ns
            rss += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
            status = (base / "status").read_bytes()
            hwm = re.search(rb"^VmHWM:\s+(\d+) kB", status, re.M)
            if hwm:
                peak = max(peak, int(hwm[1]) * 1024)
            for children in (base / "task").glob("*/children"):
                stack.extend(map(int, children.read_bytes().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total, max(rss, peak)


def _report(data, i):
    rows = [line[11:] for line in data.splitlines() if line.startswith(b"DH_METRICS ")]
    if len(rows) != 1:
        return None
    try:
        obj = strict_loads(rows[0])
        counters = {"i", "guard_hits", "proposals", "accepted", "completions", "rebuilds"}
        if (not isinstance(obj, dict) or obj.keys() != counters | {"ess"} or obj["i"] != i
                or any(type(obj[k]) is not int or obj[k] < 0 for k in counters)
                or isinstance(obj["ess"], bool) or not isinstance(obj["ess"], (int, Decimal))
                or obj["ess"] < 0):
            return None
        return obj
    except (TypeError, ValueError, ArithmeticError):
        return None


@dataclass
class RunnerReply:
    frame: dict
    received: bytes

    def provenance(self):
        error = self.frame["error"]
        result = self.frame["result"]
        evidence = None
        if error:
            try:
                raw = self.received.decode("utf-8") if self.received else None
            except UnicodeDecodeError:
                raw = None
            evidence = dict(error=error, raw=raw, bytes_sha=sha256(self.received).hexdigest()
                            if self.received else None)
        return dict(raw=request_canon({"action": result}).decode(), valid=result is not None,
                    notes_sha=None, system_sha=None, user_sha=None, prompt_bytes=None, tokens=None,
                    usage_missing=False, latency_ms=None, retries=0, model_reported=None,
                    effort=None, exit_code=None, tool_attempts=None, overhead_tokens=None,
                    quota=None, cred_rewritten=False, stdout_sha=None, runner=evidence, attempts=[])


class PolicySandbox:
    """One persistent policy process per episode. Use as a context manager."""

    def __init__(self, root: Path, *, row=None, start=None, launcher_key=None,
                 canary=None, started_utc=None):
        self.root = root.resolve()
        if (self.root / "dev_client.py").exists():
            raise ValueError("authoring deployment in a scored launcher")
        self.bundle_sha = bundle_digest(self.root / "submission")
        self.row = row
        if row is not None:
            verify_registration(row, start, bundle_sha=self.bundle_sha, launcher_key=launcher_key,
                                canary=canary, started_utc=started_utc)
            if row["seed_ref"].startswith("heldout:") and (self.root / "dh_api/vectors.json").exists():
                raise ValueError("fixture API in a held-out launcher")
        self._resources = ExitStack()
        self.proc = None
        self.dead = False
        self.supports_probe = False
        self._reset = False
        self._next_id = 1
        self.termination = "completed"
        self.cpu_ns = self.peak_rss_bytes = 0
        self.calls = []
        self.info = None

    def _launch(self):
        cleanup = self._resources
        self.stderr = cleanup.enter_context(tempfile.TemporaryFile())
        stdout = cleanup.enter_context(tempfile.TemporaryFile())
        r, w = os.pipe()
        self._write = cleanup.enter_context(os.fdopen(w, "wb", buffering=0))
        r2, w2 = os.pipe()
        self._read = cleanup.enter_context(os.fdopen(r2, "rb", buffering=0))
        args = namespace_args(self.root) + ["/opt/dh/policy_runner.py", "/opt/dh/submission/policy.py"]
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _TRAMPOLINE, str(r), str(w2), *args],
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=self.stderr,
                pass_fds=(r, w2), env={}, cwd="/", start_new_session=True)
        finally:
            os.close(r)
            os.close(w2)
        os.set_blocking(w, False)
        os.set_blocking(r2, False)
        # A broken image or unavailable namespace is a launcher outage. Keep it
        # distinct from the counted reset failure of a submitted policy.
        deadline = time.monotonic() + WALL_SECONDS
        while time.monotonic() < deadline:
            if os.pread(self.stderr.fileno(), 64, 0) == b"DH_RUNNER_READY\n":
                children = Path(f"/proc/{self.proc.pid}/task/{self.proc.pid}/children")
                pids = children.read_text().split()
                pid = int(pids[0]) if pids else self.proc.pid
                self._runner_fd = os.pidfd_open(pid)
                cleanup.callback(os.close, self._runner_fd)
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.005)
        detail = os.pread(self.stderr.fileno(), 1024, 0).decode(errors="replace")
        self._stop("crash")
        cleanup.close()
        raise RuntimeError(f"isolated launcher failed before policy reset: {detail}")

    def __enter__(self):
        return self

    def _usage(self):
        if not self.proc or self.proc.returncode is not None:
            return 0
        cpu, rss = _sample(self.proc.pid)
        self.cpu_ns = max(self.cpu_ns, cpu)
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        return rss

    def _stop(self, reason):
        self.dead = True
        self.termination = reason
        self._usage()
        if self.proc and self.proc.returncode is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status, usage = os.wait4(self.proc.pid, 0)
            self.proc.returncode = os.waitstatus_to_exitcode(status)
            self.cpu_ns = max(self.cpu_ns, round((usage.ru_utime + usage.ru_stime) * 1e9))
            self.peak_rss_bytes = max(self.peak_rss_bytes, usage.ru_maxrss * 1024)

    def close(self):
        if self.proc and not self.dead:
            self._write.close()
            deadline = time.monotonic() + WALL_SECONDS
            while time.monotonic() < deadline:
                pid, status, usage = os.wait4(self.proc.pid, os.WNOHANG)
                if pid:
                    self.proc.returncode = os.waitstatus_to_exitcode(status)
                    self.cpu_ns = max(self.cpu_ns, round((usage.ru_utime + usage.ru_stime) * 1e9))
                    self.peak_rss_bytes = max(self.peak_rss_bytes, usage.ru_maxrss * 1024)
                    self.dead = True
                    if self.proc.returncode:
                        self.termination = "crash"
                    break
                time.sleep(0.005)
            else:
                self._stop("killed")
        self._resources.close()

    def __exit__(self, exc_type, exc, tb):
        if exc_type and not self.dead:
            self._stop("killed")
        self.close()

    def _validate_reset(self, info):
        grant = self.row["grant"] if self.row else {"kind": "ordinary"}
        expected = {"ordinary": set(), "random": {"baseline_rng_state"},
                    "diagnostic": {"oracle"}}[grant["kind"]]
        if info.keys() & {"oracle", "baseline_rng_state"} != expected:
            raise ValueError("privileged reset mismatch")
        if "oracle" in info and info["oracle"].keys() != _KEY_FIELDS[grant["projection"]]:
            raise ValueError("unexpected oracle projection")
        if self.row:
            for k in ("rules_version", "variant", "mode", "profile", "tick_budget", "call_cap", "action_set"):
                if info[k] != self.row["config"][k]:
                    raise ValueError(f"reset differs from registered {k}")

    def _exchange(self, data, received, method):
        outgoing = memoryview(data)
        deadline = time.monotonic() + WALL_SECONDS
        with selectors.DefaultSelector() as selector:
            selector.register(self._read, selectors.EVENT_READ)
            selector.register(self._write, selectors.EVENT_WRITE)
            rss = 0
            cancelled = False
            cpu_timeout = False
            self._usage()
            start_cpu = self.cpu_ns
            while True:
                rss = max(rss, self._usage())
                if self.cpu_ns >= EPISODE_CPU_NS or rss > MEMORY_BYTES:
                    raise ChildProcessError("episode resource limit")
                if not outgoing and not cpu_timeout and self.cpu_ns - start_cpu >= 2_000_000_000:
                    # ITIMER_PROF covers the interpreter. Charge worker processes
                    # to the same call even while the interpreter is waiting.
                    trap = signal.SIGUSR1 if method == "probe" else signal.SIGPROF
                    signal.pidfd_send_signal(self._runner_fd, trap)
                    cpu_timeout = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if method != "probe" or outgoing or cancelled:
                        raise TimeoutError()
                    # Interrupt only the discarded fork. Drain its original
                    # response before the next act can reach the persistent policy.
                    signal.pidfd_send_signal(self._runner_fd, signal.SIGUSR1)
                    cancelled = True
                    deadline = time.monotonic() + 0.5
                    continue
                for key, mask in selector.select(min(0.02, remaining)):
                    if mask == selectors.EVENT_WRITE:
                        written = os.write(key.fd, outgoing[:65536])
                        outgoing = outgoing[written:]
                        if not outgoing:
                            selector.unregister(key.fd)
                    else:
                        block = os.read(key.fd, 65536)
                        if not block:
                            raise ChildProcessError("EOF")
                        received.extend(block)
                        if b"\n" in block:
                            if outgoing or received.count(b"\n") != 1 or received[-1] != 10:
                                raise ValueError("extraneous response frame")
                            return rss, cancelled or cpu_timeout

    def request(self, method, params):
        i = self._next_id
        req = dict(id=i, method=method, params=params)
        validate("runner_" + method + "_request", req)
        if method == "reset":
            if self._reset:
                raise ValueError("a policy process cannot be reset twice")
            self._validate_reset(params["info"])
            self.info = dict(params["info"])
            self._reset = True
            if bundle_digest(self.root / "submission") != self.bundle_sha:
                raise ValueError("deployment changed before launch")
            self._launch()
        elif not self._reset:
            raise ValueError("reset required before a policy call")
        self._next_id += 1
        start_cpu = self.cpu_ns
        rss = 0
        received = bytearray()
        frame = dict(id=i, result=None, error="crash")
        if not self.dead:
            offset = os.fstat(self.stderr.fileno()).st_size
            try:
                rss, cancelled = self._exchange(request_canon(req) + b"\n", received, method)
                reply = strict_loads(bytes(received))
                validate("runner_" + method + "_response", reply)
                if reply["id"] != i:
                    raise ValueError("wrong runner response id")
                action = reply["result"]
                if method == "act" and action and action["type"] == "move_to" and "x" in action:
                    if action["x"] >= self.info["width"] or action["y"] >= self.info["height"]:
                        raise ValueError("action coordinates outside profile")
                frame = dict(id=i, error="timeout", result=None) if cancelled else reply
            except TimeoutError:
                frame["error"] = "timeout"
                self._stop("timeout")
            except (ChildProcessError, ProcessLookupError, BrokenPipeError):
                self._stop("crash")
            except (ValueError, SchemaError, RecursionError, ArithmeticError):
                frame["error"] = "bad_json"
            if method == "reset" and frame["error"]:
                self._stop("timeout" if frame["error"] == "timeout" else "crash")
            if method != "probe" and frame["error"] == "crash" and not self.dead:
                self._stop("crash")
            end = os.fstat(self.stderr.fileno()).st_size
            diagnostics = b""
            if method == "act" and self.row and self.row["agent"]["kind"] == "frp":
                diagnostics = os.pread(self.stderr.fileno(), max(0, end - offset), offset)
            if method == "reset" and frame["error"] is None:
                marker = b"DH_ANSWER_PROBE 1\n"
                self.supports_probe = end >= len(marker) and (
                    os.pread(self.stderr.fileno(), len(marker), end - len(marker)) == marker)
        else:
            diagnostics = b""
        rss = max(rss, self._usage())
        if self.cpu_ns >= EPISODE_CPU_NS or rss > MEMORY_BYTES:
            if not self.dead:
                self._stop("crash")
            frame = dict(id=i, result=None, error="crash")
        if method == "act":
            index = params["obs"]["status"]["calls_used"] + 1
            frp = self.row and self.row["agent"]["kind"] == "frp"
            self.calls.append(dict(i=index, cpu_ns=self.cpu_ns - start_cpu, peak_rss_bytes=rss,
                                   reported=_report(diagnostics, index) if frp else None))
        return RunnerReply(frame, bytes(received))

    def write_metrics(self, run_dir, episode_id, config_sha, final_hash):
        self.close()
        if not all(re.fullmatch("[0-9a-f]{64}", v) for v in (config_sha, final_hash)):
            raise ValueError("invalid config or final log digest")
        data = request_canon(dict(episode_id=episode_id, bundle_sha=self.bundle_sha,
                                  config_sha=config_sha, final_hash=final_hash, cpu_ns=self.cpu_ns,
                                  peak_rss_bytes=self.peak_rss_bytes, termination=self.termination,
                                  calls=self.calls))
        _store(_episode_path(run_dir / "metrics", episode_id), data)
        return sha256(data).hexdigest()


class ControllerDriver:
    """Trusted, serial driver for one episode. Providers never enter the child."""

    def __init__(self, *, rpc, probes, forecasts, run_dir: Path, episode_id: str,
                 sandbox: PolicySandbox | None, supports_probe=False):
        self.rpc, self.probes, self.forecasts = rpc, probes, forecasts
        self.run_dir, self.episode_id = run_dir, episode_id
        self.sandbox = sandbox  # None when the original policy did not survive.
        self.spool = _episode_path(run_dir / "pending_probes", episode_id)
        self.supports_probe = supports_probe or (sandbox is not None and sandbox.supports_probe)
        self.pending_act = None
        self._previous_tick = None
        self.observation = None
        self.last_probe_i = None

    @classmethod
    def start(cls, *, rpc, probes, forecasts, run_dir, root, row, launcher_key=None,
              canary=None, started_utc=None, inject_oracle=None):
        """Start a newly registered job. Recovery uses resume on the original episode."""
        start = {k: row[k] for k in ("job_id", "agent", "config", "seed_ref")}
        start["run_id"] = run_dir.name
        grant = row["grant"]["kind"]
        if grant == "random":
            start["baseline_rollout"] = row["rollout"]
        if (inject_oracle is not None) != (grant == "diagnostic"):
            raise ValueError("diagnostic grant and trusted injector must agree")
        sandbox = PolicySandbox(root, row=row, start=start, launcher_key=launcher_key,
                                canary=canary, started_utc=started_utc)
        result = rpc("episode.start", start)
        validate("rpc_episode_start_result", dict(jsonrpc="2.0", id=1, result=result))
        if ("baseline_rng_state" in result) != (grant == "random"):
            raise ValueError("server start and random grant differ")
        obs = result["observation"]
        config = row["config"]
        if any(obs[k] != config[k] for k in ("profile", "mode", "variant")):
            raise ValueError("start observation and registered config differ")
        if any(obs["status"][k] != config[k] for k in ("tick_budget", "call_cap")):
            raise ValueError("start observation and registered budgets differ")
        info = {k: config[k] for k in ("profile", "mode", "variant", "tick_budget", "call_cap",
                                       "action_set", "rules_version")}
        info.update(width=len(obs["known_terrain"][0]), height=len(obs["known_terrain"]))
        if grant == "random":
            info["baseline_rng_state"] = result["baseline_rng_state"]
        if inject_oracle is not None:
            info["oracle"] = inject_oracle(result["episode_id"])
        driver = cls(rpc=rpc, probes=probes, forecasts=forecasts, run_dir=run_dir,
                     episode_id=result["episode_id"], sandbox=sandbox)
        try:
            driver.reset(info, obs)
        except BaseException:
            sandbox.close()
            raise
        return driver

    def reset(self, info, observation):
        if self.observation is not None or self.sandbox is None:
            raise ValueError("cannot replace an episode policy")
        self.sandbox.request("reset", {"info": info})
        self.supports_probe = self.sandbox.supports_probe
        self.observation = observation

    def _save_probe(self, pending):
        validate("pending_probe", pending)
        _store(self.spool, request_canon(pending))

    def _probe(self, previous_tick, calls, done):
        obs = self.observation
        tick = obs["status"]["tick"]
        if self.spool.exists():
            pending = strict_loads(self.spool.read_bytes())
            validate("pending_probe", pending)
            i = pending["i"]
            if i > calls or (i < calls and
                    (pending["record"] is None or (self.last_probe_i or 0) < i)):
                raise ValueError("pending probe conflicts with server cursor")
        else:
            if (not self.probes.due(previous_tick, tick, calls, not done, "controller")
                    or not self.supports_probe or self.last_probe_i == calls):
                return
            seq = self.probes.choose_seq(obs)
            prior, expert = self.forecasts(obs, self.probes.build_payload(seq))
            pending = dict(i=calls, seq=seq, prior_forecast=prior, expert_forecast=expert,
                           answer_raw=None, answer_ready=False, record=None)
            self._save_probe(pending)

        if pending["record"] is None:
            seq = pending["seq"]
            payload = self.probes.build_payload(seq)
            if not pending["answer_ready"]:
                answer = None
                if self.sandbox is not None:
                    reply = self.sandbox.request("probe", {"obs": obs, "probe": payload})
                    answer = reply.frame["result"]
                if answer is not None:
                    pending["answer_raw"] = request_canon(answer).decode()
                pending["answer_ready"] = True
                self._save_probe(pending)
            raw = pending["answer_raw"]
            answers = self.probes.parse_answer(raw)
            truth = self.rpc("harness.probe_truth", {"episode_id": self.episode_id, "seq": seq})
            pending["record"] = dict(i=pending["i"], tick=tick, seq=seq, payload=payload,
                                     user_sha=None, raw=raw, answers=answers, truth=truth,
                                     scores=self.probes.score(answers, truth), tokens=None, attempts=[],
                                     prior_forecast=pending["prior_forecast"],
                                     expert_forecast=pending["expert_forecast"])
            self._save_probe(pending)
        ack = self.rpc("harness.log_probe", dict(episode_id=self.episode_id, record=pending["record"]))
        validate("rpc_harness_log_probe_result", dict(jsonrpc="2.0", id=1, result=ack))
        self.last_probe_i = max(self.last_probe_i or 0, pending["i"])
        self.spool.unlink()
        _sync_dir(self.spool.parent)

    def resume(self):
        cursor = self.rpc("episode.resume", dict(run_id=self.run_dir.name, episode_id=self.episode_id))
        validate("rpc_episode_resume_result", dict(jsonrpc="2.0", id=1, result=cursor))
        if cursor["episode_id"] != self.episode_id:
            raise ValueError("wrong resume episode")
        self.observation = cursor["observation"]
        self.last_probe_i = cursor["last_probe_i"]
        calls = cursor["calls"]
        if self.pending_act is not None:
            if self.pending_act["i"] not in (calls, calls + 1):
                raise ValueError("pending act conflicts with server cursor")
            # Same accepted output, same index, including a lost terminal acknowledgement.
            return self._deliver()
        last = self.observation["last_receipt"] or {}
        self._previous_tick = self.observation["status"]["tick"] - last.get("d", {}).get("ticks", 0)
        self._after_action()
        return self.observation

    def _after_action(self):
        obs = self.observation
        status = obs["status"]
        if self._previous_tick is not None:
            self._probe(self._previous_tick, status["calls_used"], status["outcome"] != "running")
            self._previous_tick = None

    def _deliver(self):
        result = self.rpc("harness.act", self.pending_act)
        validate("rpc_harness_act_result", dict(jsonrpc="2.0", id=1, result=result))
        self.observation = result["observation"]
        self.pending_act = None
        self._after_action()
        return self.observation

    def step(self):
        if self.pending_act is not None:
            return self._deliver()
        obs = self.observation
        if obs is None or obs["status"]["outcome"] != "running":
            raise ValueError("a running policy episode is required")
        # A transport or disk error during a diagnostic must be reconciled first.
        self._after_action()
        i = obs["status"]["calls_used"] + 1
        reply = (self.sandbox.request("act", dict(obs=obs)) if self.sandbox is not None else
                 RunnerReply(dict(id=i, error="crash", result=None), b""))
        self._previous_tick = obs["status"]["tick"]
        self.pending_act = dict(episode_id=self.episode_id, i=i, action=reply.frame["result"],
                                provenance=reply.provenance())
        return self._deliver()

    def run(self, *, config_sha):
        while self.observation["status"]["outcome"] == "running":
            self.step()
        result = self.rpc("episode.finalize", {"episode_id": self.episode_id})
        validate("rpc_episode_finalize_result", dict(jsonrpc="2.0", id=1, result=result))
        if self.sandbox is not None:
            self.sandbox.write_metrics(self.run_dir, self.episode_id, config_sha, result["final_hash"])
        return result
