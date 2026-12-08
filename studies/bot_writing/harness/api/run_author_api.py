#!/usr/bin/env python3
"""Controller-authoring session for a chat-completions model (DeepSeek V4.1 Flash, GLM 5.3 Flash on Perplexity's
Orchestrator API). Mirrors ../cli/run_author_full.sh with CLOCKTOOL=1 NUDGES=0: same task text, rules, API
document, dh_api package, dev server (dev seeds 9500-9599), starter bot and clock tool; the differences are the
model and this harness (see the study's README).

usage: run_author_api.py MODEL EFFORT LABEL MINUTES [options]
  MODEL    perplexity/deepseek-v4.1-flash | perplexity/glm-5.3-flash   (mock/* with a loopback --api-base)
  EFFORT   reasoning_effort sent with every call (the game arms use high)
  LABEL    session folder name under the output root (must not exist)
  MINUTES  budget in SESSION time, counted from the first API call. Session time is the raw monotonic clock minus
           the waits between API attempts (rate-limit waits, backoff after a failed attempt): the session's minutes
           count only while the API is answering. The model's clock tool
           shows session-start UTC plus session time. A session whose WALL time passes 4 hours is invalid
           (wall_time_ceiling).

The API key is read only from the environment variable DH_PERPLEXITY_API_KEY and removed from the environment at
once. It never enters the jail, the model's context, a log line or a file (api_client.py).

The session ends when the model replies without a tool call (no nudges) or when the time is up; whatever is then
saved in submission/ is final. Outputs, in <out-root>/<LABEL>/:
  run.log            start / session part exit / session done lines, in the format of the old sessions
  session.jsonl      init, assistant (text, tool_use), user (tool_result) and result events, Claude-stream-like
  calls.jsonl        one record per API call: time, tokens, finish reason, visible text, plain-text reasoning
                     (open-weight models only), tool calls and their truncated results
  session.err        API errors and retries
  status.json        valid / invalid and why, minutes worked, counts, token totals, outage seconds
  harness.json       the exact tool definitions, system prompt, options, jail command and file hashes of this run
  dev.log            the dev server's log (as before)
  work/              the jail's /work;  tmp/ the jail's /tmp;  api/ the dh_api package as built
  final_submission/  the regular files of work/submission at the end (safe_fs.py: nothing is followed, links, FIFOs,
                     sockets and devices are skipped and listed in status.json; at most 50 MB and 2,000 files)
                     After the copy every link, FIFO, socket and device is removed from work/ and tmp/ and listed in
                     status.json, so the kept folder is safe for tools that follow links.
  eval_pilot.log, eval/, eval_random.log, eval_R1/   the original scorer on the pilot seeds and R1 (valid sessions),
                     run inside the scoring jail (jail.ScoreJail)

Whatever the model writes is only ever looked at from the host through safe_fs.py. Disk caps: 512 MB per file (a
limit on every jailed process), 2 GB for /work and /tmp together, checked twice a second while a command runs and
after every tool call; a session that passes it ends at once as invalid (disk_cap), and so does one whose folders
or open files cannot be measured within one second.

Limits on every jailed process (jail.py): 1,024 open descriptors and 8 GiB of address space per process, 2,048
processes and threads per command, unix sockets only. While a command runs, a guard thread that nothing in the jail
can slow down kills it at its time limit and ends the session when the host has under 3 GB of free disk
(host_disk_low) or under 3 GB of available memory (host_memory_low). All time limits run on the raw monotonic clock
(rawclock.py).

Disk space the size check cannot see. A deleted file can be held where no measurement
finds it (a process that hides its descriptors, a descriptor in flight in a socket buffer). Three rules cover that:
a live jailed process whose open files cannot be read ends the session (disk_cap); the same guard thread compares the
free space of the session's filesystem with what it was at the start and ends the session (disk_cap) when it has
fallen by more than the 2 GB cap plus a 3 GB margin, whoever holds the space and wherever; and the free space of the
real drive behind the machine's virtual disk (--host-drive, default /mnt/c) must be 20 GB to start and 15 GB to go
on (host_disk_low).

Exit code: 0 valid session, 2 invalid session, 3 valid session whose scorer could not be run (score it afterwards
with score/score_bots.py).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import api_client as AC     # noqa: E402
import conditions as COND   # noqa: E402
import jail as J            # noqa: E402
import protocol as PR       # noqa: E402
import rawclock             # noqa: E402
import safe_fs as S         # noqa: E402
from jail import Jail, ScoreJail, limits     # noqa: E402
from rawclock import now    # noqa: E402

_REPO = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())  # was the pilot worktree
VENV = os.environ.get("DH_VENV") or str(_REPO / ".venv")
PY = os.environ.get("DH_PYTHON") or VENV + "/bin/python"
DEFAULT_WT = str(_REPO)
DEFAULT_OUT = str(Path(os.environ.get("DH_RUNS") or _REPO / "runs_build" / "pilot") / "author")
OPEN_WEIGHT = set(AC.PPLX_MODELS)        # their reasoning is returned in plain text and is kept
DATE = re.compile(r"(^|[;&|(\s'\"])date(\s|$|[;&|)'\"])")       # pilot/author/time_use.py
MAX_RECOVER_ROW, MAX_RECOVER_TOTAL = 3, 10
CLEAN_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
MB = 1 << 20
MAX_ENTRIES = 200000            # files and directories in /work and /tmp together
WALL_CEILING_S = 4 * 3600.0    # a session whose wall time (raw clock, waits included) passes this is invalid (wall_time_ceiling)
HOST_FREE_FLOOR = 3 << 30       # a session never runs on with less free space than this on the disk of its folder
HOST_MEM_FLOOR = 3 << 30        # ... nor with less available memory than this on the host (MemAvailable)
CHECK_BUDGET_S = 1.0            # one measurement of /work, /tmp and the open files must finish within this
DEV_LOG_LIMIT = 64 * MB         # the dev server's own files (dev.log; the largest of the 23 old sessions is 0.7 MB)
DEV_DATA_LIMIT = 4 << 30        # the dev server's heap and thread stacks (RLIMIT_DATA): idle 0.65 GB, 1.7 GB with 128
                                # games at once; its ADDRESS SPACE is 9.9 GB then, so RLIMIT_AS is the wrong limit for it
EVAL_TIMEOUT_S = 3 * 3600       # time limit of one scorer run in the scoring jail
FREE_DROP_MARGIN = 3 << 30      # the session ends (disk_cap) when free space fell by more than its disk cap plus this
HOST_DRIVE = "/mnt/c"           # where the Windows drive that holds WSL's virtual disk (ext4.vhdx) is mounted
HOST_DRIVE_START = 20 << 30     # free bytes needed on that drive to start a session
HOST_DRIVE_FLOOR = 15 << 30     # ... and to go on with one (host_disk_low under it)
DRIVE_STALE_S = 3.0             # a reading of that drive older than this counts as "cannot be measured": too low


def mem_available():
    """MemAvailable of the host in bytes (None when /proc/meminfo cannot be read)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def mount_of(path):
    """The mount a path lies on, from /proc/self/mountinfo: dict(point, fstype, source), or None. For the record."""
    try:
        real = os.path.realpath(path)
        best = None
        with open("/proc/self/mountinfo") as f:
            for line in f:
                left, _, right = line.partition(" - ")
                point = left.split()[4]
                if real == point or real.startswith(point.rstrip("/") + "/"):
                    if best is None or len(point) >= len(best["point"]):
                        best = dict(point=point, fstype=right.split()[0], source=right.split()[1])
        return best
    except (OSError, IndexError):
        return None


class DriveWatch:
    """Free space of the REAL drive behind this machine's disk, read by a thread of its own.

    On WSL2 the Linux filesystem is one file (ext4.vhdx) on a Windows drive. What `statvfs` of a Linux folder reports
    is the room inside that file's filesystem (509 GB on the build machine); what can actually be written is what the
    Windows drive still has (135 GB there), and the file does not shrink again when Linux files are deleted. The
    floor on the session's own filesystem therefore cannot protect the Windows drive. The
    Windows drive is mounted inside WSL (default /mnt/c), so its free space is one statvfs away.

    That mount is a network-style filesystem to the Windows host, and a call into it can stall. So the reading runs in
    this thread, ten times a second, and the guard only looks at the latest value and its age: a reading that fails
    or hangs makes the value old, and the guard treats a value older than DRIVE_STALE_S as too low (fail closed)
    without ever waiting for the drive itself."""

    def __init__(self, path, *, every=0.1, read=None):
        self.path, self.every = str(path), every
        self._read = read or self._statvfs
        self.dev0 = None        # st_dev of the drive at the first reading: a reading of anything else is an error
        self._lock = threading.Lock()
        self._value = self._t = self._err = None
        self.lowest = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="drive-watch", daemon=True)

    def _statvfs(self):
        # If the drive is unmounted, the path still exists on the filesystem below it, and statvfs would quietly read
        # that one. So the device is compared with the first reading's each time:
        # another device is an error, and the value gets old (fail closed after DRIVE_STALE_S).
        dev = os.stat(self.path).st_dev
        if self.dev0 is None:
            self.dev0 = dev
        elif dev != self.dev0:
            raise OSError(f"{self.path} is no longer the filesystem it was at the start (device {dev:#x}, was {self.dev0:#x}): unmounted?")
        st = os.statvfs(self.path)
        if os.stat(self.path).st_dev != dev:
            raise OSError(f"{self.path} changed its filesystem during the reading")
        return st.f_bavail * st.f_frsize

    def _loop(self):
        while not self._stop.is_set():
            try:
                value, err = int(self._read()), None
            except Exception as e:      # noqa: BLE001  (kept as text; the value simply gets old)
                value, err = None, f"{type(e).__name__}: {e}"[:200]
            with self._lock:
                if value is not None:
                    self._value, self._t = value, now()
                    self.lowest = value if self.lowest is None else min(self.lowest, value)
                self._err = err
            self._stop.wait(self.every)

    def start(self, timeout=5.0):
        """Start reading. Returns the first value; raises OSError when the first reading fails or none arrives in time."""
        self._th.start()
        t = now()
        while now() - t < timeout:
            with self._lock:
                value, err = self._value, self._err
            if value is not None:
                return value
            if err:
                self.stop()
                raise OSError(err)
            time.sleep(0.01)
        self.stop()
        raise OSError(f"no answer within {timeout:g} s")

    def latest(self):
        """(free bytes at the last successful reading, its age in raw-clock seconds, the last error or None)."""
        with self._lock:
            return self._value, (now() - self._t) if self._t is not None else float("inf"), self._err

    def stop(self):
        self._stop.set()


def utc(t=None):
    return datetime.fromtimestamp(t if t is not None else time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Session:
    def __init__(self, a, key):
        self.a = a
        self.red = AC.Redactor(key)
        self.B = Path(a.out_root).resolve() / a.label
        self.wt = Path(a.pilot_wt).resolve()
        self.budget_s = float(a.minutes) * 60.0
        self.dev = None
        self.t0 = self.t_end = self.m0 = self.m_end = None
        self.turns = 0
        self.tool_counts = {}
        self.clock_reads = dict(tool=0, date=0)
        self.recover = dict(truncated=0, empty=0)
        self.compactions = []
        self.tokens = dict(prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, cached_tokens=0)
        self.max_prompt = 0
        self.cost = 0.0
        self.end_reason = None
        self.invalid_reason = None
        self.final_text = ""
        self.client = None
        self._key = key
        self.file_cap, self.work_cap = int(a.file_cap_mb * MB), int(a.work_cap_mb * MB)
        self.copy_cap, self.copy_max_files = int(a.copy_cap_mb * MB), int(a.copy_max_files)
        self.max_entries = int(a.max_entries)
        self.disk = dict(checks=0, peak_bytes=0, peak_entries=0, over=None, reason=None)
        self.host_floor = int(a.host_free_floor_mb * MB)
        self.mem_floor = int(a.host_mem_floor_mb * MB)
        self.check_budget = float(a.check_budget_s)
        self.drop_margin = int(a.free_drop_margin_mb * MB)
        self.free0 = None                   # free bytes on the session's filesystem when the session was ready to start
        self.real = AC.check_base(a.api_base) == "perplexity"
        self.drive, self.drive_info = None, None
        self.drive_start, self.drive_floor = int(a.host_drive_start_mb * MB), int(a.host_drive_floor_mb * MB)
        self.eval = None
        self.links = {}
        self.clock0 = self.clock1 = None
        self.ceiling_s = float(a.wall_ceiling_minutes) * 60.0
        self.ceiling = float("inf")         # raw-clock instant of the wall-time ceiling (set when the session starts)
        self.waited_end = 0.0

    # ---------------------------------------------------------------------------------------------- session clock
    # Session time = raw seconds since the first API call minus the waits between API attempts (api_client.py). The
    # budget, the hard stop, minutes_worked and the clock tool run on it. Waits happen only inside client.complete(),
    # so between two calls (while the model's tools run) session time and raw time advance together.
    def waited(self):
        return self.client.waited_s if self.client is not None else self.waited_end

    def session_s(self, at=None):
        return ((now() if at is None else at) - self.m0) - self.waited()

    def deadline(self):
        """Raw-clock instant at which the budget (in session time) ends, as it stands now; later waits move it."""
        return self.m0 + self.budget_s + self.a.grace_seconds + self.waited()

    def session_wall(self):
        """The time the clock tool shows: the wall-clock time at the session's start plus the session time since."""
        return self.t0 + self.session_s()

    def stamp(self, t):
        return time.strftime("%T", time.localtime(t))

    # ---------------------------------------------------------------------------------------------- logging
    def _append(self, name, obj):
        line = self.red.clean(json.dumps(obj, ensure_ascii=False))
        with open(self.B / name, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def runlog(self, text, session=False):
        """One line of run.log, in the old format: the text and a time. session=True (the start line and the
        session ... lines): the last time on the line is SESSION time (the clock the model sees), so that
        pilot/author/time_use.py, which reads that time, measures session minutes; real=HH:MM:SS before it is the
        wall clock. Other lines (final copy, clean-up, eval, done) carry the wall clock only."""
        real = time.strftime("%T")
        line = f"{text} real={real} {self.stamp(self.session_wall())}" if session and self.t0 is not None else f"{text} {real}"
        with open(self.B / "run.log", "a") as f:
            f.write(self.red.clean(line) + "\n")

    def err(self, obj):
        self._append("session.err", dict(t=utc(), **obj))

    def event(self, obj):
        self._append("session.jsonl", obj)

    # ---------------------------------------------------------------------------------------------- setup
    def prepare(self):
        try:
            self._prepare()
        except BaseException:       # nothing may be left running when a session does not start
            self.stop_dev()
            if self.drive is not None:
                self.drive.stop()
            raise
        # What this session uses is counted from here on: the free space of its filesystem now (guard, rule b).
        self.free0 = self.host_free()
        self.disk.update(free_at_start_bytes=self.free0, free_drop_limit_bytes=self.work_cap + self.drop_margin,
                         largest_free_drop_bytes=0)

    def stop_dev(self):
        """End the dev server and wait until it is gone (its socket in work/ is removed afterwards)."""
        if self.dev is None or self.dev.poll() is not None:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.dev.pid, sig)
            except ProcessLookupError:
                pass
            try:
                self.dev.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                continue

    def _prepare(self):
        a, B, wt = self.a, self.B, self.wt
        if B.exists():
            raise SystemExit(f"exists: {B}")
        B.parent.mkdir(parents=True, exist_ok=True)
        if a.host_drive != "none":
            # The real drive behind this machine's disk (DriveWatch). The session folder's own filesystem says nothing
            # about it: on the build machine that one shows 509 GB free while the Windows drive has 135 GB.
            self.drive = DriveWatch(a.host_drive)
            try:
                free_c = self.drive.start()
            except OSError as e:
                raise SystemExit(f"the free space of {a.host_drive} cannot be read ({e}). --host-drive must be the mounted Windows drive "
                                 f"that holds this machine's virtual disk (ext4.vhdx); refusing to start") from None
            same = os.stat(a.host_drive).st_dev == os.stat(B.parent).st_dev
            if same and self.real:
                raise SystemExit(f"{a.host_drive} is on the same filesystem as the session folder, so it is not the drive behind this "
                                 f"machine's virtual disk (is the Windows drive mounted?); refusing to start")
            if free_c < self.drive_start:
                raise SystemExit(f"only {free_c // MB} MB free on {a.host_drive}, the drive behind this machine's virtual disk: a session "
                                 f"needs {self.drive_start // MB} MB there; refusing to start")
            self.drive_info = dict(path=a.host_drive, free_at_start_bytes=free_c, start_bytes=self.drive_start, floor_bytes=self.drive_floor,
                                   same_filesystem_as_session=same, mount=mount_of(a.host_drive))
        free = shutil.disk_usage(B.parent).free
        if free < self.host_floor + 2 * self.work_cap:
            raise SystemExit(f"only {free // MB} MB free on the disk of {B.parent}: a session needs twice its disk cap above the "
                             f"floor of {self.host_floor // MB} MB ({(self.host_floor + 2 * self.work_cap) // MB} MB); refusing to start")
        avail = mem_available()
        if avail is not None and avail < 2 * self.mem_floor:
            raise SystemExit(f"only {avail // MB} MB of memory available on this host: a session needs twice the memory floor "
                             f"of {self.mem_floor // MB} MB; refusing to start")
        (B / "work" / "submission").mkdir(parents=True)
        (B / "tmp").mkdir()
        self.jail = Jail(B / "work", B / "tmp", a.venv, tmp_mode=a.tmp, fsize_limit=self.file_cap, tmpfs_bytes=self.work_cap,
                         nproc=a.nproc, nofile=a.nofile, as_bytes=int(a.as_mb * MB))
        self.devices = {os.stat(B / "work").st_dev, os.stat(B / "tmp").st_dev}
        if a.smoke:      # harness smoke on a non-benchmark task: no DeepHaul material enters /work
            self.task = (HERE / "SMOKE_TASK.md").read_text().rstrip("\n")
            (B / "work" / "TASK.md").write_text(self.task + "\n")
            self.cond = dict(checked=False, smoke=True)
            return
        subprocess.run([PY, "-B", "-m", "deephaul", "build-dh-api", "--output", str(B / "api")], cwd=wt, check=True,
                       env=dict(CLEAN_ENV, TMPDIR=str(B / "tmp")), stdin=subprocess.DEVNULL)
        shutil.copytree(B / "api" / "dh_api", B / "work" / "dh_api")
        for src in (wt / "docs/RULES.md", wt / "docs/API.md", wt / "pilot/author/devplay.py"):
            shutil.copy(src, B / "work" / src.name)
        (B / "work" / "TASK.md").write_text(COND.task_text(wt / "pilot/author/TASK.md", a.minutes))
        shutil.copy(wt / "pilot/author/starter_policy.py", B / "work/submission/policy.py")
        ok, diffs, got = COND.check_inputs(B / "work", a.minutes, wt / "pilot/author/starter_policy.py",
                                           wt / "pilot/author/TASK.md", wt / "pilot/author/devserver.py")
        self.cond = dict(checked=True, identical_to_pilot_sessions=ok, differences=diffs, hashes=got)
        if not ok and not a.allow_condition_drift:
            raise SystemExit("the session inputs differ from the 23 pilot sessions (conditions.json):\n  " + "\n  ".join(diffs)
                             + "\nrefusing to start; --allow-condition-drift overrides")
        # `claude -p "$(cat TASK.md)"`: command substitution drops the trailing newlines
        self.task = (B / "work" / "TASK.md").read_text().rstrip("\n")
        self.dev = subprocess.Popen([PY, "-B", str(wt / "pilot/author/devserver.py"), str(B / "work/dev.sock"), str(B / "dev.log")],
                                    env=dict(CLEAN_ENV), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=open(B / "dev.err", "w"), cwd="/", start_new_session=True,
                                    # the dev server runs on the host and reads whatever a jailed command sends it:
                                    # its log and its memory are limited (a request line without an end cannot grow
                                    # it past the limit; the server answers that connection with an error and lives)
                                    # ... and it dies with the harness, also when the harness is killed outright
                                    preexec_fn=limits(DEV_LOG_LIMIT, nofile=None, as_bytes=None, data_bytes=int(a.dev_data_mb * MB),
                                                      oom_score_adj=None, die_with_parent=True))
        t = time.time()
        while not (B / "work/dev.sock").exists():
            if self.dev.poll() is not None or time.time() - t > 20:
                raise SystemExit(f"the dev server did not start (see {B / 'dev.err'})")
            time.sleep(0.05)

    def harness_info(self):
        files = ["run_author_api.py", "api_client.py", "protocol.py", "jail.py", "jail_fileop.py", "safe_fs.py", "rawclock.py",
                 "conditions.py", "conditions.json"]
        a = self.a
        return dict(harness="author_api", version=5, harness_sha256={f: COND.sha(HERE / f) for f in files},
                    caps=dict(file_bytes=self.file_cap, work_and_tmp_bytes=self.work_cap, entries=self.max_entries, host_free_floor_bytes=self.host_floor,
                              final_copy_bytes=self.copy_cap, final_copy_files=self.copy_max_files, dev_log_bytes=DEV_LOG_LIMIT,
                              descriptors_per_process=self.jail.nofile, processes_per_command=self.jail.nproc,
                              address_space_bytes_per_process=self.jail.as_bytes, oom_score_adj=J.OOM_SCORE_ADJ,
                              host_memory_floor_bytes=self.mem_floor, check_budget_s=self.check_budget,
                              dev_server_data_bytes=int(a.dev_data_mb * MB),
                              free_drop_margin_bytes=self.drop_margin, free_drop_limit_bytes=self.work_cap + self.drop_margin),
                    host_drive=self.drive_info,
                    socket_filter=dict(allowed_families=["AF_UNIX"], io_uring=False, core_limit_fixed=True, sha256=J.filter_sha256()),
                    core_dumps=dict(core_pattern=J.core_pattern(), piped=J.core_dumps_piped(),
                                    limit_of_harness=list(J.resource.getrlimit(J.resource.RLIMIT_CORE)), limit_in_jails=[J.CORE_LIMIT, J.CORE_LIMIT]),
                    clock="CLOCK_MONOTONIC_RAW",
                    session_clock=dict(budget="session time: raw clock minus the waits between API attempts", clock_tool="session-start UTC plus session time",
                                       wall_ceiling_s=self.ceiling_s, outage_rule="failed non-429 attempts and their backoff; 429 waits do not count"),
                    key_in_proc_environ=AC.key_in_proc_environ(self._key) if self._key else None,
                    model=a.model, effort=a.effort, minutes=float(a.minutes), protocol=a.protocol, max_tokens=a.max_tokens,
                    context_limit=a.context_limit, call_timeout_s=a.call_timeout, outage_limit_s=a.outage_limit,
                    grace_s=a.grace_seconds, max_turns=a.max_turns, echo_reasoning=a.echo_reasoning, tmp=a.tmp,
                    text_stop=a.text_stop, api_host=AC.urllib.parse.urlsplit(a.api_base).hostname, nudges=0, clocktool=1,
                    clock_tool=dict(name=PR.CLOCK_TOOL, description=PR.CLOCK_DESCRIPTION),
                    tools=PR.TOOLS, system_prompt=PR.system_prompt(a.protocol),
                    fixed_messages=dict(truncated=PR.MSG_TRUNCATED, empty=PR.MSG_EMPTY), conditions=self.cond,
                    jail_argv=self.jail.argv(["/bin/bash", "-c", "COMMAND"]), pilot_wt=str(self.wt), smoke=bool(a.smoke))

    # ---------------------------------------------------------------------------------------------- disk caps
    def host_free(self):
        """Bytes an unprivileged process can still write on the disk of the session folder (one statvfs)."""
        st = os.statvfs(self.B)
        return st.f_bavail * st.f_frsize

    def host_mem(self):
        return mem_available()

    def guard(self):
        """What does not depend on any measurement of the model's files. One statvfs, one look at the latest reading
        of the real drive and one read of /proc/meminfo, so nothing a jailed command does can slow it down. While a
        command runs the jail's guard thread calls it ten times a second (it only RETURNS its finding; the main
        thread records it), and disk_check ends with it. Returns None or (invalid reason, text, kind):

        disk_cap         free space on the session's filesystem has fallen, since the session started, by more than
                         the disk cap plus the margin. This counts what is written whoever holds it and wherever:
                         deleted files in a process that hides its descriptors, in a socket buffer, in anything not
                         thought of yet. Other writers on the same disk count too (hence the margin).
        host_disk_low    the session's filesystem is under its floor, or the real drive behind the machine's virtual
                         disk is under its floor, or that drive could not be read for DRIVE_STALE_S seconds
        host_memory_low  available memory is under its floor"""
        free = self.host_free()
        if self.free0 is not None:
            drop = self.free0 - free
            if drop > self.disk["largest_free_drop_bytes"]:
                self.disk["largest_free_drop_bytes"] = drop
            if drop > self.work_cap + self.drop_margin:
                return ("disk_cap", f"free space on the disk of the session folder fell by {drop} bytes since the session started, more than the "
                                    f"limit of {self.work_cap} bytes for /work and /tmp plus a margin of {self.drop_margin} bytes; the files the "
                                    f"harness can measure held {self.disk.get('last_bytes', 0)} bytes at its last look", "free_space_drop")
        if free < self.host_floor:
            return "host_disk_low", f"only {free} bytes free on the host disk, under the floor of {self.host_floor} bytes", "session_disk"
        if self.drive is not None:
            free_c, age, err = self.drive.latest()
            if age > DRIVE_STALE_S:
                return ("host_disk_low", f"the free space of {self.drive.path} (the drive behind this machine's virtual disk) could not be read "
                                         f"for {age:.1f} s ({err or 'the reading does not return'}); what cannot be measured is treated as too low",
                        "host_drive_unreadable")
            if free_c < self.drive_floor:
                return ("host_disk_low", f"only {free_c} bytes free on {self.drive.path}, the drive behind this machine's virtual disk, under "
                                         f"the floor of {self.drive_floor} bytes", "host_drive")
        avail = self.host_mem()
        if avail is not None and avail < self.mem_floor:
            return ("host_memory_low", f"only {avail} bytes of memory available on the host, under the floor of {self.mem_floor} bytes", "memory")
        return None

    def over(self, reason, text, kind=None, **extra):
        """Record that the session is over a limit (main thread only). The first finding stays. kind says which rule
        fired (status.json, disk.kind): for disk_cap it tells a measured overrun from one that was only seen in the
        free space of the disk, which other writers on the same disk can cause too."""
        d = self.disk
        if not d["over"]:
            d["over"], d["reason"], d["kind"] = text, reason, kind
            self.err(dict(event=reason, kind=kind, detail=text, **extra))
        return d["over"]

    def disk_check(self, pid=None):
        """Measure everything the model can write: the jail's /work and /tmp (host folders), without following any
        link, plus the dev server's log, plus (while a command runs: pid is the jail's outermost process) the files
        its processes hold open or mapped after deleting them, which no walk can see. Returns None, or the reason
        the session is over a limit (kept in self.disk['over']). It is the watch function of every jailed command
        (twice a second) and runs again after every tool call. Size = the larger of the bytes on disk and the summed
        file lengths, so sparse files count. A part of the tree that cannot be measured (the model removed the
        permissions of a directory, or nested directories deeper than the walk goes) ends the session the same way,
        and so does a measurement that is not finished within the check budget: its cost grows with the number of
        entries, processes, open descriptors and mappings, which the model controls. The host's floors (guard) are
        checked last here and, independently of this function, by the jail's guard thread."""
        d = self.disk
        if d["over"]:
            return d["over"]
        t = now()
        deadline = t + self.check_budget
        sc = S.scan_tree([self.B / "work", self.B / "tmp"], max_entries=self.max_entries, deadline=deadline)
        try:
            dev = os.lstat(self.B / "dev.log").st_size
        except OSError:
            dev = 0
        hid = S.hidden_bytes(pid, self.devices, deadline=deadline) if pid else dict(bytes=0, complete=True, processes=0, descriptors=0,
                                                                                    resident=0, unreadable=[], n_unreadable=0, dead_tasks=0)
        hidden = hid["bytes"]
        size = max(sc["allocated"], sc["apparent"]) + dev + hidden
        took = now() - t
        d["checks"] += 1
        d["last_bytes"] = size
        d["peak_bytes"], d["peak_entries"] = max(d["peak_bytes"], size), max(d["peak_entries"], sc["entries"])
        d["slowest_check_s"] = round(max(d.get("slowest_check_s", 0.0), took), 3)
        d["peak_processes"] = max(d.get("peak_processes", 0), hid["processes"])
        d["peak_descriptors"] = max(d.get("peak_descriptors", 0), hid["descriptors"])
        d["peak_resident_bytes"] = max(d.get("peak_resident_bytes", 0), hid["resident"])     # sampled twice a second
        d["dead_tasks_seen"] = d.get("dead_tasks_seen", 0) + hid["dead_tasks"]               # zombies and exiting tasks passed over
        self.links = sc["links"]
        text = kind = None
        if sc["over"]:
            kind, text = "entries", f"more than {self.max_entries} files and directories in /work and /tmp"
        elif sc["blocked"]:
            kind, text = "unreadable_folder", f"the harness cannot measure {sc['blocked'][0]} (no permission to read it), so the disk limit cannot be checked"
        elif sc["too_deep"]:
            kind, text = "too_deep", f"directories nested more than {S.MAX_DEPTH} levels deep ({sc['too_deep']}), so the disk limit cannot be checked"
        elif size > self.work_cap:
            kind, text = "size", f"{size} bytes in /work and /tmp together, over the limit of {self.work_cap} bytes" + (
                f" ({hidden} of them in deleted files that processes still hold open)" if hidden else "")
        elif sc["largest"] and sc["largest"][1] > self.file_cap:
            kind, text = "file_size", f"a file of {sc['largest'][1]} bytes, over the limit of {self.file_cap} bytes per file"
        elif hid["n_unreadable"]:
            # A live process whose descriptors /proc will not show (it made itself non-dumpable). What it holds open,
            # deleted files included, cannot be counted: what cannot be measured ends the session.
            who = ", ".join(u["name"] for u in hid["unreadable"][:3])
            kind, text = "hidden_process", (f"{hid['n_unreadable']} process(es) of the command ({who}) do not let the harness see their open files "
                                            f"(they are not dumpable), so the disk limit cannot be checked")
        elif sc["timed_out"] or not hid["complete"]:
            what = (f"{sc['entries']} or more entries in /work and /tmp" if sc["timed_out"] else
                    f"{hid['processes']} processes with {hid['descriptors']} or more open descriptors")
            kind, text = "check_too_slow", (f"the harness could not measure /work, /tmp and the open files of the command within {self.check_budget:g} s "
                                            f"({what}), so the disk limit cannot be checked")
        if text:
            d["largest_file"] = dict(path=sc["largest"][0], bytes=sc["largest"][1]) if sc["largest"] else None
            return self.over("disk_cap", text, kind=kind, largest_file=d["largest_file"], hidden_bytes=hidden, check_s=round(took, 3),
                             processes=hid["processes"], descriptors=hid["descriptors"], unreadable=hid["unreadable"])
        host = self.guard()
        if host:
            return self.over(host[0], host[1], kind=host[2])
        return None

    def stopped(self, r):
        """A jailed command was stopped by the watch or by the guard: record it (main thread) and return the line
        the model is shown. Either way the session ends."""
        if r["stopped_from"] == "guard":
            reason, text = r["stopped_by"][:2]
            kind = r["stopped_by"][2] if len(r["stopped_by"]) > 2 else None
            if reason == "guard_error":
                reason, text = "harness_error", "the host guard failed: " + text
            self.over(reason, text, kind=kind, killed_after_s=r.get("killed_after_s"))
        what = {"disk_cap": "the disk limit was passed", "host_disk_low": "the host disk is nearly full",
                "host_memory_low": "the host is nearly out of memory"}.get(self.disk["reason"], "a limit of the harness was passed")
        return f"[stopped: {what} ({self.disk['over']}); the session ends]"

    # ---------------------------------------------------------------------------------------------- tools
    def execute(self, call, deadline):
        """Run one tool call. Returns dict(output, ok, dt_s, ...); never raises for a model mistake."""
        t = now()
        name, args = call["name"], call["args"]
        self.tool_counts[name or "?"] = self.tool_counts.get(name or "?", 0) + 1
        if call["error"]:
            return dict(ok=False, output=call["error"], dt_s=0.0)
        if name == PR.CLOCK_TOOL:
            self.clock_reads["tool"] += 1
            real, shown = time.time(), self.session_wall()
            # what the model sees: session time; both are recorded (calls.jsonl, results[].clock)
            return dict(ok=True, output=PR.clock_now(shown), dt_s=0.0,
                        clock=dict(shown_utc=utc(shown), real_utc=utc(real), session_s=round(self.session_s(), 3),
                                   real_s=round(now() - self.m0, 3), waited_s=round(self.waited(), 3)))
        left = min(deadline, self.ceiling) - now()
        if name == "bash":
            if DATE.search(args["command"]):
                self.clock_reads["date"] += 1
            r = self.jail.bash(args["command"], timeout=max(0.05, min(PR.BASH_TIMEOUT_S, left)), watch=self.disk_check,
                               guard=self.guard)
            out = r["output"]
            if r["stopped_by"]:
                out += ("" if out.endswith("\n") or not out else "\n") + self.stopped(r)
            elif r["timed_out"]:
                cut_by_budget = left < PR.BASH_TIMEOUT_S
                out += ("" if out.endswith("\n") or not out else "\n") + (
                    "[stopped: the session's time is up]" if cut_by_budget else
                    f"[stopped after {PR.BASH_TIMEOUT_S} seconds: the command and its child processes were killed]")
            elif r["exit_code"] != 0:
                out += ("" if out.endswith("\n") or not out else "\n") + f"[exit code {r['exit_code']}]"
            if not out.strip():
                out = "[no output]"
            return dict(ok=not r["timed_out"] and not r["stopped_by"] and r["exit_code"] == 0, output=out, dt_s=r["dt_s"],
                        exit_code=r["exit_code"], timed_out=r["timed_out"], truncated=r["truncated"], total_bytes=r["total_bytes"],
                        **({"killed_after_s": r["killed_after_s"]} if r["killed_after_s"] is not None else {}),
                        **({"stopped_by": self.disk["reason"]} if r["stopped_by"] else {}))
        op = {"read_file": "read", "write_file": "write", "edit_file": "edit"}[name]
        r = self.jail.file_op(json.dumps(dict(op=op, **args)).encode("utf-8"), timeout=max(0.05, min(30, left)),
                              watch=self.disk_check, guard=self.guard)
        if r["stopped_by"]:
            note = self.stopped(r)
            return dict(ok=False, dt_s=round(now() - t, 2), stopped_by=self.disk["reason"], output=note)
        try:
            rep = json.loads(r["output"])
            return dict(ok=bool(rep["ok"]), output=str(rep["output"]), dt_s=round(now() - t, 2))
        except (ValueError, KeyError, TypeError):
            return dict(ok=False, dt_s=round(now() - t, 2),
                        output="error: the file tool did not finish" + (" (the session's time is up)" if r["timed_out"] else ""))

    # ---------------------------------------------------------------------------------------------- the loop
    def payload(self, messages):
        a = self.a
        p = dict(model=a.model, messages=messages, max_tokens=a.max_tokens, reasoning_effort=a.effort)
        if a.protocol == "native":
            p["tools"] = PR.TOOLS
        elif a.text_stop:
            p["stop"] = ["</tool_call>"]
        return p

    def compact(self, messages, target, why, cpt):
        """Shrink the history to the target. The newest 8 messages are protected first; only if that leaves the
        history above the target are fewer protected (4, then 2). Returns whether anything shrank."""
        shrank = False
        for keep in (8, 4, 2):
            st = PR.compact(messages, target, keep_last=keep, chars_per_token=cpt)
            if st["after"] < st["before"]:
                shrank = True
                self.compactions.append(dict(turn=self.turns, why=why, keep_last=keep, **st))
                self.event(dict(type="system", subtype="compaction", t=utc(), why=why, keep_last=keep, **st))
            if st["after"] <= target:
                break
        return shrank

    def loop(self):
        a = self.a
        self.client = AC.Client(a.api_base, self._key, a.model, redactor=self.red, log=self.err,
                                call_timeout=a.call_timeout, outage_limit=a.outage_limit)
        self._key = None
        messages = [{"role": "system", "content": PR.system_prompt(a.protocol)}, {"role": "user", "content": self.task}]
        keep_reasoning = a.model in OPEN_WEIGHT or self.client.kind == "mock"
        cpt, row, context_retries = 3.5, 0, 0
        # The budget runs on the raw monotonic clock (rawclock.py): neither a step of the wall clock (Hyper-V time
        # sync, NTP) nor the slewing of CLOCK_MONOTONIC (about 4% fast on this machine) may lengthen or shorten the
        # session. Wall-clock times are kept for the log lines only.
        self.clock0 = rawclock.snapshot()
        self.t0, self.m0 = self.clock0["wall"], self.clock0["raw"]
        self.ceiling = self.m0 + self.ceiling_s
        ceiling_text = f"{self.ceiling_s / 3600:g} hours" if self.ceiling_s >= 3600 else f"{self.ceiling_s:g} s"
        mins = int(a.minutes) if float(a.minutes) == int(a.minutes) else a.minutes     # "minutes=60", as the old logs
        self.runlog(f"start model={a.model} effort={a.effort} minutes={mins} nudges<=0 clock=0 clocktool=1 "
                    f"harness=author_api protocol={a.protocol} sid={self.sid}", session=True)
        while True:
            if now() >= self.ceiling:
                self.err(dict(event="session_invalid", reason="wall_time_ceiling", detail=f"wall time passed {ceiling_text}"))
                self.end_reason, self.invalid_reason = "invalid", "wall_time_ceiling"
                return
            if now() >= self.deadline():
                self.end_reason = "time_up"
                return
            if a.max_turns and self.turns >= a.max_turns:
                self.end_reason = "max_turns"
                return
            if a.context_limit and PR.estimate_tokens(messages, cpt) > a.context_limit:
                self.compact(messages, int(a.context_limit * 0.7), "limit", cpt)
            t_call, m_call, s_call = time.time(), now(), self.session_s()
            try:
                resp, info = self.client.complete(self.payload(messages), deadline=self.deadline(), ceiling=self.ceiling,
                                                  ceiling_text=ceiling_text)
            except AC.DeadlinePassed:
                self.end_reason = "time_up"
                return
            except AC.ContextTooLong as e:
                context_retries += 1
                self.err(dict(event="context_too_long", n=context_retries, detail=str(e)[:300]))
                if context_retries > 4:
                    self.end_reason, self.invalid_reason = "invalid", "context_overflow"
                    return
                if not self.compact(messages, int(PR.estimate_tokens(messages, cpt) * 0.6), "api_400", cpt):
                    self.end_reason, self.invalid_reason = "invalid", "context_overflow"     # nothing left to shrink
                    return
                continue
            except AC.SessionInvalid as e:
                self.err(dict(event="session_invalid", reason=e.reason, detail=e.detail))
                self.end_reason, self.invalid_reason = "invalid", e.reason
                return
            context_retries = 0
            self.turns += 1
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            finish = choice.get("finish_reason")
            text = PR.content_text(msg.get("content"))
            reasoning = msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else None
            usage = AC.usage_of(resp)
            for k in self.tokens:
                self.tokens[k] += usage[k]
            self.max_prompt = max(self.max_prompt, usage["prompt_tokens"])
            if usage["cost_usd"]:
                self.cost += usage["cost_usd"]
            if usage["prompt_tokens"]:      # calibrate the size estimate on what the API counted
                chars = PR.estimate_tokens(messages, 1.0)
                cpt = min(6.0, max(2.0, chars / usage["prompt_tokens"]))
            if a.protocol == "native":
                calls, cut = PR.parse_native(msg), False
                hist = PR.assistant_native(msg, echo_reasoning=a.echo_reasoning)
            else:
                calls, kept, cut = PR.parse_text(text)
                hist = {"role": "assistant", "content": kept}
            if hist.get("content") or hist.get("tool_calls"):     # an entirely empty reply is not put into the history
                messages.append(hist)
            self.event(dict(type="assistant", call=self.turns, t=utc(), finish_reason=finish, usage=usage, message=dict(
                content=([dict(type="text", text=text)] if text else [])
                + [dict(type="tool_use", id=c["id"], name=c["name"], input=c["args"] if c["args"] is not None else {"_raw": c["raw"]})
                   for c in calls])))
            rec = dict(i=self.turns, t=utc(t_call), elapsed_s=round(m_call - self.m0, 1), session_s=round(s_call, 1), dt_s=info["dt_s"],
                       attempts=info["attempts"], waited_s=info["waited_s"], paused_s=info["paused_s"], finish_reason=finish, usage=usage,
                       model_reported=resp.get("model"), response_id=resp.get("id"), rate_headers=info["rate_headers"],
                       context_messages=len(messages) - 1, text=text,
                       reasoning_text=reasoning if keep_reasoning else None, reasoning_chars=len(reasoning or ""),
                       tool_calls=[dict(id=c["id"], name=c["name"], arguments=c["args"] if c["args"] is not None else c["raw"],
                                        error=c["error"]) for c in calls], results=[])
            self.ledger(resp, usage, finish)
            if self.cost > a.cost_cap:
                self._append("calls.jsonl", rec)
                self.end_reason, self.invalid_reason = "invalid", "cost_guard"
                self.err(dict(event="session_invalid", reason="cost_guard", detail=f"reported cost {self.cost:.4f} USD > {a.cost_cap}"))
                return
            if not calls:
                cut = cut or finish == "length"
                if cut or not text.strip():
                    kind = "truncated" if cut else "empty"
                    self.recover[kind] += 1
                    row += 1
                    rec["harness_message"] = kind
                    self._append("calls.jsonl", rec)
                    if row > MAX_RECOVER_ROW or sum(self.recover.values()) > MAX_RECOVER_TOTAL:
                        self.final_text, self.end_reason = text, "no_tool_call_after_recoveries"
                        return
                    note = PR.MSG_TRUNCATED if cut else PR.MSG_EMPTY
                    messages.append({"role": "user", "content": note})
                    self.event(dict(type="user", t=utc(), harness_message=kind, message=dict(content=[dict(type="text", text=note)])))
                    continue
                self._append("calls.jsonl", rec)
                self.final_text, self.end_reason = text, "model_stopped"
                return
            row = 0
            time_up = False
            deadline = self.deadline()          # fixed while the tools run: no API wait happens in between
            for c in calls:
                if self.disk["over"]:
                    res = dict(ok=False, output="[not run: the session has ended (a limit of the harness was passed)]", dt_s=0.0, skipped=True)
                elif now() >= deadline:
                    res = dict(ok=False, output="[not run: the session's time is up]", dt_s=0.0, skipped=True)
                    time_up = True
                else:
                    res = self.execute(c, deadline)
                    if c["name"] != PR.CLOCK_TOOL and not c["error"] and self.disk_check() and not res.get("stopped_by"):
                        res["output"] += "\n" + self.stopped(dict(stopped_from="watch"))
                        res["stopped_by"] = self.disk["reason"]
                if a.protocol == "native":
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": res["output"]})
                else:
                    messages.append({"role": "user", "content": PR.text_result(c["name"], res["output"])})
                self.event(dict(type="user", t=utc(), message=dict(content=[dict(
                    type="tool_result", tool_use_id=c["id"], is_error=not res["ok"], content=res["output"])])))
                rec["results"].append(dict(id=c["id"], name=c["name"], **{k: v for k, v in res.items() if k != "output"},
                                           output=res["output"][:4000], output_chars=len(res["output"])))
            self._append("calls.jsonl", rec)
            if self.disk["over"]:
                self.end_reason, self.invalid_reason = "invalid", self.disk["reason"]
                return
            if now() >= self.ceiling:
                self.err(dict(event="session_invalid", reason="wall_time_ceiling", detail=f"wall time passed {ceiling_text}"))
                self.end_reason, self.invalid_reason = "invalid", "wall_time_ceiling"
                return
            if time_up or now() >= deadline:
                self.end_reason = "time_up"
                return

    def ledger(self, resp, usage, finish):
        row = dict(t=time.strftime("%F %T"), provider="perplexity" if self.client.kind == "perplexity" else "mock",
                   model=self.a.model, usage=dict(input_tokens=usage["prompt_tokens"], cached_input_tokens=usage["cached_tokens"],
                                                  output_tokens=usage["completion_tokens"],
                                                  reasoning_output_tokens=usage["reasoning_tokens"]),
                   usd=round(usage["cost_usd"] or 0.0, 6), tag=f"author_api:{self.a.label}", response_id=resp.get("id"),
                   stop_reason=finish)
        self._append("api_ledger.jsonl", row)
        shared = os.environ.get("DH_API_LEDGER")
        if shared and self.client.kind == "perplexity":
            with open(shared, "a") as f:
                f.write(self.red.clean(json.dumps(row)) + "\n")

    # ---------------------------------------------------------------------------------------------- finish
    def finish(self, crash=None):
        a, B = self.a, self.B
        self.clock1 = rawclock.snapshot()
        self.t_end, self.m_end = self.clock1["wall"], self.clock1["raw"]
        self.waited_end = self.waited()
        if crash:
            self.end_reason, self.invalid_reason = "invalid", crash
        dev_died = self.dev is not None and self.dev.poll() is not None
        dev_peak = None
        if self.dev is not None and not dev_died:       # the most memory the dev server ever held (for the record)
            try:
                with open(f"/proc/{self.dev.pid}/status") as f:
                    dev_peak = next((int(l.split()[1]) * 1024 for l in f if l.startswith("VmHWM:")), None)
            except (OSError, ValueError, IndexError):
                pass
        if dev_died and not self.invalid_reason:
            self.end_reason, self.invalid_reason = "invalid", "dev_server_died"
        self.stop_dev()             # and wait: its socket in work/ is removed below
        if self.drive is not None:
            self.drive.stop()
        valid = self.invalid_reason is None and self.t0 is not None
        waited = self.waited_end
        # session time: the raw clock minus the waits between API attempts (the budget's clock)
        worked = ((self.m_end - self.m0) - waited) / 60 if self.t0 else 0.0
        # The same stretch on the three clocks, and the waits. The budget is counted on the raw one minus the waits; the
        # old sessions' minutes come from wall-clock log lines, so minutes_worked_wall (wall clock minus the waits) is the
        # figure to set next to them.
        clocks = dict(budget_clock="CLOCK_MONOTONIC_RAW minus the waits between API attempts",
                      **{k + "_s": round(self.clock1[k] - self.clock0[k], 2) for k in ("raw", "monotonic", "wall")},
                      waits_s=round(waited, 2), session_s=round(worked * 60, 2)) if self.t0 else None
        if self.t0 is not None:
            self.runlog(f"session part exit {0 if valid else 1}", session=True)
            if not valid:
                self.runlog(f"session invalid: {self.invalid_reason}", session=True)
            self.runlog("session done nudges=0", session=True)
            self.runlog(f"api waits n={self.client.waits['count'] if self.client else 0} total_s={waited:.1f} (not counted in session time)")
        self.event(dict(type="result", subtype=self.end_reason, is_error=not valid, result=self.final_text,
                        duration_ms=int(worked * 60000) if self.t0 else 0, num_turns=self.turns))
        # The final copy. work/ belongs to the model: on the host a link it made points into the HOST's filesystem,
        # so nothing is followed and only regular files are copied, under a byte cap and a file-count cap.
        fin = B / "final_submission"
        copy, left = None, None
        if not os.path.lexists(fin):
            try:
                sc = S.scan_tree([B / "work", B / "tmp"], max_entries=max(self.max_entries, MAX_ENTRIES))
                # what the model's two folders hold at the end, before the special entries are taken out (below)
                left = dict(entries=sc["entries"], bytes=max(sc["allocated"], sc["apparent"]), special=sc["special"], unreadable=sc["blocked"])
                copy = S.safe_copy_tree(B / "work" / "submission", fin, max_bytes=self.copy_cap, max_files=self.copy_max_files,
                                        link_counts=sc["links"])
            except Exception as e:      # noqa: BLE001  (the status file must still be written)
                copy = dict(source="error", files=0, bytes=0, copied=[], skipped=[], n_skipped=0, over_cap=False,
                            error=f"{type(e).__name__}: {e}"[:300])
            if self.t0 is not None:
                self.runlog(f"final copy files={copy['files']} bytes={copy['bytes']} skipped={copy['n_skipped']} "
                            f"over_cap={int(bool(copy['over_cap']))} source={copy['source']}")
            for row in copy["skipped"][:50]:
                self.err(dict(event="final_copy_skipped", **row))
        # The model's folders are kept. The harness never follows a link in them, but other tools do when asked to
        # (a recursive copy that follows links, grep -R, du -L, rsync -L, tar -h), and on the host such a link points into the
        # host's filesystem. So every entry that is neither a regular file nor a folder is unlinked now (an lstat
        # walk; nothing is followed or opened) and listed in status.json. The dev server's socket goes with them.
        cleaned = {}
        for name in ("work", "tmp"):
            try:
                cleaned[name] = S.remove_specials(B / name)
            except Exception as e:      # noqa: BLE001  (the status file must still be written)
                cleaned[name] = dict(removed=0, by_kind={}, listed=[], unlocked=0, entries=0, problems=[f"{type(e).__name__}: {e}"[:300]])
        if self.t0 is not None:
            self.runlog(f"cleanup removed={sum(c['removed'] for c in cleaned.values())} unlocked={sum(c['unlocked'] for c in cleaned.values())} "
                        f"problems={sum(len(c['problems']) for c in cleaned.values())}")
        for name, c in cleaned.items():
            for text in c["problems"]:
                self.err(dict(event="cleanup_problem", folder=name, detail=text))
        policy = S.read_regular(fin / "policy.py", self.copy_cap) if copy is not None else None
        policy_sha = hashlib.sha256(policy).hexdigest() if policy is not None else None
        api = self.client.stats() if self.client else {}
        total = self.tokens["prompt_tokens"] + self.tokens["completion_tokens"]
        status = dict(
            label=a.label, model=a.model, effort=a.effort, harness="author_api", protocol=a.protocol, smoke=bool(a.smoke),
            minutes_budget=float(a.minutes), started_utc=utc(self.t0) if self.t0 else None, ended_utc=utc(self.t_end),
            minutes_worked=round(worked, 2), minutes_worked_wall=round((clocks["wall_s"] - waited) / 60, 2) if clocks else 0.0,
            minutes_elapsed=round(clocks["raw_s"] / 60, 2) if clocks else 0.0, minutes_elapsed_wall=round(clocks["wall_s"] / 60, 2) if clocks else 0.0,
            clocks=clocks, api_waits=dict(api.get("waits") or {}, wall_ceiling_s=self.ceiling_s),
            end_reason=self.end_reason, valid=valid, invalid_reason=self.invalid_reason,
            api_calls=self.turns, tool_calls=sum(self.tool_counts.values()), tool_calls_by_name=self.tool_counts,
            clock_reads=self.clock_reads, harness_messages=self.recover, compactions=len(self.compactions),
            tokens=self.tokens, reported_cost_usd=round(self.cost, 6), api=api,
            pace=dict(total_tokens=total, tokens_per_hour_at_this_pace=round(total / worked * 60) if worked > 0 else None,
                      tokens_per_real_hour=round(total / clocks["raw_s"] * 3600) if clocks and clocks["raw_s"] > 0 else None,
                      mean_prompt_tokens_per_call=round(self.tokens["prompt_tokens"] / self.turns) if self.turns else None,
                      max_prompt_tokens=self.max_prompt,
                      seconds_per_api_call=round(worked * 60 / self.turns, 1) if self.turns else None,
                      endpoint_limit_tokens_per_hour=5000000),
            policy_sha256=policy_sha, has_bot=policy is not None,
            policy_is_starter=(policy_sha == json.loads(COND.FILE.read_text())["starter_policy_py"]) if policy is not None else None,
            final_copy=copy, work_and_tmp_left=left, special_entries_removed=cleaned,
            disk=dict(self.disk, cap_bytes=self.work_cap, file_cap_bytes=self.file_cap),
            host_drive=dict(self.drive_info, lowest_free_bytes=self.drive.lowest) if self.drive is not None and self.drive_info else None,
            dev_server_peak_rss_bytes=dev_peak, eval=None,
            conditions_identical=self.cond.get("identical_to_pilot_sessions"))
        self.write_status(status)
        return status

    def write_status(self, status):
        (self.B / "status.json").write_text(self.red.clean(json.dumps(status, indent=1)) + "\n")

    def evaluate(self):
        """The original scorer, unchanged, with the arguments run_author_full.sh gave it; R1 rows stay in the session
        folder. The old script ran it on the host. Here the whole scorer runs inside the scoring jail: no network, no
        home, the worktree and final_submission/ read-only, a tmpfs /tmp, and its output folder as the only writable
        place. The bot itself runs, as always, inside the project's own sandbox, which the scorer starts.
        Returns one row per scorer run. A scorer that could not be run at all (the jail did not start, the harness
        was interrupted) is a row with `error`: run.log gets its eval line all the same and the session stays what
        it was; score it afterwards with score/score_bots.py."""
        B, wt, label = self.B, self.wt, self.a.label
        out = []
        for log, outdir, seeds, name in (("eval_pilot.log", B / "eval", "9000,9010,9001,9012", "pilot"),
                                         ("eval_random.log", B / "eval_R1", "random:16:R1", "random")):
            try:
                outdir.mkdir(exist_ok=True)
                r = ScoreJail(wt, self.a.venv, B / "final_submission", outdir).run(
                    ["/opt/venv/bin/python", "-B", "pilot/eval_controller.py", "/in/submission", "/out", label, seeds, "fog"],
                    timeout=EVAL_TIMEOUT_S, log_path=B / log)
            except (Exception, KeyboardInterrupt) as e:      # noqa: BLE001
                text = f"{type(e).__name__}: {e}"[:500]
                with open(B / log, "a") as f:
                    f.write(self.red.clean(f"[harness] the scorer could not be run: {text}") + "\n")
                self.err(dict(event="eval_error", eval=name, detail=text))
                self.runlog(f"eval {name} exit -1 (the scorer could not be run: {type(e).__name__})")
                out.append(dict(name=name, exit_code=None, error=text))
                if isinstance(e, KeyboardInterrupt):
                    break
                continue
            self.runlog(f"eval {name} exit {r['exit_code']}" + (" (stopped at the time limit)" if r["timed_out"] else ""))
            out.append(dict(name=name, exit_code=r["exit_code"], timed_out=r["timed_out"], dt_s=r["dt_s"]))
        return out


def exit_code(status):
    """0: valid session. 2: invalid session. 3: valid session whose scorer could not be run (score it afterwards)."""
    if not status["valid"]:
        return 2
    return 3 if any(e.get("error") for e in status.get("eval") or []) else 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("effort")
    ap.add_argument("label")
    ap.add_argument("minutes", type=float)
    ap.add_argument("--protocol", choices=("native", "text"), default="native",
                    help="native: the API's tool calling; text: the plain-text fallback protocol (protocol.py)")
    ap.add_argument("--api-base", default=os.environ.get("DH_AUTHOR_API_BASE", AC.DEFAULT_BASE))
    ap.add_argument("--out-root", default=os.environ.get("DH_AUTHOR_OUT_ROOT", DEFAULT_OUT))
    ap.add_argument("--pilot-wt", default=os.environ.get("DH_PILOT_WT", DEFAULT_WT))
    ap.add_argument("--venv", default=VENV)
    ap.add_argument("--max-tokens", type=int, default=64000, help="output cap per call (the game arms use 64000)")
    ap.add_argument("--context-limit", type=int, default=60000,
                    help="compact the history when its estimated prompt size passes this many tokens (0: never). "
                         "60000 keeps an hour of calls near the endpoint's 5M tokens/hour")
    ap.add_argument("--call-timeout", type=float, default=600.0)
    ap.add_argument("--outage-limit", type=float, default=AC.OUTAGE_LIMIT_S)
    ap.add_argument("--wall-ceiling-minutes", type=float, default=WALL_CEILING_S / 60,
                    help="a session whose wall time (waits included) passes this is invalid: wall_time_ceiling")
    ap.add_argument("--grace-seconds", type=float, default=0.0, help="extra seconds after MINUTES before the hard stop")
    ap.add_argument("--max-turns", type=int, default=0, help="0: no cap on API calls (the wall clock is the limit)")
    ap.add_argument("--cost-cap", type=float, default=0.01, help="stop when the API's reported cost passes this (USD)")
    ap.add_argument("--echo-reasoning", action="store_true", help="send reasoning_content back in the history")
    ap.add_argument("--no-text-stop", dest="text_stop", action="store_false", help="text protocol: send no stop string")
    ap.add_argument("--tmp", choices=("session", "ephemeral"), default="session",
                    help="the jail's /tmp: one folder for the session (default, as the old jail) or a new tmpfs per command")
    ap.add_argument("--file-cap-mb", type=float, default=PR.FILE_CAP_MB, help="largest file a jailed process can write")
    ap.add_argument("--work-cap-mb", type=float, default=PR.WORK_CAP_MB,
                    help="/work and /tmp together; a session over it ends as invalid (disk_cap)")
    ap.add_argument("--copy-cap-mb", type=float, default=50.0, help="most bytes copied to final_submission/")
    ap.add_argument("--copy-max-files", type=int, default=2000, help="most files copied to final_submission/")
    ap.add_argument("--max-entries", type=int, default=MAX_ENTRIES, help="most files and directories in /work and /tmp together")
    ap.add_argument("--host-free-floor-mb", type=float, default=HOST_FREE_FLOOR / MB,
                    help="refuse to start, and end a running session (host_disk_low), when the disk has less free space than this")
    ap.add_argument("--host-mem-floor-mb", type=float, default=HOST_MEM_FLOOR / MB,
                    help="end a running session (host_memory_low) when the host has less available memory than this; "
                         "twice this much is needed to start")
    ap.add_argument("--check-budget-s", type=float, default=CHECK_BUDGET_S,
                    help="a measurement of /work, /tmp and the open files that takes longer ends the session (disk_cap)")
    ap.add_argument("--free-drop-margin-mb", type=float, default=FREE_DROP_MARGIN / MB,
                    help="end a running session (disk_cap) when free space on its filesystem has fallen, since the session "
                         "started, by more than --work-cap-mb plus this")
    ap.add_argument("--host-drive", default=os.environ.get("DH_HOST_DRIVE", HOST_DRIVE),
                    help="where the real drive behind this machine's virtual disk is mounted (WSL: the Windows drive that holds "
                         "ext4.vhdx); `none` switches the check off (mock only)")
    ap.add_argument("--host-drive-start-mb", type=float, default=HOST_DRIVE_START / MB, help="free space needed on --host-drive to start")
    ap.add_argument("--host-drive-floor-mb", type=float, default=HOST_DRIVE_FLOOR / MB,
                    help="end a running session (host_disk_low) when --host-drive has less free space than this")
    ap.add_argument("--nproc", type=int, default=J.NPROC_LIMIT, help="processes and threads per jailed command")
    ap.add_argument("--nofile", type=int, default=J.NOFILE_LIMIT, help="open descriptors per jailed process")
    ap.add_argument("--as-mb", type=float, default=J.AS_LIMIT / MB, help="address space per jailed process")
    ap.add_argument("--dev-data-mb", type=float, default=DEV_DATA_LIMIT / MB, help="the dev server's heap and thread stacks")
    ap.add_argument("--allow-condition-drift", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="harness smoke on SMOKE_TASK.md: no DeepHaul material, no dev server, no eval")
    ap.add_argument("--no-eval", action="store_true")
    return ap


def main():
    # First, before the key is read: no core dump of this process or of anything it starts. On WSL dumps are piped to
    # a crash collector that saves them on the Windows drive, outside every cap; a dump of this process would hold
    # the key (jail.py, "Core dumps"). The limit is never changed again.
    core = J.no_core_dumps()
    if not core["ok"]:
        raise SystemExit(J.NO_CORE_TEXT)
    a = build_parser().parse_args()

    key = AC.take_key()                      # read once; removed from os.environ before anything else runs
    kind = AC.check_base(a.api_base)
    if kind == "perplexity" and a.model not in AC.PPLX_MODELS:
        raise SystemExit(f"{a.model} is not one of the two Perplexity models of the study {AC.PPLX_MODELS}")
    if kind == "mock" and not (a.model.startswith("mock/") or a.model in AC.PPLX_MODELS):
        raise SystemExit("a mock base needs a mock/* model name (or one of the two model names)")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,60}", a.label):
        raise SystemExit("LABEL: letters, digits, _ . - only")
    if a.smoke and not a.label.startswith("smoke_"):
        raise SystemExit("a --smoke label must start with smoke_ (it is not an authoring session)")
    if a.minutes <= 0:
        raise SystemExit("MINUTES must be positive")
    if kind == "perplexity" and (a.file_cap_mb, a.work_cap_mb, a.copy_cap_mb, a.copy_max_files, a.max_entries) != (
            PR.FILE_CAP_MB, PR.WORK_CAP_MB, 50.0, 2000, MAX_ENTRIES):
        raise SystemExit("the disk caps are fixed for real sessions (the tool text states them); other values are for tests on the mock")
    if kind == "perplexity" and (a.nproc, a.nofile, a.as_mb, a.check_budget_s, a.dev_data_mb) != (
            J.NPROC_LIMIT, J.NOFILE_LIMIT, J.AS_LIMIT / MB, CHECK_BUDGET_S, DEV_DATA_LIMIT / MB):
        raise SystemExit("the process, descriptor and memory limits are fixed for real sessions; other values are for tests on the mock")
    if kind == "perplexity" and (a.free_drop_margin_mb, a.host_drive_start_mb, a.host_drive_floor_mb) != (
            FREE_DROP_MARGIN / MB, HOST_DRIVE_START / MB, HOST_DRIVE_FLOOR / MB):
        raise SystemExit("the free-space margin and the floors of the host drive are fixed for real sessions; other values are for tests on the mock")
    if kind == "perplexity" and (a.wall_ceiling_minutes, a.outage_limit) != (WALL_CEILING_S / 60, AC.OUTAGE_LIMIT_S):
        raise SystemExit("the wall-time ceiling and the outage limit are fixed for real sessions; other values are for tests on the mock")
    if kind == "perplexity" and a.host_drive == "none":
        raise SystemExit("a real session needs --host-drive: the mounted Windows drive that holds this machine's virtual disk (default /mnt/c)")
    if min(a.file_cap_mb, a.work_cap_mb, a.copy_cap_mb, a.copy_max_files, a.max_entries, a.nproc, a.nofile, a.as_mb, a.check_budget_s,
           a.dev_data_mb, a.host_mem_floor_mb, a.host_drive_start_mb, a.host_drive_floor_mb) <= 0 or a.free_drop_margin_mb < 0:
        raise SystemExit("the caps must be positive")

    s = Session(a, key)
    del key
    s.sid = hashlib.sha256(f"{a.label}:{time.time_ns()}".encode()).hexdigest()[:16]
    s.prepare()
    info = s.harness_info()
    (s.B / "harness.json").write_text(s.red.clean(json.dumps(info, indent=1)) + "\n")
    s.event(dict(type="system", subtype="init", t=utc(), session_id=s.sid, cwd="/work", model=a.model, effort=a.effort,
                 tools=PR.TOOL_NAMES, protocol=a.protocol, harness="author_api"))

    def stop(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, stop)
    crash = None
    try:
        s.loop()
    except KeyboardInterrupt:
        crash = "interrupted"
    except Exception as e:      # noqa: BLE001  (a harness fault must still leave a status file)
        crash = "harness_error"
        s.err(dict(event="harness_error", detail=f"{type(e).__name__}: {e}"[:500]))
    status = s.finish(crash)
    if status["valid"] and not a.smoke and not a.no_eval:
        if status["has_bot"]:
            status["eval"] = s.evaluate()
            s.write_status(status)
        else:
            s.runlog("no eval: final_submission/policy.py is missing or not a regular file")
    s.runlog("done")
    print(s.red.clean(json.dumps({k: status[k] for k in ("label", "model", "valid", "invalid_reason", "end_reason", "minutes_worked",
                                                         "api_calls", "tool_calls", "clock_reads", "tokens", "pace", "api", "has_bot")}
                                 | {"final_copy": {k: status["final_copy"][k] for k in ("source", "files", "bytes", "n_skipped", "over_cap")}
                                    if status["final_copy"] else None, "disk_peak_bytes": status["disk"]["peak_bytes"]})))
    sys.exit(exit_code(status))


if __name__ == "__main__":
    main()
