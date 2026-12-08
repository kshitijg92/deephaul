"""The bubblewrap jail every model-issued command runs in (authoring harness for chat-completion models).

It mirrors the jail of pilot/author/run_author_full.sh, with the changes the API harness allows:
  same:     /usr and /etc read-only, /lib /lib64 /bin /sbin symlinks, fresh /proc and /dev, the venv read-only at
            /opt/venv, the session's work directory at /work (read-write, the working directory), --clearenv with
            PATH=/opt/venv/bin:/usr/bin:/bin LANG=C.UTF-8 TERM=dumb, --die-with-parent, new pid/ipc/uts namespaces,
            a /tmp that lasts for the session (the old jail had one tmpfs for the whole CLI session), no repository.
  stricter: --unshare-net (the model API is called from OUTSIDE the jail, so the jail needs no network at all; the
            dev server is reached through the unix socket /work/dev.sock), no CLI binary, no credential file, no home
            directory (HOME=/tmp/home, an empty folder of the session scratch), the root filesystem remounted
            read-only, --new-session, bwrap itself started with an empty environment (so /proc/1/environ inside the
            jail holds nothing of the outer process), /dev read-only apart from its devices and a /dev/shm of at
            most 256 MB (both are RAM; bwrap's default leaves them writable up to half of the host's memory).

Resource limits on every jailed process (soft = hard, inherited by everything a command starts; none can be raised
inside, also not in a nested user namespace):
  file size       512 MB per file (RLIMIT_FSIZE)
  core dumps      none (RLIMIT_CORE = 1 byte, and no jailed process can change it: see "Core dumps" below)
  descriptors     1,024 open files per process (RLIMIT_NOFILE)
  address space   8 GiB per process (RLIMIT_AS): a single process that blows up gets MemoryError / ENOMEM
  processes       2,048 processes and threads per jail (RLIMIT_NPROC). This one is set INSIDE the jail (by
                  /usr/bin/prlimit, which then runs the command): set outside, the kernel counts every task the
                  user has on the whole machine against it and bubblewrap cannot even start on a busy host; set
                  inside the jail's own user namespace it counts the tasks of this jail only.
  oom_score_adj   1000: if the kernel ever has to kill for memory, it takes a jailed process first.
Socket filter (seccomp, loaded by bubblewrap itself so the jail's first process and everything after it has it):
socket() and socketpair() only for AF_UNIX (devplay.py talks to /work/dev.sock; pipes and multiprocessing keep
working), every other family refused with EPERM, io_uring refused, other syscall ABIs killed. Network namespaces
do not cover AF_VSOCK (on WSL2 a channel to the Windows host), so --unshare-net alone did not close it. The same
filter makes every change of RLIMIT_CORE a pretended success that changes nothing (below).

Core dumps. On WSL the kernel pipes every core dump to a program
(/proc/sys/kernel/core_pattern = "|/wsl-capture-crash %t %E %p %s"), which runs as root outside every jail and saves
the dump on the Windows drive: outside every disk cap, and for a dump of the harness with the API key in it. For a
piped dump the kernel ignores RLIMIT_CORE, with one exception: the value 1 makes it abort the dump (fs/coredump.c;
0, the usual "no core dumps", does NOT stop a piped dump). So:
  - every host entry point calls no_core_dumps() first: RLIMIT_CORE (1, 1) for itself and everything it starts,
    and it refuses to start when dumps are piped and the limit cannot be (1, 1) (an outer hard limit of 0);
  - limits() sets (1, 1) on every jailed process and on the dev server;
  - the socket filter answers setrlimit(RLIMIT_CORE, ...) and prlimit64(any pid, RLIMIT_CORE, new != NULL, ...) with
    errno 0: success, and nothing changes. A process could otherwise lower its limit to 0 and turn piped dumps back
    on. The project's bot sandbox "sets" (0, 0) that way and runs unchanged. Reading the limit is not affected, nor
    is any other resource. The resource is compared on its low 32 bits, as the kernel reads it.
A crash then ends the process as before, without the core flag in its exit status ("(core dumped)" in a shell).

Time limit and host floors do not depend on the size watch: a guard thread kills the command at its deadline and
calls a cheap caller-supplied function ten times a second (the harness uses it for the free-disk and free-memory
floors of the host). The size watch (the 2 GB cap on /work and /tmp) runs twice a second in the main loop.
One bwrap process per command: nothing survives a command except files in /work and /tmp (after each command the
kernel is also made to collect unix-socket garbage, which can hold deleted files: collect_unix_garbage).

ScoreJail (below) is the same kind of jail for SCORING, with the same limits and the same socket filter: the scorer
process and, inside it, the project's own bot sandbox run with no network, no home, no credentials, the worktree and
the bot read-only, a tmpfs scratch with a size limit, and one writable output folder.
"""
import ctypes
import errno
import hashlib
import os
import resource
import selectors
import signal
import socket
import subprocess
import threading
from pathlib import Path

from rawclock import now

HERE = Path(__file__).resolve().parent
BWRAP = "/usr/bin/bwrap"
PRLIMIT = "/usr/bin/prlimit"
JAIL_PATH = "/opt/venv/bin:/usr/bin:/bin"
JAIL_HOME = "/tmp/home"
FSIZE_LIMIT = 512 << 20     # bytes per file, for every process in the jail
NOFILE_LIMIT = 1024         # open descriptors per process
NPROC_LIMIT = 2048          # processes and threads per jail (one NumPy process has 16 threads on a 16-core host)
AS_LIMIT = 8 << 30          # bytes of address space per process
OOM_SCORE_ADJ = 1000        # jailed processes are the kernel's first choice when memory runs out
WATCH_EVERY = 0.5           # seconds between two calls of the watch function (main loop)
GUARD_EVERY = 0.1           # seconds between two calls of the guard function (guard thread)
SHM_BYTES = 256 << 20       # size of the jail's /dev/shm (RAM)
TMPFS_BYTES = 2 << 30       # size of a tmpfs /tmp (RAM): ephemeral mode of the session jail, and the scoring jail
HEAD_CHARS = 8000           # output cap: the first HEAD_CHARS and the last TAIL_CHARS characters are kept
TAIL_CHARS = 8000
AF_UNIX = 1


def dev_args(shm_bytes=SHM_BYTES):
    """A fresh /dev whose own tmpfs is read-only (the devices stay usable) with a small writable /dev/shm."""
    return ["--dev", "/dev", "--size", str(int(shm_bytes)), "--tmpfs", "/dev/shm", "--remount-ro", "/dev"]


PR_SET_PDEATHSIG = 1
try:
    _LIBC = ctypes.CDLL(None, use_errno=True)       # loaded here, in the parent: a preexec function must not load libraries
except OSError:
    _LIBC = None


def limits(fsize_limit, *, nofile=NOFILE_LIMIT, as_bytes=AS_LIMIT, data_bytes=None, oom_score_adj=OOM_SCORE_ADJ,
           die_with_parent=False):
    """preexec function for a process tree that runs model-written code or is fed by it. Every limit is set soft =
    hard, so it cannot be raised again. A limit the calling process itself is already under (a lower hard limit) is
    kept: the stricter of the two applies. RLIMIT_NPROC is deliberately NOT set here (module text): the jails set
    it inside, through prlimit. data_bytes (RLIMIT_DATA: heap and thread stacks, not reserved address space) is for
    the dev server, whose address space grows by about 70 MB per open connection while its real memory stays small.
    die_with_parent: the kernel kills the process when the thread that started it ends, however that happens
    (also SIGKILL). For the dev server, which is not inside bubblewrap (bubblewrap does the same for the jails).
    RLIMIT_CORE is set to (1, 1), the value that makes the kernel abort a piped core dump (module text). If the
    calling process is under a hard limit of 0 (it cannot be raised again) and dumps are piped, no process is
    started at all: OSError here, in the parent."""
    parent = os.getpid()
    core = (CORE_LIMIT, CORE_LIMIT)
    if not core_hard_allows_one():
        if core_dumps_piped():
            raise OSError(NO_CORE_TEXT)
        core = (0, 0)       # dumps go to files: a limit of 0 writes none either

    def cap(res, n):
        hard = resource.getrlimit(res)[1]
        if hard != resource.RLIM_INFINITY and n > hard:
            n = hard
        resource.setrlimit(res, (n, n))

    def apply():
        if die_with_parent:
            if _LIBC is None or _LIBC.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:
                os._exit(125)
            if os.getppid() != parent:      # the parent died before the request was in place
                os._exit(125)
        cap(resource.RLIMIT_FSIZE, fsize_limit)
        resource.setrlimit(resource.RLIMIT_CORE, core)
        if nofile:
            cap(resource.RLIMIT_NOFILE, nofile)
        if as_bytes:
            cap(resource.RLIMIT_AS, as_bytes)
        if data_bytes:
            cap(resource.RLIMIT_DATA, data_bytes)
        if oom_score_adj is not None:
            try:
                fd = os.open("/proc/self/oom_score_adj", os.O_WRONLY)
                try:
                    os.write(fd, b"%d" % oom_score_adj)
                finally:
                    os.close(fd)
            except OSError:
                pass
    return apply


CORE_PATTERN = "/proc/sys/kernel/core_pattern"
CORE_LIMIT = 1              # bytes; the one value of RLIMIT_CORE that makes the kernel abort a PIPED core dump
NO_CORE_TEXT = ("core dumps on this host are piped to a program (core_pattern starts with |), which ignores a core limit of 0 and "
                "writes each dump outside every cap; only a limit of 1 stops it, and this process is under a hard core limit "
                "of 0 that cannot be raised again. Start it from a shell without `ulimit -Hc 0` (or make core_pattern a "
                "plain file name: sudo sysctl -w kernel.core_pattern=core); refusing to start")


def core_pattern():
    """The kernel's core_pattern, or None when it cannot be read."""
    try:
        with open(CORE_PATTERN) as f:
            return f.read().strip()
    except OSError:
        return None


def core_hard_allows_one():
    """Can this process set RLIMIT_CORE to 1? Only a hard limit of 0 forbids it (RLIM_INFINITY is -1 in Python)."""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    return hard == resource.RLIM_INFINITY or hard >= CORE_LIMIT


def core_dumps_piped():
    """True when core dumps go to a program, or when that cannot be told (fail closed)."""
    pat = core_pattern()
    return pat is None or pat.startswith("|")


def no_core_dumps():
    """First thing in every program of this harness that runs on the host (run_author_api.py before it reads the
    key, probe_api.py, score/score_bots.py, the self-test, the test runner): RLIMIT_CORE (1, 1) for this process and
    everything it starts (module text, "Core dumps"). Never raised or lowered afterwards.
    Returns dict(pattern, piped, limit=[soft, hard], ok, error). ok: no core dump of this process can be written,
    because the limit is (1, 1), or because dumps go to files and the hard limit is 0. The caller refuses to start
    when ok is False (text: NO_CORE_TEXT)."""
    err = None
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (CORE_LIMIT, CORE_LIMIT))
    except (ValueError, OSError) as e:          # the hard limit is 0: it cannot be raised to 1
        err = f"{type(e).__name__}: {e}"
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    piped = core_dumps_piped()
    ok = (soft, hard) == (CORE_LIMIT, CORE_LIMIT) or (not piped and hard == 0)
    return dict(pattern=core_pattern(), piped=piped, limit=[soft, hard], ok=ok, error=err)


_FILTER = {}


def socket_filter(allowed=(AF_UNIX,)):
    """The compiled seccomp program (classic BPF, as bubblewrap's --seccomp wants it) of the jails' socket filter:
    socket() and socketpair() answer EPERM unless the address family is one of `allowed`; io_uring (which can make
    sockets without socket()) answers EPERM; setrlimit(RLIMIT_CORE, ...) and prlimit64(pid, RLIMIT_CORE, new != NULL,
    ...) answer 0 without doing anything (module text, "Core dumps"); everything else is allowed; a system call made
    through another ABI (32-bit int 0x80, x32) kills the process, which is libseccomp's default. Built with the host's libseccomp, the
    library the project's own bot sandbox uses (deephaul/harness/policy_runner.py). Raises when it cannot be built:
    a jail without the filter is never started."""
    key = tuple(allowed)
    if key in _FILTER:
        return _FILTER[key]
    lib = ctypes.CDLL("libseccomp.so.2")

    class Cmp(ctypes.Structure):        # struct scmp_arg_cmp
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]
    lib.seccomp_init.argtypes, lib.seccomp_init.restype = [ctypes.c_uint32], ctypes.c_void_p
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Cmp)]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    allow, deny, ne = 0x7fff0000, 0x00050000 | errno.EPERM, 1       # SCMP_ACT_ALLOW, SCMP_ACT_ERRNO(EPERM), SCMP_CMP_NE
    pretend, masked_eq = 0x00050000 | 0, 7                          # SCMP_ACT_ERRNO(0): "success", nothing done; SCMP_CMP_MASKED_EQ
    ctx = lib.seccomp_init(allow)
    if not ctx:
        raise OSError("seccomp_init failed")
    try:
        def rule(name, cmps=(), action=deny):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr < 0:
                raise OSError(f"libseccomp does not know the system call {name.decode()}")
            arr = (Cmp * len(cmps))(*cmps) if cmps else None
            if lib.seccomp_rule_add_array(ctx, action, nr, len(cmps), arr):
                raise OSError(f"seccomp rule for {name.decode()} failed")
        # denied when argument 0 differs from EVERY allowed family (the comparisons of one rule are ANDed)
        differs = [Cmp(0, ne, family, 0) for family in key]
        rule(b"socket", differs)
        rule(b"socketpair", differs)
        for name in (b"io_uring_setup", b"io_uring_enter", b"io_uring_register"):
            rule(name)
        # RLIMIT_CORE stays at 1. The kernel reads the resource as a 32-bit unsigned int, so only its low 32 bits are
        # compared (a value like 0x100000004 is RLIMIT_CORE to the kernel). prlimit64 only when a new limit is given:
        # reading a limit (new == NULL), of this process or another, stays possible.
        core = Cmp(0, masked_eq, 0xFFFFFFFF, resource.RLIMIT_CORE)
        rule(b"setrlimit", [core], pretend)
        rule(b"prlimit64", [Cmp(1, masked_eq, 0xFFFFFFFF, resource.RLIMIT_CORE), Cmp(2, ne, 0, 0)], pretend)
        fd = os.memfd_create("seccomp-build")
        try:
            if lib.seccomp_export_bpf(ctx, fd):
                raise OSError("seccomp_export_bpf failed")
            os.lseek(fd, 0, os.SEEK_SET)
            prog = os.read(fd, 1 << 20)
        finally:
            os.close(fd)
    finally:
        lib.seccomp_release(ctx)
    if not prog or len(prog) % 8:
        raise OSError("the seccomp program is empty or malformed")
    _FILTER[key] = prog
    return prog


def filter_sha256():
    return hashlib.sha256(socket_filter()).hexdigest()


def _filter_fd():
    """A new descriptor bubblewrap can read the filter from (one per command: reading moves the file position)."""
    fd = os.memfd_create("seccomp")
    try:
        os.write(fd, socket_filter())
        os.lseek(fd, 0, os.SEEK_SET)
    except BaseException:
        os.close(fd)
        raise
    return fd


def collect_unix_garbage():
    """Make the kernel collect unix sockets that are referenced only by descriptors in flight inside their own
    buffers. A jailed command can leave such a cycle behind, with deleted files queued in it: nothing has them open,
    every process of the command is gone, and their disk space stays taken until the kernel's garbage collector for
    unix sockets runs, which happens when a unix socket is closed somewhere on the machine. Measured on the build
    machine (2026-12-06): 11.6 MB still held one second after the command; freed 4 ms after the two lines below.
    Called after every jailed command, so that nothing survives a command except files in /work and /tmp."""
    try:
        a, b = socket.socketpair()
        a.close()
        b.close()
    except OSError:
        pass


def _kill(proc):
    # bwrap is the leader of its own process group (start_new_session). Killing it ends the jail: its child is
    # the pid namespace's init with --die-with-parent, and every process of that namespace dies with the init.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _Bwrap:
    """What the two jails share: the limits, the socket filter and the way a command is started."""
    fsize_limit, nofile, nproc, as_bytes = FSIZE_LIMIT, NOFILE_LIMIT, NPROC_LIMIT, AS_LIMIT

    def mounts(self):
        raise NotImplementedError

    def argv(self, command_argv, seccomp_fd=None):
        """The full command line. seccomp_fd: the descriptor bubblewrap reads the socket filter from; without it
        the word FD stands in its place (for the record in harness.json and jail.json)."""
        if not os.access(PRLIMIT, os.X_OK):
            raise OSError(f"{PRLIMIT} is missing: the process limit cannot be set inside the jail")
        return ([BWRAP, "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net"]
                + self.mounts() + ["--seccomp", "FD" if seccomp_fd is None else str(int(seccomp_fd)), "--",
                                   PRLIMIT, f"--nproc={self.nproc}:{self.nproc}", "--"] + list(command_argv))

    def popen(self, command_argv, **kw):
        fd = _filter_fd()
        try:
            return subprocess.Popen(self.argv(command_argv, fd), env={}, cwd="/", start_new_session=True, close_fds=True,
                                    pass_fds=(fd,), preexec_fn=limits(self.fsize_limit, nofile=self.nofile, as_bytes=self.as_bytes), **kw)
        finally:
            os.close(fd)

    _kill = staticmethod(_kill)


class Jail(_Bwrap):
    def __init__(self, work, scratch, venv, *, tmp_mode="session", fileop=HERE / "jail_fileop.py", fsize_limit=FSIZE_LIMIT,
                 tmpfs_bytes=TMPFS_BYTES, nproc=NPROC_LIMIT, nofile=NOFILE_LIMIT, as_bytes=AS_LIMIT):
        self.fsize_limit, self.tmpfs_bytes = int(fsize_limit), int(tmpfs_bytes)
        self.nproc, self.nofile, self.as_bytes = int(nproc), int(nofile), int(as_bytes)
        self.work = Path(work).resolve()
        self.scratch = Path(scratch).resolve()        # host folder behind the jail's /tmp (session mode)
        self.venv = Path(venv).resolve()
        self.fileop_path = Path(fileop).resolve()
        self.tmp_mode = tmp_mode
        if tmp_mode not in ("session", "ephemeral"):
            raise ValueError("tmp_mode must be session or ephemeral")
        if tmp_mode == "session":
            (self.scratch / "home").mkdir(parents=True, exist_ok=True)
        socket_filter()                               # built once here: a jail without its filter never starts

    def mounts(self):
        a = ["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
             "--ro-bind", "/etc", "/etc", "--proc", "/proc", *dev_args(min(SHM_BYTES, self.fsize_limit)),
             "--ro-bind", str(self.venv), "/opt/venv",
             "--ro-bind", str(self.fileop_path), "/opt/harness/fileop.py",
             "--bind", str(self.work), "/work"]
        if self.tmp_mode == "session":
            a += ["--bind", str(self.scratch), "/tmp"]
        else:
            a += ["--size", str(self.tmpfs_bytes), "--tmpfs", "/tmp", "--dir", JAIL_HOME]
        return a + ["--chdir", "/work", "--clearenv", "--setenv", "HOME", JAIL_HOME, "--setenv", "PATH", JAIL_PATH,
                    "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "dumb", "--remount-ro", "/"]

    def run(self, command_argv, *, timeout, stdin_bytes=None, cap=True, watch=None, guard=None):
        """Run one command in the jail. Returns dict(output, exit_code, timed_out, stopped_by, stopped_from, dt_s,
        total_bytes, truncated, killed_after_s). stdout and stderr are merged. With cap=True only the head and the tail of a long
        output are kept in memory.

        timeout  seconds on the raw clock. A guard thread kills the command at that deadline whatever the main loop
                 is doing, so nothing a command does to slow the watch down can let it run longer.
        guard    a cheap function without arguments, called from the guard thread ten times a second; when it
                 returns something true the command is killed and that value is returned as stopped_by
                 (stopped_from = "guard"). It must not depend on anything the jailed command controls.
        watch    a function called about twice a second from the main loop, with the pid of the jail's outermost
                 process (everything in the jail is below it); when it returns a non-empty string the command and
                 everything it started are killed and that string is returned as stopped_by (stopped_from = "watch").
                 The time one call takes delays the next call, but neither the deadline nor the guard."""
        t0 = now()
        deadline = t0 + timeout
        proc = self.popen(command_argv, stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        stop = {"timed_out": False, "guard": None, "killed_at": None}
        done = threading.Event()

        def guard_loop():
            while not done.is_set():
                if now() >= deadline:
                    stop["timed_out"] = True
                elif guard is not None:
                    try:
                        why = guard()
                    except Exception as e:      # noqa: BLE001  (a guard that fails stops the command: fail closed)
                        why = ("guard_error", f"{type(e).__name__}: {e}"[:200])
                    if why:
                        stop["guard"] = why
                if stop["timed_out"] or stop["guard"]:
                    if not done.is_set():       # the main thread has not started to reap the process
                        _kill(proc)
                        stop["killed_at"] = now()
                    return
                # kernel waits run on the slewed clock: never trust their length, look at the raw clock again
                done.wait(max(0.005, min(GUARD_EVERY, deadline - now())))

        th = threading.Thread(target=guard_loop, name="jail-guard", daemon=True)
        th.start()
        head, tail, total = bytearray(), bytearray(), 0
        keep_head, keep_tail = (HEAD_CHARS * 4, TAIL_CHARS * 4) if cap else (1 << 62, 0)   # bytes kept in memory
        watched, eof = None, False
        try:
            if stdin_bytes is not None:
                try:
                    proc.stdin.write(stdin_bytes)
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            next_watch = t0 + WATCH_EVERY
            fd = proc.stdout.fileno()
            os.set_blocking(fd, False)
            with selectors.DefaultSelector() as sel:
                sel.register(fd, selectors.EVENT_READ)
                while True:
                    if stop["timed_out"] or stop["guard"]:
                        break
                    t = now()
                    left = deadline - t
                    if left <= 0:
                        stop["timed_out"] = True
                        break
                    if watch is not None and t >= next_watch:
                        watched = watch(proc.pid) or None
                        if watched:
                            break
                        next_watch = now() + WATCH_EVERY
                    if eof:     # the command closed its output but may still run: it stays under the time limit and the watch
                        if proc.poll() is not None:
                            break
                        done.wait(min(left, 0.05))
                        continue
                    if not sel.select(min(left, 0.1)):
                        continue
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        eof = True
                        sel.unregister(fd)
                        continue
                    total += len(chunk)
                    room = keep_head - len(head)
                    if room > 0:
                        head += chunk[:room]
                        chunk = chunk[room:]
                    if chunk and keep_tail:
                        tail += chunk
                        if len(tail) > 2 * keep_tail:
                            del tail[:len(tail) - keep_tail]
        except BaseException:       # the harness itself is interrupted: nothing of the command is left running
            done.set()
            th.join()
            _kill(proc)
            proc.wait()
            proc.stdout.close()
            raise
        done.set()
        th.join()
        timed_out, stopped_by = stop["timed_out"], watched or stop["guard"]
        if timed_out or stopped_by:
            _kill(proc)
            if stop["killed_at"] is None:
                stop["killed_at"] = now()
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill(proc)
            rc = proc.wait()
        proc.stdout.close()
        collect_unix_garbage()
        if len(tail) > keep_tail:
            del tail[:len(tail) - keep_tail]
        dropped = total - len(head) - len(tail)          # bytes never kept (middle of a very long output)
        text_head = head.decode("utf-8", errors="replace")
        text_tail = tail.decode("utf-8", errors="replace")
        full = text_head + text_tail
        truncated = bool(cap) and (dropped > 0 or len(full) > HEAD_CHARS + TAIL_CHARS)
        if truncated:
            omitted = dropped + len(full) - HEAD_CHARS - TAIL_CHARS
            output = (text_head[:HEAD_CHARS] if dropped else full[:HEAD_CHARS]) \
                + f"\n[... output truncated by the harness: about {omitted} characters omitted ...]\n" \
                + (text_tail[-TAIL_CHARS:] if dropped else full[-TAIL_CHARS:])
        else:
            output = full
        return dict(output=output, exit_code=rc, timed_out=timed_out, stopped_by=stopped_by,
                    stopped_from=("watch" if watched else "guard") if stopped_by else None,
                    dt_s=round(now() - t0, 2), total_bytes=total, truncated=truncated,
                    # seconds after its start at which the command was killed (deadline, guard or watch); None: it ended by itself
                    killed_after_s=round(stop["killed_at"] - t0, 2) if stop["killed_at"] is not None else None)

    def bash(self, command, *, timeout=120, watch=None, guard=None):
        return self.run(["/bin/bash", "-c", command], timeout=timeout, watch=watch, guard=guard)

    def file_op(self, request_json_bytes, *, timeout=30, watch=None, guard=None):
        return self.run(["/usr/bin/python3", "-I", "/opt/harness/fileop.py"], timeout=timeout,
                        stdin_bytes=request_json_bytes, cap=False, watch=watch, guard=guard)


class ScoreJail(_Bwrap):
    """The jail scoring runs in. Model-written code (the bot) is executed by the project's scorer inside the project's
    own PolicySandbox (deephaul/harness/sandbox.py: user, network, pid, ipc and uts namespaces, only Python, NumPy and
    the bundle mounted read-only, a 2 GiB tmpfs, 2 GiB of memory, 600 CPU-seconds, no socket of any kind). ScoreJail
    puts the WHOLE scorer process, and with it that sandbox, inside a second jail of the same kind as the authoring jail:
      no network (--unshare-net), new pid/ipc/uts namespaces, --die-with-parent, --new-session, empty environment;
      /usr and /etc read-only; the venv read-only at /opt/venv; the worktree (engine and scorer) read-only at /opt/wt;
      the staged copy of the bot read-only at /in/submission (regular files only, made by safe_fs.safe_copy_tree);
      other inputs read-only where the caller puts them; ONE writable folder, /out; /tmp is a tmpfs with a size limit;
      no home directory, no repository checkout, no credentials, no session folder; the root filesystem read-only;
      the limits and the socket filter of the module text (512 MB per file, 1,024 descriptors and 8 GiB of address
      space per process, 2,048 processes, unix sockets only), no core dumps, a time limit on the raw clock.
    The bot never sees /opt/wt: the inner sandbox mounts only its own bundle."""

    def __init__(self, worktree, venv, submission, outdir, *, ro=(), tmp_bytes=TMPFS_BYTES, fsize_limit=FSIZE_LIMIT,
                 nproc=NPROC_LIMIT, nofile=NOFILE_LIMIT, as_bytes=AS_LIMIT):
        self.worktree, self.venv = Path(worktree).resolve(), Path(venv).resolve()
        self.submission, self.outdir = Path(submission).resolve(), Path(outdir).resolve()
        self.ro = [(str(Path(h).resolve()), j) for h, j in ro]       # extra read-only binds: (host path, path in the jail)
        self.tmp_bytes, self.fsize_limit = int(tmp_bytes), int(fsize_limit)
        self.nproc, self.nofile, self.as_bytes = int(nproc), int(nofile), int(as_bytes)
        socket_filter()

    def mounts(self):
        a = ["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
             "--ro-bind", "/etc", "/etc", "--proc", "/proc", *dev_args(),
             "--ro-bind", str(self.venv), "/opt/venv", "--ro-bind", str(self.worktree), "/opt/wt",
             "--ro-bind", str(self.submission), "/in/submission"]
        for host, inside in self.ro:
            a += ["--ro-bind", host, inside]
        return a + ["--bind", str(self.outdir), "/out", "--size", str(self.tmp_bytes), "--tmpfs", "/tmp", "--dir", JAIL_HOME,
                    "--chdir", "/opt/wt", "--clearenv", "--setenv", "HOME", JAIL_HOME, "--setenv", "PATH", JAIL_PATH,
                    "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "dumb", "--setenv", "TMPDIR", "/tmp",
                    "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--remount-ro", "/"]

    def run(self, command_argv, *, timeout, log_path):
        """Run the scorer command; stdout and stderr go to log_path (a host file the harness owns).
        Returns dict(exit_code, timed_out, dt_s)."""
        t0 = now()
        with open(log_path, "wb") as log:
            proc = self.popen(command_argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            timed_out, rc = False, None
            try:
                while rc is None:
                    try:
                        rc = proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        if now() - t0 >= timeout:
                            timed_out = True
                            _kill(proc)
                            rc = proc.wait()
            except BaseException:
                _kill(proc)
                proc.wait()
                raise
        collect_unix_garbage()
        return dict(exit_code=rc, timed_out=timed_out, dt_s=round(now() - t0, 2))
