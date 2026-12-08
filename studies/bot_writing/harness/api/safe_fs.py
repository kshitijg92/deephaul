"""Host-side handling of paths a model controls. Nothing here ever follows a link the model made.

The jail's /work and /tmp are host folders. After (and during) a session the harness looks at them from OUTSIDE the
jail: to measure their size, to copy submission/ to final_submission/, to hash policy.py. On the host a symlink the
model made inside the jail resolves against the HOST's filesystem (`submission -> /proc` is the host's /proc), so
every such step goes through this module:

  scan_tree       sizes and counts of a tree; lstat only, never descends through a link; says so when a part of the
                  tree cannot be measured (a directory without read or search permission, or nested too deep)
  hidden_bytes    disk space held by running jailed processes in files that have no name any more (deleted while
                  open or mapped), which no walk of the tree can see; every thread is looked at, and a live process
                  that hides its descriptors (non-dumpable) makes the measurement incomplete
                  Both take a deadline (raw clock) and say so when they could not finish by then: how long they take
                  depends on things the model controls (entries, processes, open descriptors, mappings), and a
                  measurement that does not finish must end the session, not delay the next check.
  safe_copy_tree  copies REGULAR FILES ONLY, opened with O_NOFOLLOW relative to directory descriptors, under a byte
                  cap and a file-count cap that are enforced while streaming; symlinks, FIFOs, sockets, devices and
                  hard links whose other names lie outside the session are skipped and listed
  read_regular    reads one file only if it is a regular file (not a link, FIFO, device), up to a byte limit
  remove_specials unlinks every symlink, FIFO, socket and device below a folder (lstat walk, nothing followed), so
                  that a kept session folder is safe for tools that do follow links
                  (`python safe_fs.py clean SESSION_FOLDER` does it for a session whose harness was killed)

Rules of the copier
- The source itself must be a real directory. If the model replaced `submission` by a symlink (or a file, FIFO, ...)
  nothing is copied.
- Directories are entered with open(O_DIRECTORY | O_NOFOLLOW, dir_fd=parent): no path component is ever resolved
  through a link, also not if something swaps a directory for a link while the copy runs.
- A file is opened with O_NOFOLLOW | O_NONBLOCK and then fstat'ed: only S_ISREG is read (a FIFO cannot block the
  harness, a device is never read), and its device and inode must be the ones seen in the listing.
- Hard links: a regular file with more than one name is copied only if all its names were found inside the session's
  own writable folders (`link_counts`), so a name for a host file cannot be used to copy that file out.
- Caps: at most max_files files and max_bytes bytes; the byte cap is checked on every chunk written, so the copy can
  never write more than max_bytes whatever the listing said.
"""
import errno
import os
import stat

try:
    from rawclock import now
except ImportError:     # run as `python -I safe_fs.py clean ...`: -I leaves this file's own folder off sys.path
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rawclock import now

CHUNK = 1 << 20
MAX_DEPTH = 64
KINDS = ((stat.S_ISLNK, "symlink"), (stat.S_ISFIFO, "fifo"), (stat.S_ISSOCK, "socket"), (stat.S_ISCHR, "character device"),
         (stat.S_ISBLK, "block device"), (stat.S_ISDIR, "directory"), (stat.S_ISREG, "file"))
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC


def kind_of(mode):
    for test, name in KINDS:
        if test(mode):
            return name
    return "other"


def show(name):
    """A file name as text that can always be written to a JSON log."""
    return os.fsencode(name).decode("utf-8", "replace") if isinstance(name, (str, bytes)) else str(name)


def _open_dir_beneath(root_fd, parts):
    """Open the directory root/parts... component by component, never through a link. Returns an fd or raises OSError."""
    cur = os.dup(root_fd)
    try:
        for p in parts:
            nxt = os.open(p, _DIR_FLAGS, dir_fd=cur)
            os.close(cur)
            cur = nxt
        return cur
    except BaseException:
        os.close(cur)
        raise


def scan_tree(roots, *, max_entries=200000, deadline=None):
    """Size of one or more trees without following anything (directories are entered by descriptor with O_NOFOLLOW,
    so a directory swapped for a link while a command is still running is not entered). Returns dict(
         allocated  bytes on disk (st_blocks * 512), each inode counted once
         apparent   sum of st_size of regular files, each inode counted once
         entries    directory entries seen (files, directories, links, ...)
         largest    (path, st_size) of the largest regular file, or None
         over       True when the walk stopped at max_entries (the totals are then lower bounds)
         blocked    paths (at most 5) the walk could not measure: a directory that cannot be opened or whose entries
                    cannot be stat'ed (the model took the permissions away), so the totals are lower bounds
         too_deep   a directory more than MAX_DEPTH levels down that was not entered, or None
         special    {"symlink": n, "fifo": n, "socket": n, ...}: entries that are neither folders nor regular files
         links      {(st_dev, st_ino): names seen} for regular files with st_nlink > 1
         timed_out  True when the walk stopped because `deadline` (rawclock.now() seconds) passed: lower bounds )
    Entries that vanish or change kind while the walk runs are ignored (commands may be running)."""
    seen, links = set(), {}
    allocated = apparent = entries = 0
    largest, over, blocked, too_deep, special, timed_out = None, False, [], None, {}, False
    gone = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ESTALE)

    def block(root, parts):
        if len(blocked) < 5:
            blocked.append("/".join(map(show, (os.path.basename(root),) + parts)))
    for root in ([roots] if isinstance(roots, (str, os.PathLike)) else roots):
        root = os.fspath(root)
        try:
            root_fd = os.open(root, _DIR_FLAGS)
        except OSError:
            continue
        try:
            stack = [()]
            while stack and not over and not timed_out:
                parts = stack.pop()
                if deadline is not None and now() > deadline:
                    timed_out = True
                    break
                try:
                    fd = _open_dir_beneath(root_fd, parts)
                except OSError as e:
                    if e.errno not in gone:
                        block(root, parts)
                    continue
                try:
                    with os.scandir(fd) as it:
                        for e in it:
                            entries += 1
                            if entries > max_entries:
                                over = True
                                break
                            if deadline is not None and not entries & 127 and now() > deadline:
                                timed_out = True
                                break
                            try:
                                st = e.stat(follow_symlinks=False)
                            except OSError as err:
                                if err.errno not in gone:
                                    block(root, parts + (e.name,))
                                continue
                            if stat.S_ISDIR(st.st_mode):
                                allocated += st.st_blocks * 512
                                if len(parts) < MAX_DEPTH:
                                    stack.append(parts + (e.name,))
                                elif too_deep is None:
                                    too_deep = "/".join(map(show, (os.path.basename(root),) + parts[:3])) + "/..."
                                continue
                            key = (st.st_dev, st.st_ino)
                            if not stat.S_ISREG(st.st_mode):
                                special[kind_of(st.st_mode)] = special.get(kind_of(st.st_mode), 0) + 1
                            elif st.st_nlink > 1:
                                links[key] = links.get(key, 0) + 1
                            if key in seen:
                                continue
                            seen.add(key)
                            allocated += st.st_blocks * 512
                            if stat.S_ISREG(st.st_mode):
                                apparent += st.st_size
                                if largest is None or st.st_size > largest[1]:
                                    largest = ("/".join(map(show, (os.path.basename(root),) + parts + (e.name,))), st.st_size)
                except OSError as e:
                    if e.errno not in gone:
                        block(root, parts)
                finally:
                    os.close(fd)
        finally:
            os.close(root_fd)
    return dict(allocated=allocated, apparent=apparent, entries=entries, largest=largest, over=over, blocked=blocked,
                too_deep=too_deep, special=special, links=links, timed_out=timed_out)


def descendants(pid, deadline=None):
    """(pids, complete): pid and every process below it (through /proc/<pid>/task/<tid>/children). complete is False
    when the walk stopped at `deadline` or at 100,000 processes."""
    out, stack = [], [pid]
    while stack:
        if len(out) >= 100000 or (deadline is not None and now() > deadline):
            return out, False
        p = stack.pop()
        out.append(p)
        try:
            for tid in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{tid}/children") as f:
                    stack += [int(x) for x in f.read().split()]
        except (OSError, ValueError):
            pass
    return out, True


PF_EXITING = 0x4            # task flag (field 9 of /proc/<pid>/stat): the task has started to exit and runs no user code any more


def _task_state(pid, tid):
    """(state letter, flags) of one task, or None when it is gone."""
    try:
        with open(f"/proc/{pid}/task/{tid}/stat", "rb") as f:
            rest = f.read().rsplit(b")", 1)[1].split()
        return rest[0].decode(), int(rest[6])
    except (OSError, IndexError, ValueError):
        return None


def _holds_nothing(pid, tid):
    """Asked AFTER /proc refused to show a task's descriptors or mappings: is that because the task is gone, dead (a
    zombie has given its files back) or on its way out (PF_EXITING: it runs no user code any more and the kernel is
    releasing what it held)? Such a task has no address space left, and /proc then shows its entries as root's. A
    task that is alive and still refuses is one that made itself non-dumpable: what it holds cannot be measured."""
    s = _task_state(pid, tid)
    return s is None or s[0] in ("Z", "X") or bool(s[1] & PF_EXITING)


def _comm(pid, tid):
    try:
        with open(f"/proc/{pid}/task/{tid}/comm", "rb") as f:
            return f.read().decode("utf-8", "replace").strip()[:32]
    except OSError:
        return "?"


def hidden_bytes(root_pid, devices, *, deadline=None):
    """Disk space the processes below root_pid hold in files without a name: deleted while still open, or deleted
    while still mapped. Such a file keeps its blocks until the last process lets go of it and no directory walk can
    see it. Only regular files on `devices` (st_dev values of the session's folders) count; each file once.

    Every TASK (thread) is looked at, not every process: threads usually share one descriptor table, but a task can
    have its own, and a process whose main thread has exited shows nothing under /proc/<pid>/fd and /proc/<pid>/maps
    while its other threads still hold everything.

    The jail's processes run under the harness's own user id, so their /proc entries are readable, with one
    exception the model controls: a process that makes itself non-dumpable (prctl PR_SET_DUMPABLE 0) has a
    /proc/<pid>/fd that belongs to root. What such a process holds cannot be measured, so the measurement is then
    NOT complete (`unreadable` names the tasks) and the caller ends the session. Zombies and tasks that are exiting
    look the same in /proc for a moment and hold nothing; they are told apart by their state (`dead_tasks` counts them).

    Returns dict(bytes, complete, processes, descriptors, resident, unreadable, dead_tasks). The cost is one stat per
    open descriptor of every task and one line per mapping of every process, all of which the model controls;
    complete is False when `deadline` (rawclock.now() seconds) passed first or a live task could not be read, and
    bytes is then only a lower bound. resident: the processes' pages in RAM, summed (shared pages count once per
    process): a rough figure for the record, not a limit.

    Not seen here, whatever is done: a deleted file that is open nowhere, for example one whose only descriptor is
    in flight inside a unix socket's buffer (SCM_RIGHTS). The harness's free-space rule covers that (run_author_api.py)."""
    found, n_fd, resident, page = {}, 0, 0, os.sysconf("SC_PAGE_SIZE")
    unreadable, dead = [], 0
    pids, complete = descendants(root_pid, deadline)

    def refused(p, tid):
        nonlocal dead
        if _holds_nothing(p, tid):
            dead += 1
        elif len(unreadable) < 5:
            unreadable.append(dict(pid=p, tid=int(tid), name=_comm(p, tid)))
        else:
            unreadable.append(None)
    for p in pids:
        if not complete:
            break
        try:
            with open(f"/proc/{p}/statm") as f:
                resident += int(f.read().split()[1]) * page
        except (OSError, ValueError, IndexError):
            pass
        try:
            tids = os.listdir(f"/proc/{p}/task")
        except OSError:
            continue        # the process is gone
        mapped = False
        for tid in tids:
            try:
                dfd = os.open(f"/proc/{p}/task/{tid}/fd", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            except PermissionError:
                dfd = None
                refused(p, tid)
            except OSError:
                dfd = None
            if dfd is not None:
                try:
                    for name in os.listdir(dfd):
                        n_fd += 1
                        if deadline is not None and not n_fd & 127 and now() > deadline:
                            complete = False
                            break
                        try:
                            st = os.stat(name, dir_fd=dfd)       # the file behind the descriptor
                        except OSError:
                            continue
                        if stat.S_ISREG(st.st_mode) and st.st_nlink == 0 and st.st_dev in devices:
                            found[(st.st_dev, st.st_ino)] = max(st.st_size, st.st_blocks * 512)
                except OSError:
                    pass
                finally:
                    os.close(dfd)
            if not complete:
                break
            if mapped:      # one address space per process: read from the first task that still has one
                continue
            try:
                with open(f"/proc/{p}/task/{tid}/maps", "rb", buffering=1 << 16) as f:
                    for i, line in enumerate(f):
                        mapped = True
                        if deadline is not None and not i & 1023 and now() > deadline:
                            complete = False
                            break
                        if not line.rstrip().endswith(b"(deleted)"):
                            continue
                        rng, _, off, dev, ino = line.split(None, 5)[:5]
                        major, minor = (int(x, 16) for x in dev.split(b":"))
                        key = (os.makedev(major, minor), int(ino))
                        if key[0] in devices and key[1]:
                            a, b = (int(x, 16) for x in rng.split(b"-"))
                            found[key] = max(found.get(key, 0), int(off, 16) + b - a)
            except PermissionError:
                refused(p, tid)
            except (OSError, ValueError):
                pass
            if not complete:
                break
    n_unreadable = len(unreadable)
    return dict(bytes=sum(found.values()), complete=complete and not n_unreadable, processes=len(pids), descriptors=n_fd,
                resident=resident, unreadable=[u for u in unreadable if u], n_unreadable=n_unreadable, dead_tasks=dead)


def read_regular(path, max_bytes, *, dir_fd=None):
    """The bytes of `path` if it is a regular file of at most max_bytes, else None. The last component is opened
    with O_NOFOLLOW; a FIFO or device is never read. (The directories above `path` must be the harness's own.)"""
    try:
        fd = os.open(path, _FILE_FLAGS, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            return None
        out = bytearray()
        while len(out) <= max_bytes:
            chunk = os.read(fd, min(CHUNK, max_bytes + 1 - len(out)))
            if not chunk:
                break
            out += chunk
        return bytes(out) if len(out) <= max_bytes else None
    finally:
        os.close(fd)


def _list(root_fd, max_entries):
    """List everything below an open directory descriptor without following links.
    Returns (files, skipped, stopped): files is [(parts, lstat)] of regular files, skipped the rows for the rest."""
    files, skipped = [], []
    count = 0
    stack = [()]
    while stack:
        parts = stack.pop()
        try:
            fd = _open_dir_beneath(root_fd, parts)
        except OSError as e:
            skipped.append(dict(path="/".join(map(show, parts)) or ".", kind="directory", reason="could not be opened without following links: " + type(e).__name__))
            continue
        try:
            for name in sorted(os.listdir(fd)):
                count += 1
                if count > max_entries:
                    return files, skipped, True
                rel = parts + (name,)
                try:
                    st = os.lstat(name, dir_fd=fd)
                except OSError as e:
                    skipped.append(dict(path="/".join(map(show, rel)), kind="unreadable", reason=type(e).__name__))
                    continue
                if stat.S_ISREG(st.st_mode):
                    files.append((rel, st))
                elif stat.S_ISDIR(st.st_mode):
                    if len(rel) >= MAX_DEPTH:
                        skipped.append(dict(path="/".join(map(show, rel)), kind="directory", reason=f"deeper than {MAX_DEPTH} levels"))
                    else:
                        stack.append(rel)
                else:
                    row = dict(path="/".join(map(show, rel)), kind=kind_of(st.st_mode), reason="not a regular file")
                    if stat.S_ISLNK(st.st_mode):
                        try:
                            row["target"] = show(os.readlink(name, dir_fd=fd))[:300]
                        except OSError:
                            pass
                    skipped.append(row)
        except OSError as e:
            skipped.append(dict(path="/".join(map(show, parts)) or ".", kind="directory", reason="could not be listed: " + type(e).__name__))
        finally:
            os.close(fd)
    return files, skipped, False


def _open_beneath(root_fd, parts):
    """Open the regular file root/parts... without following a link in any component. Returns an fd or raises OSError."""
    cur = _open_dir_beneath(root_fd, parts[:-1])
    try:
        return os.open(parts[-1], _FILE_FLAGS, dir_fd=cur)
    finally:
        os.close(cur)


def safe_copy_tree(src, dst, *, max_bytes, max_files, link_counts=None, first=("policy.py",), max_entries=100000):
    """Copy the regular files below `src` to the new directory `dst` (see the module text for the rules).
    link_counts: {(st_dev, st_ino): names found inside the session's own folders} from scan_tree(...)["links"]; when
    None, the names found inside `src` itself are counted. Returns a report dict:
      source        "directory" | "missing" | the kind of thing found instead ("symlink", "fifo", ...)
      files, bytes  what was copied
      copied        relative paths copied (at most 200 listed)
      skipped       [{path, kind, reason[, target]}] (at most 200 listed), n_skipped the full count
      over_cap      True when files were left out because of max_files / max_bytes / max_entries"""
    src, dst = os.fspath(src), os.fspath(dst)
    os.makedirs(dst, exist_ok=False)
    rep = dict(source="directory", files=0, bytes=0, copied=[], skipped=[], n_skipped=0, over_cap=False,
               max_bytes=max_bytes, max_files=max_files)

    def skip(row):
        rep["n_skipped"] += 1
        if len(rep["skipped"]) < 200:
            rep["skipped"].append(row)

    try:
        st = os.lstat(src)
    except OSError:
        rep["source"] = "missing"
        return rep
    if not stat.S_ISDIR(st.st_mode):
        rep["source"] = kind_of(st.st_mode)
        row = dict(path=".", kind=rep["source"], reason="the source itself is not a directory: nothing is copied")
        if stat.S_ISLNK(st.st_mode):
            try:
                row["target"] = show(os.readlink(src))[:300]
            except OSError:
                pass
        skip(row)
        return rep
    try:
        root_fd = os.open(src, _DIR_FLAGS)
    except OSError as e:
        rep["source"] = "unreadable"
        skip(dict(path=".", kind="directory", reason="could not be opened without following links: " + type(e).__name__))
        return rep
    try:
        rst = os.fstat(root_fd)
        if (rst.st_dev, rst.st_ino) != (st.st_dev, st.st_ino):
            rep["source"] = "changed"
            skip(dict(path=".", kind="directory", reason="the source changed while it was being opened"))
            return rep
        files, skipped, stopped = _list(root_fd, max_entries)
        for row in skipped:
            skip(row)
        if stopped:
            rep["over_cap"] = True
            skip(dict(path=".", kind="directory", reason=f"more than {max_entries} entries: the listing stopped there"))
        if link_counts is None:
            link_counts = {}
            for _, fst in files:
                if fst.st_nlink > 1:
                    k = (fst.st_dev, fst.st_ino)
                    link_counts[k] = link_counts.get(k, 0) + 1
        files.sort(key=lambda f: (0 if len(f[0]) == 1 and f[0][0] in first else 1, f[0]))
        dst_fd = os.open(dst, _DIR_FLAGS)
        try:
            for parts, fst in files:
                rel = "/".join(map(show, parts))
                if fst.st_nlink > 1 and link_counts.get((fst.st_dev, fst.st_ino), 0) < fst.st_nlink:
                    skip(dict(path=rel, kind="hard link", reason=f"{fst.st_nlink} names, not all of them inside the session's folders"))
                    continue
                if rep["files"] >= max_files:
                    rep["over_cap"] = True
                    skip(dict(path=rel, kind="file", reason=f"over the cap of {max_files} files"))
                    continue
                if rep["bytes"] + fst.st_size > max_bytes:
                    rep["over_cap"] = True
                    skip(dict(path=rel, kind="file", reason=f"{fst.st_size} bytes: over the cap of {max_bytes} bytes in total"))
                    continue
                try:
                    fd = _open_beneath(root_fd, parts)
                except OSError as e:
                    skip(dict(path=rel, kind="file", reason="could not be opened without following links: " + type(e).__name__))
                    continue
                try:
                    now = os.fstat(fd)
                    if not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != (fst.st_dev, fst.st_ino):
                        skip(dict(path=rel, kind=kind_of(now.st_mode), reason="changed since it was listed"))
                        continue
                    out_dir = os.dup(dst_fd)
                    try:
                        for p in parts[:-1]:
                            try:
                                os.mkdir(p, 0o755, dir_fd=out_dir)
                            except FileExistsError:
                                pass
                            nxt = os.open(p, _DIR_FLAGS, dir_fd=out_dir)
                            os.close(out_dir)
                            out_dir = nxt
                        out = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                                      0o755 if fst.st_mode & 0o100 else 0o644, dir_fd=out_dir)
                    finally:
                        os.close(out_dir)
                    written, cut = 0, False
                    try:
                        while True:
                            room = max_bytes - rep["bytes"] - written
                            if room <= 0:
                                cut = bool(os.read(fd, 1))
                                break
                            chunk = os.read(fd, min(CHUNK, room))
                            if not chunk:
                                break
                            os.write(out, chunk)
                            written += len(chunk)
                    finally:
                        os.close(out)
                    rep["bytes"] += written
                    rep["files"] += 1
                    if len(rep["copied"]) < 200:
                        rep["copied"].append(rel)
                    if cut:
                        rep["over_cap"] = True
                        skip(dict(path=rel, kind="file", reason=f"cut at the cap of {max_bytes} bytes in total (the file grew while it was copied)"))
                finally:
                    os.close(fd)
        finally:
            os.close(dst_fd)
    finally:
        os.close(root_fd)
    return rep


def remove_specials(root, *, max_listed=200):
    """Unlink everything below the directory `root` that is neither a regular file nor a directory: symlinks, FIFOs,
    sockets, devices. For the model's own folders (work/, tmp/) once a session is over and its bot has been copied:
    the harness never follows such entries, but other tools do when asked to (`cp -rL`, `grep -R`, `du -L`, `rsync -L`,
    `tar -h`, Python's `shutil.copytree`), and a kept session folder gets copied around. On the host a link the model
    made points into the HOST's filesystem.

    An lstat walk by descriptor: directories are opened with O_NOFOLLOW relative to their parent, nothing else is
    opened, no link is followed, link targets are only read as text. The walk keeps one descriptor however deep the
    tree is (it goes back up through `..` and checks that it arrived where it came from) and never leaves the
    filesystem of `root`. A directory the model left without read, write or search permission gets them back for its
    user who owns it first (through a descriptor of the directory itself), or what is inside could not be looked at.
    Regular files and directories are left exactly as they are.

    Returns dict(removed, by_kind, listed, unlocked, entries, problems): listed has at most max_listed rows
    {path, kind[, target]} for removed entries and {path, kind: "directory", action} for unlocked ones."""
    root = os.fspath(root)
    rep = dict(removed=0, by_kind={}, listed=[], unlocked=0, entries=0, problems=[])

    def problem(text):
        if len(rep["problems"]) < 20:
            rep["problems"].append(text[:400])

    def unlock(name, dir_fd, st, shown):
        """Give the owning user rwx on a directory: through an O_PATH descriptor of that very directory, never by path."""
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o700 == 0o700:
            return
        try:
            p = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        except OSError as e:
            problem(f"{shown}: could not be unlocked: {type(e).__name__}")
            return
        try:
            pst = os.fstat(p)
            if stat.S_ISDIR(pst.st_mode) and (pst.st_dev, pst.st_ino) == (st.st_dev, st.st_ino):
                os.chmod(f"/proc/self/fd/{p}", mode | 0o700)
                rep["unlocked"] += 1
                if len(rep["listed"]) < max_listed:
                    rep["listed"].append(dict(path=shown, kind="directory", action=f"mode {mode:o} -> {mode | 0o700:o}"))
        except OSError as e:
            problem(f"{shown}: could not be unlocked: {type(e).__name__}")
        finally:
            os.close(p)

    try:
        st0 = os.lstat(root)
    except OSError:
        return rep                          # nothing there (the jail's /tmp was a RAM disk, or the folder was never made)
    if not stat.S_ISDIR(st0.st_mode):
        problem(f"{show(os.path.basename(root))} is itself a {kind_of(st0.st_mode)}: left alone")
        return rep
    unlock(root, None, st0, ".")
    try:
        cur = os.open(root, _DIR_FLAGS)
    except OSError as e:
        problem(f"the folder could not be opened: {type(e).__name__}")
        return rep
    try:
        # one row per level of the path walked so far: [names still to look at, (st_dev, st_ino), name of the directory]
        stack = [[sorted(os.listdir(cur), reverse=True), (st0.st_dev, st0.st_ino), "."]]

        def shown_path(name):
            return "/".join(map(show, [lvl[2] for lvl in stack[1:]] + [name]))[:400]
        while stack:
            names = stack[-1][0]
            if not names:
                stack.pop()
                if stack:
                    up = os.open("..", _DIR_FLAGS, dir_fd=cur)
                    os.close(cur)
                    cur = up
                    ust = os.fstat(cur)
                    if (ust.st_dev, ust.st_ino) != stack[-1][1]:
                        problem("the tree changed while it was walked: stopped")
                        break
                continue
            name = names.pop()
            rep["entries"] += 1
            try:
                st = os.lstat(name, dir_fd=cur)
            except OSError as e:
                problem(f"{shown_path(name)}: {type(e).__name__}")
                continue
            if stat.S_ISREG(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                if st.st_dev != st0.st_dev:
                    problem(f"{shown_path(name)}: another filesystem is mounted here: not entered")
                    continue
                unlock(name, cur, st, shown_path(name))
                try:
                    fd = os.open(name, _DIR_FLAGS, dir_fd=cur)
                except OSError as e:
                    problem(f"{shown_path(name)}: could not be entered: {type(e).__name__}")
                    continue
                fst = os.fstat(fd)
                if (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
                    os.close(fd)
                    problem(f"{shown_path(name)}: changed while it was looked at: not entered")
                    continue
                try:
                    inside = sorted(os.listdir(fd), reverse=True)
                except OSError as e:
                    os.close(fd)
                    problem(f"{shown_path(name)}: could not be listed: {type(e).__name__}")
                    continue
                os.close(cur)
                cur = fd
                stack.append([inside, (st.st_dev, st.st_ino), name])
                continue
            kind = kind_of(st.st_mode)
            row = dict(path=shown_path(name), kind=kind) if len(rep["listed"]) < max_listed else None
            if row is not None and stat.S_ISLNK(st.st_mode):
                try:
                    row["target"] = show(os.readlink(name, dir_fd=cur))[:300]
                except OSError:
                    pass
            try:
                os.unlink(name, dir_fd=cur)
            except OSError as e:
                problem(f"{shown_path(name)} ({kind}): could not be removed: {type(e).__name__}")
                continue
            rep["removed"] += 1
            rep["by_kind"][kind] = rep["by_kind"].get(kind, 0) + 1
            if row is not None:
                rep["listed"].append(row)
    except OSError as e:
        problem(f"the walk stopped: {type(e).__name__}: {e}")
    finally:
        os.close(cur)
    return rep


def has_only_regular(root):
    """True when everything below `root` is a directory or a regular file with one name (used to verify a copy)."""
    for d, dirs, names in os.walk(root, followlinks=False):
        for n in dirs + names:
            st = os.lstat(os.path.join(d, n))
            if not (stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1)):
                return False
    return True


def main(argv):
    """safe_fs.py clean SESSION_FOLDER...: what the harness does at the end of every session, for a session folder
    whose harness was killed before it got there (no status.json): remove every link, FIFO, socket and device from
    its work/ and tmp/. Prints one JSON line per folder."""
    import json
    if len(argv) < 2 or argv[0] != "clean":
        print(main.__doc__)
        return 2
    for folder in argv[1:]:
        out = {name: remove_specials(os.path.join(folder, name)) for name in ("work", "tmp")}
        print(json.dumps(dict(folder=folder, **out)))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
