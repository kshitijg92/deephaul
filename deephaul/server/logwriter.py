"""The sole writer of episode JSONL. Locks are on the published log inode."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

from deephaul.core.canon import log_record_canon, log_record_hash, ordinary_loads, strict_loads
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate

GENESIS = "0" * 64


class CorruptLog(RuntimeError):
    """A complete record or replayed transition disagrees with its contract."""


def seal(fields, previous):
    record = dict(fields, prev=previous)
    record["hash"] = log_record_hash(record)
    validate("log_" + fields["rec"], record)
    return record


def decode(line, previous):
    try:
        if not line.endswith(b"\n"):
            raise ValueError("unterminated record")
        exact = strict_loads(line)
        validate("log", exact)
        # Hash ordinary rows with their stored float spellings, then replay the exact values.
        chain_record = exact if exact["rec"] == "probe" else ordinary_loads(line)
        if exact["prev"] != previous or log_record_hash(chain_record) != exact["hash"]:
            raise ValueError("chain mismatch")
        return exact
    except (ValueError, KeyError, TypeError, SchemaError, RecursionError) as exc:
        raise CorruptLog("invalid complete episode record") from exc


@contextmanager
def directory_lock(path: Path):
    # Registered runs already have a directory; interactive startup may have to
    # create the runs root too. Persist each newly created directory entry.
    ancestors = []
    parent = path.parent
    while not parent.exists():
        ancestors.append(parent.parent)
        parent = parent.parent
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.fsync(fd)  # a previous process may have exited just after linking a header
        for ancestor in [*reversed(ancestors), path.parent]:
            parent_fd = os.open(ancestor, os.O_DIRECTORY | os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        yield fd
    finally:
        os.close(fd)


def publish(path, directory_fd, header):
    """Called under the directory lock. Publish an entire durable header at once."""
    record = seal(header, GENESIS)
    staging = path.parent / ".episode-header.tmp"
    # A crash between link and unlink leaves two names for a *published* inode.
    staging.unlink(missing_ok=True)
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(log_record_canon(record) + b"\n")
            size = out.tell()
            out.flush()
            os.fsync(out.fileno())
        os.link(staging, path)  # exclusive publication, never replaces an episode
    finally:
        staging.unlink(missing_ok=True)
    os.fsync(directory_fd)
    return record, size


@contextmanager
def writer(path):
    with path.open("r+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield file


def append(file, fields, previous):
    record = seal(fields, previous)
    file.seek(0, os.SEEK_END)
    file.write(log_record_canon(record) + b"\n")
    file.flush()
    os.fsync(file.fileno())
    return record


def records(file):
    """Read a locked log, validating each complete line before dropping a torn tail."""
    file.seek(0)
    previous = GENESIS
    for line in file:
        if not line.endswith(b"\n"):
            file.truncate(file.tell() - len(line))
            file.seek(0, os.SEEK_END)
            break
        record = decode(line, previous)
        previous = record["hash"]
        yield record
    # Recovery may have found a complete write left by a crash before fsync.
    os.fsync(file.fileno())
