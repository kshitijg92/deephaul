"""The sole writer of episode JSONL. Locks are on the published log inode."""
from contextlib import contextmanager
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate

GENESIS = "0" * 64


class CorruptLog(RuntimeError):
    """A complete record or replayed transition disagrees with its contract."""


def _ordinary_canon(value):
    # SHIM(C0): Python's int-to-text limit can reject a legal unbounded action quantity.
    # Keep canon's ordinary float spellings without changing process-wide integer limits.
    try:
        return canon(value)
    except ValueError:
        if type(value) is int:
            return request_canon(value)
        if isinstance(value, dict):
            pairs = (canon(k) + b":" + _ordinary_canon(value[k]) for k in sorted(value))
            return b"{" + b",".join(pairs) + b"}"
        if isinstance(value, list):
            return b"[" + b",".join(map(_ordinary_canon, value)) + b"]"
        raise


def _ordinary_loads(data):
    return json.loads(data, parse_int=lambda token: int(Decimal(token)))


def _encode(record):
    if record["rec"] == "probe":
        return request_canon(record)
    try:
        return _ordinary_canon(record)
    except TypeError:
        # Strict ingress retains fractional Decimals, e.g. a CLI quota percentage.
        # Preserve their exact text in JSONL for reconstruction of the request SHA.
        return request_canon(record)


def seal(fields, previous):
    record = dict(fields, prev=previous)
    data = _encode(record)
    if record["rec"] != "probe":
        data = _ordinary_canon(_ordinary_loads(data))
    record["hash"] = sha256(data).hexdigest()
    validate("log_" + fields["rec"], record)
    return record


def decode(line, previous):
    try:
        if not line.endswith(b"\n"):
            raise ValueError("unterminated record")
        exact = strict_loads(line)
        validate("log", exact)
        record = exact.copy()
        if exact["rec"] != "probe":
            # Preserve e.g. 1.0 vs 1 for the ordinary Python canon hash.
            record = _ordinary_loads(line)
        digest = record.pop("hash")
        if record["prev"] != previous or sha256(_encode(record)).hexdigest() != digest:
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
            out.write(_encode(record) + b"\n")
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
    file.write(_encode(record) + b"\n")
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
