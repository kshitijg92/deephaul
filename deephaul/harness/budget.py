"""Run-local, fsynced invocation accounting. The journal is the sole spend authority."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fcntl import LOCK_EX, flock
from hashlib import sha256
import os
from pathlib import Path
from tempfile import mkstemp
from threading import RLock

from deephaul.core.canon import request_canon, strict_loads
from deephaul.schemas.validate import validate


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def utc(value: datetime) -> str:
    if value.utcoffset() != timedelta(0):
        raise ValueError("UTC clock required")
    return value.isoformat().replace("+00:00", "Z")


def instant(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def directory(path):
    if not path.exists():
        directory(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)
        sync_dir(path.parent)


def atomic_write(path: Path, data: bytes):
    directory(path.parent)
    fd, temp = mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)


def retire(path):
    path.unlink(missing_ok=True)
    sync_dir(path.parent)


@contextmanager
def locked(path):
    directory(path.parent)
    with path.open("ab") as f:
        flock(f, LOCK_EX)
        yield


def store_blob(root, data):
    key = digest(data)
    path = root / "blobs" / key
    if path.exists():
        read_blob(root, key, len(data))
    else:
        atomic_write(path, data)
    return key


def read_blob(root, key, size=None):
    data = (root / "blobs" / key).read_bytes()
    if digest(data) != key or (size is not None and len(data) != size):
        raise ValueError("corrupt invocation blob")
    return data


class StageBBudget:
    def __init__(self):
        self._spent = Counter()

    def remaining(self, *, model=None, seed=None, probe=False):
        if type(probe) is not bool:
            raise ValueError("invalid probe flag")
        if model is None and seed is None and not probe:
            limit = 108
        elif type(model) is int and model in (0, 1) and type(seed) is int and seed in range(26):
            limit = 21 if probe else 400
        else:
            raise ValueError("invalid registered pair")
        return limit - self._spent[model, seed, probe]

    def reserve(self, *, model=None, seed=None, calls=1, probe=False) -> bool:
        if type(calls) is not int or calls < 1:
            raise ValueError("invalid reservation")
        if calls > self.remaining(model=model, seed=seed, probe=probe):
            return False
        self._spent[model, seed, probe] += calls
        return True

    @property
    def total(self):
        return self._spent.total()


class PreflightBudget:
    def __init__(self):
        self.total = 0

    def remaining(self):
        return 400 - self.total

    def reserve(self, *, calls=1):
        if type(calls) is not int or calls < 1:
            raise ValueError("invalid preflight reservation")
        if calls > self.remaining():
            return False
        self.total += calls
        return True


WINDOWS = {"five_hour": timedelta(hours=5), "seven_day": timedelta(days=7)}


def quota_reset(quota, costs, now, outstanding=0):
    """Check the next launch against every measured account window."""
    pauses = []
    for name in WINDOWS:
        window = (quota or {}).get(name)
        if window is None:
            continue
        reset = instant(window["reset_utc"]) if window["reset_utc"] else now + timedelta(hours=1)
        if reset > now and Decimal(str(window["used_pct"])) + (outstanding + 1) * Decimal(str(costs[name])) > 85:
            pauses.append(reset)
    return max(pauses, default=None)


def projected_duration(calls, quota, costs, now, outstanding=0):
    """Earliest last grant with the measured window costs for one allocated account."""
    waits = [timedelta(0)]
    for name, price in costs.items():
        cost = Decimal(str(price))
        if cost <= 0 or cost > 85:
            raise ValueError("quota cost must be measured")
        window = (quota or {}).get(name)
        reset = instant(window["reset_utc"]) if window and window["reset_utc"] else now + WINDOWS[name]
        used = Decimal(str(window["used_pct"])) if window and reset > now else 0
        if reset <= now:
            reset += (1 + (now - reset) // WINDOWS[name]) * WINDOWS[name]
        left = max(0, int((85 - used) // cost))
        remaining = calls + outstanding - left
        if remaining > 0:
            capacity = int(85 // cost)
            waits.append(max(timedelta(0), reset - now) + ((remaining-1)//capacity) * WINDOWS[name])
    if calls and not costs:
        raise ValueError("missing quota calibration")
    return max(waits)


def interrupted(reserve):
    attempt = {k: reserve[k] for k in ("invocation_id", "attempt", "user_sha", "reservation")}
    attempt.update(outcome="interrupted", error="interrupted", **dict.fromkeys(
        ("started_utc", "model_reported", "exit_code", "stdout_sha", "tokens", "latency_ms")))
    return dict(rec="finish", invocation_id=reserve["invocation_id"], attempt=attempt,
                **dict.fromkeys(("system_bytes", "user_bytes", "delivered_system_sha",
                                 "delivered_user_sha", "evidence_sha")))


class QuotaPause(Exception):
    def __init__(self, until):
        self.until = until
        super().__init__(utc(until))


class InvocationJournal:
    """Independent workers tail the journal under flock. Job locks cover launch through delivery."""
    def __init__(self, root, *, vendors=("claude", "codex"), pairs=None, initial_quota=None):
        self.root = Path(root)
        directory(self.root)
        self.path = self.root / "invocations.jsonl"
        self.vendors = tuple(vendors)
        self.pairs = pairs or {}
        self.offset = 0
        self._mutex = RLock()
        self.stage_b = StageBBudget()
        self.preflight = PreflightBudget()
        self.grants = {}
        self.finishes = {}
        self.requests = defaultdict(list)
        self.first_b = None
        self.account_quota = dict(initial_quota or {})
        self.outstanding = Counter()
        self.counts = Counter()
        with self.transaction():
            pass

    def _pair(self, row):
        if row["job_id"] in self.pairs:
            return self.pairs[row["job_id"]]
        ref = row["seed_ref"] or ""
        if not ref.startswith("heldout:H"):
            raise ValueError("unregistered stage B slot")
        return self.vendors.index(row["vendor"]), int(ref[9:])

    def _funding(self, row):
        grant = row["reservation"]
        if grant == "preflight":
            return self.preflight, {}
        if grant == "shared":
            return self.stage_b, {}
        model, seed = self._pair(row)
        return self.stage_b, dict(model=model, seed=seed, probe=grant == "probe")

    def _index(self, row):
        n = row["invocation_id"]
        if row["rec"] == "reserve":
            budget, slot = self._funding(row)
            if n != len(self.grants) + 1 or not budget.reserve(**slot):
                raise ValueError("invalid reservation sequence or exhausted class")
            self.grants[n] = row
            self.counts[row["reservation"]] += 1
            self.outstanding[row["vendor"], row["account"]] += 1
            self.requests[row["job_id"], row["purpose"], row["i"]].append(n)
            if self.first_b is None and row["reservation"] != "preflight":
                self.first_b = instant(row["reserved_utc"])
        else:
            grant = self.grants[n]
            a = row["attempt"]
            if n in self.finishes or any(a[k] != grant[k] for k in ("invocation_id", "attempt", "reservation", "user_sha")):
                raise ValueError("invalid invocation finish linkage")
            self.finishes[n] = row
            key = grant["vendor"], grant["account"]
            self.outstanding[key] -= 1
            if row["evidence_sha"]:
                data = read_blob(self.root, row["evidence_sha"])
                try:
                    evidence = strict_loads(data)
                except ValueError:  # An opaque sanitized evidence blob is also valid.
                    evidence = None
                if isinstance(evidence, dict) and (evidence.get("quota") or evidence.get("paused_until")):
                    previous = self.account_quota.get(key, {})
                    windows = dict(previous.get("quota") or {})
                    for name, window in (evidence.get("quota") or {}).items():
                        if window is not None:
                            windows[name] = window
                    pauses = [x["paused_until"] for x in (previous, evidence) if x.get("paused_until")]
                    self.account_quota[key] = dict(evidence, quota=windows,
                        paused_until=max(pauses, key=instant) if pauses else None)

    @contextmanager
    def transaction(self):
        with self._mutex, locked(self.root / ".invocations.lock"):
            created = not self.path.exists()
            with self.path.open("a+b") as stream:
                if created:
                    sync_dir(self.root)
                stream.seek(self.offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.truncate(self.offset)
                        stream.flush()
                        os.fsync(stream.fileno())
                        break
                    row = strict_loads(line)
                    validate("invocation_record", row)
                    self._index(row)
                    self.offset += len(line)
                yield stream

    def _append(self, stream, row):
        data = request_canon(row) + b"\n"
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        self._index(row)
        self.offset += len(data)

    def reserve(self, *, now, purpose, vendor, account, job_id=None, seed_ref=None, i=None,
                system_sha=None, user_sha=None, preflight=False, costs=None, before_grant=None):
        """Returns the fsynced grant, None on exhaustion, or suspends before spending."""
        with self.transaction() as stream:
            linked = purpose in ("step", "probe")
            previous = self.requests[job_id, purpose, i] if linked else []
            grant = "preflight" if preflight or purpose in (
                "canary", "smoke", "positive_control", "quota_calibration") else "shared"
            if linked and preflight and (seed_ref or "").startswith("heldout:"):
                raise ValueError("held-out pair cannot use preflight funding")
            if not preflight and linked and not previous:
                grant = "action" if purpose == "step" else "probe"
            if grant != "preflight" and self.first_b and now >= self.first_b + timedelta(days=84):
                return None
            key = vendor, account
            evidence = self.account_quota.get(key, {})
            until = evidence.get("paused_until")
            if until and instant(until) > now:
                raise QuotaPause(instant(until))
            if costs:
                windows = dict(evidence.get("quota") or {})
                for name, window in windows.items():
                    if window and not window["reset_utc"]:
                        observed = instant(evidence["finished_utc"])
                        windows[name] = dict(window, reset_utc=utc(observed + timedelta(hours=1)))
                reset = quota_reset(windows, costs, now, self.outstanding[key])
                if reset:
                    raise QuotaPause(reset)
            row = dict(rec="reserve", invocation_id=len(self.grants)+1, reserved_utc=utc(now),
                       reservation=grant, purpose=purpose, vendor=vendor, account=account,
                       job_id=job_id, seed_ref=seed_ref, i=i, attempt=len(previous)+1,
                       system_sha=system_sha, user_sha=user_sha)
            validate("invocation_record", row)
            budget, slot = self._funding(row)
            if not budget.remaining(**slot):
                return None
            if before_grant is not None:
                before_grant(row["invocation_id"])
            self._append(stream, row)
            return row

    def finish(self, row):
        validate("invocation_record", row)
        if row["rec"] != "finish":
            raise ValueError("finish record required")
        with self.transaction() as stream:
            existing = self.finishes.get(row["invocation_id"])
            if existing is not None:
                if request_canon(existing) != request_canon(row):
                    raise ValueError("conflicting finish")
                return
            for part in ("system", "user"):
                sha = row[f"delivered_{part}_sha"]
                length = row[f"{part}_bytes"]
                if (sha is None) != (length is None):
                    raise ValueError("missing delivery digest or length")
                if sha is not None:
                    read_blob(self.root, sha, length)
            grant = self.grants[row["invocation_id"]]
            if any(row["attempt"][k] != grant[k] for k in ("invocation_id", "attempt", "reservation", "user_sha")):
                raise ValueError("finish differs from grant")
            if row["evidence_sha"]:
                read_blob(self.root, row["evidence_sha"])
            self._append(stream, row)

    def completion(self, grant, result, started, finished):
        attempt = {k:grant[k] for k in ("invocation_id", "attempt", "reservation", "user_sha")}
        attempt.update(started_utc=utc(started), model_reported=result.model_reported, outcome=result.outcome,
                       exit_code=result.exit_code, error=None if result.outcome == "ok" else result.outcome,
                       stdout_sha=result.stdout_sha, tokens=result.tokens, latency_ms=result.latency_ms)
        evidence = finish_evidence(result, finished)
        row = dict(rec="finish", invocation_id=grant["invocation_id"], attempt=attempt,
                   evidence_sha=store_blob(self.root, request_canon(evidence)))
        for part, data in (("system", result.delivered_system), ("user", result.delivered_user)):
            row[part+"_bytes"] = None if data is None else len(data)
            row["delivered_"+part+"_sha"] = None if data is None else store_blob(self.root, data)
        return row

    def recover_controls(self):
        """Fence every standalone worker while recovering interrupted standalone grants."""
        with locked(self.root / "locks" / "standalone"):
            self._recover_controls_locked()

    def _recover_controls_locked(self):
        with self.transaction():
            open_ids = [n for n, grant in self.grants.items()
                        if grant["purpose"] not in ("step", "probe") and (
                            n not in self.finishes or (self.root / "pending" / f"inv-{n}.json").exists())]
        for n in open_ids:
            path = self.root / "pending" / f"inv-{n}.json"
            if path.exists():
                spool = strict_loads(path.read_bytes())
                validate("completion_spool", spool)
                if spool["finish"]["invocation_id"] != n or spool["accepted"] is not None:
                    raise ValueError("invalid standalone completion")
                self.finish(spool["finish"])
                retire(path)
            else:
                self.finish(interrupted(self.grants[n]))

    def control(self, *, now, purpose, vendor, account, system, user, invoke, preflight=False, costs=None):
        """Run one injected control under its grant. Return None when no launch was funded."""
        if purpose in ("step", "probe"):
            raise ValueError("episode invocation requires the step loop")
        with locked(self.root / "locks" / "standalone"):
            self._recover_controls_locked()
            parts = dict(system=system, user=user)
            intended = {k+"_sha": store_blob(self.root, v) if v is not None else None for k, v in parts.items()}
            grant = self.reserve(now=now(), purpose=purpose, vendor=vendor, account=account,
                                 preflight=preflight, costs=costs, **intended)
            if grant is None:
                return None
            started = now()
            result = invoke(system, user)
            finish = self.completion(grant, result, started, now())
            spool = dict(finish=finish, accepted=None)
            validate("completion_spool", spool)
            path = self.root / "pending" / f"inv-{grant['invocation_id']}.json"
            atomic_write(path, request_canon(spool))
            self.finish(finish)
            retire(path)
            return result


def finish_evidence(result, now):
    evidence = dict(result.evidence, outcome=result.outcome, quota=result.quota,
                    cred_rewritten=result.cred_rewritten, finished_utc=utc(now))
    if result.outcome == "quota":
        reset = evidence.get("refusal_reset_utc")
        windows = [instant(w["reset_utc"]) for w in (result.quota or {}).values()
                   if w and w["reset_utc"] and instant(w["reset_utc"]) > now]
        until = instant(reset) if reset else max(windows, default=now + timedelta(hours=1))
        evidence["paused_until"] = utc(until)
    return evidence
