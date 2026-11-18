"""Exhaustive E-011 certificates for registered tiny openings.

Pass a backend explicitly in fixture tests. Production solve() binds the
engine lazily. Use evidence_run(run_dir, fixtures={name: state_hash, ...}) to
select the registered run and its frozen openings. Without this context,
DEEPHAUL_RUN_DIR selects the run directory (default runs/exact-tiny), and
the C0 cases and spares supply the names. Reports and completed tables are
canonical JSON under the run directory's evidence/x1/.
"""
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from math import isfinite
from os import environ, replace as atomic_replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time

from deephaul.core import constants as C
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.core.state import GameState, SolverBackend
from deephaul.core.types import Action, BITS, ITEMS, LINES, ORE_GLYPHS
from deephaul.testing.fixtures import tiny_world_cases, tiny_world_spares

_RUN = ContextVar("exact_evidence_run", default=(None, None))
_IDLE = dict(mode="idle", start=None, prefix="", remaining=0)
# SHIM(C0): test_delta_interfaces registers this synthetic opening only in
# its test body. It has no descriptor among the 40 cases or eight spares.
_CONTROL_NAMES = {"sha256:9be99f6052d1f0f3a61e3096ec70410f729648285e3171f1e8ba3b168d4547dc": "one-call"}


@contextmanager
def evidence_run(run_dir: Path, *, fixtures: Mapping[str, str] | None = None):
    """Bind run-local publication and optional name → opening commitments."""
    by_hash = None
    if fixtures is not None:
        by_hash = {commitment: name for name, commitment in fixtures.items()}
        if len(by_hash) != len(fixtures) or any(not isinstance(name, str) or not name for name in fixtures):
            raise ValueError("expected unique fixture commitments and nonempty names")
    token = _RUN.set((Path(run_dir), by_hash))
    try:
        yield
    finally:
        _RUN.reset(token)


def _fixture_name(commitment, backend, by_hash):
    if by_hash is not None:
        if commitment in by_hash:
            return by_hash[commitment]
    else:
        if commitment in _CONTROL_NAMES:
            return _CONTROL_NAMES[commitment]
        for load in (tiny_world_cases, tiny_world_spares):
            for name, state in load(backend=backend):
                if state_hash(state) == commitment:
                    return name
    raise ValueError(f"unregistered tiny opening {commitment}")


def _buy_actions(state, profile):
    rig = state.rig
    for name, tier, prices in zip(LINES, rig.tiers, profile.tier_price):
        if tier + 1 < len(prices) and 0 <= prices[tier + 1] <= rig.credits:
            yield {"type": "buy", "item": name}
    for index, (name, price) in enumerate(zip(BITS, profile.bit_price)):
        if rig.bits_owned & (1 << index):
            if index != rig.bit_active:
                yield {"type": "switch_bit", "bit": name}
        elif index and 0 <= price <= rig.credits:
            yield {"type": "buy", "item": name}
    for item, count, limit, price in zip(ITEMS, rig.items, profile.item_max, profile.item_price):
        for quantity in range(1, limit - count + 1):
            if price < 0 or quantity * price > rig.credits:
                break
            yield {"type": "buy", "item": item, **({"qty": quantity} if quantity > 1 else {})}
    tank, hull = profile.tier_value[:2]
    for item, missing, affordable in (
        ("refuel", tank[rig.tiers[0]] - rig.fuel, rig.credits * C.REFUEL_FU_PER_CREDIT),
        ("repair", hull[rig.tiers[1]] - rig.hull, rig.credits // C.REPAIR_CREDITS_PER_HP),
    ):
        for quantity in range(1, min(affordable, missing) + 1):
            yield {"type": "buy", "item": item, **({"qty": quantity} if quantity < missing else {})}


def _actions(state: GameState) -> Iterator[Action]:
    """Nonmovement candidates. The backend decides admission and all effects."""
    rig = state.rig
    profile = C.profile(state.config.profile)
    at_base = rig.y == 0 and profile.base_x[0] <= rig.x <= profile.base_x[1]
    yield {"type": "end_run"}
    yield {"type": "scan"}
    if at_base:
        yield from _buy_actions(state, profile)
    for name, count in zip(ITEMS, rig.items):
        if count:
            if name == "charge":
                for direction in C.DIRECTION_OFFSETS:
                    yield {"type": "use", "item": name, "dir": direction}
            else:
                yield {"type": "use", "item": name}
    for counts in product(*(range(n + 1) for n in rig.cargo)):
        if any(counts):
            items = {g: n for g, n in zip(ORE_GLYPHS, counts) if n}
            yield {"type": "jettison", "items": items}
            if at_base:
                yield {"type": "sell"} if counts == rig.cargo else {"type": "sell", "items": items}


@dataclass(slots=True)
class _Label:
    state: GameState
    start: '_Label | None' = None
    prefix: str = ""
    # Canonical bytes of completed actions only. Equal keys have equal call
    # counts, so comparing these tuples orders tied paths as canon(actions).
    actions: tuple[bytes, ...] = ()
    edges: list = field(default_factory=list)

    def key(self):
        batch = _IDLE if self.start is None else dict(
            mode="open", start=state_record(self.start.state), prefix=self.prefix,
            remaining=C.MOVES_MAX - len(self.prefix))
        return dict(state=state_record(self.state), batch=batch)


def _closed(label, action, backend):
    start = label.start or label
    after, reply = backend.step(start.state, action)
    if reply["ok"]:
        return _Label(after, actions=start.actions + (canon(action),))
    return None


def _uninterrupted(after, events, refusal, length):
    return (refusal is None and after.outcome == "running" and after.tick < after.config.tick_budget
            and after.config.action_set != "primitive" and length < C.MOVES_MAX
            and all(e["e"] not in ("gas", "cave") for e in events))


def _movement(label, backend):
    opening = label.start or label
    before = label.state
    if label.start is None:
        before = replace(before, calls=before.calls + 1, invalid_streak=0)
    else:
        yield {"kind": "close"}, _closed(label, {"type": "moves", "seq": label.prefix}, backend)
    for direction in C.DIRECTION_OFFSETS:
        seq = label.prefix + direction
        after, events, refusal = backend.primitive_step(before, direction)
        if _uninterrupted(after, events, refusal, len(seq)):
            successor = _Label(after, opening, seq, opening.actions)
        else:
            successor = _closed(label, {"type": "moves", "seq": seq}, backend)
        yield {"kind": "extend", "dir": direction}, successor


def _successors(label, backend, check_cpu):
    for choice, successor in _movement(label, backend):
        # Even an immediately refused direction closes through the valid moves
        # action. A schema/ABI failure here cannot certify an omitted edge.
        if successor is None:
            raise ValueError("backend rejected a schema-valid move batch")
        yield choice, successor
    if label.start is None:
        for action in _actions(label.state):
            check_cpu()
            successor = _closed(label, action, backend)
            if successor is not None:
                yield {"kind": "act", "action": action}, successor


class _Cap(Exception):
    pass


class _Search:
    def __init__(self, backend, label_cap, deadline):
        self.backend = backend
        self.label_cap = label_cap
        self.deadline = deadline
        self.labels = {}
        self.fewest_calls = {}
        self.queue = []
        self.best_rank = None
        self.witness = None
        self.optimum = None
        self.expanded = 0
        self.successors = 0
        self.open_count = 0
        self.probed_depth = {}

    def count_open_prefixes(self, s):
        """Count distinct open keys in a single batch before materializing their rows.

        A fixed start and direction string determine the entire primitive trace.
        At equal length, strings with identical complete engine state thus have
        the same outgoing directions. Each accepted direction appends one letter
        to each distinct string; no two such edges can generate the same prefix.
        Count that multiplicity exactly. Never merge these prefixes in a proof.
        """
        room = self.label_cap - len(self.labels)
        depth = min(C.MOVES_MAX - 1, s.config.tick_budget - s.tick - 1, s.rig.fuel)
        pos = (s.rig.x, s.rig.y)
        # This optional count can only help when one batch might fill the cap.
        # Retry at a location with a longer horizon (e.g. after buying fuel).
        if (s.config.action_set == "primitive" or depth <= self.probed_depth.get(pos, 0)
                or (4 ** (depth + 1) - 4) // 3 <= room):
            return
        self.probed_depth[pos] = depth
        layer = [(replace(s, calls=s.calls + 1, invalid_streak=0), 1)]
        for length in range(1, depth + 1):
            following = {}
            for before, count in layer:
                for direction in C.DIRECTION_OFFSETS:
                    self.check_cpu()
                    after, events, refusal = self.backend.primitive_step(before, direction)
                    if not _uninterrupted(after, events, refusal, length):
                        continue
                    if self.open_count + count > room:
                        self.open_count = room
                        raise _Cap("label_cap")
                    self.open_count += count
                    key = canon(state_record(after))
                    prior = following.get(key)
                    following[key] = (after, count + (prior[1] if prior else 0))
            if not following:
                break
            layer = following.values()
        # Ordinary expansion records these exact edges, including edges of
        # different prefixes which share all their physical fields.
        self.open_count = 0

    def check_cpu(self):
        if process_time() >= self.deadline:
            raise _Cap("label_cap" if len(self.labels) + self.open_count >= self.label_cap else "cpu_cap")

    def insert(self, label):
        key = label.key()
        ident = sha256(canon(key)).hexdigest()
        existing = self.labels.get(ident)
        if existing is not None:
            if label.actions < existing.actions:
                existing.actions = label.actions
            return ident, None

        s = label.state
        if label.start is None and s.outcome == "running":
            # Only remove an idle label when *every* field except calls is
            # identical. The kept path can replay every arriving suffix with
            # strictly fewer calls, including the same tick refusals and falls.
            equivalent = sha256(canon(key["state"] | {"calls": 0})).digest()
            previous = self.fewest_calls.get(equivalent)
            if previous is not None and previous[0] < s.calls:
                return ident, previous[1]
            self.fewest_calls[equivalent] = s.calls, ident
        if len(self.labels) >= self.label_cap:
            raise _Cap("label_cap")
        self.labels[ident] = label
        # A voluntary close can preserve both tick and calls. Process open
        # labels first at that pair so all tied incoming paths precede a pop.
        heappush(self.queue, (s.tick, s.calls, label.start is None, ident))
        return ident, None

    def run(self, initial):
        root, _ = self.insert(_Label(initial))
        while self.queue:
            self.check_cpu()
            *_, ident = heappop(self.queue)
            label = self.labels[ident]
            s = label.state
            if s.outcome == "arrived":
                haul = self.backend.haul(s)
                objective = (s.tick, -haul) if s.config.mode == "sprint" else (-haul, s.tick)
                rank = (*objective, s.calls, label.actions)
                if self.best_rank is None or rank < self.best_rank:
                    self.best_rank, self.witness, self.optimum = rank, label.actions, haul
            elif s.outcome == "running":
                if label.start is None:
                    self.count_open_prefixes(s)
                for choice, successor in _successors(label, self.backend, self.check_cpu):
                    target, kept = self.insert(successor)
                    label.edges.append(dict(choice=choice, successor=target, dominated_by=kept))
                    self.successors += 1
                    self.check_cpu()
                label.edges.sort(key=lambda edge: canon(edge["choice"]))
                self.expanded += 1
        return root

    def table_bytes(self, name, initial_hash, root):
        # Stream the rows in canon() order to avoid a second full table in RAM.
        header = canon(dict(fixture=name, initial_state_hash=initial_hash, root=root))
        yield header[:-1] + b',"rows":['
        for i, ident in enumerate(sorted(self.labels)):
            self.check_cpu()
            label = self.labels[ident]
            if i:
                yield b","
            yield canon(dict(id=ident, key=label.key(), edges=label.edges))
        yield b"]}"


def _publish(directory, chunks, before_publish=None):
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    stream = NamedTemporaryFile(dir=directory, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            for chunk in chunks:
                stream.write(chunk)
                digest.update(chunk)
        if before_publish is not None:
            before_publish()
        address = digest.hexdigest()
        atomic_replace(staged, directory / (address + ".json"))
        return address
    finally:
        staged.unlink(missing_ok=True)


def solve_with_backend(initial: GameState, *, backend: SolverBackend, label_cap=2000000, cpu_cap_s=120) -> dict:
    """Return the closed ExactReport and publish its content-addressed evidence."""
    started = process_time()
    if type(label_cap) is not int or label_cap < 0 or not isfinite(cpu_cap_s) or cpu_cap_s < 0:
        raise ValueError("expected nonnegative label and finite CPU caps")
    run_dir, registrations = _RUN.get()
    directory = (run_dir or Path(environ.get("DEEPHAUL_RUN_DIR", "runs/exact-tiny"))) / "evidence" / "x1"
    commitment = state_hash(initial)
    config_hash = sha256(canon(asdict(initial.config))).hexdigest()
    code_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    name = _fixture_name(commitment, backend, registrations)
    search = _Search(backend, label_cap, started + cpu_cap_s)
    table_sha = reason = witness = optimum = None
    try:
        root = search.run(initial)
        if search.witness is not None:
            witness = [json.loads(a) for a in search.witness]
            optimum = search.optimum
        table_sha = _publish(directory, search.table_bytes(name, commitment, root), search.check_cpu)
        status = "NO_ARRIVAL" if witness is None else "OPTIMAL"
    except _Cap as cap:
        reason, = cap.args
        witness = optimum = None
        status = "UNKNOWN"
    report = dict(fixture=name, initial_state_hash=commitment, config_hash=config_hash,
                  code_hash=code_hash, status=status, optimum=optimum,
                  witness_actions=witness, labels_sha=table_sha, unique_labels=len(search.labels) + search.open_count,
                  expanded_labels=search.expanded, successor_count=search.successors + search.open_count,
                  cpu_s=process_time() - started, cap_reason=reason)
    _publish(directory, (canon(report),))
    return report


def solve(initial: GameState, *, label_cap=2000000, cpu_cap_s=120) -> dict:
    """Solve a registered opening using the production engine."""
    from deephaul.core import engine

    return solve_with_backend(initial, backend=engine, label_cap=label_cap, cpu_cap_s=cpu_cap_s)
