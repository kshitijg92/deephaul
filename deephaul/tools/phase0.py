"""Offline phase 0, steps 3–5. Run with python -m deephaul.tools.phase0 --help.

Use the same --run-dir as the dev cold run. Full tuning consumes manifests/dev.json.
For convergence, --dev-evidence names seedsets' content-addressed step-1 evidence
index (or put its {path,sha256} at phase0/dev-evidence.json). A reduced tuning
panel can use a fresh directory. Only a full tuning panel can feed checking.

B3's optional --bundle-factory FILE exports build(path, *, rung, cadence, singleton)
and returns an H3 Bundle or its root. rung is zero-based, cadence is an integer,
"never", or None for VOI. The singleton deployment accepts the trusted grant.
Checking takes B3's withheld calibration rows and offline-controls boolean as JSON
files (--calibration and --offline-controls, default phase0/{calibration,offline-controls}.json).
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing, contextmanager
from copy import copy, deepcopy
import ctypes
from dataclasses import asdict, dataclass
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import signal
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from deephaul.core import engine
from deephaul.core.canon import canon, ordinary_loads
from deephaul.core.rng import seed_commitment
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.harness import probes, run
from deephaul.harness.budget import atomic_write, locked
from deephaul.harness.bundle import build_bundle, bundle_digest, check_import_closure
from deephaul.killtest import a7, certify
from deephaul.tools import check_frp, seedsets as s
from deephaul.tools.build_dh_api import build as build_api

ROOT = s.PACKAGE.parent
TREES = tuple("deephaul/" + name for name in ("planners/a", "planners/b", "agents", "baselines", "core"))
COMMANDS = ("tune-expert", "frp-ladder", "frp-cadence", "checking")
CADENCES = (24, 48, 72, 96, 144, "never")
TUNING = tuple(range(64))
CHECKING = tuple(range(64, 128))


def read(path):
    return ordinary_loads(path.read_bytes())


def write(path, value):
    atomic_write(path, canon(value))


def revision(*, check_clean=True):
    args = ["HEAD", *("HEAD:" + path for path in TREES)]
    head, *trees = subprocess.check_output(["git", "rev-parse", *args], cwd=ROOT, text=True).splitlines()
    if check_clean and subprocess.check_output(["git", "status", "--porcelain", "--", *TREES], cwd=ROOT):
        raise ValueError("uncommitted changes in a frozen planner, agent, baseline or core tree")
    return dict(head=head, trees=dict(zip(TREES, trees, strict=True)))


def cpu_ns():
    times = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return round(1e9 * sum(t.ru_utime + t.ru_stime for t in times))


class Journal:
    """One atomic SQLite transaction per finished work item, including its replay links."""
    def __init__(self, root, command):
        self.root = root
        self.path = root / "phase0" / command
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest = self.path / "manifest.json"
        self.db = self.path / "checkpoints.sqlite"
        with closing(self.connect()) as db:
            db.execute("CREATE TABLE IF NOT EXISTS done (id TEXT PRIMARY KEY, value BLOB, cpu_ns INTEGER)")
        self.start_cpu = cpu_ns()
        self.past_cpu = self.accounted_cpu()
        self.pinned = False

    def connect(self):
        return sqlite3.connect(self.db, timeout=60)

    def start(self, contract):
        if self.manifest.exists():
            old = read(self.manifest)
            if old["pinned"] and old["contract"] != contract:
                raise ValueError(f"{self.path.name} inputs changed since checkpoint; use a new run")
        self.pinned = True
        self.record(contract, "running")

    def record(self, contract, state, **extra):
        done, cpu = self.usage()
        write(self.manifest, dict(contract=contract, state=state, pinned=self.pinned, checkpoints=done,
                                  cpu_ns=self.past_cpu + cpu_ns() - self.start_cpu, checkpoint_cpu_ns=cpu,
                                  cpu_affinity=sorted(os.sched_getaffinity(0)), **extra))

    def accounted_cpu(self):
        m = read(self.manifest) if self.manifest.exists() else {}
        # Completed workers commit their own CPU before the parent acknowledges them.
        return m.get("cpu_ns", 0) + self.usage()[1] - m.get("checkpoint_cpu_ns", 0)

    def usage(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT count(*), coalesce(sum(cpu_ns),0) FROM done").fetchone()

    def items(self, prefix):
        with closing(self.connect()) as db:
            return {k: ordinary_loads(v) for k, v in db.execute(
                "SELECT id,value FROM done WHERE id LIKE ? ORDER BY id", (prefix + "%",))}

    def once(self, key, perform, *, nested=False):
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM done WHERE id=?", (key,)).fetchone()
            if row:
                return ordinary_loads(row[0])
            start = cpu_ns()
            prior = self.usage()[1] if nested else 0
            value = perform()
            elapsed = cpu_ns() - start
            if nested:
                elapsed -= self.usage()[1] - prior
            with db:
                db.execute("INSERT INTO done VALUES (?,?,?)", (key, canon(value), max(0, elapsed)))
            return value


def dev_manifest(root, slots):
    path = root / "manifests/dev.json"
    if path.exists():
        snapshot = read(path)
        rows = certify.checked_seeds(snapshot)
        if snapshot["salt_commitment"] is not None or [r["logical_ref"] for r in rows] != [
                f"dev:{i:03}" for i in range(128)]:
            raise ValueError("expected step-1 dev membership")
        return snapshot
    if tuple(slots) in (TUNING, CHECKING):
        raise ValueError("missing step-1 manifests/dev.json")
    # A subset smoke has its own explicit membership. Do not admit unrequested seeds.
    rows = [dict(logical_ref=f"dev:{i:03}", source_index=i, seed_commitment=seed_commitment(i),
                 world_attempt=engine.generate_world(i, engine.make_config()).attempt) for i in slots]
    return dict(rows=rows, membership_sha=s.digest(canon([list(r.values()) for r in rows])), salt_commitment=None)


@contextmanager
def public_api(root):
    path = root / "phase0/runtime"
    build_api(path)
    def owned(name):
        return (name == "dh_api" or name.startswith("dh_api.")
                or name in ("deephaul.agents.expert", "deephaul.agents.expert_helpers"))
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if owned(k)}
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path.remove(str(path))
        for k in list(sys.modules):
            if owned(k):
                del sys.modules[k]
        sys.modules.update(saved)


def forecasts(obs, payload):
    from deephaul.agents.expert import expert_forecast
    return probes.prior_forecast(obs, payload), expert_forecast(obs, payload)


def fixture_gate():
    path = ROOT / "tests/B2/test_expert_golden.py"
    names = ("full_resources_at_reset_no_refuel_loop", "full_hold_beside_valuable_ore_returns",
             "low_reserve_with_profitable_target_returns", "endgame_trigger_underground_returns_then_procures",
             "refused_target_is_invalidated_not_retried")
    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "fixtures.xml"
        result = subprocess.run(["taskset", "-c", ",".join(map(str, sorted(os.sched_getaffinity(0)))),
                                 sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                 "--runxfail", "--junitxml", str(report),
                                 *(f"{path}::test_fixture_{n}" for n in names)], cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise ValueError("B2 policy fixtures must pass before tuning:\n" + result.stdout + result.stderr)
        cases = ElementTree.parse(report).findall(".//testcase")
        if any(c.find("skipped") is not None for c in cases) or {c.get("name").split("[")[0] for c in cases} != {
                "test_fixture_" + n for n in names}:
            raise ValueError("missing or skipped B2 policy fixture")
    return dict(fixtures=list(names), passed=len(cases))


def expert_grid():
    from deephaul.agents.expert import load_configs
    grid = load_configs()["grid"]
    if [r["index"] for r in grid] != list(range(384)) or len({r["config_sha256"] for r in grid}) != 384:
        raise ValueError("expected B2's complete ordered grid")
    return grid


def local_expert(slot, variant, record):
    from deephaul.agents.expert import ExpertConfig, ExpertPolicy
    cfg = engine.make_config(variant=variant)
    state = engine.reset(slot, cfg)
    policy = ExpertPolicy(ExpertConfig.from_dict(record["config"]))
    info = {k: v for k, v in asdict(cfg).items() if k not in ("view_radius", "obs_format")}
    policy.reset(dict(info, height=state.terrain.shape[0], width=state.terrain.shape[1]))
    actions = []
    receipt = None
    while state.outcome == "running":
        action = policy.act(enrich_observation(engine.observe(state), receipt))
        if not record["config"]["scan"] and (action["type"] == "scan" or action.get("item") == "scanner"):
            raise ValueError("scan-disabled policy attempted a scan or scanner purchase")
        actions.append(action)
        state, reply = engine.step(state, action)
        receipt = public_reply(reply)
    return dict(outcome=state.outcome, haul=engine.haul(state), calls=state.calls, tick=state.tick,
                actions_sha=s.digest(canon(actions)))


@dataclass(frozen=True)
class Deployment:
    path: str
    bundle_sha: str
    config_sha: str
    image_sha: str
    prior_sha: str | None = None

    def verify(self, root):
        directory = root / self.path
        if bundle_digest(directory) != self.image_sha or bundle_digest(directory / "submission") != self.bundle_sha:
            raise ValueError(f"frozen deployment changed: {directory}")
        return directory


def deployment(root, directory, config_sha):
    prior = directory / "submission/frp_public_prior.json"
    return Deployment(str(directory.relative_to(root)), bundle_digest(directory / "submission"),
                      config_sha, bundle_digest(directory), s.digest(prior.read_bytes()) if prior.exists() else None)


def archive_bundle(root, source):
    base = root / "phase0/bundles"
    image_sha = bundle_digest(source)
    dest = base / image_sha
    base.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=base) as tmp:
            staged = Path(tmp) / "publish"
            shutil.copytree(source, staged)
            staged.rename(dest)
    if bundle_digest(dest) != image_sha:
        raise ValueError("archived deployment differs from factory bytes")
    return dest


def pack_expert(root, selected):
    data = read(s.PACKAGE / "agents/expert_configs.json")
    data["selected"] = selected
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        for name in ("expert.py", "expert_helpers.py"):
            shutil.copyfile(s.PACKAGE / "agents" / name, source / name)
        write(source / "expert_configs.json", data)
        built = build_bundle(Path(tmp) / "bundle", submission=source, entry="expert.py",
                             api=root / "phase0/runtime/dh_api", rules=ROOT / "docs/RULES.md",
                             api_doc=ROOT / "docs/API.md")
        dest = archive_bundle(root, built.root)
    return {v: deployment(root, dest, selected[v]) for v in s.VARIANTS}


def default_factory(path, *, rung, cadence, singleton):
    import tests.B3.dev_panel as dev_panel
    # SHIM(B3): wave3-complete predates deploy_cadence and diagnostic reset.
    # The B3 handoff adds both; singleton uses the same rung bytes with a grant.
    if (cadence is not None or singleton) and not hasattr(dev_panel, "deploy_cadence"):
        raise ValueError("B3 cadence/singleton deployment required; pass --bundle-factory FILE")
    if cadence is not None:
        return dev_panel.deploy_cadence(path, cadence, rung=rung)
    return dev_panel.deploy(path, rung=rung)


def pack_frp(root, factory, rung, *, cadence=None, singleton=False):
    with TemporaryDirectory() as tmp:
        built = factory(Path(tmp), rung=rung, cadence=cadence, singleton=singleton)
        source = Path(built if isinstance(built, (str, Path)) else built.root)
        check_import_closure(source, frp=True)
        dest = archive_bundle(root, source)
    cfg_path = dest / "submission/frp_config.json"
    cfg = read(cfg_path)
    ladder = read(s.PACKAGE / "baselines/frp_config.json")["ladder"]
    if [cfg[k] for k in ("particles", "beam", "outer", "inner")] != ladder[rung]:
        raise ValueError("B3 bundle does not match requested rung")
    expected_scan = "voi" if cadence is None else "never" if cadence == "never" else {"cadence": cadence}
    if "scan_policy" in cfg and cfg["scan_policy"] != expected_scan:
        raise ValueError("B3 bundle does not match requested scan policy")
    return deployment(root, dest, s.digest(cfg_path.read_bytes()))


def load_factory(path):
    if path is None:
        return default_factory
    spec = spec_from_file_location("phase0_b3_factory", path)
    if not spec or not spec.loader:
        raise ValueError("expected a Python file exporting build(path, *, rung, cadence, singleton)")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.resolve().parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.resolve().parent))
    return module.build


@dataclass(frozen=True)
class Episode:
    key: str
    slot: int
    variant: str
    role: str
    deploy: Deployment

    @property
    def ref(self):
        return f"dev:{self.slot:03}"

    def policy(self, root):
        d = self.deploy
        if self.role in ("expert", "control"):
            agent = dict(kind="script", name="expert", config_sha256=d.config_sha, rollout=None)
        elif self.role in ("true", "oracle"):
            base, projection = ("frp", "singleton") if self.role == "true" else ("expert", "rules+hazards")
            agent = dict(kind="diagnostic", base=base, oracle=projection, config_sha256=d.config_sha)
        else:
            agent = dict(kind="frp", config_sha256=d.config_sha, bundle_sha256=d.bundle_sha)
        purpose = ("diagnostic" if agent["kind"] == "diagnostic" else
                   "policy" if self.role in ("expert", "frp") else "tuning")
        return self.key, engine.make_config(variant=self.variant), agent, root / d.path, purpose


def register(session, episodes):
    rows = []
    for ep in episodes:
        key, cfg, agent, _, purpose = ep.policy(session.root)
        row = s.make_job(key, ep.ref, session.commitments[ep.ref], cfg, agent, purpose, session.phase)
        if agent["kind"] == "diagnostic":
            row["grant"] = dict(kind="diagnostic", projection=agent["oracle"], bundle_sha=ep.deploy.bundle_sha)
        rows.append(row)
    session.register(rows)


def recover_partial(session, ep, work):
    """Only an interrupted, unmeasured offline CPU attempt may restart from reset."""
    row = session.registered[ep.key]
    start = {k: row[k] for k in ("job_id", "agent", "config", "seed_ref")}
    with s.server(session.root, session.head, session.extra) as rpc:
        eid = rpc("episode.start", dict(start, run_id=session.root.name))["episode_id"]
        cursor = rpc("episode.resume", dict(episode_id=eid, run_id=session.root.name))
    metrics = Path("metrics", eid + ".json")
    if (cursor["done"] and (session.root / metrics).exists()) or not cursor["calls"]:
        return
    binding = Path("evidence/v1/policy-bindings", eid + ".json")
    if (session.root / binding).exists():
        original = run.document(session.root, read(session.root / binding))
        if original.get("metrics_sha"):
            raise ValueError("completed episode lost its sealed metrics or terminal cursor")
    # SHIM(H3): an open episode's sandbox state/CPU counters die with its supervisor.
    # Retain partial evidence, then retry the *same* preregistered row. Move log last.
    failed = work / "interrupted" / ep.key
    failed.mkdir(parents=True, exist_ok=True)
    log = Path(eid + ".jsonl")
    dest = failed / s.digest((session.root / log).read_bytes())
    for relative in (Path("pending_probes", eid + ".json"), binding, metrics, log):
        source = session.root / relative
        if source.exists():
            output = dest / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            source.replace(output)


def measured(session, ep, work):
    # Give each job its own validation-evidence accumulator; H1 seals a sub-batch
    # against the already committed shared registry. Only the parent joins the batch.
    worker = copy(session)
    worker.files, worker.logs = {}, {}
    marker = work / "started" / ep.key
    if marker.exists():
        recover_partial(worker, ep, work)
    else:
        write(marker, dict(job_id=ep.key, registry_sha=worker.head))
    ep.deploy.verify(session.root)
    oracle = check_frp.injector if ep.role in ("oracle", "true") else None
    barrier = {}
    def commit(kind, value):
        worker._commit_dev(kind, value)
        if kind == "manifest":
            barrier.update(value)
    worker.commit = commit
    log, = worker.policies(ep.ref, [ep.policy(worker.root)], oracle=oracle)
    final = log[-1]
    score = {k: final[k] for k in ("outcome", "haul", "calls", "tick")}
    score["actions_sha"] = s.digest(canon([r["parsed"] for r in log if r["rec"] == "step"]))
    return dict(score=score, entry=worker.logs[ep.key], files=worker.files, barrier=barrier)


# Under fork each worker inherits a read-only schedule and registry. SQLite opens
# a fresh connection per work item. A killed parent cannot discard finished rows.
def _init_worker(fn, parent):
    # Linux workers inherit the scheduler flock. Release it even on parent SIGKILL.
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
        os._exit(1)
    global _work
    _work = fn


def _do_work(item):
    _work(item)


def parallel(items, fn, workers):
    if workers == 1:
        for item in items:
            fn(item)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                 initializer=_init_worker, initargs=(fn, os.getpid())) as pool:
            todo = iter(items)
            pending = [pool.submit(_do_work, item) for item in islice(todo, workers)]
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in pending:
                    if future in done:
                        future.result()
                pending = [f for f in pending if f not in done]
                pending.extend(pool.submit(_do_work, item) for item in islice(todo, len(done)))


def server_jobs(journal, session, episodes, workers):
    register(session, episodes)
    def execute(ep):
        journal.once("episode/" + ep.key, lambda: measured(session, ep, journal.path))
    parallel(episodes, execute, workers)
    results = journal.items("episode/")
    for ep in episodes:
        record = results["episode/" + ep.key]
        session.logs[ep.key] = record["entry"]
        session.files.update(record["files"])
    return {ep.key: results["episode/" + ep.key]["score"] for ep in episodes}


def scores_table(candidates, slots, get_score):
    table = []
    for candidate in candidates:
        row = dict(candidate=candidate)
        for v in s.VARIANTS:
            scores = [get_score(candidate, i, v) for i in slots]
            row[v] = dict(total=sum(r["haul"] for r in scores), arrivals=sum(r["outcome"] == "arrived" for r in scores))
        table.append(row)
    return table


def maxima(table):
    return {v: max(table, key=lambda row: row[v]["total"])["candidate"] for v in s.VARIANTS}


def ladder_choice(table):
    from tests.B3.dev_panel import select_rung
    return select_rung([{v: row[v]["total"] for v in s.VARIANTS} for row in table])


def result_of(root, command, slots):
    path = root / "phase0" / command
    manifest = read(path / "manifest.json")
    if manifest["state"] != "complete" or manifest["contract"]["seeds"] != list(slots):
        raise ValueError(f"{command} must complete on the matching tuning panel")
    contract = manifest["contract"]
    current = revision()["trees"]
    changed = [path for path in TREES if contract["trees"][path] != current[path]]
    if changed:
        # Applying the requested selected-only JSON patch between stages is legitimate.
        cfg = "deephaul/agents/expert_configs.json"
        head = contract["head"]
        paths = subprocess.check_output(["git", "diff", "--name-only", head, "HEAD", "--", *TREES],
                                        cwd=ROOT, text=True).splitlines()
        if paths != [cfg]:
            raise ValueError(f"{command} frozen source trees have changed")
        old = ordinary_loads(subprocess.check_output(["git", "show", f"{head}:{cfg}"], cwd=ROOT))
        new = read(ROOT / cfg)
        expert = read(root / "phase0/tune-expert/manifest.json")
        selected = run.document(root, expert["result"])["selected"]
        if new != dict(old, selected=selected):
            raise ValueError("changes exceed the frozen expert selection patch")
    return run.document(root, manifest["result"])


def register_grid(j, snapshot, grid, slots):
    # The large in-process schedule has its own phase-0 H1 authority. S1 control
    # validation need not load 49,152 unrelated registrations on every replay.
    session = s.MeasuredRun(j.path / "grid", snapshot)
    configs = {v: engine.make_config(variant=v) for v in s.VARIANTS}
    rows = []
    for record in grid:
        agent = dict(kind="script", name="expert", rollout=None, config_sha256=record["config_sha256"])
        for v in s.VARIANTS:
            for slot in slots:
                ref = f"dev:{slot:03}"
                key = f"grid-{record['index']:03}-{v}-{slot:03}"
                rows.append(s.make_job(key, ref, session.commitments[ref], configs[v], agent, "tuning", 0))
    session.register(rows)
    return dict(run_id=session.root.name, registry_sha=session.head, authority_sha=session.authority)


def tune(j, session, slots, workers, contract, dev_evidence):
    grid = expert_grid()
    controls = list(dict.fromkeys((0, len(grid)//2, len(grid)-1)))
    bundles = {n: pack_expert(j.root, dict.fromkeys(s.VARIANTS, grid[n]["config_sha256"])) for n in controls}
    episodes = [Episode(f"control-{n}-{v}-{slots[0]}", slots[0], v, "control", bundles[n][v])
                for n in controls for v in s.VARIANTS]
    contract.update(config_shas=[r["config_sha256"] for r in grid],
                    bundle_shas=sorted({ep.deploy.bundle_sha for ep in episodes}),
                    image_shas=sorted({ep.deploy.image_sha for ep in episodes}),
                    episodes=len(grid)*len(slots)*2+len(episodes))
    j.start(contract)
    j.once("fixtures", fixture_gate)
    registry = j.once("grid-registry", lambda: register_grid(j, session.membership, grid, slots))
    server = server_jobs(j, session, episodes, workers)
    controls_by_slot = {(n, slots[0], v): server[f"control-{n}-{v}-{slots[0]}"] for n in controls for v in s.VARIANTS}

    def local_key(n, i, v):
        return f"local/{n}-{v}-{i}"
    def execute(item):
        n, i, v = item
        def play():
            result = local_expert(i, v, grid[n])
            if item in controls_by_slot and result != controls_by_slot[item]:
                raise ValueError(f"S1 replay-validated expert control differs from the engine loop: {item}")
            return result
        j.once(local_key(n, i, v), play)
    done = j.items("local/")
    parallel(((n, i, v) for n in range(len(grid)) for v in s.VARIANTS for i in slots
              if local_key(n, i, v) not in done), execute, workers)
    local = j.items("local/")
    table = scores_table(range(len(grid)), slots, lambda n, i, v: local[local_key(n, i, v)])
    for row in table:
        row["candidate"] = grid[row["candidate"]]["config_sha256"]
    selected = maxima(table)
    deployments = pack_expert(j.root, selected)
    patch = [dict(op="replace", path="/selected", value=selected)]
    write(j.path / "expert-selected.patch.json", patch)
    result = dict(table=table, selected=selected, deployments={v: asdict(d) for v,d in deployments.items()},
                  controls=server, grid_registration=registry, patch=patch)
    if tuple(slots) == TUNING:
        write(j.path / "selection.json", result)
        result["convergence"] = j.once("convergence", lambda: dev_convergence(j, session.membership, dev_evidence),
                                       nested=True)
    return result


def frp_sweep(j, session, slots, workers, contract, factory, cadence):
    ladder = read(s.PACKAGE / "baselines/frp_config.json")["ladder"]
    if cadence:
        selection = result_of(j.root, "frp-ladder", slots)
        rung = selection["selected"]
        selected_bundle = Deployment(**selection["table"][rung]["deployment"])
        selected_bundle.verify(j.root)
        candidates = CADENCES
    else:
        candidates = range(len(ladder))
    bundles = {c: pack_frp(j.root, factory, rung if cadence else c, cadence=c if cadence else None)
               for c in candidates}
    if len({d.bundle_sha for d in bundles.values()}) != len(bundles):
        raise ValueError("different FRP configurations need distinct deployments")
    if cadence and selection["bundle_sha"] in {d.bundle_sha for d in bundles.values()}:
        raise ValueError("cadence factory returned the ordinary VOI deployment")
    if cadence and any(d.prior_sha != selected_bundle.prior_sha for d in bundles.values()):
        raise ValueError("cadence factory changed the selected FRP's public prior")
    prefix = "cadence" if cadence else "ladder"
    def key(c, i, v):
        return f"{prefix}-{c}-{v}-{i:03}"
    episodes = [Episode(key(c, i, v), i, v, prefix, bundles[c])
                for c in candidates for v in s.VARIANTS for i in slots]
    contract.update(bundle_shas=[d.bundle_sha for d in bundles.values()],
                    image_shas=[d.image_sha for d in bundles.values()],
                    config_shas=[d.config_sha for d in bundles.values()], episodes=len(episodes))
    j.start(contract)
    scores = server_jobs(j, session, episodes, workers)
    table = scores_table(candidates, slots, lambda c, i, v: scores[key(c, i, v)])
    for row in table:
        row["deployment"] = asdict(bundles[row["candidate"]])
        row["rung"] = ladder[rung if cadence else row["candidate"]]
    if cadence:
        return dict(table=table, selected=maxima(table), rung=rung, voi_bundle_sha=selection["bundle_sha"])
    selected = ladder_choice(table)
    return dict(table=table, selected=selected, bundle_sha=bundles[selected].bundle_sha)


def dev_index(root, path, snapshot):
    pin = root / "phase0/dev-evidence.json"
    if path is None and not pin.exists():
        # Standalone seedsets archives its index without a named pointer. Match the
        # complete cold schedule, never a score or a filesystem modification time.
        wanted = {"random/" + row["logical_ref"] for row in snapshot["rows"]}
        wanted.update("validation/" + r["job_id"] for row in snapshot["rows"] for r in row["planner_runs"])
        matches = []
        for file in sorted((root / "evidence/v1").glob("*.json")):
            with file.open("rb") as stream:
                if stream.read(10) != b'{"files":[':
                    continue
            index = read(file)
            if index.get("kind") == "evidence" and wanted <= {f["name"] for f in index["files"]}:
                matches.append(dict(path=str(file.relative_to(root)), sha256=file.stem))
        if len(matches) != 1:
            raise ValueError("no unique step-1 replay index; pass --dev-evidence FILE")
        run.checked_bytes(root, matches[0])
        write(pin, matches[0])
    path = path or pin
    value = read(path)
    if set(value) == {"path", "sha256"}:
        run.checked_bytes(root, value)
        return value
    return s.save(root, value)


def restore(root, snapshot, evidence, slots):
    session = s.MeasuredRun(root, snapshot, forecasts=forecasts)
    reports = s.restore_evidence(session, evidence)
    dependencies = ("deephaul/planners/a", "deephaul/planners/b", "deephaul/core", "deephaul/agents/random_agent.py")
    if subprocess.run(["git", "diff", "--quiet", session.git, "HEAD", "--", *dependencies], cwd=ROOT).returncode:
        raise ValueError("step-1 planner, engine or random-anchor sources changed")
    for i in slots:
        row = snapshot["rows"][i]
        if row["logical_ref"] != f"dev:{i:03}" or row["qualification"]["status"] != "ok":
            raise ValueError(f"dev:{i:03} has no qualified cold reference")
        run.check_reference_jobs(row, session.registered, session.logs, reports)
        check_budgets(row)
    return session


def check_budgets(row):
    for plan in row["planner_runs"]:
        if hasattr(s, "check_budget"):
            s.check_budget(plan["job_id"], plan["budget_s"], plan["result"])
        # SHIM(V1): the seedsets lacks the shared guard.
        elif plan["result"]["cpu_s"] > plan["budget_s"]:
            raise ValueError(f"{plan['job_id']} exceeded its registered planner CPU budget")


def checkpoint_planners(j, session):
    """Reuse a completed search and both validated executions across stage restarts."""
    planner = session.planner
    def cached(ref, cfg, name, budget, **options):
        key = s.digest(canon([ref, asdict(cfg), name, budget, options]))
        def measure():
            prior_files, prior_logs = set(session.files), set(session.logs)
            record, result = planner(ref, cfg, name, budget, **options)
            check_budgets(dict(planner_runs=[record]))
            return dict(record=record, result=result,
                        files={k: session.files[k] for k in sorted(session.files.keys() - prior_files)},
                        logs={k: session.logs[k] for k in sorted(session.logs.keys() - prior_logs)})
        saved = j.once("planner/" + key, measure)
        session.files.update(saved["files"])
        session.logs.update(saved["logs"])
        return saved["record"], saved["result"]
    session.planner = cached


def dev_convergence(j, snapshot, evidence):
    """Continue the signed standard checkpoints. Reuse step-1 random and Sprint runs."""
    root = j.root
    session = restore(root, snapshot, evidence, range(128))
    if "convergence" in session.files:
        result = run.document(root, session.files["convergence"])
        if not result["passed"]:
            raise ValueError("dev convergence failed at the final rung")
        return dict(seeds=s.save(root, snapshot), evidence=evidence, budget_s=result["budget_s"])
    checkpoint_planners(j, session)
    for budget in s.LADDER:
        checkpoint = root / "phase0/tune-expert" / f"convergence-{budget}.json"
        parent_sha = s.digest(canon(snapshot))
        if checkpoint.exists():
            saved = read(checkpoint)
            working = run.document(root, saved["seeds"])
            if working["parent_sha"] != parent_sha or saved["budget_s"] != budget:
                raise ValueError("convergence checkpoint has a different cold parent")
            session = restore(root, working, saved["evidence"], range(128))
            if saved["passed"]:
                return {k: saved[k] for k in ("seeds", "evidence", "budget_s")}
            checkpoint_planners(j, session)
            snapshot = working
            continue
        working = deepcopy(snapshot)
        working["parent_sha"] = s.save(root, snapshot)["sha256"]
        if budget != s.LADDER[0]:
            for i, row in enumerate(working["rows"]):
                if 32 <= i < 64:
                    continue
                anchors = run.document(root, session.files["random/" + row["logical_ref"]])
                sprint = [r for r in row["planner_runs"] if r["objective"] == "sprint"]
                new = s.qualify_slot(session, dict(row, planner_runs=sprint), budget, anchors)
                new.update(a_ref=row["a_ref"], a_ref_reason=row["a_ref_reason"])
                if new["qualification"]["status"] != "ok":
                    raise ValueError(f"failed cold requalification for {row['logical_ref']} at {budget}s")
                working["rows"][i] = new
        passed = s.reached_convergence(session, working, range(24))
        for row in working["rows"]:
            check_budgets(row)
        session.files["convergence"] = s.save(root, dict(budget_s=budget, passed=passed))
        result = dict(seeds=s.save(root, working), evidence=session.evidence(), budget_s=budget)
        write(checkpoint, dict(result, passed=passed))
        if passed:
            return result
        snapshot = working
    raise ValueError("dev convergence failed at 2400 CPU-seconds")


def checking_jobs(slots, expert, frp, singleton, cadence):
    deployments = dict(expert=expert, frp=dict.fromkeys(s.VARIANTS, frp), oracle=expert,
                       true=dict.fromkeys(s.VARIANTS, singleton), cadence=cadence)
    return [Episode(f"checking-{role}-{v}-{i:03}", i, v, role, variants[v])
            for i in slots for v in s.VARIANTS for role, variants in deployments.items()]


def freeze_checking(j, session, snapshot, slots):
    """Per-slot checkpoints for the initial A7 snapshot; certification is a later barrier."""
    updated = deepcopy(snapshot)
    updated["parent_sha"] = s.save(j.root, snapshot)["sha256"]
    violations, uncovered = [], []
    for i in slots:
        row = snapshot["rows"][i]
        ref = row["logical_ref"]

        def polish():
            logs = [s.records(j.root, entry) for key, entry in sorted(session.logs.items())
                    if entry["seed_ref"] == ref and entry["mode"] == "haul"
                    and session.registered[key]["agent"]["kind"] != "planner"]
            bad = s.cold_violations([row], logs)
            prior_files, prior_logs = set(session.files), set(session.logs)
            revised, missed = s.polish_slot(session, row, logs, stage="A",
                                            new_job_ids={log[0]["job_id"] for log in logs})
            check_budgets(revised)
            if revised["h_ref"] > min(revised["ub_market"], revised["ub_list"]):
                raise ValueError(f"{ref} reference exceeds its asserted upper bound")
            s.check_frozen([revised], logs, bad)
            return dict(row=revised, violations=bad, uncovered=missed,
                        files={k: session.files[k] for k in sorted(session.files.keys() - prior_files)},
                        logs={k: session.logs[k] for k in sorted(session.logs.keys() - prior_logs)})

        checkpoint = j.once("polish/" + ref, polish, nested=True)
        session.files.update(checkpoint["files"])
        session.logs.update(checkpoint["logs"])
        updated["rows"][i] = checkpoint["row"]
        violations.extend(checkpoint["violations"])
        uncovered.extend(checkpoint["uncovered"])
    reached = [updated["rows"][i] for i in slots]
    session.reference_hash = s.digest(canon([[r["logical_ref"], r["h_ref"]] for r in reached]))
    for row in reached:
        row["ref_frozen_hash"] = session.reference_hash
    s.schema("seed_manifest", updated)
    check = a7.display(certify.check3(reached, violations, []))
    session.files["checking/check3"] = s.save(j.root, dict(check=check, uncovered=uncovered))
    return updated, check


def first_a7(session, snapshot, assignments, calibration, offline, check):
    check_frp.measured_strength(session, snapshot, assignments, calibration_rows=calibration, offline_controls=offline)
    evidence = session.evidence()
    def registry_ref(sha):
        return dict(path=f"registries/{sha}.json", sha256=sha)
    refs = dict(registry=registry_ref(session.head), authority=registry_ref(session.authority),
                jobs=session.files["manifest"], seeds=s.save(session.root, snapshot), evidence=evidence)
    job = dict(phase=0, operation="a7", run_dir=str(session.root), inputs=refs, output_path="phase0/checking/a7.ref.json")
    s.schema("phase_job", job)
    results, _, hold = a7.a7_phase(session.root, job, {k: run.document(session.root, r) for k,r in refs.items()})
    if results is not None and results["results"]["cold_reference"] != check:
        raise ValueError("A7 and the frozen check-3 assessment differ")
    report = (results or {}).get("results")
    output = dict(status="blocked" if hold else "ok", reason=hold, outputs={}, next="none")
    if report is not None:
        index = dict(schema="deephaul.phase_evidence/0.2", kind="a7",
                     files=[dict(name="results", **certify.publish(session.root, report))])
        s.schema("phase_evidence", index)
        output["outputs"]["a7"] = certify.publish(session.root, index)
    run.validate_phase_result(job, output)
    write(session.root / job["output_path"], output)
    write(session.root / "phase0/checking/a7.json", report if report is not None else output)
    return dict(report=report, phase_result=output, inputs=refs)


def checking(j, workers, contract, factory, calibration_path, offline_path):
    selected = result_of(j.root, "tune-expert", TUNING)
    ladder = result_of(j.root, "frp-ladder", TUNING)
    cadence = result_of(j.root, "frp-cadence", TUNING)
    rung = ladder["selected"]
    if cadence["rung"] != rung or cadence["voi_bundle_sha"] != ladder["bundle_sha"]:
        raise ValueError("cadence was tuned against a different FRP rung")
    ordinary = Deployment(**ladder["table"][rung]["deployment"])
    expert = {v: Deployment(**selected["deployments"][v]) for v in s.VARIANTS}
    by_d = {r["candidate"]: Deployment(**r["deployment"]) for r in cadence["table"]}
    matched = {v: by_d[cadence["selected"][v]] for v in s.VARIANTS}
    singleton = pack_frp(j.root, factory, rung, singleton=True)
    if singleton.prior_sha != ordinary.prior_sha:
        raise ValueError("singleton factory changed the selected FRP's public prior")
    episodes = checking_jobs(CHECKING, expert, ordinary, singleton, matched)
    for d in sorted({ep.deploy for ep in episodes}, key=lambda d: (d.path, d.config_sha)):
        d.verify(j.root)
    calibration = read(calibration_path or j.root / "phase0/calibration.json")
    offline = read(offline_path or j.root / "phase0/offline-controls.json")
    s.schema("frp_offline_controls", offline)
    if not isinstance(calibration, list) or not calibration:
        raise ValueError("missing B3 withheld-observation calibration rows")
    inputs = selected["convergence"]
    snapshot = run.document(j.root, inputs["seeds"])
    session = restore(j.root, snapshot, inputs["evidence"], CHECKING)
    reached = {ep.ref for ep in episodes}
    session.logs = {k: e for k, e in session.logs.items() if e["seed_ref"] in reached and e["mode"] == "haul"}
    session.files = {k: r for k,r in session.files.items()
                     if k.partition("/")[0] in ("validation", "metrics", "grant")
                     and k.partition("/")[2] in session.logs}
    contract.update(config_shas=sorted({e.deploy.config_sha for e in episodes}),
                    bundle_shas=sorted({e.deploy.bundle_sha for e in episodes}), episodes=len(episodes),
                    schedule_sha=s.digest(canon([asdict(e) for e in episodes])),
                    cold=inputs, calibration_sha=s.digest(canon(calibration)), offline_controls_sha=s.digest(canon(offline)))
    j.start(contract)
    if not offline:
        evidence = s.index(j.root, "evidence", s.publish_summaries(j.root, frp_offline_controls=False))
        _, _, hold = a7.a7_phase(j.root, {}, {"evidence": run.document(j.root, evidence)})
        output = run.blocked(hold)
        write(j.path / "a7.json", output)
        write(j.path / "a7.ref.json", output)
        return dict(report=None, phase_result=output)
    server_jobs(j, session, episodes, workers)
    checkpoint_planners(j, session)
    assignments = {f"dev:{i:03}": {v: {} for v in s.VARIANTS} for i in CHECKING}
    for ep in episodes:
        if ep.role != "oracle":
            assignments[ep.ref][ep.variant][ep.role] = ep.key
    snapshot, check = freeze_checking(j, session, snapshot, CHECKING)
    return j.once("a7", lambda: first_a7(session, snapshot, assignments, calibration, offline, check))


def status(root, source):
    start = cpu_ns()
    commands = {}
    for name in COMMANDS:
        path = root / "phase0" / name / "manifest.json"
        if not path.exists():
            commands[name] = dict(state="pending", cpu_ns=0)
            continue
        m = read(path)
        contract = m["contract"]
        j = Journal(root, name)
        with closing(j.connect()) as db:
            done = db.execute("SELECT count(*) FROM done WHERE id LIKE 'local/%' OR id LIKE 'episode/%'").fetchone()[0]
            polish = db.execute("SELECT count(*) FROM done WHERE id LIKE 'polish/%'").fetchone()[0]
        commands[name] = dict(state=m["state"], seeds=contract["seeds"], bundle_shas=contract.get("bundle_shas", []),
                              config_shas=contract.get("config_shas", []), done=done,
                              remaining=contract.get("episodes", 0) - done, cpu_ns=j.accounted_cpu())
        if name == "checking":
            commands[name]["polish_remaining"] = len(CHECKING) - polish
            commands[name]["a7_pending"] = not bool(j.items("a7"))
        if name == "tune-expert" and contract["seeds"] == list(TUNING):
            commands[name]["convergence_pending"] = not bool(j.items("convergence"))
        if "error" in m:
            commands[name]["error"] = m["error"]
    result = dict(**source, commands=commands, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  cpu_ns=sum(c["cpu_ns"] for c in commands.values()), status_cpu_ns=cpu_ns() - start)
    for field in ("seeds", "bundle_shas", "config_shas"):
        result[field] = sorted({value for stage in commands.values() for value in stage.get(field, [])})
    write(root / "phase0/status/manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in (*COMMANDS, "status"):
        cli = subs.add_parser(name)
        cli.add_argument("--run-dir", type=Path, required=True)
        cli.add_argument("--workers", type=int, default=1)
        if name in COMMANDS[:3]:
            cli.add_argument("--seeds", default="0-63", help="inclusive tuning range, or comma-separated slots")
        if name == "tune-expert":
            cli.add_argument("--dev-evidence", type=Path, help="step-1 replay evidence index or its file reference")
        if name in ("frp-ladder", "frp-cadence", "checking"):
            cli.add_argument("--bundle-factory", type=Path)
        if name == "checking":
            cli.add_argument("--calibration", type=Path)
            cli.add_argument("--offline-controls", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root, name = args.run_dir.resolve(), args.command
    source = revision(check_clean=name != "status")
    if name == "status":
        for stage, row in status(root, source)["commands"].items():
            progress = f"{row['done']} done, {row['remaining']} remaining" if "done" in row else "unstarted"
            print(f"{stage:12}  {row['state']:12}  {progress}, {row['cpu_ns']/3.6e12:.4f} CPU-h")
            if row.get("convergence_pending"):
                print("  Dev convergence pending")
            if row.get("a7_pending"):
                print(f"  {row['polish_remaining']} polish slots remaining, A7 pending")
            if "error" in row:
                print("  " + row["error"])
        return 0
    slots = s.slots_arg(args.seeds, 63) if hasattr(args, "seeds") else list(CHECKING)
    # One scheduler owns the append-only dev registry. Status can read during a run.
    with locked(root / "locks/phase0-scheduler"), public_api(root):
        j = Journal(root, name)
        counts = {"tune-expert": 384*2*len(slots)+6, "frp-ladder": 3*2*len(slots),
                  "frp-cadence": len(CADENCES)*2*len(slots), "checking": 10*len(slots)}
        contract = dict(**source, command=name, seeds=slots, episodes=counts[name], config_shas=[], bundle_shas=[])
        factory_path = getattr(args, "bundle_factory", None)
        if factory_path:
            contract["factory_sha"] = s.digest(factory_path.read_bytes())
        try:
            if name == "checking":
                result = checking(j, args.workers, contract, load_factory(factory_path), args.calibration, args.offline_controls)
            else:
                snapshot = dev_manifest(root, slots)
                contract["membership_sha"] = snapshot["membership_sha"]
                session = s.MeasuredRun(root, snapshot, forecasts=forecasts)
                if name == "tune-expert":
                    evidence = dev_index(root, args.dev_evidence, snapshot) if tuple(slots) == TUNING else None
                    contract["dev_evidence"] = evidence
                    if evidence:
                        # Check the handoff before spending any tuning CPU.
                        contract["dev_snapshot_sha"] = s.digest(canon(snapshot))
                        restore(root, snapshot, evidence, range(128))
                    result = tune(j, session, slots, args.workers, contract, evidence)
                else:
                    result = frp_sweep(j, session, slots, args.workers, contract, load_factory(factory_path),
                                       cadence=name == "frp-cadence")
            hold = result.get("phase_result", {}).get("reason")
            ref = s.save(root, result)
            write(j.path / "result.json", result)
            shas = sorted({d["bundle_sha"] for d in result.get("deployments", {}).values()})
            j.record(contract, "hold" if hold else "complete", result=ref, selected_bundle_shas=shas)
            print(canon(dict(result=ref, selected=result.get("selected"), hold=hold)).decode())
            return int(bool(hold))
        except Exception as exc:
            if not j.manifest.exists() or not read(j.manifest)["pinned"] or j.pinned:
                j.record(contract, "interrupted", error=str(exc))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
