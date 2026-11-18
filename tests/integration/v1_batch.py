"""Offline committed batches, the stdio client and B1's deployed public API."""
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.rng import seed_commitment
from deephaul.harness.budget import InvocationJournal
from deephaul.harness.run import register, seal
from deephaul.schemas.validate import validate
from deephaul.server.seeds import SeedStore

ROOT = Path(__file__).resolve().parents[2]
UTC = "2026-11-20T10:00:00Z"
ENGINE = "abc123"


def digest(data):
    return sha256(data).hexdigest()


@lru_cache(maxsize=1)
def dev_membership():
    cfg = engine.make_config()
    rows = [[f"dev:{seed:03d}", seed, seed_commitment(seed), engine.generate_world(seed, cfg).attempt]
            for seed in range(128)]
    return digest(canon(rows))


def encode(rows, *, rechain):
    tip = "0" * 64
    lines = []
    for original in rows:
        row = original.copy()
        codec = request_canon if row["rec"] == "probe" else canon
        if rechain:
            del row["hash"]
            row["prev"] = tip
            tip = row["hash"] = digest(codec(row))
        lines.append(codec(row) + b"\n")
    return b"".join(lines), tip


def job(name, *, seed=0, config=None, agent=None, ref=None, commitment=None, purpose="policy", **fields):
    config = config or engine.make_config()
    ref = ref or f"dev:{seed:03d}"
    agent = agent or dict(kind="script", name="expert", config_sha256=None, rollout=None)
    rollout = agent.get("rollout")
    grant = dict(kind="ordinary") if rollout is None else dict(kind="random", rollout=rollout)
    return dict(job_id=name, phase=0, agent=agent, agent_tag="sha256:"+digest(canon(agent)),
                seed_ref=ref, seed_commitment=commitment or seed_commitment(seed), config=asdict(config),
                rollout=rollout, grant=grant, launcher_key=None, canary_run_id=None, purpose=purpose,
                replay_of=None) | fields


def random_job(index, **config):
    seed, rollout = index % 128, index // 128
    agent = dict(kind="script", name="random", config_sha256=None, rollout=rollout)
    return job(f"random-{index:04d}", seed=seed, config=engine.make_config(**config), agent=agent)


class Batch:
    def __init__(self, root, rows, *, corpus_store=False):
        self.root = root
        self.rows = rows
        self.seed_set_hash = dev_membership()
        self.corpus_store = corpus_store
        if corpus_store:
            from v1_checkpoints import CorpusStore
            self.seeds = CorpusStore(backend=engine)
        else:
            self.seeds = SeedStore(backend=engine)
        commits = []
        batch = dict(schema="deephaul.job_registry/0.2", run_id=root.name, phase=0,
                     prereg_sha=None, parent_sha=None, rows=sorted(rows, key=lambda r: r["job_id"]))
        register(root, batch, signed_parent=None, signed_study=None, membership={},
                 commit=lambda kind, value: commits.append(value))
        self.registry_sha = commits[0]["registry_sha"]
        self.paths = []

    @contextmanager
    def server(self, *, role="harness", shim=True, extra=()):
        cmd = [sys.executable, "-B", "-m", "deephaul.server.main"]
        binding = ""
        if shim and "from deephaul.testing import stub_engine as backend" in (
                ROOT / "deephaul/server/main.py").read_text():
            # SHIM(S1): the wave-1 CLI still points to the stub. Change only the
            # injected backend in the child. Keep S1 transport, registry, seed
            # store, locks, logwriter and resume on their ordinary paths.
            binding = "from deephaul.core import engine; main.backend=engine; "
        if self.corpus_store:
            binding += (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
                        "from v1_checkpoints import CorpusStore; main.SeedStore=CorpusStore; ")
        if binding:
            cmd = [sys.executable, "-B", "-c", "from deephaul.server import main; " + binding
                   + "raise SystemExit(main.main())"]
        args = ["--role", role, "--run-dir", self.root, "--run-id", self.root.name,
                "--registry-sha", self.registry_sha, "--engine-git", ENGINE, "--started-utc", UTC]
        with subprocess.Popen([*cmd, *args, *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              cwd=ROOT) as child:
            try:
                yield RPC(child)
            finally:
                child.stdin.close()
                assert child.wait(timeout=20) == 0

    def seal(self, *, authority=None):
        metadata = dict(rules_version="dh-0.2.1", engine_git=ENGINE, numpy=np.__version__,
                        python=platform.python_version(), started_utc=UTC, ended_utc=UTC,
                        reference_set_hash=None, seed_set_hash=self.seed_set_hash)
        commits = []
        seal(self.root, metadata, ledger=InvocationJournal(self.root), signed_registry=self.registry_sha,
             signed_authority=authority or self.registry_sha, log_paths=self.paths, commit=lambda k, v: commits.append(v))
        self.anchors = {k: commits[0][k] for k in ("manifest_sha", "registry_sha")}
        self.anchors["prereg_sha"] = commits[0]["authority_sha"]
        return self.anchors

    def start(self, rpc, row):
        params = {k: row[k] for k in ("config", "job_id", "seed_ref", "agent")}
        if row["rollout"] is not None:
            params["baseline_rollout"] = row["rollout"]
        start = rpc("episode.start", dict(params, run_id=self.root.name))
        self.paths.append(start["episode_id"] + ".jsonl")
        return start


class RPC:
    def __init__(self, child):
        self.child = child
        self.i = 0

    def exchange(self, data, method=None):
        self.child.stdin.write(data + b"\n")
        self.child.stdin.flush()
        reply = strict_loads(self.child.stdout.readline())
        validate("rpc_error" if "error" in reply else "rpc_" + method.replace(".", "_") + "_result", reply)
        return reply

    def __call__(self, method, params):
        self.i += 1
        request = dict(jsonrpc="2.0", id=self.i, method=method, params=params)
        validate("rpc_" + method.replace(".", "_") + "_request", request)
        frame = self.exchange(request_canon(request), method)
        assert frame["id"] == self.i and "result" in frame, frame
        return frame["result"]


def play_random(batch, make_policy):
    calls = 0
    with batch.server() as rpc:
        for n, row in enumerate(batch.rows):
            start = batch.start(rpc, row)
            eid, obs = start["episode_id"], start["observation"]
            policy = make_policy()
            info = {k: row["config"][k] for k in ("variant", "mode", "profile", "action_set", "tick_budget",
                                                     "call_cap", "rules_version")}
            policy.reset(dict(info, height=len(obs["known_terrain"]), width=len(obs["known_terrain"][0]),
                              baseline_rng_state=start["baseline_rng_state"]))
            while obs["status"]["outcome"] == "running":
                params = dict(episode_id=eid, i=obs["status"]["calls_used"] + 1, action=policy.act(obs))
                result = rpc("play.act", params)
                if n == 0 and params["i"] == 1:
                    assert rpc("play.act", params) == result
                obs = result["observation"]
            final = rpc("episode.finalize", dict(episode_id=eid))
            calls += final["calls"]
    batch.seal()
    return calls
