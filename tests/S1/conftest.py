from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import pytest

from deephaul.core.canon import canon
from deephaul.core.hashing import state_hash
from deephaul.server.rpc import make_dispatch
from deephaul.testing import stub_engine as engine
from deephaul.testing.fixtures import tiny_world
from deephaul.testing.stub_seeds import make_store

DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"


def vector(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


def sha(data):
    return sha256(data).hexdigest()


def params(registry, row):
    return dict(run_id=registry["run_id"], **{k: row[k] for k in ("job_id", "config", "seed_ref", "agent")},
                **({"baseline_rollout": row["rollout"]} if row["rollout"] is not None else {}))


def request(method, p, ident=1):
    return dict(jsonrpc="2.0", id=ident, method=method, params=p)


class Run:
    def __init__(self, path, *, agent=None, config=None, state=None):
        self.path = path
        config = config or engine.make_config(profile="tiny-stub")
        state = state or engine.initial_state(tiny_world("stub"), config)
        agent = agent or dict(kind="controller", name="rig", author=dict(vendor="offline", model="test"),
                              policy_sha256="a"*64)
        self.store = make_store(physical={"dev:000": 0}, fixtures={("fixture:stub", state.config): state})
        self.row = dict(phase=0, job_id="test-job", agent=agent, agent_tag="sha256:" + sha(canon(agent)),
                        seed_ref="fixture:stub", seed_commitment=state_hash(state), config=asdict(state.config),
                        rollout=None, grant={"kind": "ordinary"}, launcher_key=None, canary_run_id=agent.get("canary_run_id"),
                        purpose="policy", replay_of=None)
        if self.row["canary_run_id"]:
            self.row["launcher_key"] = "a"*64
        self.head = dict(schema="deephaul.job_registry/0.2", run_id="test-run", phase=0, parent_sha=None,
                         prereg_sha=None, rows=[self.row])
        self.dispatch = self.server()

    def server(self, role="harness"):
        return make_dispatch(backend=engine, seeds=self.store, run_dir=self.path, role=role, registry=self.head)

    def send(self, method, **p):
        return self.dispatch(request(method, p))

    def start(self):
        result = self.send("episode.start", **params(self.head, self.row))["result"]
        self.eid = result["episode_id"]
        self.log = self.path / (self.eid + ".jsonl")
        return result

    def call(self, method, **p):
        return self.send(method, episode_id=self.eid, **p)

    def cursor(self):
        return self.call("episode.resume", run_id=self.head["run_id"])

    def rows(self):
        return [json.loads(line) for line in self.log.read_bytes().splitlines()]


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)
