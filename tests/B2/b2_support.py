"""B2 test support: in-process episodes, fixture states, and real-server dev episodes.

The server runner follows the pattern of tests/integration (S1 stdio subprocess with
the real engine, H1 registration and sealing, V1 replay validation). It is a private
copy so that B2 tests depend on no other owner's test files.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UTC = "2026-11-20T10:00:00Z"
ENGINE = "b2-dev"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MAX_WORKERS = 4          # the machine is shared: never more than 4 parallel episodes


def build_api(target: Path) -> Path:
    subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(target)],
                   cwd=ROOT, check=True)
    return target


@contextmanager
def expert_modules(api: Path):
    """Import the expert against the production dh_api, restoring sys.modules afterwards."""
    owned = ("deephaul.agents.expert", "deephaul.agents.expert_helpers")
    saved = {n: m for n, m in sys.modules.items() if n == "dh_api" or n.startswith("dh_api.") or n in owned}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(api))
    try:
        yield import_module("deephaul.agents.expert")
    finally:
        sys.path.remove(str(api))
        for name in [n for n in sys.modules if n == "dh_api" or n.startswith("dh_api.") or n in owned]:
            del sys.modules[name]
        sys.modules.update(saved)


def episode_info(config, *, action_set="macro", oracle=None):
    from deephaul.core import constants
    prof = constants.profile(config.profile)
    info = dict(mode=config.mode, variant=config.variant, profile=config.profile, width=prof.width,
                height=prof.height, action_set=action_set, tick_budget=config.tick_budget,
                call_cap=config.call_cap, rules_version=config.rules_version)
    if oracle is not None:
        info["oracle"] = oracle
    return info


def configs(expert):
    return expert.load_configs()


def config_by_name(expert, name):
    """Named representative configurations (B2-01): the acceptance configuration of §8.3,
    each priority option at the acceptance parameters, the low corner of the numeric
    axes, both reconnaissance modes and the scan-disabled acceptance configuration."""
    data = expert.load_configs()
    acc = data["acceptance"]["config"]
    if name == "acceptance":
        return acc
    if name == "acceptance-scan-off":
        return data["acceptance_scan_disabled"]["config"]
    for record in data["grid"]:
        c = record["config"]
        same = all(c[k] == acc[k] for k in ("R", "k1", "k2", "k_end"))
        if name == c["name"] and same and c["recon"] == "off":
            return c
        if name == "A-" + c["recon"] and c["name"] == "A" and same:
            return c
        if (name == "A-low" and c["name"] == "A" and c["recon"] == "off"
                and (c["R"], c["k1"], c["k2"], c["k_end"]) == (150, "1.2", 15, "1.1")):
            return c
    raise KeyError(name)


FAMILIES = ("acceptance", "B", "C", "D", "A-cut", "B-cut", "C-cut", "D-cut", "A-low",
            "A-S1-dip", "A-S2-dip", "acceptance-scan-off")


# ----------------------------------------------------------------------------------
# In-process episodes (engine.step with enriched observations, exactly as the server)
# ----------------------------------------------------------------------------------

def run_inprocess(expert, state, config_dict=None, *, policy=None, info=None, limit=None, record=False):
    from deephaul.core import engine
    from deephaul.core.wire import enrich_observation, public_reply
    cfg = expert.ExpertConfig.from_dict(config_dict) if config_dict is not None else None
    policy = policy or expert.ExpertPolicy(cfg)
    policy.reset(info or episode_info(state.config))
    obs = enrich_observation(engine.observe(state), None)
    actions, stats = [], dict(cpu_max=0.0, cpu=0.0, bad=0, repeats=0)
    last = None
    while state.outcome == "running" and (limit is None or len(actions) < limit):
        t = time.process_time()
        action = policy.act(obs)
        dt = time.process_time() - t
        stats["cpu"] += dt
        stats["cpu_max"] = max(stats["cpu_max"], dt)
        after, full = engine.step(state, action)
        pub = public_reply(full)
        stats["bad"] += pub.get("error") == "bad_action"
        if last == action and after.tick == state.tick and after.rig == state.rig:
            stats["repeats"] += 1
        last = action
        actions.append(action)
        state = after
        obs = enrich_observation(engine.observe(state), pub)
    return state, actions, stats


def dev_state(seed, variant):
    from deephaul.core import engine
    return engine.reset(seed, engine.make_config(variant=variant))


# ----------------------------------------------------------------------------------
# Real-server dev episodes
# ----------------------------------------------------------------------------------

def _digest(data):
    return sha256(data).hexdigest()


def expert_job(expert, config_dict, seed, variant):
    from deephaul.core import engine
    from deephaul.core.canon import canon
    from deephaul.core.rng import seed_commitment
    sha = expert.config_sha256(config_dict)
    agent = dict(kind="script", name="expert", config_sha256=sha, rollout=None)
    return dict(job_id=f"expert-{sha[:12]}-{variant}-{seed:03d}", phase=0, agent=agent,
                agent_tag="sha256:" + _digest(canon(agent)), seed_ref=f"dev:{seed:03d}",
                seed_commitment=seed_commitment(seed), config=asdict(engine.make_config(variant=variant)),
                rollout=None, grant=dict(kind="ordinary"), launcher_key=None, canary_run_id=None,
                purpose="policy", replay_of=None)


class Rpc:
    def __init__(self, child):
        self.child = child
        self.i = 0

    def __call__(self, method, params):
        from deephaul.core.canon import request_canon, strict_loads
        from deephaul.schemas.validate import validate
        self.i += 1
        request = dict(jsonrpc="2.0", id=self.i, method=method, params=params)
        validate("rpc_" + method.replace(".", "_") + "_request", request)
        self.child.stdin.write(request_canon(request) + b"\n")
        self.child.stdin.flush()
        reply = strict_loads(self.child.stdout.readline())
        validate("rpc_error" if "error" in reply else "rpc_" + method.replace(".", "_") + "_result", reply)
        assert reply["id"] == self.i and "result" in reply, reply
        return reply["result"]


class Batch:
    """A sealed dev batch: register, serve with the real S1 server, seal, replay."""

    def __init__(self, root: Path, rows):
        from deephaul.harness.run import register
        from deephaul.server.seeds import SeedStore
        from deephaul.core import engine
        self.root, self.rows, self.paths = root, rows, []
        self.seeds = SeedStore(backend=engine)
        commits = []
        batch = dict(schema="deephaul.job_registry/0.2", run_id=root.name, phase=0, prereg_sha=None,
                     parent_sha=None, rows=sorted(rows, key=lambda r: r["job_id"]))
        register(root, batch, signed_parent=None, signed_study=None, membership={},
                 commit=lambda kind, value: commits.append(value))
        self.registry_sha = commits[0]["registry_sha"]

    @contextmanager
    def server(self):
        args = [sys.executable, "-B", "-m", "deephaul.server.main", "--role", "harness",
                "--run-dir", str(self.root), "--run-id", self.root.name, "--registry-sha", self.registry_sha,
                "--engine-git", ENGINE, "--started-utc", UTC]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT) as child:
            try:
                yield Rpc(child)
            finally:
                child.stdin.close()
                assert child.wait(timeout=60) == 0

    def seal(self):
        from deephaul.core.canon import canon
        from deephaul.harness.budget import InvocationJournal
        from deephaul.harness.run import seal
        from deephaul.core import engine
        from deephaul.core.rng import seed_commitment
        rows = [[f"dev:{s:03d}", s, seed_commitment(s), engine.generate_world(s, engine.make_config()).attempt]
                for s in range(128)]
        metadata = dict(rules_version="dh-0.2.1", engine_git=ENGINE, numpy=np.__version__,
                        python=platform.python_version(), started_utc=UTC, ended_utc=UTC,
                        reference_set_hash=None, seed_set_hash=_digest(canon(rows)))
        commits = []
        seal(self.root, metadata, ledger=InvocationJournal(self.root), signed_registry=self.registry_sha,
             signed_authority=self.registry_sha, log_paths=self.paths, commit=lambda k, v: commits.append(v))
        self.anchors = dict(manifest_sha=commits[0]["manifest_sha"], registry_sha=commits[0]["registry_sha"],
                            prereg_sha=commits[0]["authority_sha"])

    def validate(self):
        from deephaul.tools.replay import validate
        return [validate(self.root / path, self.seeds, self.root, **self.anchors) for path in self.paths]


def play(batch: Batch, expert, configs_by_sha):
    """Drive every registered job through play.act with the in-process expert."""
    results = []
    with batch.server() as rpc:
        for row in batch.rows:
            params = {k: row[k] for k in ("config", "job_id", "seed_ref", "agent")}
            start = rpc("episode.start", dict(params, run_id=batch.root.name))
            batch.paths.append(start["episode_id"] + ".jsonl")
            obs = start["observation"]
            cfg = expert.ExpertConfig.from_dict(configs_by_sha[row["agent"]["config_sha256"]])
            policy = expert.ExpertPolicy(cfg)
            config = row["config"]
            policy.reset(dict(mode=config["mode"], variant=config["variant"], profile=config["profile"],
                              width=len(obs["known_terrain"][0]), height=len(obs["known_terrain"]),
                              action_set=config["action_set"], tick_budget=config["tick_budget"],
                              call_cap=config["call_cap"], rules_version=config["rules_version"]))
            bad = repeats = 0
            cpu_max = 0.0
            last = None
            while obs["status"]["outcome"] == "running":
                t = time.process_time()
                action = policy.act(obs)
                cpu_max = max(cpu_max, time.process_time() - t)
                result = rpc("play.act", dict(episode_id=start["episode_id"], i=obs["status"]["calls_used"] + 1,
                                              action=action))
                reply = result["reply"]
                bad += reply.get("error") == "bad_action"
                status = result["observation"]["status"]
                if last == action and status["tick"] == obs["status"]["tick"] and status["pos"] == obs["status"]["pos"]:
                    repeats += 1
                last = action
                obs = result["observation"]
            final = rpc("episode.finalize", dict(episode_id=start["episode_id"]))
            results.append(dict(job_id=row["job_id"], seed=int(row["seed_ref"][4:]),
                                variant=config["variant"], config_sha256=row["agent"]["config_sha256"],
                                outcome=final["outcome"], haul=final["haul"], ticks=final["ticks"],
                                calls=final["calls"], bad=bad, repeats=repeats, cpu_max=round(cpu_max, 3),
                                final_hash=final["final_hash"]))
    batch.seal()
    return results


def _server_worker(args):
    root, api, config_dict, seeds, variant = args
    with expert_modules(Path(api)) as expert:
        rows = [expert_job(expert, config_dict, s, variant) for s in seeds]
        batch = Batch(Path(root), rows)
        results = play(batch, expert, {expert.config_sha256(config_dict): config_dict})
        reports = batch.validate()
    for res, rep in zip(results, reports):
        res["replay"] = rep["status"]
    return results


def server_sweep(tmp: Path, api: Path, config_dicts, seeds, variants, workers=MAX_WORKERS):
    """Dev episodes through the real server, one sealed batch per (config, variant)."""
    jobs = []
    for i, cfg in enumerate(config_dicts):
        for v in variants:
            jobs.append((str(tmp / f"b2-{i:02d}-{v}"), str(api), cfg, list(seeds), v))
    if workers <= 1:
        return [r for job in jobs for r in _server_worker(job)]
    with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool:
        return [r for batch in pool.map(_server_worker, jobs) for r in batch]


def _inproc_worker(args):
    api, config_dict, seed, variant = args
    with expert_modules(Path(api)) as expert:
        state, actions, stats = run_inprocess(expert, dev_state(seed, variant), config_dict)
        from deephaul.core import engine
        return dict(seed=seed, variant=variant, config_sha256=expert.config_sha256(config_dict),
                    outcome=state.outcome, haul=engine.haul(state), ticks=state.tick, calls=state.calls,
                    bad=stats["bad"], repeats=stats["repeats"], cpu_max=round(stats["cpu_max"], 3),
                    cpu=round(stats["cpu"], 2))


def inprocess_sweep(api: Path, config_dicts, seeds, variants, workers=MAX_WORKERS):
    jobs = [(str(api), c, s, v) for c in config_dicts for v in variants for s in seeds]
    with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool:
        return list(pool.map(_inproc_worker, jobs, chunksize=1))


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def save_fixture(name, data):
    FIXTURES.mkdir(exist_ok=True)
    (FIXTURES / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
