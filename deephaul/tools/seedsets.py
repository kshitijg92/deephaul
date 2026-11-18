"""Structural membership, registered planner searches, and reference qualification."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np

from deephaul.core import constants as C, engine
from deephaul.core.canon import canon, log_record_hash, log_record_loads, request_canon, strict_loads
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.rng import heldout_seed, salt_commitment, seed_commitment
from deephaul.core.types import UnsolvableSeed
from deephaul.harness import run
from deephaul.harness.budget import InvocationJournal, atomic_write, locked
from deephaul.harness.bundle import build_bundle, bundle_digest
from deephaul.harness.sandbox import ControllerDriver
from deephaul.planners.a.plan import plan_state as plan_a
from deephaul.planners.b.plan import plan_state as plan_b
from deephaul.schemas.validate import validate as schema, validate_audit_link
from deephaul.server.rpc import build_identity
from deephaul.server.seeds import SeedStore
from deephaul.tools import replay, upper_bound

PACKAGE = Path(__file__).resolve().parents[1]
PLANNERS = ("P_A", "P_B")
VARIANTS = ("fog", "full")
LADDER = (600, 1200, 2400)


def digest(data):
    return sha256(data).hexdigest()


def save(root, obj):
    return run.archive(root, "evidence/v1", canon(obj))


def index(root, kind, refs):
    obj = dict(schema="deephaul.phase_evidence/0.2", kind=kind,
               files=[dict(name=k, **refs[k]) for k in sorted(refs)])
    schema("phase_evidence", obj)
    return save(root, obj)


def publish_summaries(root, **values):
    refs = {}
    for name, value in values.items():
        if name not in ("validity", "operations", "bound_controls", "frp_offline_controls", "strength"):
            raise ValueError("unknown phase summary")
        schema(name, value)
        refs[name] = save(root, value)
    return refs


def audit_link(root, source, audit_index, *, index_root=None):
    """Authenticate an external run at its own barrier before linking its relative index."""
    schema("audit_source", source)
    audit_root = root.parent / source["run_id"]
    raw = run.checked_bytes(index_root or audit_root, audit_index)
    nested = run.document(index_root or audit_root, audit_index)
    schema("audit_evidence", nested)
    refs = {entry["name"]: entry for entry in nested["files"]}
    for entry in refs.values():
        if not (audit_root / entry["path"]).resolve().is_relative_to(audit_root.resolve()):
            raise ValueError("audit artifact outside its run")
        run.checked_bytes(audit_root, entry)
    manifest = run.document(audit_root, refs["manifest"])
    schema("run_manifest", manifest)
    if (manifest["run_id"], manifest["registry_sha"], manifest["prereg_sha"]) != (
            source["run_id"], source["registry_sha"], source["authority_sha"]):
        raise ValueError("wrong audit run or authority")
    link = run.archive(root, "evidence/v1", raw)
    phase = dict(schema="deephaul.phase_evidence/0.2", kind="evidence", files=[dict(name="audit_evidence", **link)])
    validate_audit_link(phase, root.name, source, raw)
    return link


def admission(salt=None, *, generate=engine.generate_world, derive=heldout_seed):
    config = engine.make_config()
    config_sha = digest(canon(asdict(config)))
    held = salt is not None
    size = 192 if held else 128
    counter = size
    seen, rows, rejections = set(), [], []
    for slot in range(size):
        candidate = slot
        while True:
            if len(seen) >= 384:
                raise ValueError("384 candidate attempts exhausted")
            seed = derive(salt, candidate) if held else candidate
            if seed in seen:
                raise ValueError("duplicate derived physical seed")
            seen.add(seed)
            try:
                world = generate(seed, config)
                break
            except UnsolvableSeed:
                if not held:
                    raise
                rejections.append(dict(source_index=candidate, reason="UnsolvableSeed"))
                candidate, counter = counter, counter + 1
        rows.append(dict(logical_ref=(f"heldout:H{slot:03d}" if held else f"dev:{slot:03d}"),
                         source_index=candidate, seed_commitment=seed_commitment(seed), world_attempt=world.attempt,
                         config_hash=config_sha, planner_runs=[], qualification=dict(status="pending", reason=None),
                         exposed=False, a_ref_reason="not_scheduled", **dict.fromkeys(("h_cold", "cold_jobs",
                         "h_rand", "ub_market", "ub_list", "ub_inputs", "ub_transport", "a_ref", "h_ref",
                         "ref_source", "ref_frozen_hash"))))
    membership = [[r[k] for k in ("logical_ref", "source_index", "seed_commitment", "world_attempt")] for r in rows]
    result = dict(schema="deephaul.manifest/0.2", rows=rows, rejections=rejections, candidates_used=counter,
                  parent_sha=None, reference_evidence=None, membership_sha=digest(canon(membership)),
                  salt_commitment=salt_commitment(salt) if held else None)
    schema("seed_manifest", result)
    return result


def rank(result):
    if not result["arrived"]:
        return (1,)
    h, t = result["haul"], result["arrival_tick"]
    objective = (-h, t) if result["objective"] == "haul" else (t, -h)
    return (0, *objective, result["calls"], canon(result["actions"]))


def failures(pair, anchors):
    if set(pair) != set(PLANNERS) or set(anchors) != set(VARIANTS):
        raise ValueError("incomplete qualification")
    cold = max(p["haul"] for p in pair.values())
    for scores in anchors.values():
        if len(scores) != 8 or any(type(h) is not int or h < 0 for h in scores):
            raise ValueError("expected eight validated nonnegative random Hauls")
    if any(10 * sum(s) > 8 * cold for s in anchors.values()):
        return PLANNERS
    return tuple(p for p in PLANNERS if not pair[p]["arrived"] or pair[p]["haul"] < 1)


def convergence(pairs):
    """Pairs contain two standard planner results and their own 4b continuations."""
    if len(pairs) != 24:
        raise ValueError("check 2 requires 24 slots")
    gains, before_sum, after_sum = [], 0, 0
    for before, after in pairs:
        if any(not a["arrived"] and b["arrived"] for a, b in zip(before, after, strict=True)):
            return False
        a, b = (max(r["haul"] for r in panel) for panel in (before, after))
        if not a and b:
            return False
        gains.append(Fraction(b-a, a) if a else Fraction(0))
        before_sum += a
        after_sum += b
    return (before_sum > 0 and 100 * after_sum <= 101 * before_sum and median(gains) <= Fraction(1, 100)
            and max(gains) <= Fraction(1, 10) and sum(v > Fraction(3, 100) for v in gains) <= 2)


def check_budget(job_id, budget, result, outer_cpu_s=None):
    """§6.4: budget_s covers all work after entering plan_state (P0-01). Zero tolerance."""
    if result["cpu_s"] > budget:
        raise ValueError(f"{job_id} reported {result['cpu_s']} CPU seconds with a {budget}-second budget")
    if outer_cpu_s is not None and outer_cpu_s > budget:
        raise ValueError(f"{job_id} used {outer_cpu_s} outer CPU seconds with a {budget}-second budget")


def code_hash(planner):
    folder = PACKAGE / "planners" / {"P_A": "a", "P_B": "b"}[planner]
    paths = [p for p in sorted(folder.glob("*.py")) if p.name != "__init__.py" or planner == "P_A"]
    return digest(canon([[p.name, digest(p.read_bytes())] for p in paths]))


def make_job(job_id, ref, commitment, cfg, agent, purpose, phase, *, replay_of=None):
    rollout = agent.get("rollout")
    grant = dict(kind="ordinary") if rollout is None else dict(kind="random", rollout=rollout)
    return dict(job_id=job_id, phase=phase, agent=agent, agent_tag="sha256:"+digest(canon(agent)),
                config=asdict(cfg), seed_ref=ref, seed_commitment=commitment, rollout=rollout, grant=grant,
                launcher_key=None, canary_run_id=None, purpose=purpose, replay_of=replay_of)


@contextmanager
def server(root, head, extra):
    cmd = [sys.executable, "-B", "-m", "deephaul.server.main", "--role", "harness", "--run-dir", str(root),
           "--run-id", root.name, "--registry-sha", head, *extra]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True) as proc:
        def call(method, params):
            frame = dict(jsonrpc="2.0", id=1, method=method, params=params)
            stem = "rpc_" + method.replace(".", "_")
            schema(stem + "_request", frame)
            proc.stdin.write(request_canon(frame) + b"\n")
            proc.stdin.flush()
            reply = strict_loads(proc.stdout.readline())
            schema("rpc_error" if "error" in reply else stem + "_result", reply)
            if "error" in reply or reply["id"] != 1:
                raise ValueError(f"{method}: {reply.get('error', 'wrong id')}")
            return reply["result"]
        try:
            yield call
        finally:
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise ValueError("server exited unsuccessfully")


def _play(rpc, root, job, actions, *, open_loop=False):
    start = rpc("episode.start", dict(run_id=root.name, **{k:job[k] for k in ("job_id","agent","seed_ref","config")}))
    eid, obs = start["episode_id"], start["observation"]
    for action in actions:
        if obs["status"]["outcome"] != "running":
            if open_loop:
                break
            raise ValueError("planner submitted actions after termination")
        obs = rpc("play.act", dict(episode_id=eid, i=obs["status"]["calls_used"]+1, action=action))["observation"]
    if open_loop and obs["status"]["outcome"] == "running":
        rpc("play.act", dict(episode_id=eid, i=obs["status"]["calls_used"]+1, action={"type":"end_run"}))
    return rpc("episode.finalize", dict(episode_id=eid))


def records(root, entry):
    """Read the exact sealed bytes consumed by a measurement, including every chain link."""
    rows = []
    prev = "0" * 64
    with (root / entry["log"]).open("rb") as stream:
        for line in stream:
            rec = log_record_loads(line)
            if not line.endswith(b"\n") or rec["prev"] != prev or rec["hash"] != log_record_hash(rec):
                raise ValueError("changed episode bytes")
            prev = rec["hash"]
            rows.append(rec)
    if prev != entry["final_hash"] or rows[0]["job_id"] != entry["job_id"]:
        raise ValueError("episode differs from validated barrier")
    return rows


class MeasuredRun:
    """Register, execute, seal and replay each sub-batch before returning any scores."""

    def __init__(self, root, membership, *, phase=0, registry_sha=None, authority_sha=None, salt_path=None,
                 commit=None, probes=None, forecasts=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.membership = membership
        self.phase, self.head, self.authority = phase, registry_sha, authority_sha
        self.held = membership["salt_commitment"] is not None
        self.external_registry = registry_sha is not None
        self.commit = commit or self._commit_dev
        self.local_head = self.root/"evidence/v1/dev-registry-head.json"
        if registry_sha is None and not self.held and self.local_head.exists():
            pin = run.document(self.root,strict_loads(self.local_head.read_bytes()))
            self.head,self.authority = pin["registry_sha"],pin["authority_sha"]
        self.registered, _ = run.registry(self.root, self.head)
        self.reference_hash = None
        self.ledger_logs = []
        self.probes, self.forecasts = probes, forecasts
        self.files, self.logs = {}, {}
        self.extra = []
        if self.held:
            if not (salt_path and authority_sha and registry_sha):
                raise ValueError("held-out measurements need the study signer and private seed store")
            manifest = save(self.root, membership)
            self.extra = ["--heldout-manifest", str(self.root / manifest["path"]), "--salt-file", str(salt_path)]
        self.seeds = SeedStore(backend=engine, heldout_manifest=membership if self.held else None,
                               salt=salt_path.read_bytes() if self.held else None)
        self.commitments = {r["logical_ref"]:r["seed_commitment"] for r in membership["rows"]}
        self.git, self.utc = build_identity()
        self.ended_utc = self.utc

    def _commit_dev(self, kind, value):
        if (self.held or self.external_registry) and kind == "registry":
            raise ValueError("new phase jobs require an independently committed H1 registry")
        save(self.root, dict(kind=kind, barrier=value))
        if kind=="registry":
            with locked(self.root/"locks/v1-dev-registry"):
                if self.local_head.exists():
                    last = run.document(self.root,strict_loads(self.local_head.read_bytes()))
                    if last["registry_sha"]!=value["parent_sha"]:
                        raise ValueError("phase registry changed while scheduling jobs")
                pin = dict(registry_sha=value["registry_sha"],authority_sha=self.authority or value["registry_sha"])
                atomic_write(self.local_head,canon(save(self.root,pin)))

    def register(self, rows):
        missing = []
        for row in rows:
            old = self.registered.get(row["job_id"])
            if old is None:
                missing.append(row)
            elif canon(row) != canon(old):
                raise ValueError("registered job changed on retry")
        if not missing:
            return
        batch = dict(schema="deephaul.job_registry/0.2", run_id=self.root.name, phase=self.phase,
                     prereg_sha=self.authority if self.held else None, parent_sha=self.head,
                     rows=sorted(missing, key=lambda r:r["job_id"]))
        self.head = run.register(self.root, batch, signed_parent=self.head, signed_study=batch["prereg_sha"],
                                 membership=self.commitments, commit=self.commit)["sha256"]
        self.registered.update((r["job_id"], r) for r in missing)
        if self.authority is None:
            self.authority = self.head

    def capture(self, rows, perform, *, validation_inputs=None):
        self.register(rows)
        with server(self.root, self.head, self.extra) as rpc:
            finals = [perform(rpc, row) for row in rows]
        paths = [final["log"] for final in finals]
        ref = self.seal(list(dict.fromkeys(self.ledger_logs + paths)))
        entries = run.document(self.root, ref)["episodes"]
        by_id = {e["job_id"]:e for e in entries}
        for row in rows:
            job_id = row["job_id"]
            entry = by_id[job_id]
            providers = (replay.replay_inputs(evidence=index(self.root,"evidence",self.files),**validation_inputs)
                         if validation_inputs is not None else nullcontext())
            with providers:
                report = replay.validate(self.root/entry["log"],self.seeds,self.root,manifest_sha=ref["sha256"],
                                         prereg_sha=self.authority,registry_sha=self.head)
            if not report["ok"] or report["status"] != "valid_final":
                raise ValueError(f"{job_id} failed independent replay: {report}")
            self.files["validation/"+job_id] = save(self.root, report)
            self.logs[job_id] = entry
            if entry["metrics_sha"]:
                self.files["metrics/"+job_id] = dict(path=f"metrics/{entry['episode_id']}.json",
                                                      sha256=entry["metrics_sha"])
        return [records(self.root, by_id[r["job_id"]]) for r in rows]

    def seal(self, paths):
        metadata = dict(rules_version=engine.make_config().rules_version, engine_git=self.git, numpy=np.__version__,
                        python=platform.python_version(), started_utc=self.utc, ended_utc=self.ended_utc,
                        reference_set_hash=self.reference_hash, seed_set_hash=self.membership["membership_sha"])
        return run.seal(self.root, metadata, ledger=InvocationJournal(self.root), signed_registry=self.head,
                        signed_authority=self.authority, log_paths=paths, commit=self.commit)

    def evidence(self):
        self.files["manifest"] = self.seal([r["log"] for r in self.logs.values()])
        return index(self.root, "evidence", self.files)

    def planner_jobs(self, ref, cfg, name, budget, *, phase="cold", purpose="planner", search_seed=0,
                     tag="", paired=True):
        job_id = "-".join(filter(None, (ref.replace(":", "-"), name, cfg.mode, phase, str(budget), tag)))
        agent = dict(kind="planner", name=name, phase=phase, objective=cfg.mode, budget_s=budget,
                     search_seed=search_seed, code_sha256=code_hash(name))
        rows = []
        for variant in ([cfg.variant, "full" if cfg.variant == "fog" else "fog"] if paired else [cfg.variant]):
            config = replace(cfg, variant=variant)
            primary = variant == cfg.variant
            rows.append(make_job(job_id if primary else job_id+"-"+variant, ref, self.seeds.commitment(ref, config=config),
                                 config, agent, purpose if primary else "planner_replay", self.phase,
                                 replay_of=None if primary else job_id))
        return rows

    def planner(self, ref, cfg, name, budget, *, phase="cold", purpose="planner", schedule="standard", search_seed=0,
                incumbent=None, parent=None, tag="", planning=None):
        paired = planning is None
        rows = self.planner_jobs(ref,cfg,name,budget,phase=phase,purpose=purpose,search_seed=search_seed,
                                 tag=tag,paired=paired)
        job_id,agent = rows[0]["job_id"],rows[0]["agent"]
        source = self.seeds.fixture(ref, config=cfg)
        if source is None:
            seed = self.seeds.resolve(ref)
            world = engine.generate_world(seed, replace(cfg, profile="default"))
            source = engine.initial_state(world, cfg)
        # Register before starting the search. Both S1 executions reuse the one result.
        ckpts = self.root / "checkpoints" / ("pa" if name == "P_A" else "pb")
        ckpts.mkdir(parents=True, exist_ok=True)
        previous = ckpts / (parent["job_id"]+".bin") if parent else None
        if previous and digest(previous.read_bytes()) != parent["result"]["checkpoint_id"]:
            raise ValueError("checkpoint does not match parent")
        checkpoint = ckpts / (job_id+".bin")
        result = None
        plan_path = self.root / "evidence/v1/searches" / (job_id+".json")
        search_inputs = dict(incumbent_sha=digest(canon(incumbent)), code_sha=agent["code_sha256"],
                             parent_sha=parent["result"]["checkpoint_id"] if parent else None)
        def execute(rpc, row):
            nonlocal result
            if result is None:
                initial = planning(source) if planning else source
                with locked(self.root/"locks"/("search-"+digest(job_id.encode()))):
                    if plan_path.exists():
                        saved = run.document(self.root,strict_loads(plan_path.read_bytes()))
                        if saved["inputs"]!=search_inputs:
                            raise ValueError("search inputs changed on retry")
                        result, outer = saved["result"], saved.get("outer_cpu_s")
                    else:
                        start = time.process_time()
                        result = (plan_a if name == "P_A" else plan_b)(
                            initial, budget, schedule=schedule, search_seed=search_seed, incumbent=incumbent,
                            checkpoint_in=previous, checkpoint_out=checkpoint)
                        outer = time.process_time() - start
                        atomic_write(plan_path,canon(save(self.root,dict(inputs=search_inputs,result=result,
                                                                         outer_cpu_s=outer))))
                schema("plan_result", result)
                check_budget(job_id, budget, result, outer)
                if (result["code_hash"] != agent["code_sha256"] or result["initial_state_hash"] != state_hash(initial)
                    or result["checkpoint_id"] != digest(checkpoint.read_bytes())
                    or result["checkpoint_parent_sha"] != (parent["result"]["checkpoint_id"] if parent else None)
                    or result["world_hash"] != digest(canon(state_record(initial.world)))
                    or result["config_hash"] != digest(canon(asdict(cfg)))
                    or (result["objective"], result["schedule"], result["search_seed"]) != (cfg.mode, schedule, search_seed)):
                    raise ValueError("planner source or checkpoint identity mismatch")
            return _play(rpc, self.root, row, result["actions"], open_loop=not paired)
        logs = self.capture(rows, execute)
        if not paired:
            self.files["plan/"+job_id] = save(self.root, result)
            return logs[0]
        replays = {}
        for row, log in zip(rows, logs, strict=True):
            hdr, final = log[0], log[-1]
            if (final["outcome"], final["haul"], final["calls"], final["tick"] if result["arrived"] else None) != (
                    result["outcome"], result["haul"], result["calls"], result["arrival_tick"]):
                raise ValueError("planner summary differs from its executed actions")
            replays[row["config"]["variant"]] = dict(job_id=row["job_id"], log=self.logs[row["job_id"]]["log"],
                final_hash=final["hash"], initial_state_hash=hdr["initial_state_hash"], config_hash=digest(canon(hdr["config"])))
        origin = replays[cfg.variant]
        prior_work = parent["work_units_total"] if parent else 0
        measured = dict(planner=name, phase=phase, objective=cfg.mode, budget_s=budget, search_seed=search_seed,
                        schedule=schedule, job_id=job_id, log=origin["log"], log_final_hash=origin["final_hash"],
                        checkpoint_parent_sha=result["checkpoint_parent_sha"], replays=replays,
                        result={k:v for k,v in result.items() if k!="actions"}, work_units_total=result["work_units"],
                        work_units_this_run=result["work_units"]-prior_work,
                        cpu_s_total=result["cpu_s"] + (parent["cpu_s_total"] if parent else 0))
        schema("planner_run", measured)
        return measured, result

    def policies(self, ref, configs, *, oracle=None):
        """configs contains (job id, Config, Agent, deployed bundle, purpose) per policy."""
        rows = [make_job(i, ref, self.commitments[ref], cfg, agent, purpose, self.phase)
                for i, cfg, agent, bundle, purpose in configs]
        bundles = {i:Path(bundle) for i, _, _, bundle, _ in configs}
        if oracle:
            for row in rows:
                row["grant"] = dict(kind="diagnostic",projection=row["agent"]["oracle"],
                                    bundle_sha=bundle_digest(bundles[row["job_id"]]/"submission"))
        capability = {}
        ops = self.probes
        if ops is None:
            try:
                from deephaul.harness import probes as ops
            except ImportError:
                # SHIM(H2): no probe is due for a policy without answer_probe.
                class NoProbe:
                    @staticmethod
                    def due(*args):
                        return False
                ops = NoProbe
        forecasts = self.forecasts or getattr(ops, "forecasts", None)
        def execute(rpc,row):
            with locked(self.root/"locks"/("policy-"+digest(row["job_id"].encode()))):
                return execute_once(rpc,row)

        def execute_once(rpc, row):
            job_id = row["job_id"]
            start = dict(run_id=self.root.name,**{k:row[k] for k in ("job_id","config","agent","seed_ref")})
            if row["rollout"] is not None:
                start["baseline_rollout"] = row["rollout"]
            eid = rpc("episode.start",start)["episode_id"]
            cursor = rpc("episode.resume",dict(episode_id=eid,run_id=self.root.name))
            cfg_sha = row["agent"].get("config_sha256") or digest(canon(row["config"]))
            deployment = bundle_digest(bundles[job_id]/"submission")
            binding_path = self.root/"evidence/v1/policy-bindings"/(eid+".json")
            if cursor["done"]:
                # Reuse the original process measurements and diagnostic grant on retry.
                stored = run.document(self.root,strict_loads(binding_path.read_bytes()))
                metrics = strict_loads((self.root/"metrics"/(eid+".json")).read_bytes())
                completed = stored.get("metrics_sha")
                if completed and completed!=digest((self.root/"metrics"/(eid+".json")).read_bytes()):
                    raise ValueError("closed policy metrics differ from completed capture")
                if (stored["job"]!=row or stored["bundle_sha"]!=deployment or metrics["bundle_sha"]!=deployment
                    or metrics["config_sha"]!=cfg_sha):
                    raise ValueError("closed policy has a different registration or deployment")
                capability[job_id] = stored["supports_probe"]
                if oracle:
                    self.files["grant/"+job_id] = stored["grant"]
                return rpc("episode.finalize",dict(episode_id=eid))
            if cursor["calls"]:
                raise ValueError("open CPU episode requires the original H3 supervisor")
            inject = oracle(self.root,row,bundles[job_id],rpc,start=start,evidence=self.files) if oracle else None
            driver = ControllerDriver.start(rpc=rpc, probes=ops, forecasts=forecasts,run_dir=self.root,
                                            root=bundles[job_id],row=row,inject_oracle=inject)
            try:
                capability[job_id] = driver.supports_probe
                if driver.supports_probe and (forecasts is None or not hasattr(ops,"choose_seq")):
                    raise ValueError("probe-capable policy requires public forecast providers")
                bound = dict(job=row,bundle_sha=deployment,supports_probe=driver.supports_probe,
                             grant=self.files.get("grant/"+job_id))
                atomic_write(binding_path,canon(save(self.root,bound)))
                final = driver.run(config_sha=cfg_sha)
                bound["metrics_sha"] = digest((self.root/"metrics"/(eid+".json")).read_bytes())
                atomic_write(binding_path,canon(save(self.root,bound)))
                return final
            finally:
                driver.sandbox.close()
        providers = dict(probes=ops,forecasts=forecasts,controller_probes=lambda job:capability[job["job_id"]])
        return self.capture(rows,execute,validation_inputs=providers)


def random_bundle(root):
    destination = root / "bundles/random"
    with locked(root / "locks/build-random"):
        with TemporaryDirectory() as tmp:
            staging = Path(tmp)
            subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(staging / "api")],
                           check=True, stdout=sys.stderr)
            submission = staging / "source"
            submission.mkdir()
            (submission / "policy.py").write_bytes((PACKAGE / "agents/random_agent.py").read_bytes())
            bundle = build_bundle(staging / "bundle", submission=submission, api=staging / "api/dh_api",
                                  rules=PACKAGE.parent / "docs/RULES.md", api_doc=PACKAGE.parent / "docs/API.md")
            if destination.exists():
                if any((destination / p.relative_to(bundle.root)).read_bytes() != p.read_bytes()
                       for p in bundle.root.rglob("*") if p.is_file()) or bundle_digest(destination/"submission") != bundle.bundle_sha:
                    raise ValueError("random runtime differs from the frozen build")
            else:
                import shutil
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(bundle.root, destination)
    return destination


def random_jobs(ref, bundle):
    jobs = []
    for v in VARIANTS:
        for i in range(8):
            agent = dict(kind="script", name="random", rollout=i, config_sha256=None)
            jobs.append((f"{ref.replace(':','-')}-random-{v}-{i}", engine.make_config(variant=v), agent,
                         bundle, "qualification"))
    return jobs


def random_anchors(session, ref, bundle):
    logs = session.policies(ref, random_jobs(ref,bundle))
    return {v:[log[-1]["haul"] for log in logs if log[0]["config"]["variant"] == v] for v in VARIANTS}


def verified_bound_inputs(root, opening, *, fresh):
    """Authenticate X1's numeric input against the physical opening and the frozen tables."""
    p = C.profile(opening.config.profile)
    r = opening.rig
    constants = dict(profile=asdict(p),bit_ticks=C.BIT_TICKS,bit_fuel_pct=C.BIT_FUEL_PCT,
                     ore_mass=C.ORE_MASS,market_floor=C.MARKET_FLOOR,market_step=C.MARKET_STEP)
    constant_ref = save(root,constants)
    start = None if fresh else dict(y=r.y,credits=r.credits,cargo=list(r.cargo),sold_surface=list(opening.sold_surface),
                                    hold_tier=r.tiers[2],shield_tier=r.tiers[3])
    inputs = dict(ore_counts=[int((opening.ore==i).sum()) for i in range(1,7)],prices=list(opening.world.rules.price),
                  start=start,lp=None)
    actual = upper_bound.bound_inputs(opening,fresh_reset=fresh)
    expected = dict(inputs,inputs_sha=digest(canon(inputs)),reset_hash=state_hash(opening),
                    constants_hash=constant_ref["sha256"],certificate_sha=None)
    if actual!=expected:
        raise ValueError("bound input differs from registered opening or constants")
    return expected


def qualify_slot(session, row, rung, anchors, *, sprint=False):
    if rung not in LADDER:
        raise ValueError("invalid standard rung")
    ref = row["logical_ref"]
    budget = 60 if ref.startswith("dev:") and 32 <= int(ref[-3:]) < 64 else rung
    cfg = engine.make_config()
    std = {p:session.planner(ref, cfg, p, budget) for p in PLANNERS}
    runs = list(row["planner_runs"]) + [std[p][0] for p in PLANNERS]
    kept = std.copy()
    for p in failures({p:v[1] for p,v in std.items()}, anchors):
        new = session.planner(ref, cfg, p, budget*4, phase="audit", schedule="audit", search_seed=1,
                              tag="qualification")
        runs.append(new[0])
        if rank(new[1]) < rank(std[p][1]):
            kept[p] = new
    bad = failures({p:v[1] for p,v in kept.items()}, anchors)
    initial = engine.reset(session.seeds.resolve(ref), cfg)
    ub = verified_bound_inputs(session.root,initial,fresh=True)
    profile = C.profile(cfg.profile)
    bounds = profile, ub["ore_counts"], ub["prices"]
    sprint_runs = [session.planner(ref, engine.make_config("sprint"), p, 600) for p in PLANNERS] if sprint else []
    runs.extend(r for r, _ in sprint_runs)
    a_ref = min((v["arrival_tick"] for _, v in sprint_runs if v["arrived"]), default=None)
    cold_jobs = {prefix+"_"+suffix:records[p][0]["job_id"] for prefix,p in zip(("pa","pb"),PLANNERS)
                 for suffix, records in (("standard", std), ("retained", kept))}
    return dict(row, planner_runs=runs, cold_jobs=cold_jobs, h_cold=max(kept[p][1]["haul"] for p in PLANNERS),
                h_rand={v:sum(anchors[v])/8 for v in VARIANTS}, ub_inputs=ub,
                ub_list=upper_bound.list_bound(*bounds), ub_market=upper_bound.market_bound(*bounds),
                qualification=dict(status="reference_failed" if bad else "ok",
                                   reason="cold_qualification" if bad else None),
                a_ref=a_ref, a_ref_reason=None if a_ref is not None else "no_sprint_reference" if sprint else "not_scheduled")


def measure(session, slots, rung=600):
    snapshot = deepcopy(session.membership)
    snapshot["parent_sha"] = save(session.root, session.membership)["sha256"]
    bundle = random_bundle(session.root)
    # Freeze the entire standard batch before a single search result or policy action.
    ordinary = []
    for slot in slots:
        ref = snapshot["rows"][slot]["logical_ref"]
        for i,cfg,agent,_,purpose in random_jobs(ref,bundle):
            ordinary.append(make_job(i,ref,session.commitments[ref],cfg,agent,purpose,session.phase))
        for planner in PLANNERS:
            budget = 60 if not session.held and 32<=slot<64 else rung
            ordinary.extend(session.planner_jobs(ref,engine.make_config(),planner,budget))
            if slot<(16 if session.held else 32):
                ordinary.extend(session.planner_jobs(ref,engine.make_config("sprint"),planner,600))
    session.register(ordinary)
    for slot in slots:
        row = snapshot["rows"][slot]
        ref = row["logical_ref"]
        anchors = random_anchors(session, ref, bundle)
        session.files["random/"+ref] = save(session.root, anchors)
        snapshot["rows"][slot] = qualify_slot(session, row, rung, anchors, sprint=slot < (16 if session.held else 32))
    schema("seed_manifest", snapshot)
    return snapshot


def convert(log, source, target):
    """Convert one independently validated arriving log to a portable incumbent."""
    header, final = log[0], log[-1]
    if (header["initial_state_hash"] != state_hash(source) or final["rec"] != "final" or final["outcome"] != "arrived"
        or source.config.mode != "haul" or replace(target.config, variant=source.config.variant) != source.config):
        raise ValueError("incompatible incumbent opening")
    # Different knowledge on a companion is expected. Everything physical, including
    # the checkpoint history and resources, must agree.
    physical = lambda s: {k:v for k,v in state_record(s).items() if k not in ("know","know_rev","config","plan")}
    if physical(source) != physical(target):
        raise ValueError("incompatible incumbent world or rig")
    actions = []
    original = source
    for rec in log[1:-1]:
        if rec["rec"] != "step":
            continue
        action, reply = rec["parsed"], rec["reply_full"]
        original, actual = engine.step(original,action)
        if actual!=reply or state_hash(original)!=rec["state_hash"]:
            raise ValueError("source receipt differs from registered start")
        if not action or reply["kind"] == "preview" or not reply["ok"]:
            continue
        if action["type"]=="moves":
            if reply["executed"]:
                actions.append(action)
        elif action["type"] in ("move_to","return_to_base"):
            pos = tuple(reply["d"]["pos"][0])
            seq = []
            for event in reply["events"]:
                if event["e"] in ("dig", "move", "fall"):
                    x, y = event["pos"]
                    if event["e"] != "fall":
                        seq.append({(0,1):"D",(0,-1):"U",(-1,0):"L",(1,0):"R"}[x-pos[0],y-pos[1]])
                    pos = x, y
            if len(seq) != reply["executed"]:
                raise ValueError("incomplete primitive trace")
            actions.extend(dict(type="moves", seq="".join(seq[i:i+64])) for i in range(0,len(seq),64))
        else:
            actions.append(action)
    if (original.outcome!="arrived" or engine.haul(original)!=final["haul"] or original.tick!=final["tick"]
        or original.calls!=final["calls"]):
        raise ValueError("source witness differs from original final")
    tips = {}
    for start in (source, target):
        state = start
        for act in actions:
            if state.outcome != "running":
                raise ValueError("incumbent exceeds call or tick capacity")
            state, reply = engine.step(state, act)
            if not reply["ok"]:
                raise ValueError("converted action refused")
        if state.outcome != "arrived" or engine.haul(state) != final["haul"]:
            raise ValueError("nonportable witness")
        tips[start.config.variant] = state_hash(state)
    if set(tips) != set(VARIANTS):
        raise ValueError("conversion requires distinct variant starts")
    return dict(actions=actions, config_hash=digest(canon(asdict(target.config))), world_hash=digest(canon(
                state_record(target.world))), initial_state_hash=state_hash(target), source_log_hash=final["hash"]), tips


def cold_violations(rows, trajectories, previous=()):
    cold = {r["logical_ref"]:r["h_cold"] for r in rows}
    slots = set(previous)
    for log in trajectories:
        header, final = log[0], log[-1]
        if (final["rec"] == "final" and header["agent"]["kind"] != "planner" and header["config"]["mode"] == "haul"
                and final["haul"] > cold[header["seed_ref"]]):
            slots.add(header["seed_ref"])
    return sorted(slots)


def check_frozen(rows, trajectories, violations):
    by_ref = {r["logical_ref"]:r for r in rows}
    for log in trajectories:
        header, final = log[0], log[-1]
        if final["rec"] != "final" or header["config"]["mode"] != "haul":
            continue
        row = by_ref[header["seed_ref"]]
        bounds = [row[k] for k in ("h_ref","ub_market","ub_list","ub_transport") if row[k] is not None]
        if row["h_ref"] is None or row["ub_market"] is None or final["haul"] > min(bounds):
            raise ValueError("validated Haul exceeds the frozen reference or bound")
    lifts = [Fraction(r["h_ref"],r["h_cold"]) if r["h_cold"] else float("inf") if r["h_ref"] else 1 for r in rows]
    return 20 * len(set(violations)) <= len(rows) and median(lifts) <= Fraction(101,100)


def polish_slot(session, row, policy_logs, *, stage, new_job_ids, run_polish=True):
    ref = row["logical_ref"]
    cfg = engine.make_config()
    openings = {v:engine.reset(session.seeds.resolve(ref), replace(cfg, variant=v)) for v in VARIANTS}
    runs = list(row["planner_runs"])
    portable, original, source_ranks = [], [], {}
    def consider(log):
        h, end = log[0], log[-1]
        if h["seed_ref"] != ref or h["config"]["mode"] != "haul":
            raise ValueError("unexpected witness in polish")
        if end["rec"] != "final" or end["outcome"] != "arrived":
            return
        v = h["config"]["variant"]
        submitted = [r["parsed"] for r in log if r["rec"]=="step"]
        source_ranks[h["job_id"]] = (-end["haul"],end["tick"],end["calls"],canon(submitted))
        try:
            inc, tips = convert(log, openings[v], openings["full" if v=="fog" else "fog"])
            inc.update(initial_state_hash=state_hash(openings["fog"]), config_hash=digest(canon(asdict(cfg))))
            session.files["conversion/"+h["job_id"]] = save(session.root, dict(incumbent=inc, replays=tips))
            portable.append((source_ranks[h["job_id"]], h["job_id"], inc))
        except ValueError as exc:
            session.files["conversion/"+h["job_id"]] = save(session.root, dict(error=str(exc), source_log_hash=end["hash"]))
        original.append(dict(logical_ref=ref, job_id=h["job_id"], variant=v, final_hash=end["hash"], haul=end["haul"]))
    for rec in runs:
        if rec["objective"]=="haul":
            consider(records(session.root, session.logs[rec["job_id"]]))
    for log in policy_logs:
        consider(log)
    best = min(portable, default=(None,None,None))
    strongest = best[2]
    input_name = "polish-input/"+ref
    old = session.files.get(input_name)
    old_source = run.document(session.root,old)["job_id"] if old else None
    new_controller = any(log[0]["job_id"]==best[1] and log[0]["agent"]["kind"]=="controller"
                         for log in policy_logs)
    repolish = not session.held and new_controller and best[1]!=old_source and not run_polish
    if run_polish or repolish:
        tag = "controllers" if repolish else stage
        session.files[input_name] = save(session.root,dict(job_id=best[1],source_sha=digest(canon(strongest))))
        measured, _ = session.planner(ref, cfg, "P_B", 300, phase="polish", incumbent=strongest, tag=tag)
        runs.append(measured)
        consider(records(session.root, session.logs[measured["job_id"]]))
    new = {x["job_id"] for x in original if x["job_id"] in new_job_ids and x["haul"] > row["h_cold"]}
    if new:
        best_new = min((t for t in portable if t[1] in new), default=None)
        # Break Haul ties using the validated original tick, calls and actions.
        winner = min((x for x in original if x["job_id"] in new),key=lambda x:source_ranks[x["job_id"]])
        warm = best_new if best_new and best_new[1]==winner["job_id"] else min(portable, default=None)
        b = next(r["budget_s"] for r in runs if r["job_id"] == row["cold_jobs"]["pb_standard"])
        for p in PLANNERS:
            if any(r["phase"]=="rescue" and r["planner"]==p and r["job_id"].endswith("-"+stage) for r in runs):
                continue
            m, _ = session.planner(ref, cfg, p, 4*b, phase="rescue", search_seed=1, schedule="audit",
                                   incumbent=warm[2] if warm else None, tag=stage)
            runs.append(m)
    def validated_rank(i):
        m = runs[i]
        actions = [r["parsed"] for r in records(session.root, session.logs[m["job_id"]]) if r["rec"]=="step"]
        return rank(dict(m["result"], actions=actions))
    win = min((i for i,r in enumerate(runs) if r["objective"]=="haul"), key=validated_rank)
    value = runs[win]["result"]["haul"]
    source = dict(kind="planner", index=win)
    uncovered = sorted((x for x in original if x["haul"] > value),key=lambda x:x["job_id"])
    if uncovered:
        witness = max(uncovered, key=lambda x:x["haul"])
        source = dict(kind="nonportable", **{k:witness[k] for k in ("job_id","variant","final_hash")})
        value = witness["haul"]
    return dict(row, planner_runs=runs, h_ref=value, ref_source=source), uncovered


def reached_convergence(session, snapshot, slots):
    pairs = []
    for slot in slots:
        row = snapshot["rows"][slot]
        standards = {r["job_id"]:r for r in row["planner_runs"]}
        before, after = [], []
        for p, key in zip(PLANNERS, ("pa_standard","pb_standard"), strict=True):
            std = standards[row["cold_jobs"][key]]
            audit, result = session.planner(row["logical_ref"], engine.make_config(), p, 3*std["budget_s"],
                phase="audit", schedule="audit", parent=std, search_seed=std["search_seed"], tag="convergence")
            row["planner_runs"].append(audit)
            before.append(std["result"])
            after.append(result)
        pairs.append((before, after))
    return convergence(pairs)


def slots_arg(value, maximum):
    slots = []
    for part in value.split(","):
        ends = part.split("-")
        if len(ends) == 1 and ends[0].isdigit():
            slots.append(int(part))
        elif len(ends) == 2 and all(s.isdigit() for s in ends) and int(ends[0]) <= int(ends[1]):
            slots.extend(range(int(ends[0]), int(ends[1])+1))
        else:
            raise ValueError("expected a comma-separated list of seed numbers or inclusive ranges")
    if not slots or len(set(slots)) != len(slots) or min(slots)<0 or max(slots)>maximum:
        raise ValueError("invalid or repeated seed")
    return sorted(slots)


def outputs(**refs):
    return dict(status="ok", reason=None, outputs=refs, next="none")


def restore_evidence(session, index_ref, *, manifest_ref=None):
    root = session.root
    idx = run.document(root,index_ref)
    schema("phase_evidence",idx)
    keys = [r["name"] for r in idx["files"]]
    if idx["kind"]!="evidence" or keys!=sorted(set(keys)):
        raise ValueError("invalid measurement evidence index")
    refs = {f["name"]:{k:f[k] for k in ("path","sha256")} for f in idx["files"]}
    for ref in refs.values():
        run.checked_bytes(root, ref)
    link = refs["manifest"]
    if manifest_ref and link["sha256"]!=manifest_ref["sha256"]:
        raise ValueError("wrong signed measurement manifest")
    manifest = run.document(root,link)
    schema("run_manifest",manifest)
    _, chain = run.registry(root,session.head)
    if (manifest["run_id"]!=root.name or manifest["prereg_sha"]!=session.authority
        or manifest["registry_sha"] not in chain or manifest["seed_set_hash"]!=session.membership["membership_sha"]):
        raise ValueError("measurement barrier or membership mismatch")
    reports = {}
    for entry in manifest["episodes"]:
        job_id = entry["job_id"]
        report = run.document(root,refs["validation/"+job_id])
        valid_status = "valid_final" if entry["status"]=="final" else "valid_missing"
        if not report["ok"] or report["status"]!=valid_status or report["log"]!=entry["log"]:
            raise ValueError("invalid measurement report: "+job_id)
        row = session.registered[job_id]
        if valid_status=="valid_missing" and row["purpose"]!="stage_b":
            raise ValueError("required measurement missing: "+job_id)
        if row["agent"]["kind"]=="llm_step":
            session.ledger_logs.append(entry["log"])
        if entry["metrics_sha"] and refs["metrics/"+job_id]["sha256"]!=entry["metrics_sha"]:
            raise ValueError("metrics differ from manifest")
        reports[job_id] = report
        session.logs[job_id] = entry
    session.files.update(refs)
    session.utc = manifest["started_utc"]
    session.ended_utc = manifest["ended_utc"]
    session.git = manifest["engine_git"]
    session.extra += ["--started-utc", session.utc, "--engine-git", session.git]
    return reports


def independence(session, *, authors=("P1","P2")):
    graph_script = PACKAGE.parent/"tests/integration/test_import_graph.py"
    env = dict(os.environ, PYTHONPATH=str(PACKAGE.parent), PYTHONDONTWRITEBYTECODE="1")
    audit = subprocess.run([sys.executable,"-B",str(graph_script)],cwd=PACKAGE.parent,
                           env=env,capture_output=True,check=True)
    graph = strict_loads(audit.stdout)
    roots = [(session.root/"checkpoints"/d).resolve() for d in ("pa","pb")]
    caches = [[p,str(path)] for p,path in zip(PLANNERS,roots,strict=True)]
    report = dict(pa_author=authors[0],pb_author=authors[1],distinct_authors=authors[0]!=authors[1],
                  pa_code_sha=code_hash("P_A"),pb_code_sha=code_hash("P_B"),
                  pa_cache_root=str(roots[0]),pb_cache_root=str(roots[1]),
                  disjoint_caches=not any(p.is_relative_to(q) for p,q in (roots,roots[::-1])),
                  t20_ok=True,pb_isolated_ok=True,import_graph_sha=save(session.root,graph)["sha256"],
                  cache_audit_sha=save(session.root,caches)["sha256"])
    schema("independence",report)
    session.files["independence"] = save(session.root,report)


def toy_bounds():
    """Enumerate both markets and all feasible final hold tiers in 64 two-ore economies."""
    p = C.profile("tiny-shield-two")
    matches = 0
    for a in range(8):
        for b in range(8):
            prices = [5+b,0,0,0,0,41+3*a]
            counts = [a,0,0,0,0,b]
            revenues = [[sum(price*max(40,100-2*i)//100 for i in range(n))
                         for n in range(count+1)] for count,price in ((a,prices[0]),(b,prices[5]))]
            best = 0
            for d in range(a+1):
                for e in range(b+1):
                    # All remaining units may be sold at nonnegative surface prices.
                    value = revenues[0][d]+revenues[0][a-d]+revenues[1][e]+revenues[1][b-e]
                    for tier,capacity in enumerate(p.tier_value[2]):
                        if d*C.ORE_MASS[0]+e*C.ORE_MASS[5]<=capacity:
                            best = max(best,p.start_credits-18-sum(p.tier_price[2][1:tier+1])+value)
            matches += best==upper_bound.market_bound(p,counts,prices)
    return matches


def inspect_exact(root, fixture, opening):
    from deephaul.tools import exact_tiny

    with exact_tiny.evidence_run(root,fixtures={fixture:state_hash(opening)}):
        result = exact_tiny.solve(opening)
    result_sha = digest(canon(result))
    def x1(sha):
        return run.document(root,dict(path=f"evidence/x1/{sha}.json",sha256=sha))
    if (x1(result_sha)!=result or result["fixture"]!=fixture
        or result["code_hash"]!=digest(Path(exact_tiny.__file__).read_bytes())):
        raise ValueError("X1 exact search identity mismatch")
    table = x1(result["labels_sha"]) if result["labels_sha"] else None
    return result,result_sha,replay.verify_exact(opening,result,table)


def brute_controls(root):
    from itertools import product
    from deephaul.testing.fixtures import tiny_world

    world = tiny_world("stub")
    cfg = engine.make_config(profile="tiny-stub",variant="full",tick_budget=2,call_cap=1)
    base = engine.initial_state(world,cfg)
    depot = C.profile(cfg.profile).depot_row
    checks = []
    for n,(y,fuel,cash,cargo) in enumerate(((depot-1,1,0,0),(depot-1,1,7,0),(depot-1,1,3,1),
                                             (depot-1,0,3,0),(depot-3,1,0,0))):
        name = f"one-call-{n}"
        rig = replace(base.rig,y=y,fuel=fuel,cargo=(cargo,0,0,0,0,0),credits=cash)
        state = engine.initial_state(world,cfg,rig=rig)
        actions = [dict(type="moves",seq="".join(ds)) for length in (1,2) for ds in product("UDLR",repeat=length)]
        actions += [dict(type="end_run"),dict(type="scan")]
        if cargo:
            actions.append(dict(type="jettison",items={"h":1}))
        # Away from shops, with zero items, a single call and at most one
        # fuel unit, the second attempted movement closes every possible prefix.
        terminal = [engine.step(state,act)[0] for act in actions]
        best = max((engine.haul(s) for s in terminal if s.outcome=="arrived"),default=None)
        result,sha,closed = inspect_exact(root,name,state)
        checks.append(dict(fixture=name,exact_digest=sha,arrived=best is not None,optimum=best,
                           agrees=closed and result["optimum"]==best))
    schema("brute_force",checks)
    return checks


def tiny_audit(session, frozen_pairs):
    from deephaul.testing.fixtures import tiny_world_cases

    cases = tiny_world_cases()
    pairs = [[name,state_hash(state)] for name,state in cases]
    if pairs!=frozen_pairs or len(pairs)!=40 or len({p[0] for p in pairs})!=40:
        raise ValueError("fixture order or opening differs from the frozen X1/C0 suite")
    suite_sha = save(session.root,pairs)["sha256"]
    checks = brute_controls(session.root)
    brute = save(session.root,checks)
    rows, sufficient = [],0
    for name,opening in cases:
        result,sha,closed = inspect_exact(session.root,name,opening)
        jobs = [session.planner("fixture:"+name,opening.config,p,30,purpose="tiny")[0]["job_id"] for p in PLANNERS]
        rows.append(dict(fixture=name,initial_state_hash=state_hash(opening),exact_status=result["status"],
                         optimum=result["optimum"],exact_digest=sha,closure_ok=closed,
                         pa_job_id=jobs[0],pb_job_id=jobs[1]))
        if closed and result["optimum"] is not None:
            inp = verified_bound_inputs(session.root,opening,fresh=False)
            bound = upper_bound.market_bound(C.profile(opening.config.profile),inp["ore_counts"],
                                             inp["prices"],start=inp["start"])
            if bound<result["optimum"]:
                raise ValueError("exact optimum exceeds asserted bound")
            sufficient += 1
    report = dict(suite_sha=suite_sha,brute_force_sha=brute["sha256"],rows=rows)
    schema("tiny_report",report)
    session.files.update(tiny_report=save(session.root,report),brute_force=brute)
    session.files.update(publish_summaries(session.root,bound_controls=dict(toy_equal=toy_bounds(),
                                                                          tiny_at_least_optimum=sufficient)))
    independence(session)


def reset_audit(session, rows):
    audited = []
    for row in rows:
        ref = row["logical_ref"]
        slot_seed = session.seeds.resolve(ref)
        base = engine.reset(slot_seed,engine.make_config())
        bounds = verified_bound_inputs(session.root,base,fresh=True)
        if bounds != row["ub_inputs"]:
            raise ValueError("bound inputs differ from reset")
        parents = {r["result"]["checkpoint_id"]:r for r in row["planner_runs"]}
        for m in row["planner_runs"]:
            parent = m["checkpoint_parent_sha"]
            if parent is not None:
                prior = parents[parent]
                path = session.root / "checkpoints" / ("pa" if m["planner"]=="P_A" else "pb") / (prior["job_id"]+".bin")
                if prior["planner"]!=m["planner"] or digest(path.read_bytes())!=parent:
                    raise ValueError("invalid continuation lineage")
            for v,rec in m["replays"].items():
                job = session.registered[rec["job_id"]]
                config = engine.make_config(**job["config"])
                start = engine.reset(slot_seed, config)
                if (job["seed_ref"]!=ref or config.variant!=v or rec["initial_state_hash"]!=state_hash(start)
                    or rec["config_hash"]!=digest(canon(job["config"]))):
                    raise ValueError("wrong reference opening")
                audited.append(dict(logical_ref=ref,job_id=job["job_id"],config_hash=rec["config_hash"],
                    initial_state_hash=rec["initial_state_hash"],checkpoint_parent_sha=parent,reset_ok=True,
                    bound_inputs_ok=True,lineage_ok=True,**{k:bounds[k] for k in ("reset_hash","inputs_sha",
                    "constants_hash","ore_counts","prices","start")}))
    report = dict(membership_sha=session.membership["membership_sha"],
                  rows=sorted(audited,key=lambda r:(r["logical_ref"],r["job_id"])))
    schema("reset_audit",report)
    return save(session.root,report)


def qualify(session, snapshot, slots, rung, *, audit):
    working = measure(session, slots, rung)
    while audit:
        passed = reached_convergence(session, working, range(24))
        save(session.root,working)
        if passed or rung==LADDER[-1]:
            session.files["convergence"] = save(session.root,dict(budget_s=rung,passed=passed))
            break
        rung *= 2
        successor = deepcopy(working)
        successor["parent_sha"] = save(session.root,working)["sha256"]
        for slot in slots:
            row = successor["rows"][slot]
            if not session.held and 32<=slot<64:
                continue
            anchors = run.document(session.root,session.files["random/"+row["logical_ref"]])
            sprint_runs = [r for r in row["planner_runs"] if r["objective"]=="sprint"]
            fresh = qualify_slot(session,dict(row,planner_runs=sprint_runs),rung,anchors)
            fresh.update(a_ref=row["a_ref"],a_ref_reason=row["a_ref_reason"])
            successor["rows"][slot] = fresh
        working = successor
    return working


def freeze(session, snapshot, slots, *, audit_source, tiny_sha, independence_sha):
    for slot in slots:
        row = snapshot["rows"][slot]
        jobs = [rr["job_id"] for r in row["planner_runs"] for rr in r["replays"].values()]
        reports = {j:run.document(session.root,session.files["validation/"+j]) for j in jobs}
        run.check_reference_jobs(row,session.registered,session.logs,reports)
    out = deepcopy(snapshot)
    out["parent_sha"] = save(session.root,snapshot)["sha256"]
    if session.phase==5:
        barrier = run.document(session.root,session.files["manifest"])
        sha = barrier["ledger_sha"]
        ledger = run.checked_bytes(session.root,dict(path=f"ledgers/{sha}.jsonl",sha256=sha))
        exposed = {r["seed_ref"] for line in ledger.splitlines() if (r:=strict_loads(line))["rec"]=="reserve"
                   and r["purpose"] in ("step","probe")}
        for row in out["rows"]:
            row["exposed"] |= row["logical_ref"] in exposed
    prior = snapshot["reference_evidence"] or {}
    previous_jobs = set(prior.get("trajectories",[]))
    reached = [snapshot["rows"][i] for i in slots]
    cold = {}
    for row in reached:
        std = {r["job_id"]:r for r in row["planner_runs"]}
        pair = [std[row["cold_jobs"][key]] for key in ("pa_standard","pb_standard")]
        a,b = [r["result"]["haul"] for r in pair]
        if 10*abs(a-b)>max(a,b):
            cold[row["logical_ref"]] = pair[int(b<a)]
    disagreement = 5*len(cold)>len(reached)
    stage = "B" if session.phase==5 else "A"
    violations = {k:set(prior.get("cold_violations_"+k,[])) for k in ("A","B")}
    tips, uncovered = set(previous_jobs), []
    for slot,row in zip(slots,reached,strict=True):
        ref = row["logical_ref"]
        logs = (records(session.root,e) for e in session.logs.values() if e["seed_ref"]==ref and
                e["mode"]=="haul" and session.registered[e["job_id"]]["agent"]["kind"]!="planner" and e["status"]=="final")
        logs = list(logs)
        for log in logs:
            if log[-1]["haul"]>row["h_cold"]:
                job_id = log[0]["job_id"]
                k = "B" if session.registered[job_id]["purpose"]=="stage_b" else "A"
                violations[k].add(ref)
                tips.add(job_id)
        added = tips-previous_jobs
        if disagreement and ref in cold and not any(r["search_seed"]==2 and r["phase"]=="audit" for r in row["planner_runs"]):
            lower = cold[ref]
            measured,_ = session.planner(ref,engine.make_config(),lower["planner"],4*lower["budget_s"],
                                         phase="audit",schedule="audit",search_seed=2,tag="agreement")
            row = dict(row,planner_runs=[*row["planner_runs"],measured])
        updated, missed = polish_slot(session,row,logs,stage=stage,new_job_ids=added,
                                      run_polish=not any(r["phase"]=="polish" for r in row["planner_runs"]))
        if updated["h_ref"]>min(updated["ub_market"],updated["ub_list"]):
            raise ValueError("reference exceeds asserted bound")
        updated["exposed"] |= out["rows"][slot]["exposed"]
        out["rows"][slot] = updated
        uncovered.extend(missed)
    rows = [out["rows"][i] for i in slots]
    session.reference_hash = digest(canon([[r["logical_ref"],r["h_ref"]] for r in rows]))
    for row in rows:
        row["ref_frozen_hash"] = session.reference_hash
    out["reference_evidence"] = dict(membership_sha=out["membership_sha"],audit_source=audit_source,
        tiny_report_sha=tiny_sha,independence_sha=independence_sha,certification_sha=None,
        reached_slots=[r["logical_ref"] for r in rows],cold_violations_A=sorted(violations["A"]),
        cold_violations_B=sorted(violations["B"]),uncovered=uncovered,trajectories=sorted(tips),
        reset_audit_sha=reset_audit(session,rows)["sha256"])
    schema("seed_manifest",out)
    return out


def phase(job, *, commit=None, salt_path=None, probes=None, forecasts=None):
    root = Path(job["run_dir"])
    inputs = job["inputs"]
    operation = job["operation"]
    snapshot = admission() if operation=="dev" else run.document(root,inputs["seeds"])
    held = snapshot["salt_commitment"] is not None
    if held and salt_path is None:
        salt_path = root.parent.parent/"secrets/heldout_salt.bin"
    session = MeasuredRun(root,snapshot,phase=job["phase"],registry_sha=inputs["registry"]["sha256"],
        authority_sha=inputs["study" if "study" in inputs else "authority"]["sha256"],salt_path=salt_path,
        commit=commit,probes=probes,forecasts=forecasts)
    if operation=="dev":
        result = measure(session,range(128))
    elif operation=="qualify":
        study = run.document(root,inputs["study"])
        schema("seed_manifest",snapshot)
        rung = study["budget_s"]
        if job["phase"]==2:
            result = qualify(session,snapshot,range(96),rung,audit=True)
        else:
            std = snapshot["rows"][0]["cold_jobs"]["pa_standard"]
            rung = next(r["budget_s"] for r in snapshot["rows"][0]["planner_runs"] if r["job_id"]==std)
            result = qualify(session,snapshot,range(96,192),rung,audit=False)
    elif operation=="polish":
        try:
            restore_evidence(session,inputs["evidence"],manifest_ref=inputs["jobs"])
        except (ValueError, KeyError):
            return run.invalid("integrity_failure")
        prior = snapshot["reference_evidence"] or {}
        if held:
            study = run.document(root,inputs["authority"])
            source = study["dev_authority"]
            audit_ref = session.files.get("audit_evidence")
            if not audit_ref:
                return run.blocked("missing_prereg_evidence")
            nested = run.document(root,audit_ref)
            session.files["audit_evidence"] = audit_link(root,source,audit_ref,index_root=root)
            refs = {r["name"]:r for r in nested["files"]}
        else:
            source = prior.get("audit_source") or dict(run_id=root.name,manifest_sha=inputs["jobs"]["sha256"],
                registry_sha=session.head,authority_sha=session.authority)
            refs = session.files
        if not all(k in refs for k in ("independence","tiny_report")):
            return run.blocked("missing_prereg_evidence")
        slots = [i for i,r in enumerate(snapshot["rows"]) if r["cold_jobs"] and (held or i>=64)]
        result = freeze(session,snapshot,slots,audit_source=source,tiny_sha=refs["tiny_report"]["sha256"],
                        independence_sha=refs["independence"]["sha256"])
    else:
        raise ValueError("unknown measurement operation")
    ref = save(root,result)
    evidence = session.evidence()
    atomic_write(root/"manifests"/("heldout.json" if held else "dev.json"),canon(result))
    if operation=="dev" and any(r["qualification"]["status"]!="ok" for r in result["rows"]):
        return run.blocked("acceptance_hold")
    return outputs(seeds=ref,evidence=evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seeds", default="0-127")
    parser.add_argument("--admission-only", action="store_true")
    parser.add_argument("--tiny-suite",type=Path,help="independently frozen ordered [fixture, opening hash] pairs")
    parser.add_argument("--dev-convergence",action="store_true",help="run the post-acceptance dev ladder")
    parser.add_argument("--salt-file", type=Path)
    args = parser.parse_args(argv)
    if args.job:
        operation = strict_loads(args.job.read_bytes())["operation"]
        if operation not in ("dev","qualify","polish"):
            raise ValueError("unexpected seedsets operation")
        return run.phase_entry(operation, phase, ["--job", str(args.job)])
    if not args.run_dir:
        parser.error("--run-dir required")
    if args.salt_file and not args.admission_only:
        parser.error("held-out measurements require a preregistered qualification job")
    membership = admission(args.salt_file.read_bytes() if args.salt_file else None)
    root = args.run_dir.resolve()
    manifest = membership
    if args.tiny_suite:
        if args.salt_file or args.admission_only or args.dev_convergence:
            parser.error("tiny suite requires a separate dev audit run")
        session = MeasuredRun(root,membership)
        tiny_audit(session,strict_loads(args.tiny_suite.read_bytes()))
        print(canon(session.evidence()).decode())
        return 0
    if not args.admission_only:
        session = MeasuredRun(root, membership)
        slots = slots_arg(args.seeds,127)
        if args.dev_convergence and slots!=list(range(128)):
            parser.error("dev convergence requires the full dev manifest")
        manifest = qualify(session,membership,slots,600,audit=True) if args.dev_convergence else measure(session,slots)
        session.evidence()
    ref = save(root, manifest)
    converged = not args.dev_convergence or run.document(root,session.files["convergence"])["passed"]
    path = root / "manifests" / ("heldout.json" if args.salt_file else "dev.json")
    atomic_write(path, canon(manifest))
    print(canon(ref).decode())
    return int(not converged or any(r["qualification"]["status"]=="reference_failed" for r in manifest["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
