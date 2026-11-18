"""Server-private physical seed resolution, checkpoint materialization and job authority."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re

from deephaul.core.canon import canon, strict_loads
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.rng import heldout_seed, salt_commitment, seed_commitment
from deephaul.core.types import Config
from deephaul.schemas.validate import validate


class SeedStore:
    def __init__(self, *, backend, heldout_manifest=None, salt=None):
        self.backend = backend
        self.heldout = {}
        self._cases = None
        self._fixtures = {}
        if heldout_manifest is None and salt is None:
            return
        validate("seed_manifest", heldout_manifest)
        if salt is None or salt_commitment(salt) != heldout_manifest["salt_commitment"]:
            raise ValueError("salt commitment mismatch")
        membership = []
        for index, row in enumerate(heldout_manifest["rows"]):
            ref = row["logical_ref"]
            if ref != f"heldout:H{index:03d}" or index >= 192:
                raise ValueError("invalid held-out slot")
            seed = heldout_seed(salt, row["source_index"])
            if seed in self.heldout.values() or seed_commitment(seed) != row["seed_commitment"]:
                raise ValueError("invalid held-out seed commitment")
            self.heldout[ref] = seed
            membership.append([ref, row["source_index"], row["seed_commitment"], row["world_attempt"]])
        if sha256(canon(membership)).hexdigest() != heldout_manifest["membership_sha"]:
            raise ValueError("seed membership digest mismatch")

    def resolve(self, seed_ref):
        if re.fullmatch(r"dev:[0-9]{3}", seed_ref) and int(seed_ref[4:]) < 128:
            return int(seed_ref[4:])
        return self.heldout[seed_ref]

    def fixture(self, seed_ref, *, config=None):
        if not seed_ref.startswith("fixture:"):
            return None
        from deephaul.testing import fixtures
        if self._cases is None:
            from importlib.resources import files
            suite = json.loads(files(fixtures.__package__).joinpath("fixtures/tiny_cases.json").read_bytes())
            self._cases = {"fixture:" + case["name"]: case for case in suite["cases"] + suite["spares"]}
        case = self._cases[seed_ref]
        original = Config(**case["config"])
        config = config or original
        if replace(config, variant=original.variant) != original or config.variant not in ("fog", "full"):
            raise ValueError("unsupported fixture config")
        key = seed_ref, config
        if key not in self._fixtures:
            state = fixtures.materialize(case, backend=self.backend, variant=config.variant)
            if config != original:
                primary = self.fixture(seed_ref, config=original)
                for field in ("world", "terrain", "ore", "hazard", "rig", "tick", "calls", "sold_surface"):
                    if state_record(getattr(state, field)) != state_record(getattr(primary, field)):
                        raise ValueError(f"fixture replay changes physical opening {field}")
            self._fixtures[key] = state
        return self._fixtures[key]

    def commitment(self, seed_ref, *, config=None):
        fixture = self.fixture(seed_ref, config=config)
        return state_hash(fixture) if fixture is not None else seed_commitment(self.resolve(seed_ref))


def _committed_json(directory: Path, digest: str):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid committed digest")
    raw = (directory / (digest + ".json")).read_bytes()
    strict_loads(raw)
    obj = json.loads(raw)
    if sha256(raw).hexdigest() != digest or raw != canon(obj):
        raise ValueError("registry bytes disagree with committed head")
    return obj


def read_registry(run_dir: Path, digest: str):
    return _committed_json(run_dir / "registries", digest)


def diagnostic_bundle_matches(run_dir, row):
    if row["launcher_key"] is None:
        return True  # Offline unkeyed fixture: the literal GrantSpec is the authority.
    launcher = _committed_json(run_dir / "evidence" / "v1", row["launcher_key"])
    validate("launcher_key", launcher)
    return launcher["bundle_sha"] == row["grant"]["bundle_sha"]


def registered_jobs(head, run_dir):
    """The caller supplies the authorized head. Follow only its content-addressed parents."""
    head = deepcopy(head)
    chain = []
    seen = set()
    run_id = head["run_id"]
    while True:
        validate("job_registry", head)
        if head["run_id"] != run_id:
            raise ValueError("registry belongs to a different run")
        if chain and (head["phase"] > chain[-1]["phase"] or
                      head["prereg_sha"] not in (None, chain[-1]["prereg_sha"])):
            raise ValueError("registry authority changed")
        chain.append(head)
        parent = head["parent_sha"]
        if parent is None:
            break
        if parent in seen:
            raise ValueError("registry cycle")
        seen.add(parent)
        head = read_registry(run_dir, parent)
    jobs = {}
    for batch in reversed(chain):
        ids = [r["job_id"] for r in batch["rows"]]
        if ids != sorted(ids) or len(ids) != len(set(ids)) or jobs.keys() & ids:
            raise ValueError("duplicate or unordered registered job")
        jobs.update(zip(ids, batch["rows"]))
        for row in batch["rows"]:
            agent = row["agent"]
            if row["agent_tag"] != "sha256:" + sha256(canon(agent)).hexdigest():
                raise ValueError("registered agent digest mismatch")
            if row["seed_ref"].startswith("heldout:") and batch["prereg_sha"] is None:
                raise ValueError("held-out job without study registration")
            if agent["kind"] == "llm_step" and agent["canary_run_id"] != row["canary_run_id"]:
                raise ValueError("registered canary mismatch")
            if agent["kind"] == "script" and agent["rollout"] != row["rollout"]:
                raise ValueError("registered rollout mismatch")
            if row["purpose"] == "planner_replay":
                source = jobs.get(row["replay_of"])
                cfg = row["config"]
                if (not source or source["replay_of"] is not None or source["agent"] != agent or
                    source["seed_ref"] != row["seed_ref"] or source["config"]["variant"] == cfg["variant"] or
                    source["config"] != dict(cfg, variant=source["config"]["variant"])):
                    raise ValueError("planner replay does not match its primary job")
    return jobs


def opening(backend, seeds, row, jobs):
    """Use exactly the registered physical or variant-specific checkpoint start."""
    config = backend.make_config(**row["config"])
    ref = row["seed_ref"]
    if seeds.commitment(ref, config=config) != row["seed_commitment"]:
        raise ValueError("seed commitment mismatch")
    if ref.startswith("fixture:"):
        state = seeds.fixture(ref, config=config)
        if state is None or state.config != config or state_hash(state) != row["seed_commitment"]:
            raise ValueError("fixture commitment mismatch")
        return state
    if config.profile == "default":
        return backend.reset(seeds.resolve(ref), config)
    source = jobs[row["replay_of"]] if row.get("replay_of") else row
    if (config.profile != "default-a4" or source["purpose"] != "a4" or row["phase"] != 0
            or row["agent"]["kind"] != "planner" or not re.fullmatch(r"dev:0(?:[0-2][0-9]|3[01])", ref)):
        raise ValueError("unauthorized physical profile")
    world = backend.generate_world(seeds.resolve(ref), replace(config, profile="default"))
    return backend.initial_state(world, config)
