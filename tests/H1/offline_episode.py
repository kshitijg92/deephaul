"""Local fake vendor, S1 stdio and an independent V1 replay for a sealed dev job."""
from dataclasses import asdict
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.rng import seed_commitment
from deephaul.core.types import Config
from deephaul.harness import cli_adapters as cli, run
from deephaul.harness.budget import InvocationJournal, digest, instant, utc
from deephaul.harness.prompts import TEMPLATES, build_prompt
from deephaul.harness.step_loop import StepLoop, server_rpc
from deephaul.testing import stub_probes

FAKE = Path(__file__).with_name("fake_vendor.py").resolve()
START = "2026-11-18T09:00:00Z"
REVISION = "abc123"
TEMPLATE, ACTIONS = ((TEMPLATES / n).read_bytes() for n in ("step.txt", "actions.txt"))
RULES = Path("docs/RULES.md").read_bytes()


class Episode:
    def __init__(self, root, *, vendor="codex", variant="fog", seed=0, scenario="normal", marker="private-a"):
        self.root, self.seed, self.vendor = root, seed, vendor
        self.config = Config(variant=variant)
        self.scenario, self.marker = scenario, marker
        self.time = instant(START)
        self.job_id = f"{variant}-{seed:03d}"
        self.grants_started = []
        self.seed_ref = f"dev:{seed:03d}"
        args = [sys.executable, "-I", str(FAKE), vendor, scenario, marker]
        sha = digest(FAKE.read_bytes())
        self.effort = "max" if vendor == "codex" else "high"
        model = cli.MODELS[vendor]
        launcher = dict(account="offline", os_user="fixture", harness_git=REVISION, argv=args,
                        model=model, effort=self.effort, bundle_sha=None, **dict.fromkeys((
                            "os_image_sha", "environment_sha", "prompt_delivery_sha", "harness_sha",
                            "server_sha", "sandbox_sha", "adapter_sha", "cli_sha"), sha))
        key = run.archive(root, "evidence/v1", canon(launcher))["sha256"]
        binding = dict(launcher_key=key, canary_run_id="offline-capture", passed=True, completed_utc=START)
        samples = [dict(input_tokens=50, prompt_tokens=20, counter="fixture", counter_sha=sha,
                        usage_formula="cache-inclusive", framing=f) for f in ("short", "cached_long")]
        preflight = dict(schema="deephaul.phase_evidence/0.2", kind="preflight", files=[
            dict(name=name, **run.archive(root, "preflight", canon(obj)))
            for name, obj in (("calibration", {key: samples}), ("canary", dict(bindings=[binding])))])
        self.evidence = run.evidence_index(root, dict(preflight=run.archive(root, "indices", canon(preflight))))
        system, _ = build_prompt(TEMPLATE, RULES, ACTIONS, "", [], {}, self.config)
        agent = dict(kind="llm_step", cli=vendor, cli_version="local-fixture", model=model, effort=self.effort,
                     argv=args, environment_keys=[], cli_sha256=sha, config_sha=sha, tools_disabled_evidence_sha=sha,
                     prompt_template_sha=digest(TEMPLATE), rules_sha=digest(RULES), actions_sha=digest(ACTIONS),
                     system_sha=digest(system), canary_run_id=binding["canary_run_id"])
        self.row = dict(job_id=self.job_id, phase=0, agent_tag="sha256:" + digest(canon(agent)), agent=agent,
                        seed_ref=self.seed_ref, seed_commitment=seed_commitment(seed), config=asdict(self.config),
                        rollout=None, grant=dict(kind="ordinary"), launcher_key=key, canary_run_id=agent["canary_run_id"],
                        purpose="preflight", replay_of=None)
        head = dict(schema="deephaul.job_registry/0.2", phase=0, run_id=root.name, parent_sha=None,
                    prereg_sha=None, rows=[self.row])
        self.commits = {}
        run.register(root, head, signed_parent=None, signed_study=None, membership={}, commit=self.commits.__setitem__)
        self.head = self.commits["registry"]["registry_sha"]
        credential = root / "dummy-login" / vendor / ("auth.json" if vendor == "codex" else ".credentials.json")
        credential.parent.mkdir(parents=True)
        credential.write_text("{}")
        self.invoke = cli.recorded_invoker(vendor, effort=self.effort, credential_root=credential.parent.parent,
                                           cli_path="/nonexistent", baseline=30, count_prompt=lambda s, u: 20,
                                           read_capture=self.capture)

    def capture(self, plan):
        # Always execute this repository's stand-in with the absolute interpreter path.
        # The vendor argv is inspected, never executed.
        assert plan.argv[0] == self.vendor
        system = (plan.cwd.parent / "system.txt").read_bytes()
        user = plan.stdin.read_bytes()
        self.grants_started.append((digest(system), digest(user)))
        args = self.row["agent"]["argv"]
        with plan.stdin.open("rb") as stdin:
            proc = subprocess.run(args, env=plan.env, cwd=plan.cwd, stdin=stdin, capture_output=True,
                                  close_fds=plan.close_fds, timeout=10)
        last = plan.cwd.parent / "last.txt"
        session = plan.cwd.parent / "codex/fake-session.jsonl"
        return cli.Capture(proc.stdout, proc.stderr, proc.returncode, 10,
                           last_message=last.read_bytes() if last.exists() else None,
                           session=session.read_bytes() if session.exists() else b""), system, user

    def server(self):
        return server_rpc(self.root, self.head, started_utc=START, engine_git=REVISION)

    def driver(self, rpc):
        return StepLoop(rpc=rpc, probes=stub_probes, forecasts=stub_probes.forecasts, invoke=self.invoke,
                        journal=InvocationJournal(self.root), now=lambda: self.time, job_id=self.job_id,
                        seed_ref=self.seed_ref, vendor=self.vendor, account="offline", model=cli.MODELS[self.vendor],
                        effort=self.effort, config=self.config, template=TEMPLATE, rules=RULES,
                        actions=ACTIONS, preflight=True)

    def wait(self, until):
        assert until >= self.time
        self.time = until

    def play(self):
        with self.server() as rpc:
            driver = self.driver(rpc)
            self.eid = driver.start(self.row)
            return driver.run(self.eid, wait_until=self.wait)

    def seal(self):
        log = self.eid + ".jsonl"
        rows = list(map(strict_loads, (self.root / log).read_bytes().splitlines()))
        seed_set = [[self.seed_ref, self.seed, self.row["seed_commitment"], rows[0]["world_attempt"]]]
        meta = dict(rules_version=self.config.rules_version, engine_git=REVISION, numpy=np.__version__,
                    python=platform.python_version(), started_utc=START, ended_utc=utc(self.time),
                    reference_set_hash=None, seed_set_hash=digest(canon(seed_set)))
        run.seal(self.root, meta, ledger=InvocationJournal(self.root), signed_registry=self.head,
                 signed_authority=self.head, log_paths=[log], commit=self.commits.__setitem__)
        return rows

    def replay(self):
        # Independent process: the H1 driver has no engine, state or private seed-store dependency.
        program = """
import json, sys
from pathlib import Path
from deephaul.core import engine
from deephaul.server.seeds import SeedStore
from deephaul.testing import stub_probes
from deephaul.tools.replay import replay_inputs, validate
root, log, evidence, anchors = json.load(sys.stdin)
with replay_inputs(probes=stub_probes, forecasts=stub_probes.forecasts, evidence=evidence):
    report = validate(Path(log), SeedStore(backend=engine), Path(root), **anchors)
print(json.dumps(report))
"""
        barrier = self.commits["manifest"]
        anchors = dict(manifest_sha=barrier["manifest_sha"], registry_sha=barrier["registry_sha"],
                       prereg_sha=barrier["authority_sha"])
        inputs = [str(self.root), self.eid + ".jsonl", self.evidence, anchors]
        proc = subprocess.run([sys.executable, "-B", "-c", program], input=request_canon(inputs),
                              capture_output=True, check=True, close_fds=True)
        return strict_loads(proc.stdout)
