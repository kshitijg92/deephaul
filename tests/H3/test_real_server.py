"""Production B1 policies through isolated runners, S1 stdio and sealed V1 replay."""
from hashlib import sha256
from pathlib import Path

from deephaul.core.canon import canon, strict_loads
from deephaul.core import engine
from deephaul.core.hashing import state_hash
from deephaul.harness.bundle import build_bundle, check_import_closure
from deephaul.harness.sandbox import ControllerDriver
from deephaul.testing import stub_probes
from deephaul.tools.replay import validate
from tests.integration.v1_batch import Batch, job, random_job


ROOT = Path(__file__).resolve().parents[2]


def _baseline(tmp_path, name, production_api):
    agents = ROOT / "deephaul/agents"
    random = (agents / "random_agent.py").read_text()
    code = random if name == "random" else (agents / "dive.py").read_text()
    if name == "dive" and "from .random_agent import" in code:
        # SHIM(B1): inline the wave-2 movement predicates until E-018 lands.
        # Keep B1's exact dive class and make_policy. No sibling policy is deployed.
        code = random[:random.index("def _line_buyable(")] + code[code.index("class _DivePolicy:"):]
    source = tmp_path / name
    source.mkdir()
    (source / "policy.py").write_text(code)
    bundle = build_bundle(tmp_path / (name + "-image"), submission=source, api=production_api,
                          rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md")
    check_import_closure(bundle.root)
    return bundle


def test_real_baselines_through_registered_runner_and_replay(tmp_path, production_api):
    images = {name: _baseline(tmp_path, name, production_api) for name in ("random", "dive")}
    dive = dict(kind="script", name="dive", config_sha256=None, rollout=None)
    rows = [random_job(i) for i in range(4)] + [job(f"dive-{i}", seed=i, agent=dive) for i in range(4)]
    batch = Batch(tmp_path / "baselines", rows)
    calls = max_act_cpu = max_cpu = peak = 0
    with batch.server(shim=False) as rpc:
        for row in rows:
            image = images[row["agent"]["name"]]
            driver = ControllerDriver.start(rpc=rpc, probes=stub_probes, forecasts=stub_probes.forecasts,
                                            run_dir=batch.root, root=image.root, row=row)
            with driver.sandbox:
                opening = engine.reset(int(row["seed_ref"][4:]), engine.make_config(**row["config"]))
                assert driver.observation == dict(engine.observe(opening), last_receipt=None)
                final = driver.run(config_sha=sha256(canon(row["config"])).hexdigest())
            batch.paths.append(final["log"])
            with (batch.root / final["log"]).open("rb") as log:
                assert strict_loads(next(log))["initial_state_hash"] == state_hash(opening)
                for line in log:
                    rec = strict_loads(line)
                    if rec["rec"] == "step":
                        assert rec["runner"] is None and rec["valid"]
            metrics = strict_loads((batch.root / "metrics" / (driver.episode_id + ".json")).read_bytes())
            assert metrics["bundle_sha"] == image.bundle_sha
            assert metrics["termination"] == "completed" and len(metrics["calls"]) == final["calls"]
            calls += final["calls"]
            max_act_cpu = max(max_act_cpu, *(r["cpu_ns"] for r in metrics["calls"]))
            max_cpu = max(max_cpu, metrics["cpu_ns"])
            peak = max(peak, metrics["peak_rss_bytes"])
    batch.seal()
    for path in batch.paths:
        report = validate(batch.root / path, batch.seeds, batch.root, **batch.anchors)
        assert report["status"] == "valid_final", report
    assert len(set(batch.paths)) == 8
    print(f"8 validated episodes, {calls} calls, max act {max_act_cpu/1e6:.2f} ms CPU, "
          f"max episode {max_cpu/1e9:.3f} s CPU, peak RSS {peak/2**20:.2f} MiB")
