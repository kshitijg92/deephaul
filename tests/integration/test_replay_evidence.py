"""Registered fixture, planner, diagnostic and metered step tracks across the real wire."""
from dataclasses import replace
from datetime import timedelta
from importlib.resources import files
import json

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import state_hash
from deephaul.core.rng import heldout_seed, salt_commitment, seed_commitment
from deephaul.harness import cli_adapters as cli
from deephaul.harness.budget import InvocationJournal, instant, store_blob
from deephaul.harness.prompts import build_prompt, TEMPLATES
from deephaul.harness.run import archive, register
from deephaul.harness.step_loop import StepLoop
from deephaul.server.seeds import SeedStore
from deephaul.testing import stub_probes
from deephaul.tools.replay import replay_inputs, validate
from v1_batch import Batch, digest, encode, job, UTC
from v1_checkpoints import checkpoint


def index(root, kind, **refs):
    value = dict(schema="deephaul.phase_evidence/0.2", kind=kind,
                 files=[dict(name=k, **v) for k, v in sorted(refs.items())])
    return archive(root, "indices", canon(value))


def checked(batch, path):
    report = validate(batch.root / path, batch.seeds, batch.root, **batch.anchors)
    assert report["ok"] and report["log"] == path and report["first_divergence"] is None, report
    return report


def test_admitted_seed_and_study_authority(tmp_path):
    batch = Batch(tmp_path / "admission", [])
    salt = bytes(range(32))
    seed = heldout_seed(salt, 0)
    opening = engine.reset(seed, engine.make_config())
    ref = "heldout:H000"
    row = job("qualified", ref=ref, commitment=seed_commitment(seed), phase=2, purpose="qualification")
    study = canon(dict(dev_authority=batch.registry_sha, salt_commitment=salt_commitment(salt)))
    (batch.root / "prereg.json").write_bytes(study)
    registered = dict(schema="deephaul.job_registry/0.2", run_id=batch.root.name, phase=2,
                      parent_sha=batch.registry_sha, prereg_sha=digest(study), rows=[row])
    commits = []
    register(batch.root, registered, signed_parent=batch.registry_sha, signed_study=digest(study),
             membership={ref: row["seed_commitment"]}, commit=lambda k, v: commits.append(v))
    batch.registry_sha = commits[0]["registry_sha"]
    batch.seed_set_hash = digest(canon([[ref, 0, row["seed_commitment"], opening.world.attempt]]))
    membership = json.loads(files("deephaul.testing").joinpath("fixtures/seed_manifest_example.json").read_bytes())
    membership["rows"][0].update(logical_ref=ref, seed_commitment=row["seed_commitment"], world_attempt=opening.world.attempt)
    membership.update(membership_sha=batch.seed_set_hash, salt_commitment=salt_commitment(salt))
    private_salt, member_file = tmp_path / "private-salt", tmp_path / "membership.json"
    private_salt.write_bytes(salt)
    member_file.write_bytes(canon(membership))
    batch.seeds = SeedStore(backend=engine, heldout_manifest=membership, salt=salt)
    with batch.server(extra=("--salt-file", private_salt, "--heldout-manifest", member_file)) as rpc:
        eid = batch.start(rpc, row)["episode_id"]
        assert rpc("harness.state_hash", dict(episode_id=eid))["hash"] == state_hash(opening)
        assert rpc("play.act", dict(episode_id=eid, i=1, action=dict(type="end_run")))["done"]
        rpc("episode.finalize", dict(episode_id=eid))
    batch.seal(authority=digest(study))
    path = batch.root / batch.paths[0]
    checked(batch, path.name)
    assert str(seed).encode() not in path.read_bytes() and salt.hex().encode() not in path.read_bytes()
    assert not validate(path, SeedStore(backend=engine), batch.root, **batch.anchors)["ok"]
    (batch.root / "prereg.json").write_bytes(study + b"\n")
    assert not validate(path, batch.seeds, batch.root, **batch.anchors)["ok"]


def test_variant_fixture_prefix_and_a4(tmp_path):
    store = SeedStore(backend=engine)
    ref = "fixture:excavated"
    cfg = store.fixture(ref).config
    planner = dict(kind="planner", name="P_A", phase="cold", objective="haul", budget_s=30,
                   search_seed=1, code_sha256=digest(b"offline planner"))
    rows = []
    for primary, seed_ref, config in [("prefixed", ref, cfg), ("restricted", "dev:001",
                                      engine.make_config(profile="default-a4"))]:
        for variant in ("fog", "full"):
            c = replace(config, variant=variant)
            partner = variant == "full"
            rows.append(job(f"{primary}-{variant}", ref=seed_ref, config=c, commitment=store.commitment(seed_ref, config=c),
                            agent=planner, purpose="planner_replay" if partner else "a4" if primary == "restricted"
                            else "tiny", replay_of=f"{primary}-fog" if partner else None))
    batch = Batch(tmp_path / "paired", rows)
    with batch.server() as rpc:
        for row in rows:
            start = batch.start(rpc, row)
            calls = start["observation"]["status"]["calls_used"]
            assert calls == int(row["seed_ref"] == ref)
            assert start["observation"]["last_receipt"] is None
            eid = start["episode_id"]
            step = rpc("play.act", dict(episode_id=eid, i=calls+1, action={"type":"end_run"}))
            assert step["done"]
            rpc("episode.finalize", dict(episode_id=eid))
    batch.seal()
    for path in batch.paths:
        checked(batch, path)


def test_oracle_reads_and_missing_tail(tmp_path):
    projection = "map"
    grant = dict(kind="diagnostic", projection=projection, bundle_sha=digest(b"offline-bundle"))
    agent = dict(kind="diagnostic", base="frp", oracle=projection, config_sha256=digest(b"offline-config"))
    row = job("oracle", agent=agent, purpose="diagnostic", grant=grant)
    batch = Batch(tmp_path / "diagnostic", [row])
    with batch.server() as rpc:
        start = batch.start(rpc, row)
        eid = start["episode_id"]
        what = ["hazards", "map"]
        actual = rpc("harness.reveal_truth", dict(episode_id=eid, what=what))
        sha = digest(canon(actual))
        opening = rpc("harness.state_hash", dict(episode_id=eid))["hash"]
        rpc("harness.abort", dict(episode_id=eid, reason="aborted", detail="offline diagnostic", attempts=[]))
    batch.seal()
    ev = dict(job_id=row["job_id"], bundle_sha=grant["bundle_sha"], projection=projection,
              reads=[dict(state_hash=opening, what=what, result_sha=sha)], init_sha=sha)
    log = batch.paths[0]
    for valid in (True, False):
        if not valid:
            ev["reads"][0]["result_sha"] = digest(b"wrong oracle response")
        ptr = index(batch.root, "evidence", **{"grant/oracle": archive(batch.root, "evidence/v1", canon(ev))})
        with replay_inputs(evidence=ptr):
            if valid:
                assert checked(batch, log)["status"] == "valid_missing"
            else:
                r = validate(batch.root / log, batch.seeds, batch.root, **batch.anchors)
                assert r["first_divergence"] == dict(i=0, field="grant.result_sha")


def test_controller_probe_retry_and_omission(tmp_path):
    s = checkpoint("controller-probe")
    agent = dict(kind="controller", name="fixture", policy_sha256=digest(b"test policy"),
                 author=dict(vendor="offline", model="fixture"))
    row = job("controller", ref="fixture:v1-controller-probe", commitment=state_hash(s),
              config=s.config, agent=agent, purpose="acceptance")
    batch = Batch(tmp_path / "controller", [row], corpus_store=True)
    with batch.server() as rpc:
        eid = batch.start(rpc, row)["episode_id"]
        first = rpc("play.act", dict(episode_id=eid, i=1, action=dict(type="scan")))
        obs = first["observation"]
        assert not first["done"] and s.tick < 150 <= obs["status"]["tick"]
        seq = stub_probes.choose_seq(obs)
        payload = stub_probes.build_payload(seq)
        prior, expert = stub_probes.forecasts(obs, payload)
        truth = rpc("harness.probe_truth", dict(episode_id=eid, seq=seq))
        raw = '{"p_hazard":0.2}'
        answers = stub_probes.parse_answer(raw)
        record = dict(i=1, tick=obs["status"]["tick"], seq=seq, payload=payload, truth=truth, raw=raw,
                      answers=answers, scores=stub_probes.score(answers, truth), expert_forecast=expert,
                      prior_forecast=prior, tokens=None, user_sha=None, attempts=[])
        rpc("harness.log_probe", dict(episode_id=eid, record=record))
    with batch.server() as rpc:
        resumed = rpc("episode.resume", dict(run_id=batch.root.name, episode_id=eid))
        assert resumed["last_probe_i"] == 1 and resumed["history"] == [first["reply"]]
        assert rpc("harness.log_probe", dict(episode_id=eid, record=record)) == {"ok": True}
        assert rpc("play.act", dict(episode_id=eid, i=2, action=dict(type="end_run")))["done"]
        rpc("episode.finalize", dict(episode_id=eid))
    batch.seal()
    path = batch.root / batch.paths[0]
    with replay_inputs(probes=stub_probes, forecasts=stub_probes.forecasts, controller_probes=lambda job: True):
        checked(batch, path.name)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert [r["rec"] for r in rows] == ["header", "step", "probe", "step", "final"]
        altered, tip = encode([r for r in rows if r["rec"] != "probe"], rechain=True)
        path.write_bytes(altered)
        manifest = json.loads((batch.root / "manifest.json").read_bytes())
        manifest["episodes"][0]["final_hash"] = tip
        anchor = archive(batch.root, "manifests", canon(manifest))["sha256"]
        report = validate(path, batch.seeds, batch.root, **(batch.anchors | dict(manifest_sha=anchor)))
        assert report["first_divergence"] == dict(i=1, field="probe.schedule")


def test_sealed_llm_retry_probe_notes_and_evidence(tmp_path):
    # An offline adapter capture passes through H1's normal acceptance checks.
    # No vendor process, network access or nondeterministic clock is involved.
    root = tmp_path / "recorded"
    cfg = engine.make_config(call_cap=21)
    template, rules, actions = (TEMPLATES / "step.txt").read_bytes(), b"test rules", b"test actions"
    system, user = build_prompt(template, rules, actions, "", [], engine.observe(engine.reset(0, cfg)), cfg)
    model, effort = cli.MODELS["codex"], "max"
    blob = digest(b"offline binary")
    launcher = dict(account="test", os_user="fixture", harness_git="abc123", argv=["offline"], model=model,
                    effort=effort, **dict.fromkeys(("os_image_sha", "environment_sha", "prompt_delivery_sha",
                    "harness_sha", "server_sha", "sandbox_sha", "adapter_sha", "cli_sha"), blob), bundle_sha=None)
    key = archive(root, "evidence/v1", canon(launcher))["sha256"]
    binding = dict(launcher_key=key, canary_run_id="offline", passed=True, completed_utc=UTC)
    samples = [dict(framing=framing, input_tokens=50, prompt_tokens=20, counter="offline",
                    counter_sha=blob, usage_formula="cache-inclusive") for framing in ("short", "cached_long")]
    preflight = index(root, "preflight", canary=archive(root, "preflight", canon(dict(bindings=[binding]))),
                      calibration=archive(root, "preflight", canon({key: samples})))
    evidence = index(root, "evidence", preflight=preflight)
    agent = dict(kind="llm_step", cli="codex", cli_version="offline", cli_sha256=blob, model=model, effort=effort,
                 argv=launcher["argv"], environment_keys=[], config_sha=blob, tools_disabled_evidence_sha=blob,
                 prompt_template_sha=digest(template), rules_sha=digest(rules), actions_sha=digest(actions),
                 system_sha=digest(system), canary_run_id="offline")
    row = job("metered", config=cfg, agent=agent, purpose="preflight", launcher_key=key, canary_run_id="offline")
    batch = Batch(root, [row])
    journal = InvocationJournal(root)
    clock = [instant(UTC)]
    # A crash occurred after the reserve and before starting a vendor process.
    journal.reserve(now=clock[0], purpose="step", vendor="codex", account="test", job_id=row["job_id"],
                    seed_ref=row["seed_ref"], i=1, system_sha=store_blob(root, system), user_sha=store_blob(root, user),
                    preflight=True)
    clock[0] += timedelta(seconds=1)

    def invoke(system, user):
        raw = (b'{"p_hazard":0.20000000000000001,"hold_value":"unused"}' if b"\nPROBE\n" in user else
               b'{"action":{"type":"move_to","x":16,"y":0},"notes":"keep this note"}')
        stdout = canon(dict(type="turn.completed", usage=dict(input_tokens=50, output_tokens=8)))
        session = [dict(type="turn_context", payload=dict(model=model, effort=effort)),
                   dict(type="event_msg", payload=dict(type="token_count",
                        rate_limits=dict(primary=dict(window_minutes=300, used_percent=1, resets_at=None))))]
        capture = cli.Capture(stdout, b"", 0, 10, last_message=raw, session=b"\n".join(map(canon, session)))
        return cli.assess("codex", capture, effort=effort, prompt_tokens=20, baseline=30,
                          delivered_system=system, delivered_user=user)

    with batch.server() as rpc:
        # SHIM(H2/B2): the real probe and forecast providers arrive separately.
        driver = StepLoop(rpc=rpc, probes=stub_probes, forecasts=stub_probes.forecasts, invoke=invoke,
                          journal=journal, now=lambda: clock[0], job_id=row["job_id"], seed_ref=row["seed_ref"],
                          vendor="codex", account="test", model=model, effort=effort, config=cfg, template=template,
                          rules=rules, actions=actions, preflight=True)
        eid = driver.start(row)
        final = driver.run(eid, wait_until=lambda t: clock.__setitem__(0, t))
        assert final["status"] == "final"
        batch.paths.append(eid + ".jsonl")
    batch.seal()
    log = batch.paths[0]
    rows = [strict_loads(line) for line in (root / log).read_bytes().splitlines()]
    assert [(a["outcome"], a["started_utc"]) for a in rows[1]["attempts"][:1]] == [("interrupted", None)]
    probe, = [r for r in rows if r["rec"] == "probe"]
    assert probe["i"] == 20 and request_canon(probe["answers"]["p_hazard"]) == b"0.20000000000000001"
    assert json.loads((root / "manifest.json").read_bytes())["invocations"]["preflight_reserved"] == 23
    with replay_inputs(evidence=evidence, probes=stub_probes, forecasts=stub_probes.forecasts):
        assert checked(batch, log)["status"] == "valid_final"
        wrong_calibration = archive(root, "preflight", canon({key: [dict(s, input_tokens=51) for s in samples]}))
        changed = index(root, "preflight", calibration=wrong_calibration,
                        canary=archive(root, "preflight", canon(dict(bindings=[binding]))))
        with replay_inputs(evidence=index(root, "evidence", preflight=changed)):
            wrong = validate(root / log, batch.seeds, root, **batch.anchors)
            assert wrong["first_divergence"] == dict(i=1, field="evidence.baseline")
        # Active H1 journal may advance. Only the sealed, committed ledger prefix enters replay.
        (root / "invocations.jsonl").write_bytes(b"later live bytes\n")
        assert checked(batch, log)["status"] == "valid_final"
        delivered = root / "blobs" / probe["user_sha"]
        delivered.write_bytes(delivered.read_bytes() + b"\n")
        bad = validate(root / log, batch.seeds, root, **batch.anchors)
        assert not bad["ok"]
