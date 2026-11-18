"""Real-backend fixture commitments, transcripts and clean reproduction."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deephaul.core import engine
from deephaul.core.canon import canon, request_canon
from deephaul.core.hashing import state_hash, state_record
from deephaul.core.types import Config
from deephaul.schemas.validate import validate
from deephaul.server.rpc import Dispatch
from deephaul.server.seeds import SeedStore
from deephaul.testing.fixtures import tiny_world_cases, tiny_world_spares
from deephaul.tools.exact_tiny import evidence_run, solve

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "deephaul/testing/fixtures"


def load(name):
    return json.loads((DATA / (name + ".json")).read_bytes())


@pytest.mark.parametrize("seed", ["1", "23"])
def test_clean_regeneration(tmp_path, seed):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "tests/C0/author_fixtures.py", "--output", str(tmp_path)],
                   check=True, env=env, cwd=ROOT)
    # These two synthetic wave-0 control sets have their own independent authors.
    expected = {p.relative_to(DATA) for p in DATA.rglob("*") if p.suffix in (".py", ".json", ".jsonl")}
    expected -= {Path("exact_evidence.json"), Path("recovery_vectors.json")}
    actual = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
    assert actual == expected
    for path in sorted(actual):
        assert (tmp_path / path).read_bytes() == (DATA / path).read_bytes(), path


def test_real_opening_commitments():
    descriptors = load("tiny_cases")
    hashes = load("real_openings")
    suite = tiny_world_cases() + tiny_world_spares()
    assert len(hashes) == len(suite) == 48
    seeds = SeedStore(backend=engine)
    for case, (name, original) in zip(descriptors["cases"] + descriptors["spares"], suite, strict=True):
        assert name == case["name"] and set(hashes[name]) == {"fog", "full"}
        for variant in ("fog", "full"):
            config = replace(Config(**case["config"]), variant=variant)
            ref = "fixture:" + name
            state = seeds.fixture(ref, config=config)
            assert hashes[name][variant] == seeds.commitment(ref, config=config) == state_hash(state)
            assert state.calls == len(case["prefix"])
            if variant == original.config.variant:
                assert state_hash(original) == hashes[name][variant]
            for key in ("world", "terrain", "ore", "hazard", "rig", "tick", "calls", "sold_surface"):
                assert state_record(getattr(original, key)) == state_record(getattr(state, key))
        assert hashes[name]["fog"] != hashes[name]["full"]


@pytest.mark.parametrize("variant", ["fog", "full"])
def test_straight_exact_closure(tmp_path, variant):
    from tests.C0.test_delta_proofs import verify
    config = engine.make_config(profile="tiny-straight", variant=variant)
    opening = SeedStore(backend=engine).fixture("fixture:straight", config=config)
    with evidence_run(tmp_path, fixtures={"straight": load("real_openings")["straight"][variant]}):
        report = solve(opening)
    validate("exact_report", report)
    proof = (tmp_path / "evidence/x1" / (report["labels_sha"] + ".json")).read_bytes()
    assert sha256(proof).hexdigest() == report["labels_sha"]
    # Full tank and hull, empty hold/inventory, no scanner. These are the
    # affordable, available upgrades, bits and single items at this Wellhead.
    verify(json.loads(proof), report, engine, opened=opening, purchases=(
        "tank", "hull", "hold", "shield", "scanner", "auger", "comb", "punch",
        "fuel_cell", "recall", "repair_kit"))
    assert report["witness_actions"] == [{"type":"moves", "seq":"DDDDD"}]
    assert report["status"] == "OPTIMAL" and report["cap_reason"] is None
    assert report["unique_labels"] < 2_000_000
    for action in report["witness_actions"]:
        opening, _ = engine.step(opening, action)
    assert opening.outcome == "arrived" and engine.haul(opening) == report["optimum"] == 24


def test_e2_handoff_and_real_scan_deltas():
    handoff = load("known_worlds")
    assert [r["seed"] for r in handoff["worlds"]] == list(range(4))
    for row in handoff["worlds"]:
        state = engine.reset(row["seed"], engine.make_config())
        world = state.world
        check = handoff["checks"][str(row["seed"])]
        assert sha256(canon(state_record(world))).hexdigest() == check["world_sha256"]
        assert state_record(world.rules) == row["rules"]
        assert (world.noise_key, world.attempt) == (row["noise_key"], row["attempt"])
        for field, digest in row["hashes"].items():
            dtype = "<i2" if field == "spine" else "u1"
            assert sha256(np.asarray(getattr(world, field), dtype=dtype).tobytes()).hexdigest() == digest
        assert len(row["scans"]) == 3
        for index, readings in enumerate(row["scans"]):
            after, reply = engine.step(state, {"type":"scan"})
            assert reply["ok"] and state.scan_index == index and after.scan_index == index + 1
            ys, xs = np.nonzero(after.know.hz_tot != state.know.hz_tot)
            assert [[int(x), int(y), int(after.know.hz_pos[y,x] - state.know.hz_pos[y,x])]
                    for y,x in zip(ys, xs, strict=True)] == readings
            state = after


def test_rpc_transcript_replays_with_actual_logs(tmp_path):
    protocol = load("rpc_protocol_examples")
    manifest = load("run_manifest_example")
    assert sha256(canon(protocol["registry"])).hexdigest() == manifest["registry_sha"]
    dispatch = Dispatch(backend=engine, seeds=SeedStore(backend=engine), run_dir=tmp_path,
                        role="harness", registry=protocol["registry"], engine_git=manifest["engine_git"],
                        started_utc=manifest["started_utc"])
    try:
        for exchange in protocol["transcript"]:
            response = dispatch(exchange["request"])
            assert "result" in response
            assert sha256(request_canon(response)).hexdigest() == exchange["response_sha"]
    finally:
        dispatch.close()
    for episode in manifest["episodes"]:
        raw = (tmp_path / (episode["episode_id"]+".jsonl")).read_bytes()
        assert raw == (DATA / episode["log"]).read_bytes()
        assert json.loads(raw.splitlines()[-1])["hash"] == episode["final_hash"]
