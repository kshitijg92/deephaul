"""Frozen V2 inputs from an offline run on E1, the S1 stdio server and H1 StepLoop.

Dev seed 0 ran 20 refuel calls, starting with a 5,000-digit quantity. The registered
probe followed call 20. An injected CLI timeout at call 21 exhausted active time.
H1 sealed the preflight ledger and V1 replayed the missing episode (1,265 checks).
The zip retains the exact consumer inputs from this run, including both commitments.
"""
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import pytest

from deephaul.killtest import certify as c


REGISTRY = "b3a1595151a73ee8c9f21a087c4711242aa7b4a4c53c8638da94f89a724de0b4"
MANIFEST = "ccf26d5e75ee09ff244d678f7c113f5a3649788589cd561947ee929ab8bf2f76"
INDEX = "dd8b7ff0d39940ed5e2945b160c19f653ab76b895c8fc0df6982ad27439556de"


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / "metered"
    with ZipFile(Path(__file__).with_name("metered_batch.zip")) as archive:
        archive.extractall(root)
    registry = dict(path=f"registries/{REGISTRY}.json", sha256=REGISTRY)
    refs = dict(registry=registry, authority=registry, jobs=dict(path="manifest.json", sha256=MANIFEST),
                evidence=dict(path=f"indices/{INDEX}.json", sha256=INDEX))
    inputs = {k: c.decoded(c.read_bytes(root / ref["path"], ref["sha256"])) for k, ref in refs.items()}
    files = c.index_files(root, inputs["evidence"], "evidence")
    _, episodes = c.phase_batch(root, dict(inputs=refs), inputs, files)
    return episodes["charged"], inputs["jobs"]


def test_w1_02_sealed_step_probe_and_abort_links(batch):
    ep, manifest = batch
    assert manifest["invocations"] == dict(preflight_reserved=22, stage_b_reserved=0, shared_reserved=0)
    assert [s["attempts"][0]["invocation_id"] for s in ep.steps] == list(range(1, 21))
    assert ep.probes[0]["attempts"][0]["invocation_id"] == 21
    assert ep.tail["attempts"][0]["invocation_id"] == 22 and ep.haul is None


def test_w1_09_shared_log_codec_through_batch_reader(batch):
    ep, _ = batch
    assert ep.actions[0]["qty"] == 10**4999
    assert ep.probes[0]["answers"]["p_hazard"] == Decimal("0.20000000000000001")
