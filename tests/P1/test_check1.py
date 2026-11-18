"""§6.4 check 1 against X1's certificates for the frozen tiny suite."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from deephaul.core import engine
from deephaul.core.hashing import state_hash
from deephaul.planners.a.plan import plan_state
from deephaul.testing.fixtures import materialize
from tests.P1.dev_cold import dual_replay, register_pair


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "deephaul/testing/fixtures"
X1 = ROOT / "tests/X1"
SUITE_SHA = "2e3a7c35469e7daabb5ebc17cf9340e090e4cc06717b97956dd9a99903f5cf4c"
CHECK1_BUDGET = 30


def test_check1_on_frozen_suite(tmp_path):
    frozen = (FIXTURES / "frozen_tiny_suite.json").read_bytes()
    assert sha256(frozen).hexdigest() == SUITE_SHA
    cases = json.loads((FIXTURES / "tiny_cases.json").read_bytes())["cases"]
    openings = json.loads((FIXTURES / "real_openings.json").read_bytes())
    with (X1 / "measurements.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["group"] == "proposed"]

    misses = []
    with ZipFile(X1 / "wave3-evidence.zip") as archive:
        for (name, primary_hash), case, row in zip(json.loads(frozen), cases, rows, strict=True):
            digest = row["exact_sha"]
            raw = archive.read(f"runs/x1-proposed/evidence/x1/{digest}.json")
            assert sha256(raw).hexdigest() == digest
            report = json.loads(raw)
            assert name == case["name"] == row["fixture"] == report["fixture"]
            assert primary_hash == report["initial_state_hash"] == openings[name][case["config"]["variant"]]
            assert report["status"] == "OPTIMAL"
            optimum = report["optimum"]
            for variant in ("fog", "full"):
                start = materialize(case, backend=engine, variant=variant)
                assert state_hash(start) == openings[name][variant]
                batch = register_pair(tmp_path / f"{name}-{variant}", None, variant, CHECK1_BUDGET, fixture=name)
                result = plan_state(start, CHECK1_BUDGET)
                dual_replay(batch, result)
                if not result["arrived"] or result["haul"] != optimum:
                    misses.append((name, variant, result["outcome"], result["haul"], optimum - result["haul"]))
    assert not misses, f"(fixture, variant, outcome, haul, gap): {misses}"
