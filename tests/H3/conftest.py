from pathlib import Path
import json

import pytest

from deephaul.harness.bundle import build_bundle


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "deephaul/testing/fixtures"


@pytest.fixture
def pack(tmp_path):
    def build(code, **kwargs):
        submission = tmp_path / "src"
        submission.mkdir(exist_ok=True)
        (submission / "policy.py").write_text(code)
        return build_bundle(tmp_path / "opt/dh", submission=submission,
                            api=FIXTURES / "stub_api/dh_api", rules=ROOT / "docs/RULES.md",
                            api_doc=ROOT / "docs/API.md", fixture=True, **kwargs)
    return build


@pytest.fixture
def frames():
    return json.loads((FIXTURES / "runner_examples.json").read_bytes())
