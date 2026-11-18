from pathlib import Path
import json
import subprocess
import sys

import pytest

from deephaul.harness.bundle import build_bundle


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "deephaul/testing/fixtures"


@pytest.fixture(scope="session")
def production_api(tmp_path_factory, request):
    destination = tmp_path_factory.mktemp("h3-public-api")
    subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api",
                    "--profile", getattr(request, "param", "default"), "--output", destination], check=True, cwd=ROOT)
    return destination / "dh_api"


@pytest.fixture
def pack(tmp_path):
    def build(code, **kwargs):
        submission = tmp_path / "src"
        submission.mkdir(exist_ok=True)
        (submission / "policy.py").write_text(code)
        kwargs.setdefault("api", FIXTURES / "stub_api/dh_api")
        kwargs.setdefault("fixture", True)
        return build_bundle(tmp_path / "opt/dh", submission=submission, rules=ROOT / "docs/RULES.md",
                            api_doc=ROOT / "docs/API.md", **kwargs)
    return build


@pytest.fixture
def frames():
    return json.loads((FIXTURES / "runner_examples.json").read_bytes())
