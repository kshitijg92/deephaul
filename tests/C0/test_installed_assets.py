"""Check the prompt assets through an installed distribution built without network access."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def build_python():
    """Use the test interpreter when equipped, or the local offline packaging environment."""
    if "DEEPHAUL_BUILD_PYTHON" in os.environ:
        return os.environ["DEEPHAUL_BUILD_PYTHON"]
    check = "import setuptools, pip; setuptools.Distribution().get_command_class('bdist_wheel')"
    for python in dict.fromkeys((sys.executable, sys._base_executable)):
        if subprocess.run([python, "-c", check], capture_output=True).returncode == 0:
            return python
    conda = shutil.which("conda")
    if conda:
        base = subprocess.check_output([conda, "info", "--base"], text=True).strip()
        return str(Path(base) / "bin/python")
    raise RuntimeError("Set DEEPHAUL_BUILD_PYTHON to a local Python with pip and the setuptools wheel backend")


def test_wheel_installs_exact_harness_templates(tmp_path):
    stage = tmp_path / "source"
    package = stage / "deephaul"
    shutil.copytree(ROOT / "deephaul", package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "pyproject.toml", stage)
    python = build_python()
    pip = [python, "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    subprocess.run([*pip, "wheel", "--no-index", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", str(tmp_path), str(stage)], cwd=tmp_path, check=True)
    wheel, = tmp_path.glob("deephaul-*.whl")
    target = tmp_path / "installed"
    subprocess.run([*pip, "install", "--no-index", "--no-deps", "--no-compile", "--target",
                    str(target), str(wheel)], cwd=tmp_path, check=True)
    script = """
import json, sys
from hashlib import sha256
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from deephaul.harness.prompts import TEMPLATES
assert TEMPLATES == Path(sys.argv[1]) / "deephaul/harness/templates"
print(json.dumps({p.name: sha256(p.read_bytes()).hexdigest() for p in TEMPLATES.glob("*.txt")}))
"""
    actual = subprocess.check_output([sys.executable, "-I", "-B", "-c", script, str(target)], cwd=tmp_path)
    expected = {p.name:sha256(p.read_bytes()).hexdigest() for p in (ROOT / "deephaul/harness/templates").glob("*.txt")}
    assert {"actions.txt", "leak_audit.txt", "step.txt"} <= expected.keys()
    assert json.loads(actual) == expected
