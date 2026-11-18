from hashlib import sha256
from pathlib import Path

import pytest

from deephaul.harness.bundle import build_bundle, check_import_closure
from deephaul.harness.sandbox import PolicySandbox


ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "deephaul/testing/fixtures/stub_api/dh_api"


def test_frp_vendoring_from_packaged_bytes(tmp_path, frames):
    src = tmp_path / "src"
    src.mkdir()
    (src / "frp.py").write_text("""from . import frp_model as model
class Policy:
    def reset(self, info): pass
    def act(self, obs): return model.act()
make_policy = Policy
""")
    (src / "frp_model.py").write_text("""from deephaul.planners.a.trip_kernel import action
def act():
    return action()
""")
    kernel = tmp_path / "trip_kernel.py"
    kernel.write_text("""from deephaul.core import constants as C
from deephaul.core.types import ActionSet
def action():
    return {"type":"scan"} if C.profile("default").height == 120 else None
""")
    kwargs = dict(api=API, submission=src, rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md",
                  entry="frp.py", kernel=kernel, fixture=True)
    a = build_bundle(tmp_path / "a", **kwargs)
    b = build_bundle(tmp_path / "b", **kwargs)
    assert a.bundle_sha == b.bundle_sha
    assert a.kernel_source_sha == sha256(kernel.read_bytes()).hexdigest()
    packaged = a.root / "submission/trip_kernel.py"
    assert a.kernel_vendored_sha == sha256(packaged.read_bytes()).hexdigest() != a.kernel_source_sha
    (src / "frp_model.py").unlink()
    with PolicySandbox(a.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        assert runner.request("act", frames[1]["request"]["params"]).frame["result"] == {"type": "scan"}
    packaged.write_text("def action():\n    import deephaul.core.state\n")
    with pytest.raises(ValueError):
        check_import_closure(a.root, frp=True)


@pytest.mark.parametrize("relative,code", [
    ("submission/extra.py", "def later():\n    from deephaul.core import rng"),
    ("dh_api/obs.py", "from .state import World"),
    ("submission/extra.py", "import other_project"),
    ("submission/extra.py", "from importlib import import_module as load\nload('deephaul')"),
    ("submission/helpers/__init__.py", "from ..hidden import seed"),
    ("submission/helpers/helper.py", "from . import missing"),  # a missing package
    ("submission/collections.py", "from pathlib import Path"),
    ("submission/numpy/__init__.py", ""),
    ("submission/__pycache__/stale.pyc", "bytes"),
    ("submission/extra.so", "bytes"),
])
def test_packaged_import_graph(pack, relative, code):
    root = pack("def make_policy(): pass").root
    dep = root / relative
    dep.parent.mkdir(parents=True, exist_ok=True)
    dep.write_text(code)
    with pytest.raises(ValueError):
        check_import_closure(root)


def test_bundle_rejects_symlink_and_fixture_api_in_scored_image(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "policy.py").write_text("def make_policy(): pass")
    args = dict(submission=src, api=API, rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md")
    with pytest.raises(ValueError, match="only for fixtures"):
        build_bundle(tmp_path / "a", **args)
    (src / "alias.py").symlink_to(src / "policy.py")
    with pytest.raises(ValueError, match="non-regular"):
        build_bundle(tmp_path / "b", fixture=True, **args)
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_c0_fixture_kernel_imports_inside_launcher(tmp_path, frames):
    src = tmp_path / "src"
    src.mkdir()
    (src / "policy.py").write_text("""from trip_kernel import Scenario, RigState, propose, complete
class Policy:
    def reset(self, info): assert callable(propose) and callable(complete)
    def act(self, obs): return {"type":"scan"}
make_policy=Policy
""")
    kernel = ROOT / "deephaul/testing/stub_trip_kernel.py"
    bundle = build_bundle(tmp_path / "fixture", submission=src, api=API, entry="policy.py",
                          kernel=kernel, rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md",
                          fixture=True)
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        assert runner.request("act", frames[1]["request"]["params"]).frame["result"] == {"type": "scan"}
