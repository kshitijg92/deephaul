from hashlib import sha256
from pathlib import Path
import shutil
from zipfile import ZipFile

import pytest

from deephaul.harness.bundle import build_bundle, check_import_closure, freeze_bundle, verify_deployment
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
    ("policy_runner.py", "from deephaul.core import state"),
    ("submission/extra.py", "from dh_api import missing"),
    ("submission/extra.py", "import policy_runner"),
])
def test_packaged_import_graph(pack, relative, code):
    root = pack("def make_policy(): pass").root
    dep = root / relative
    dep.parent.mkdir(parents=True, exist_ok=True)
    dep.write_text(code)
    with pytest.raises(ValueError):
        check_import_closure(root)


def test_bundle_rejects_symlink_and_fixture_api_in_scored_image(tmp_path, production_api):
    src = tmp_path / "src"
    src.mkdir()
    (src / "policy.py").write_text("def make_policy(): pass")
    lookup = tmp_path / "lookup/dh_api"
    shutil.copytree(production_api, lookup)
    (lookup / "vectors.json").write_text("{}")
    args = dict(submission=src, api=lookup, rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md")
    with pytest.raises(ValueError, match="only for fixtures"):
        build_bundle(tmp_path / "a", **args)
    (src / "alias.py").symlink_to(src / "policy.py")
    with pytest.raises(ValueError, match="non-regular"):
        build_bundle(tmp_path / "b", fixture=True, **args)
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_changed_rules_rejected_before_publish(tmp_path, production_api):
    source = tmp_path / "source"
    source.mkdir()
    (source / "policy.py").write_text("def make_policy(): pass")
    rules = tmp_path / "RULES.md"
    rules.write_bytes((ROOT / "docs/RULES.md").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="RULES_SHA256"):
        build_bundle(tmp_path / "image", submission=source, api=production_api,
                     rules=rules, api_doc=ROOT / "docs/API.md")
    assert not (tmp_path / "image").exists()


@pytest.mark.parametrize("production_api", ["tiny-stub"], indirect=True)
def test_production_frp_kernel_and_capture(tmp_path, production_api, frames):
    src = tmp_path / "frp"
    src.mkdir()
    (src / "frp.py").write_text("""import os, sys
from pathlib import Path
from .frp_model import first_trip
class Policy:
    def reset(self, info):
        assert "oracle" not in info and "baseline_rng_state" not in info
        assert os.getpid() == 1 and sys.flags.isolated
        assert not any(m == "deephaul" or m.startswith("deephaul.") for m in sys.modules)
        assert not Path("/opt/dh/dev_client.py").exists()
        assert not Path("/proc/self/environ").exists()
        for fd in range(5, 100):
            try: os.fstat(fd)
            except OSError: continue
            raise AssertionError(fd)
    def act(self, obs):
        return first_trip(obs)
make_policy = Policy
""")
    (src / "frp_model.py").write_text("""import numpy as np
from dh_api.obs import decode_obs
from dh_api.public_rules import GAS_DMG_RANGE, CAVE_DMG_RANGE, HEAT_RATE_RANGE
from deephaul.planners.a.trip_kernel import RigState, Scenario, propose, complete

def first_trip(obs):
    kv = decode_obs(obs)
    k = kv.know
    # A deterministic public hypothesis for unknown cells.
    terrain = np.where(k.terrain_k == 0, 1, k.terrain_k)
    scn = Scenario(kv.profile, terrain, k.ore_k, np.zeros_like(terrain), k.price_lo,
                   k.burn_lo, GAS_DMG_RANGE[0], CAVE_DMG_RANGE[0], HEAT_RATE_RANGE[0])
    rs = RigState(kv.rig, kv.tick, kv.calls, kv.tick_budget, kv.call_cap,
                  "macro", kv.sold_surface, k.burn_hi)
    kw = dict(objective="haul", max_plans=4, work_units=256, seed=0)
    options = propose(scn, rs, route_alts=2, **kw)
    plans = complete(scn, rs, beam=2, max_trips=2, **kw)
    return (plans[0].trips[0] if plans else options[0]).actions[0]
""")
    kernel = ROOT / "deephaul/planners/a/trip_kernel.py"
    args = dict(submission=src, entry="frp.py", api=production_api, rules=ROOT / "docs/RULES.md",
                api_doc=ROOT / "docs/API.md", kernel=kernel)
    bundle = build_bundle(tmp_path / "image", **args)
    check_import_closure(bundle.root, frp=True)
    frozen = freeze_bundle(tmp_path / "archive", **args)
    assert freeze_bundle(tmp_path / "archive", **args) == frozen
    record = verify_deployment(frozen, frozen.name)
    assert record["bundle_sha"] == bundle.bundle_sha
    assert record["kernel_source_sha"] == sha256(kernel.read_bytes()).hexdigest()
    assert record["kernel_vendored_sha"] == sha256((frozen / "submission/trip_kernel.py").read_bytes()).hexdigest()
    with ZipFile(frozen / "capture") as capture:
        assert capture.namelist() == ["frp.py", "frp_model.py"]
        for name in capture.namelist():
            assert capture.read(name) == (src / name).read_bytes()
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        reply = runner.request("act", frames[1]["request"]["params"])
        assert reply.frame["error"] is None and reply.frame["result"]["type"]
    (frozen / "submission/frp_model.py").write_text("")
    with pytest.raises(ValueError, match="frozen record"):
        verify_deployment(frozen, frozen.name)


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
    with pytest.raises(ValueError, match="fixture trip kernel"):
        build_bundle(tmp_path / "scored", submission=src, api=API, kernel=kernel,
                     rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md")
    bundle = build_bundle(tmp_path / "fixture", submission=src, api=API, entry="policy.py",
                          kernel=kernel, rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md",
                          fixture=True)
    with PolicySandbox(bundle.root) as runner:
        assert runner.request("reset", frames[0]["request"]["params"]).frame["error"] is None
        assert runner.request("act", frames[1]["request"]["params"]).frame["result"] == {"type": "scan"}
