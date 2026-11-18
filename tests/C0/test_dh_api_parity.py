"""T55: verify the installed policy package against its trusted sources."""
from pathlib import Path
import subprocess
import sys


from deephaul.core.hashing import canon, state_record
from deephaul.testing import stub_engine
from deephaul.core.wire import knowledge_view_equal
from deephaul.testing.fixtures import recorded_observations, recorded_views
from deephaul.tools.build_dh_api import _definitions, build


def compare_package(package, observations, decode, render, plan, tmp_path):
    # Each side decodes independently. Hash the complete decoded records so a
    # shared formatting error cannot conceal lost array elements or counters.
    from hashlib import sha256
    cases = []
    for i, obs in enumerate(observations):
        kv = decode(obs)
        if "view" in obs:
            radius = int(obs["view"].split(" r=")[1].split()[0])
            fmt = "ascii_json"
        else:
            radius = max(max(abs(x-kv.rig.x), abs(y-kv.rig.y)) for x,y,*_ in obs["view_tiles"])
            fmt = "json"
        target = ((i * 7) % kv.width, (i * 3) % kv.height)
        options = {"objective": "fuel" if i % 2 else "ticks", "avoid_flagged": bool(i % 3)}
        assert render(kv, fmt, radius) == {**obs, "last_receipt": None}
        cases.append([obs, fmt, radius, target, options, sha256(canon(state_record(kv))).hexdigest(),
                      plan(kv, target, **options)])

    frames = tmp_path / "frames.json"
    frames.write_bytes(canon(cases))
    subprocess.run([sys.executable, "-I", "-B", "-c", """
import dataclasses
import hashlib
import json
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from dh_api.obs import decode_obs
from dh_api.observe import render
from dh_api.local_preview import plan_path
from dh_api.public_rules import RULES_MANIFEST, RULES_SHA256
assert isinstance(RULES_MANIFEST["unit_price"], int) and len(RULES_SHA256) == 64
def record(x):
    if isinstance(x, np.ndarray):
        return dict(dtype=x.dtype.kind + str(x.itemsize), shape=list(x.shape), values=x.flatten().tolist())
    if dataclasses.is_dataclass(x):
        return {f.name: record(getattr(x, f.name)) for f in dataclasses.fields(x)}
    return x
with open(sys.argv[2], encoding="utf-8") as stream:
    for obs, fmt, radius, target, opts, digest, estimate in json.load(stream):
        kv = decode_obs(obs)
        encoded = json.dumps(record(kv), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        assert hashlib.sha256(encoded).hexdigest() == digest
        assert render(kv, fmt, radius) == {**obs, "last_receipt": None}
        assert plan_path(kv, tuple(target), **opts) == estimate
assert not any(n == "deephaul" or n.startswith("deephaul.") for n in sys.modules)
""", str(package.parent), str(frames)], check=True)


def _fixture_source(root, module):
    path = root / "deephaul/testing/stub_engine.py"
    header = ("from collections import deque\nfrom typing import Literal\nimport numpy as np\n"
              "from . import constants as C\n"
              "from .types import Knowledge, KnowledgeView, Rig, Obs, ObsFormat, PlanEstimate\n")
    names = ("render", "_base", "decode_obs") if module == "observe" else ("plan_path",)
    return "\n\n".join([header, *_definitions(path.read_text(encoding="utf-8"), names)]) + "\n"


def test_t55_stub_parity(tmp_path):
    observations = recorded_observations()
    assert len(observations) == len({canon(obs) for obs in observations}) == 1000
    # Exercise the wave-0 double in isolation. The ordinary builder requires both producers.
    root = tmp_path / "fixture-source"
    project = Path(__file__).resolve().parents[2]
    for filename in ("deephaul/core/types.py", "deephaul/core/constants.py",
                     "deephaul/testing/stub_engine.py", "docs/RULES.md", "docs/rules_manifest.json"):
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((project / filename).read_bytes())
    for module in ("observe", "pathing"):
        (root / f"deephaul/core/{module}.py").write_text(_fixture_source(root, module))
    for profile in sorted({obs["profile"] for obs in observations}):
        package = build(tmp_path / profile, root=root, active_profile=profile)
        compare_package(package, [o for o in observations if o["profile"] == profile],
                        stub_engine.decode_obs, stub_engine.render, stub_engine.plan_path, tmp_path)


def test_t55_real_engine_parity(tmp_path):
    from deephaul.core.observe import decode_obs, render
    from deephaul.core.pathing import plan_path

    observations = recorded_observations()
    assert len(observations) == len({canon(obs) for obs in observations}) == 1000
    for obs, view in zip(observations, recorded_views(), strict=True):
        assert knowledge_view_equal(decode_obs(obs), view)
    for profile in sorted({obs["profile"] for obs in observations}):
        package = build(tmp_path / profile, active_profile=profile)
        compare_package(package, [obs for obs in observations if obs["profile"] == profile],
                        decode_obs, render, plan_path, tmp_path)
