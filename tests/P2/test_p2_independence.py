"""D6 and the T20 precondition: P_B imports neither core.pathing nor planners.a, works with both
unimportable, never submits coordinate routing, and keeps its own cache root."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deephaul.planners.b import evidence as EV
from deephaul.planners.b.exact import Exact

ROOT = Path(__file__).resolve().parents[2]
CORE_ALLOWED = {"constants", "types", "state", "rng", "canon", "hashing", "wire", "parse", "engine", "scoring"}
FORBIDDEN = ("deephaul.core.pathing", "deephaul.planners.a")


def test_import_graph_is_own_package_core_without_pathing_numpy_and_stdlib():
    edges = EV.import_edges()
    assert edges == sorted(edges) and edges
    for importer, imported in edges:
        assert not imported.startswith(FORBIDDEN), (importer, imported)
        assert imported not in ("__import__", "importlib.import_module"), (importer, imported)
        parts = imported.split(".")
        if parts[0] == "deephaul":
            if parts[1:3] == ["planners", "b"]:
                continue
            assert parts[1] == "core" and (len(parts) == 2 or parts[2] in CORE_ALLOWED), imported
        else:
            assert parts[0] in sys.stdlib_module_names or parts[0] in ("numpy", "__future__"), imported


def test_no_import_statement_names_the_forbidden_modules():
    for path in EV.sources():
        text = path.read_text()
        assert not re.search(r"^\s*(from|import)\s+[\w.]*(pathing|planners\.a)\b", text, re.M), path.name
        assert not re.search(r"^\s*from\s+\.\.(\s|a\b)", text, re.M), path.name   # no relative reach to planners.a


BLOCKED_RUN = r"""
import importlib, importlib.abc, sys
sys.path.insert(0, "tests/P2")
FORBIDDEN = ("deephaul.core.pathing", "deephaul.planners.a")
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name in FORBIDDEN or name.startswith(tuple(f + "." for f in FORBIDDEN)):
            raise ImportError("blocked " + name)
sys.meta_path.insert(0, Block())
for f in FORBIDDEN:
    try:
        importlib.import_module(f)
        raise SystemExit("blocker failed for " + f)
    except ImportError:
        pass
from deephaul.planners.b import evidence
for p in evidence.sources():
    importlib.import_module("deephaul.planners.b." + p.stem)
from deephaul.planners.b.plan import plan_state
from deephaul.core import engine as E
from deephaul.testing.fixtures import tiny_world_cases
cases = dict(tiny_world_cases(backend=E))
a = plan_state(cases["straight"], 10, stop_after_units=200)
b = plan_state(cases["cave-fall"], 10, stop_after_units=400)
c = plan_state(E.reset(2, E.make_config("haul", "full")), 60, stop_after_units=300)
assert a["arrived"] and a["haul"] == 24 and b["arrived"] and c["arrived"], (a["outcome"], b["outcome"], c["outcome"])
assert not [m for m in sys.modules if m.startswith(FORBIDDEN)]
print("OK", a["haul"], b["haul"])
"""


def test_planner_b_works_on_the_real_engine_with_pathing_and_planner_a_unimportable():
    out = subprocess.run([sys.executable, "-c", BLOCKED_RUN], cwd=ROOT, capture_output=True, text=True,
                         env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.startswith("OK 24 ")


def test_the_engine_gate_refuses_coordinate_routing():
    class Never:
        def step(self, state, action):
            raise AssertionError("must not reach the engine")
    ex = Exact(Never(), None, b"", b"")
    for action in ({"type": "move_to", "x": 1, "y": 1, "confirm": True}, {"type": "return_to_base"}):
        with pytest.raises(AssertionError, match="never submits"):
            ex.step(None, action)


def test_independence_evidence_inputs(tmp_path):
    names = [p.name for p in EV.sources()]
    assert "__init__.py" not in names and "plan.py" in names
    assert re.fullmatch(r"[0-9a-f]{64}", EV.code_hash())
    root = EV.cache_root(tmp_path / "runs" / "kt1")
    assert root.parts[-2:] == ("checkpoints", "pb") and root.is_absolute()
