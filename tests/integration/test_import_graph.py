"""T20 checks Python edges inside functions, packages and deployed bundles."""
import ast
from fnmatch import fnmatchcase
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from deephaul.harness.bundle import build_bundle
from v1_batch import ROOT

# Names below are relative to deephaul, except for dh_api and flat bundle modules.
FOUNDATION = ("core.canon", "core.constants", "core.types", "core.state", "core.rng")
C0 = (*FOUNDATION, "core.hashing", "core.wire", "core.parse", "schemas.validate", "testing.*",
      "tools.generate_rules", "tools.build_dh_api", "tools.check_spec_numbers", "__main__")
PUBLIC = ("dh_api", "dh_api.*")
H1 = tuple("harness." + n for n in ("step_loop", "prompts", "cli_adapters", "budget", "run", "mcp_wrapper"))
H3 = tuple("harness." + n for n in ("authoring", "bundle", "sandbox", "policy_runner", "dev_client"))
X1 = ("tools.exact_tiny", "tools.upper_bound", "tools.upper_bound_lp")
V1 = ("tools.replay", "tools.acceptance", "tools.canary", "tools.seedsets", "tools.check_frp")
B1 = ("agents.random_agent", "agents.dive", "agents.greedy")
B2 = ("agents.expert", "agents.expert_helpers")

# First matching row applies. Narrow per-file rules precede their owner defaults.
RULES = [
    (("core.canon", "core.types", "core.rng"), ()),
    (("core.constants", "core.state"), ("core.types",)),
    (("testing.fixtures",), (*C0, "core.engine")),
    (("__main__",), ("tools.generate_rules", "tools.build_dh_api", "tools.check_spec_numbers")),
    (C0, C0),
    (("core.engine",), ("core.*", "schemas.validate")),
    (("core.physics",), (*FOUNDATION, "core.knowledge", "core.market")),
    (("core.market", "core.macros", "core.worldgen", "core.scoring"), FOUNDATION),
    (("core.knowledge",), ("core.constants", "core.types", "core.rng")),
    (("core.observe", "core.pathing", "planners.a.trip_kernel"), ("core.constants", "core.types")),
    (("server.*",), ("server.*", "core.*", "schemas.*")),
    (H1, (*H1, "core.canon", "schemas.*", "core.types", "core.parse", "core.wire", "core.hashing", "harness.probes")),
    # dh-0.3 named rejection reasons: a classifier beside parse_envelope for the step runner.
    (("harness.reasons",), ("core.canon", "core.constants", "core.parse", "core.types", "schemas.*")),
    (("harness.probes",), ("core.canon", "schemas.*", *PUBLIC)),
    (("harness.policy_runner", "harness.dev_client"), PUBLIC),
    (H3, (*H3, "core.canon", "schemas.*", "harness.probes", *PUBLIC)),
    (B1, PUBLIC),
    (B2, (*B2, *PUBLIC)),
    (("baselines.frp*",), ("baselines.frp*", "frp*", "trip_kernel", *PUBLIC)),
    (("planners.a.*",), ("planners.a.*", "core.*")),
    (("planners.b.*",), ("planners.b.*", "core.*")),
    (X1, (*X1, "core.*", "testing.fixtures")),
    # P0-02: acceptance reuses phase0's paired public forecast provider and API context.
    (("tools.acceptance",), (*V1, "tools.phase0", "core.*", "server.*", "schemas.*", "harness.*",
                             "planners.a.plan", "planners.b.plan", *X1, "testing.fixtures")),
    (V1, (*V1, "core.*", "server.*", "schemas.*", "harness.*", "planners.a.plan", "planners.b.plan",
          *X1, "testing.fixtures")),
    (("tools.phase0",), ("tools.seedsets", "tools.check_frp", "tools.build_dh_api", "agents.expert",
                         "core.engine", "core.canon", "core.rng", "core.wire", "harness.probes",
                         "harness.run", "harness.budget", "harness.bundle", "killtest.a7",
                         "killtest.certify", "tests.B3.dev_panel")),
    (("killtest.*",), ("killtest.*", "core.canon", "schemas.*")),
    (PUBLIC, PUBLIC),
]

# External producer violations get their own strict xfail. A new edge in
# the same file is independently reported by test_source_edges.
PENDING = {
}


def modules(directory, prefix):
    result = {}
    for path in sorted(directory.rglob("*.py")):
        parts = path.relative_to(directory).with_suffix("").parts
        if prefix == "deephaul" and parts[:2] == ("testing", "fixtures"):
            continue  # a separate standalone package root
        if parts[-1] == "__init__":
            parts = parts[:-1]
        result[".".join(filter(None, (prefix, *parts)))] = path
    return result


def imports(name, path, sources):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    dynamic = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("importlib", "builtins"):
            dynamic.update(a.asname or a.name for a in node.names if a.name in ("import_module", "__import__"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, ""
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for a in node.names:
                child = base + "." + a.name
                if child in sources or base in ("deephaul", "deephaul.core", "deephaul.harness",
                                                  "deephaul.server", "deephaul.testing", "dh_api"):
                    yield child, ""
                else:
                    yield base, a.name
        elif isinstance(node, ast.Call):
            fn = node.func
            if not (isinstance(fn, ast.Name) and fn.id in dynamic or
                    isinstance(fn, ast.Attribute) and fn.attr in ("import_module", "__import__")):
                continue
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                base = node.args[1] if len(node.args) > 1 else next(
                    (kw.value for kw in node.keywords if kw.arg == "package"), None)
                relative_to = base.value if isinstance(base, ast.Constant) and isinstance(base.value, str) else package
                yield resolve_name(arg.value, relative_to), ""
            elif name == "deephaul.__main__" and isinstance(arg, ast.Name) and arg.id == "module":
                # The dispatcher is a finite table. Its server branch returns
                # via subprocess before the import_module call.
                assignment, = [n for n in tree.body if isinstance(n, ast.Assign)
                               and any(t.id == "COMMANDS" for t in n.targets if isinstance(t, ast.Name))]
                for command, target in ast.literal_eval(assignment.value).items():
                    if command != "server":
                        yield target, ""
            else:
                yield "<unresolved dynamic import>", ""


def _matches(name, patterns):
    return any(fnmatchcase(name, pat) for pat in patterns)


def edges(sources):
    graph = {}
    violations = set()
    routing_exports = set()
    for name, path in sources.items():
        owner = name.removeprefix("deephaul.")
        allowed = next((targets for files, targets in RULES if _matches(owner, files)), None)
        if path.name == "__init__.py":
            allowed = ()
        elif allowed is None:
            violations.add((owner, "<unassigned module>"))
            allowed = ()
        graph[name] = set()
        for target, symbol in imports(name, path, sources):
            if path.name == "__init__.py":
                violations.add((owner, target))
            local = target.removeprefix("deephaul.")
            if local == "core.engine" and symbol in ("plan_path", "*"):
                routing_exports.add(name)
            if name.startswith("deephaul.agents.") and target == "random_agent":
                local, target = "agents.random_agent", "deephaul.agents.random_agent"
            if target in sources:
                graph[name].add(target)
            if target.split(".")[0] in sys.stdlib_module_names:
                continue
            if target.split(".")[0] == "numpy" and owner != "core.canon":
                continue
            if (not _matches(local, allowed) or
                    owner.startswith("dh_api") and target.startswith("deephaul") or
                    owner == "core.knowledge" and local == "core.rng" and symbol != "splitmix64" or
                    owner.startswith("planners.b.") and (local == "core.pathing" or symbol == "plan_path")):
                violations.add((owner, local))
        if "deephaul.core.engine" in graph[name] or owner.startswith("planners.b."):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.Attribute) and node.attr == "plan_path":
                    routing_exports.add(name)
    for name in graph:
        if name.startswith("deephaul.planners.b."):
            todo, seen = [name], set()
            while todo:
                current = todo.pop()
                if current not in seen and current != "deephaul.core.engine":
                    seen.add(current)
                    todo.extend(graph[current])
            if routing_exports & seen:
                violations.add((name.removeprefix("deephaul."), "plan_path"))
    return graph, violations


@pytest.fixture(scope="module")
def source_graph():
    return edges(modules(ROOT / "deephaul", "deephaul"))


def test_source_edges(source_graph):
    graph, violations = source_graph
    assert not (violations - PENDING.keys()), sorted(violations - PENDING.keys())
    tuple(TopologicalSorter(graph).static_order())
    # The lazy shared engine dispatch is the sole permitted path to E4 from P_B.
    for name in graph:
        if name.startswith("deephaul.planners.b."):
            todo, seen = [name], set()
            while todo:
                current = todo.pop()
                if current in seen:
                    continue
                seen.add(current)
                todo.extend(t for t in graph[current] if not (current == "deephaul.core.engine"
                                                             and t == "deephaul.core.pathing"))
            assert "deephaul.core.pathing" not in seen
            assert not any(t.startswith("deephaul.planners.a") for t in seen)


@pytest.mark.parametrize("edge", [pytest.param(edge, marks=pytest.mark.xfail(strict=True, reason=reason),
                                               id=" -> ".join(edge)) for edge, reason in PENDING.items()])
def test_producer_edge_removed(source_graph, edge):
    assert edge not in source_graph[1]


def test_generated_api_closure(public_api, tmp_path):
    sources = modules(public_api / "dh_api", "dh_api")
    assert not {n.rsplit(".", 1)[-1] for n in sources} & {"worldgen", "rng", "state", "deephaul"}
    graph, violations = edges(sources)
    assert not violations
    tuple(TopologicalSorter(graph).static_order())
    subprocess.run([sys.executable, "-IB", "-c", """
import importlib, sys
sys.path.insert(0, sys.argv[1])
for module in sys.argv[2:]:
    importlib.import_module(module)
assert not any(n == 'deephaul' or n.startswith('deephaul.') for n in sys.modules)
""", public_api, *sorted(sources)], cwd=tmp_path, check=True)


@pytest.mark.parametrize("frp", [False, True])
def test_packaged_import_closure(public_api, tmp_path, frp):
    submission = tmp_path / "source"
    submission.mkdir()
    # Exercise deployment now with a CPU policy and the real vendored kernel.
    # Use the production FRP as soon as its entry point is present.
    frp_source = ROOT / "deephaul/baselines"
    if frp and (frp_source / "frp.py").is_file():
        for path in sorted(frp_source.glob("frp*")):
            shutil.copyfile(path, submission / path.name)
        entry = "frp.py"
    else:
        entry = "policy.py"
        shutil.copyfile(ROOT / "deephaul/agents/random_agent.py", submission / entry)
    bundle = build_bundle(tmp_path / "installed", submission=submission, entry=entry, api=public_api / "dh_api",
                          rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md",
                          kernel=ROOT / "deephaul/planners/a/trip_kernel.py" if frp else None, authoring=not frp)
    public = modules(bundle.root / "dh_api", "dh_api")
    deployed = modules(bundle.root / "submission", "")
    runtime = {p.stem: p for p in bundle.root.glob("*.py")}
    sources = public | deployed | runtime
    graph = {}
    for name, path in sources.items():
        graph[name] = set()
        for target, symbol in imports(name, path, sources):
            if target in sources:
                assert name not in public or target in public
                assert name in runtime or target not in runtime
                graph[name].add(target)
            else:
                assert target.split(".")[0] in sys.stdlib_module_names | {"numpy"}, (name, target, symbol)
    tuple(TopologicalSorter(graph).static_order())


def test_coordinate_free_planner_replay_without_routing():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname == 'deephaul.core.pathing' or fullname.startswith('deephaul.planners.a'):
            raise ImportError(fullname)
sys.meta_path.insert(0, Block())
from importlib.util import find_spec
from deephaul.core import engine
from deephaul.testing import fixtures
s = engine.initial_state(fixtures.tiny_world("straight"), engine.make_config(profile="tiny-straight"))
if find_spec("deephaul.planners.b.plan"):
    from deephaul.planners.b.plan import plan_state
    plan_state(s, budget_s=1, search_seed=0, stop_after_units=1)
after, reply = engine.step(s, {"type":"moves","seq":"D"})
assert after.calls == 1 and reply["executed"] == 1
"""], cwd=ROOT, check=True)


# The tests consume the C0 contracts/fixtures, their owned modules, and the
# following real integration backends named in the wave handoffs.
TEST_BACKENDS = {
    "C0": ("core.engine", "core.knowledge", "core.physics", "core.pathing", "core.observe", "core.worldgen",
           "server.*", "tools.exact_tiny", "dh_api*"),
    "E1": ("core.*",),
    "E2": ("core.worldgen",),
    "E3": ("core.knowledge", "core.observe", "core.engine"),
    "E4": ("core.pathing",),
    "E5": ("core.scoring",),
    "B1": (*B1, *PUBLIC, "core.knowledge", "core.observe", "core.pathing", "core.worldgen", "core.engine",
           "core.scoring", "core.physics"),
    "B2": (*B2, *PUBLIC),
    "B3": ("baselines.frp*", *PUBLIC, "planners.a.trip_kernel"),
    "S1": ("server.*", "core.engine", "core.scoring", "core.worldgen"),
    "H1": (*H1, "harness.probes"), "H2": ("harness.probes", *PUBLIC), "H3": (*H3, *PUBLIC),
    "P1": ("planners.a.*", "core.*"), "P2": ("planners.b.*", "core.*"),
    "V2": ("killtest.*",), "X1": (*X1, "core", "core.*"),
}


# Check each known external dependency independently. All other edges still gate.
OWNER_EDGES = {
    "tests/C0/test_audit_contracts.py": ("harness.run",),
    "tests/S1/test_w1_contracts.py": ("harness.run",),
    "tests/S1/test_real_recovery.py": ("harness.budget", "harness.cli_adapters", "harness.prompts",
                                      "harness.run", "harness.step_loop"),
    "tests/S1/test_real_stdio.py": ("harness.budget", "harness.run"),
    # orchestrator 2026-11-18: wave-3 tests merged after V1 branched (T10 needs the engine; H3 real-server smoke)
    "tests/H2/test_calibration_probes.py": ("core.engine",),
    "tests/H3/test_real_server.py": ("core.engine", "tools.replay"),
    "tests/P2/p2_cold.py": ("tools.replay", "tools.upper_bound"),
    "tests/P2/test_p2_search.py": ("tools.upper_bound",),
    "tests/B2/b2_cases.py": ('core.engine', 'core.knowledge'),
    "tests/B2/b2_support.py": ('core.engine', 'harness.budget', 'harness.run', 'server.seeds', 'tools.replay'),
    "tests/B2/b2_traces.py": ('core.engine',),
    "tests/B2/regen_fixtures.py": ('core.engine',),
    "tests/B2/test_expert_golden.py": ('core.engine',),
    "tests/B2/test_expert_static.py": ('core.engine', 'harness.bundle', 'harness.sandbox'),
    "tests/B2/test_expert_units.py": ('core.engine', 'core.market'),
    "tests/B3/conftest.py": ('harness.bundle',),
    "tests/B3/dev_panel.py": ('core.engine', 'harness.bundle', 'harness.sandbox', 'tools.replay'),
    "tests/B3/fit_terrain.py": ('core.engine',),
    "tests/B3/test_frp_evidence.py": ('core.engine',),
    "tests/B3/test_frp_model.py": ('core.engine',),
}


def owner_edges():
    sources = modules(ROOT / "deephaul", "deephaul")
    violations = set()
    for owner, allowed in TEST_BACKENDS.items():
        for path in sorted((ROOT / "tests" / owner).rglob("*.py")):
            extra = ("harness.bundle",) if (owner, path.name) == ("P1", "test_trip_kernel.py") else ()
            for target, _ in imports("tests." + owner + "." + path.stem, path, sources):
                if target.startswith("deephaul."):
                    edge = target.removeprefix("deephaul.")
                    if not _matches(edge, (*C0, *allowed, *extra)):
                        violations.add((str(path.relative_to(ROOT)), edge))
    return violations


def test_owner_unit_tests_use_their_declared_backends():
    assert not owner_edges() - {(p, e) for p, edges in OWNER_EDGES.items() for e in edges}


@pytest.mark.parametrize("path,edge", [
    pytest.param(p, e, marks=pytest.mark.xfail(strict=True, raises=AssertionError,
                 reason=f"{Path(p).parts[1]}: integration dependency outside declared test backend"))
    for p, edges in OWNER_EDGES.items() for e in edges])
def test_external_owner_backend(path, edge):
    assert (path, edge) not in owner_edges()


def test_disallowed_late_import_and_reexport(tmp_path):
    for name, code in {
        "deephaul/core/knowledge": "from .rng import stream as reused\n",
        "deephaul/core/physics": "from .engine import plan_path as coordinates\n",
        "deephaul/planners/b/route": "from ...core import pathing as routing\n",
        "deephaul/planners/b/plan": "from ...core.physics import coordinates\ndef route():\n from .route import routing\n",
        "dh_api/obs": "from importlib import import_module as load\ndef decode():\n load('deephaul.core.state')\n",
    }.items():
        path = (tmp_path / name).with_suffix(".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    graph, bad = edges(modules(tmp_path / "dh_api", "dh_api") | modules(tmp_path / "deephaul", "deephaul"))
    assert ("core.knowledge", "core.rng") in bad
    assert ("planners.b.route", "core.pathing") in bad
    assert ("planners.b.plan", "plan_path") in bad
    assert ("dh_api.obs", "core.state") in bad
    assert "deephaul.planners.b.route" in graph["deephaul.planners.b.plan"]


if __name__ == "__main__":
    # E-011 uses the very same T20 graph and isolated planner exercise as pytest.
    import json
    graph, violations = edges(modules(ROOT / "deephaul", "deephaul"))
    test_source_edges((graph,violations))
    test_coordinate_free_planner_replay_without_routing()
    print(json.dumps(sorted([a,b] for a,targets in graph.items() for b in targets)))
