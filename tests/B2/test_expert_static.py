"""B2 static checks: import closure, configuration grid, T42 manifest audit, bundle."""
import ast
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from b2_support import ROOT, dev_state, episode_info

AGENTS = ROOT / "deephaul/agents"
FILES = ("expert.py", "expert_helpers.py")
SPEC = (ROOT / "docs/SPEC.md").read_text(encoding="utf-8").splitlines()
RULES_MANIFEST = json.loads((ROOT / "docs/rules_manifest.json").read_text())
MANIFEST = json.loads((AGENTS / "expert_manifest.json").read_text(encoding="utf-8"))
CONFIGS = json.loads((AGENTS / "expert_configs.json").read_text(encoding="utf-8"))

LISTS = {  # §6.5 line 1996, transcribed independently of the generator
    "A": "tank hold hold punch tank tank scanner hold hull",
    "B": "tank punch hold hold tank scanner tank hold hull",
    "C": "hold hold tank tank comb punch scanner tank hull",
    "D": "comb tank hold hold tank punch scanner auger hull",
}


def _tree(name):
    return ast.parse((AGENTS / name).read_text(encoding="utf-8"))


def test_imports_are_dh_api_stdlib_numpy_or_own_helper():
    for name in FILES:
        for node in ast.walk(_tree(name)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module == "expert_helpers", (name, node.module)
                    continue
                mods = [node.module]
            elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                    "__import__", "import_module"):
                pytest.fail(f"dynamic import in {name}")
            else:
                continue
            for mod in mods:
                top = mod.split(".")[0]
                assert top in sys.stdlib_module_names | {"numpy", "dh_api"}, (name, mod)
                assert top != "deephaul"


def test_configuration_grid_is_printed_order_and_frozen_by_hash(expert):
    assert {k: " ".join(v) for k, v in CONFIGS["priority_lists"].items()} == LISTS
    options = [(n, LISTS[n].split()) for n in "ABCD"] + [(n + "-cut", LISTS[n].split()[:4]) for n in "ABCD"]
    expected = [dict(name=n, priority=p, R=R, k1=k1, k2=k2, k_end=ke, recon=rc, scan=True)
                for (n, p), R, k1, k2, ke, rc in product(options, (150, 300), ("1.2", "1.4"), (15, 40),
                                                         ("1.1", "1.25"), ("off", "S1-dip", "S2-dip"))]
    grid = CONFIGS["grid"]
    assert len(grid) == 384 == len(expected)
    assert [r["config"] for r in grid] == expected
    assert [r["index"] for r in grid] == list(range(384))
    for record in grid:
        data = json.dumps(record["config"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert sha256(data.encode()).hexdigest() == record["config_sha256"] == expert.config_sha256(record["config"])
    assert len({r["config_sha256"] for r in grid}) == 384
    # §8.3 fixed acceptance configuration, and its scan-disabled companion (A2/A6).
    acc = CONFIGS["acceptance"]["config"]
    assert acc == dict(name="A", priority=LISTS["A"].split(), R=300, k1="1.4", k2=40, k_end="1.25",
                       recon="off", scan=True)
    assert CONFIGS["acceptance_scan_disabled"]["config"] == dict(acc, scan=False)
    assert CONFIGS["selected"] == {"fog": CONFIGS["acceptance"]["config_sha256"],
                                   "full": CONFIGS["acceptance"]["config_sha256"]}
    loaded = expert.load_configs()
    assert set(loaded["by_sha"]) == {r["config_sha256"] for r in grid} | {
        CONFIGS["acceptance_scan_disabled"]["config_sha256"]}
    assert expert.selected_config("fog") == expert.ExpertConfig.from_dict(acc)


def test_t42_manifest_declares_every_constant(expert):
    """T42: no constant outside expert_manifest.json; each resolves to RULES or §6.5 or an ISSUE."""
    from deephaul.core import constants as C
    helpers = (AGENTS / "expert_helpers.py").read_text(encoding="utf-8").splitlines()
    b0 = next(i for i, l in enumerate(helpers, 1) if "BEGIN EXPERT CONSTANTS" in l)
    b1 = next(i for i, l in enumerate(helpers, 1) if "END EXPERT CONSTANTS" in l)
    block = {}
    for node in _tree("expert_helpers.py").body:
        if isinstance(node, ast.Assign) and b0 < node.lineno < b1:
            block[node.targets[0].id] = ast.literal_eval(node.value)
    # 1. Every numeric literal other than 0 and 1 lives in the declared block.
    for name in FILES:
        for node in ast.walk(_tree(name)):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                inside = name == "expert_helpers.py" and b0 < node.lineno < b1
                assert node.value in (0, 1) or inside, (name, node.lineno, node.value)
    # 2. The block and the manifest agree exactly.
    entries = {e["name"]: e for e in MANIFEST["constants"]}
    assert set(entries) == set(block)
    # The builder's issues log is not part of every checkout; its headings are checked only when it is present.
    issues_path = next((p for p in (ROOT / "ISSUES.md", ROOT / "build_notes" / "ISSUES_B2.md",
                                    ROOT / "docs" / "history" / "build_issues" / "ISSUES_B2.md") if p.exists()), None)
    issues = issues_path.read_text(encoding="utf-8") if issues_path else None
    for name, value in block.items():
        e = entries[name]
        assert e["value"] == value
        if e["kind"] == "public_shim":
            assert RULES_MANIFEST[e["rules_name"]] == e["rules_line"]
            assert getattr(C, e["rules_name"]) == value
        elif e["kind"] in ("pseudocode", "unit"):
            assert e["quote"] in SPEC[e["spec_line"] - 1], name
        else:
            assert e["kind"] == "implementation" and (issues is None or f"## {e['issue']}" in issues)
    # 3. Every public_rules import resolves to the public RULES line map.
    imported = set()
    for name in FILES:
        for node in ast.walk(_tree(name)):
            if isinstance(node, ast.ImportFrom) and node.module == "dh_api.public_rules":
                imported.update(a.name for a in node.names)
    assert imported == {e["name"] for e in MANIFEST["public"]}
    for e in MANIFEST["public"]:
        assert RULES_MANIFEST[e["rules_name"]] == e["rules_line"]
    from dh_api.public_rules import RULES_MANIFEST as published, RULES_SHA256
    assert MANIFEST["rules_sha256"] == RULES_SHA256 == sha256((ROOT / "docs/RULES.md").read_bytes()).hexdigest()
    assert all(published[e["rules_name"]] == e["rules_line"] for e in MANIFEST["public"])
    assert MANIFEST["fitted"]["file"] == "deephaul/agents/expert_configs.json"


def _bundle(tmp_path, public_api):
    from deephaul.harness.bundle import build_bundle
    submission = tmp_path / "submission-src"
    submission.mkdir()
    for name in ("expert.py", "expert_helpers.py", "expert_configs.json"):
        shutil.copyfile(AGENTS / name, submission / name)
    return build_bundle(tmp_path / "opt/dh", submission=submission, entry="expert.py",
                        api=public_api / "dh_api", rules=ROOT / "docs/RULES.md", api_doc=ROOT / "docs/API.md")


def test_bundle_closure_and_isolated_flat_load(tmp_path, public_api, expert):
    """The H3-packed bundle passes its closure audit and loads with -I and no deephaul import."""
    bundle = _bundle(tmp_path, public_api)
    sub = bundle.root / "submission"
    assert "from expert_helpers import" in (sub / "expert.py").read_text()
    state = dev_state(5, "fog")
    from deephaul.core import engine
    obs = engine.observe(state)
    info = episode_info(state.config)
    script = """
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import importlib.util
spec = importlib.util.spec_from_file_location("policy", sys.argv[1] + "/policy.py")
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
data = json.load(sys.stdin)
policy = module.make_policy()
policy.reset(data["info"])
out = [policy.act(data["obs"]), policy.answer_probe(data["obs"], data["probe"])]
assert not any(n.split(".")[0] == "deephaul" for n in sys.modules)
print(json.dumps(out))
"""
    probe = dict(schema="deephaul.probe/0.2", seq="DDDD", questions=["fuel_to_surface", "p_hazard", "hold_value"])
    run = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(sub), str(bundle.root)],
                         input=json.dumps(dict(info=info, obs=obs, probe=probe)), text=True,
                         capture_output=True, check=True, cwd=tmp_path)
    action, answer = json.loads(run.stdout)
    policy = expert.make_policy()
    policy.reset(info)
    assert action == policy.act(obs)
    assert set(answer) == {"fuel_to_surface", "p_hazard", "hold_value"}


def test_isolated_policy_runner_actions_and_probe(tmp_path, public_api, expert):
    """The real H3 launcher (namespaces, seccomp, fd 3/4 framing) runs the expert bundle."""
    from deephaul.core import engine
    from deephaul.core.wire import enrich_observation, public_reply
    from deephaul.harness.sandbox import PolicySandbox
    bundle = _bundle(tmp_path, public_api)
    state = dev_state(2, "full")
    info = episode_info(state.config)
    local = expert.make_policy()
    local.reset(info)
    obs = enrich_observation(engine.observe(state), None)
    try:
        sandbox = PolicySandbox(bundle.root)
        sandbox.request("reset", {"info": info})
    except (RuntimeError, OSError) as exc:  # pragma: no cover - launcher outage on this host
        pytest.skip(f"isolated launcher unavailable: {exc}")
    with sandbox:
        assert sandbox.supports_probe
        for _ in range(6):
            reply = sandbox.request("act", {"obs": obs})
            assert reply.frame["error"] is None
            action = reply.frame["result"]
            assert action == local.act(obs)
            state, full = engine.step(state, action)
            obs = enrich_observation(engine.observe(state), public_reply(full))
        probe = dict(schema="deephaul.probe/0.2", seq="DD", questions=["fuel_to_surface", "p_hazard", "hold_value"])
        reply = sandbox.request("probe", {"obs": obs, "probe": probe})
        assert reply.frame["error"] is None
        assert set(reply.frame["result"]) == {"fuel_to_surface", "p_hazard", "hold_value"}
