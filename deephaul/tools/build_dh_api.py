"""Vendor the public modules under the flat dh_api namespace."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from deephaul.core import constants as C

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ("constants", "types", "observe", "pathing")

POLICY = '''from typing import Any, NotRequired, Protocol, TypedDict

from .types import ActionSet

Obs = dict[str, Any]
Action = dict[str, Any]


class EpisodeInfo(TypedDict):
    mode: str
    variant: str
    profile: str
    width: int
    height: int
    action_set: ActionSet
    tick_budget: int
    call_cap: int
    rules_version: str
    oracle: NotRequired[dict]
    baseline_rng_state: NotRequired[dict]


class Policy(Protocol):
    def reset(self, info: EpisodeInfo) -> None: ...
    def act(self, obs: Obs) -> Action: ...
'''


def _vendor(source: str) -> str:
    # The alias form also preserves names bound by "import ... as ...".
    source = re.sub(r"(?m)^(\s*)import deephaul\.core\.(\w+) as (\w+)",
                    r"\1from . import \2 as \3", source)
    source = re.sub(r"(?m)^(\s*)import deephaul\.core\.(\w+)\b",
                    r"\1import dh_api.\2", source)
    source = re.sub(r"(?m)^(\s*)from deephaul\.core import ", r"\1from . import ", source)
    source = source.replace("deephaul.core.", "dh_api.")
    source = re.sub(r"(?m)^(\s*)from \.\.core(?=\.| import )", r"\1from dh_api", source)
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
            if node.module in (None, "dh_api"):
                names.extend(alias.name for alias in node.names)
        for name in filter(None, names):
            top = name.split(".", 1)[0]
            if isinstance(node, ast.ImportFrom) and node.level:
                allowed = node.level == 1 and name in PUBLIC
            elif top == "dh_api":
                allowed = name == top or name.removeprefix("dh_api.") in PUBLIC
            else:
                allowed = top in sys.stdlib_module_names or top == "numpy" or (
                    isinstance(node, ast.ImportFrom) and node.module == "dh_api" and name in PUBLIC)
            if not allowed:
                raise ValueError(f"private module in dh_api source: {name}")
    return source


def _definitions(source, names):
    tree = ast.parse(source)
    return [ast.get_source_segment(source, node) for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names]


def _fixture_source(root, module):
    # SHIM(E3): copy only public observation functions into the fixture build.
    # SHIM(E4): the routing stand-in consumes the same KnowledgeView.
    path = root / "deephaul/testing/stub_engine.py"
    if not path.is_file():
        raise FileNotFoundError(f"{module} not yet available and fixture source is missing")
    header = ("from collections import deque\nfrom typing import Literal\nimport numpy as np\n"
              "from . import constants as C\n"
              "from .types import Knowledge, KnowledgeView, Rig, Obs, ObsFormat, PlanEstimate\n")
    names = ("render", "_base", "decode_obs") if module == "observe" else ("plan_path",)
    return "\n\n".join([header, *_definitions(path.read_text(encoding="utf-8"), names)]) + "\n"


def _public_constants(source, manifest, profiles):
    # Serialize only the selected public geometries. No registry of audit cases
    # or fixture construction routines is installed in the policy environment.
    lines = ["from .types import RulesProfile, BITS, ITEMS, LINES, ORE_GLYPHS, TERRAIN_GLYPHS"]
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            names = {n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
            if names and names <= manifest.keys():
                lines.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.FunctionDef) and node.name in manifest and node.name != "profile":
            lines.append(ast.get_source_segment(source, node))
    lines.append("PROFILES = {" + ", ".join(f"{p.name!r}: {p!r}" for p in profiles) + "}")
    lines.extend(_definitions(source, ("profile",)))
    return "\n\n".join(lines) + "\n"


def build(output: Path, root: Path = ROOT, *, active_profile: str | None = None) -> Path:
    core = root / "deephaul/core"
    manifest = json.loads((root / "docs/rules_manifest.json").read_bytes())
    rules = (root / "docs/RULES.md").read_bytes()
    modules = {}
    stubbed = []
    for name in ("observe", "pathing"):
        path = core / f"{name}.py"
        if path.is_file():
            modules[name] = _vendor(path.read_text(encoding="utf-8"))
        else:
            modules[name] = _fixture_source(root, name)
            stubbed.append(name)
    if active_profile:
        profiles = [C.profile(active_profile)]
    elif stubbed:
        profiles = [C.DEFAULT, C.profile("tiny-stub"), C.profile("tiny-route-merge")]
    else:
        profiles = [C.DEFAULT]
    types_source = (core / "types.py").read_text(encoding="utf-8")
    modules["types"] = _vendor(types_source[:types_source.index("class ParsedOutput")])
    modules["constants"] = _public_constants((core / "constants.py").read_text(encoding="utf-8"), manifest, profiles)
    package = output / "dh_api"
    exports = ", ".join(sorted(name for name in manifest if name.isidentifier()))
    modules.update({
        "__init__": "",
        "policy": POLICY,
        "obs": "from .observe import decode_obs\nfrom .types import KnowledgeView, Knowledge, Rig\n",
        "local_preview": "from .pathing import plan_path\n",
        "public_rules": f"from .constants import ({exports})\n"
                        f"RULES_SHA256 = {sha256(rules).hexdigest()!r}\n"
                        f"RULES_MANIFEST = {manifest!r}\n",
    })
    package.mkdir(parents=True, exist_ok=True)
    extra = sorted(p.name for p in package.iterdir() if p.name != "__pycache__"
                   and p.name not in {name + ".py" for name in modules})
    if extra:
        raise ValueError(f"unexpected files in public package: {extra}")
    for name, content in modules.items():
        (package / f"{name}.py").write_text(content, encoding="utf-8", newline="\n")
    return package


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--profile", help="geometry to include in a single-profile build")
    args = parser.parse_args(argv)
    try:
        build(args.output, active_profile=args.profile)
        missing = [name for name in ("observe", "pathing") if not (ROOT / "deephaul/core" / f"{name}.py").is_file()]
        if missing:
            print("Wave-0 fixture implementations: " + ", ".join(missing), file=sys.stderr)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
