"""Build a fresh /opt/dh tree and audit the bytes which will actually run."""
import ast
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from deephaul.core.canon import canon


_HERE = Path(__file__).parent
_PRIVATE = {"deephaul", "worldgen", "state", "rng"}
_PUBLIC = {"__init__", "constants", "types", "observe", "pathing", "policy", "obs",
           "local_preview", "public_rules"}
_RUNTIME = {"dh_api", "numpy", "policy_runner", "dev_client"}
_STUB_KERNEL_SHA = "f4df2c9558dc2f80f2f04a89fdc1ccf18fa2dfa42e831f9dab6510b03e92daef"


@dataclass(frozen=True)
class Bundle:
    root: Path
    bundle_sha: str
    kernel_source_sha: str | None
    kernel_vendored_sha: str | None


def _files(directory, *, source=False):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"expected a directory: {directory}")
    for path in sorted(directory.rglob("*"), key=lambda p: p.relative_to(directory).as_posix()):
        if "__pycache__" in path.relative_to(directory).parts:
            if source:
                continue
            raise ValueError(f"bytecode in deployment: {path}")
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"non-regular bundle member: {path}")
        if path.is_file():
            yield path


def bundle_digest(submission: Path) -> str:
    entries = [[p.relative_to(submission).as_posix(), sha256(p.read_bytes()).hexdigest()]
               for p in _files(submission)]
    return sha256(canon(entries)).hexdigest()


def check_import_closure(root: Path, *, frp: bool = False) -> None:
    """T20. Check every packaged Python file, including lazy and re-export edges."""
    sources = {}
    for directory, prefix in ((root / "dh_api", "dh_api."), (root / "submission", "")):
        for path in _files(directory):
            parts = path.relative_to(directory).with_suffix("").parts
            if path.suffix not in {".py", ".json"} or _PRIVATE.intersection(parts):
                raise ValueError(f"forbidden bundle member: {path}")
            if prefix and (len(parts) != 1 or parts[0] not in _PUBLIC | {"vectors"}):
                raise ValueError(f"unexpected public API member: {path}")
            if not prefix and (parts[0] in sys.stdlib_module_names | _RUNTIME
                               or frp and any(n.startswith("expert") for n in parts)):
                raise ValueError(f"forbidden submission member: {path}")
            if path.suffix == ".py":
                name = prefix + ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
                sources[name.rstrip(".")] = path

    def allowed(name, owner):
        top = name.split(".")[0]
        if (top in _PRIVATE or not name or
            top not in sys.stdlib_module_names | {"numpy"} and
            (name not in sources or owner.startswith("dh_api") and top != "dh_api")):
            raise ValueError(f"forbidden or missing import {name!r} in {owner}")

    for owner, path in sources.items():
        tree = ast.parse(path.read_bytes(), filename=str(path))
        package = owner if path.name == "__init__.py" else owner.rpartition(".")[0]
        import_functions = {"__import__"}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
                import_functions.update(a.asname or a.name for a in node.names
                                        if a.name in {"import_module", "__import__"})
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    allowed(a.name, owner)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".") if package else []
                    if node.level > len(parts):
                        raise ValueError(f"relative import outside package in {owner}")
                    base = ".".join(parts[:len(parts) + 1 - node.level] + ([base] if base else []))
                allowed(base, owner)
                for alias in node.names:
                    target = base + "." + alias.name
                    if alias.name in _PRIVATE or target in sources:
                        allowed(target, owner)
                        if alias.name in _PRIVATE:
                            raise ValueError(f"private import in {owner}: {target}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if ((isinstance(fn, ast.Name) and fn.id in import_functions) or
                    (isinstance(fn, ast.Attribute) and fn.attr in {"import_module", "__import__"})):
                    if not node.args or not isinstance(node.args[0], ast.Constant):
                        raise ValueError(f"unresolved dynamic import in {owner}")
                    name = node.args[0].value
                    if not isinstance(name, str):
                        raise ValueError(f"invalid import name in {owner}")
                    allowed(name, owner)


def _rewrite(source: bytes, mapping: dict[str, str]) -> bytes:
    """Rewrite only mapped import statements, leaving unrelated bytes untouched."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    edits = []
    qualified = {a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for a in node.names if a.name in mapping and "." in a.name and not a.asname}
    for node in ast.walk(tree):
        changed = False
        replacement = node
        if isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            if module in mapping:
                node.module, node.level = mapping[module], 0
                changed = True
            elif all((module.rstrip(".") + "." + a.name) in mapping for a in node.names):
                names = [ast.alias(mapping[(module.rstrip(".") + "." + a.name)], a.asname or a.name)
                         for a in node.names]
                replacement = ast.Import(names=names)
                changed = True
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name in mapping:
                    a.name = mapping[a.name]
                    changed = True
        elif qualified and isinstance(node, ast.Attribute):
            name = ast.unparse(node)
            if name in qualified:
                replacement = ast.parse(mapping[name], mode="eval").body
                changed = True
        if changed:
            edits.append((starts[node.lineno - 1] + node.col_offset,
                          starts[node.end_lineno - 1] + node.end_col_offset,
                          ast.unparse(replacement).encode()))
    for start, end, new in sorted(edits, reverse=True):
        source = source[:start] + new + source[end:]
    return source


def build_bundle(destination: Path, *, submission: Path, api: Path, rules: Path,
                 api_doc: Path, entry: str = "policy.py", kernel: Path | None = None,
                 fixture: bool = False, authoring: bool = False) -> Bundle:
    """Publish a complete, previously absent deployment. api is C0's dh_api directory."""
    if destination.exists():
        raise FileExistsError(destination)
    if Path(entry).name != entry or not entry.endswith(".py"):
        raise ValueError("entry must name a submitted Python file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        root = Path(staging) / "dh"
        public, target = root / "dh_api", root / "submission"
        public.mkdir(parents=True)
        target.mkdir()
        for p in _files(api, source=True):
            if p.name == "vectors.json" and not fixture:
                raise ValueError("recorded public API is only for fixtures")
            shutil.copyfile(p, public / p.relative_to(api))
        if not all((public / (name + ".py")).is_file()
                   for name in ("__init__", "policy", "obs", "local_preview", "public_rules")):
            raise ValueError("incomplete standalone public package")
        if not (submission / entry).is_file():
            raise ValueError("missing policy entry")
        source_files = list(_files(submission, source=True))
        flat = [p.stem for p in source_files if p.parent == submission and p.suffix == ".py"]
        if kernel:
            mapping = {"deephaul.baselines." + n: n for n in flat}
            mapping["deephaul.planners.a.trip_kernel"] = "trip_kernel"
        else:
            mapping = {"deephaul.agents." + n: n for n in flat}
        top_mapping = mapping | {"." + n: n for n in flat}
        for p in source_files:
            out = target / p.relative_to(submission)
            out.parent.mkdir(parents=True, exist_ok=True)
            source = p.read_bytes()
            if p.suffix == ".py":
                source = _rewrite(source, top_mapping if p.parent == submission else mapping)
            out.write_bytes(source)
        if entry != "policy.py":
            # Keep its real name for imports made by sibling helpers.
            with (target / "policy.py").open("x") as f:
                f.write(f"from {Path(entry).stem} import make_policy\n")
        src_sha = dst_sha = None
        if kernel:
            source = kernel.read_bytes()
            src_sha = sha256(source).hexdigest()
            if src_sha == _STUB_KERNEL_SHA and not fixture:
                raise ValueError("fixture trip kernel in a scored bundle")
            vendored = _rewrite(source, {"deephaul.core.constants": "dh_api.public_rules",
                                         "deephaul.core.types": "dh_api.types"})
            with (target / "trip_kernel.py").open("xb") as f:
                f.write(vendored)
            dst_sha = sha256(vendored).hexdigest()
        check_import_closure(root, frp=kernel is not None)
        shutil.copyfile(rules, root / "RULES.md")
        shutil.copyfile(api_doc, root / "API.md")
        # E-006: compile the very same standalone stdlib codec into each entry point.
        codec = files("deephaul.core").joinpath("canon.py").read_bytes()
        schema_dir = files("deephaul.schemas")
        action = json.loads(schema_dir.joinpath("action.schema.json").read_bytes())
        plan = json.loads(schema_dir.joinpath("plan_id.schema.json").read_bytes())
        grammar = f"_ACTIONS = {action['oneOf']!r}\n_PLAN_ID = {plan!r}\n".encode()
        runner = (_HERE / "policy_runner.py").read_bytes()
        (root / "policy_runner.py").write_bytes(codec + b"\n" + grammar + runner)
        if authoring:
            client = (_HERE / "dev_client.py").read_bytes()
            (root / "dev_client.py").write_bytes(codec + b"\n" + client)
        digest = bundle_digest(target)
        os.rename(root, destination)
    return Bundle(destination, digest, src_sha, dst_sha)
