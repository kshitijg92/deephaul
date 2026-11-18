"""Build a fresh /opt/dh tree and audit the bytes which will actually run."""
import ast
from dataclasses import dataclass
import errno
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
import symtable
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from deephaul.core.canon import canon, strict_loads


_HERE = Path(__file__).parent
_PRIVATE = {"deephaul", "worldgen", "state", "rng"}
_PUBLIC = {"__init__", "constants", "types", "observe", "pathing", "policy", "obs",
           "local_preview", "public_rules"}
_RUNTIME = {"dh_api", "numpy", "policy_runner", "dev_client"}
_PROGRAMS = {"policy_runner", "dev_client"}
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
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"non-regular bundle member: {path}")
        if "__pycache__" in path.relative_to(directory).parts:
            if source:
                continue
            raise ValueError(f"bytecode in deployment: {path}")
        if path.is_file():
            yield path


def bundle_digest(submission: Path) -> str:
    entries = [[p.relative_to(submission).as_posix(), sha256(p.read_bytes()).hexdigest()]
               for p in _files(submission)]
    return sha256(canon(entries)).hexdigest()


def _check_rules(public_rules, data):
    """Read C0's generated literal without importing candidate code into the parent."""
    published = [node.value for node in ast.parse(public_rules.read_bytes()).body
                 if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                 and target.id == "RULES_SHA256" for target in node.targets)]
    if (len(published) != 1 or not isinstance(published[0], ast.Constant)
            or published[0].value != sha256(data).hexdigest()):
        raise ValueError("RULES.md differs from the public API's RULES_SHA256")


def check_import_closure(root: Path, *, frp: bool = False) -> None:
    """T20. Check every packaged Python file, including lazy and re-export edges."""
    sources = {}
    packages = set()
    exports = {}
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
                name = name.rstrip(".")
                if name in sources:
                    raise ValueError(f"ambiguous packaged module: {name}")
                sources[name] = path
                if path.name == "__init__.py":
                    packages.add(name)
                    source = path.read_bytes()
                    table = symtable.symtable(source, str(path), "exec")
                    exports[name] = {s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
                    if any(isinstance(node, ast.ImportFrom) and node.names[0].name == "*"
                           for node in ast.walk(ast.parse(source))):
                        exports[name].add("*")
                names = name.split(".")
                packages.update(".".join(names[:i]) for i in range(1, len(names)))
    for path in sorted(root.glob("*.py")):
        if path.stem not in _PROGRAMS or path.is_symlink():
            raise ValueError(f"unexpected runtime program: {path}")
        sources[path.stem] = path

    def allowed(name, owner):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names or top == "numpy":
            return
        if (not name or top in _PRIVATE | _PROGRAMS or name not in sources and name not in packages
                or (owner in _PROGRAMS or owner.split(".")[0] == "dh_api") and top != "dh_api"):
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
                    if alias.name in _PRIVATE:
                        raise ValueError(f"private import in {owner}: {target}")
                    if target in sources or target in packages:
                        allowed(target, owner)
                    elif (base in packages and alias.name != "*"
                          and not {alias.name, "*", "__getattr__"}.intersection(exports.get(base, ()))):
                        raise ValueError(f"missing package export {target!r} in {owner}")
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
        modules = set()
        for p in source_files:
            if p.suffix == ".py":
                parts = p.relative_to(submission).with_suffix("").parts
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                modules.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
        module_names = sorted(modules)
        if kernel:
            mapping = {"deephaul.baselines." + n: n for n in module_names}
            mapping["deephaul.planners.a.trip_kernel"] = "trip_kernel"
        else:
            mapping = {"deephaul.agents." + n: n for n in module_names}
        top_mapping = mapping | {"." + n: n for n in module_names}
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
        data = rules.read_bytes()
        _check_rules(public / "public_rules.py", data)
        (root / "RULES.md").write_bytes(data)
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
        check_import_closure(root, frp=kernel is not None)
        digest = bundle_digest(target)
        os.rename(root, destination)
    return Bundle(destination, digest, src_sha, dst_sha)


def verify_deployment(directory: Path, record_sha: str) -> dict:
    """Verify the independently pinned record and each archived input/output digest."""
    raw = (directory / "deployment.json").read_bytes()
    if sha256(raw).hexdigest() != record_sha:
        raise ValueError("deployment record digest mismatch")
    record = strict_loads(raw)
    kernel = directory / "kernel.source"
    actual = dict(capture_sha=sha256((directory / "capture").read_bytes()).hexdigest(),
                  bundle_sha=bundle_digest(directory / "submission"),
                  kernel_source_sha=None, kernel_vendored_sha=None)
    if kernel.exists():
        actual["kernel_source_sha"] = sha256(kernel.read_bytes()).hexdigest()
        actual["kernel_vendored_sha"] = sha256((directory / "submission/trip_kernel.py").read_bytes()).hexdigest()
    if actual != record:
        raise ValueError("deployment bytes differ from the frozen record")
    return record


def freeze_bundle(archive: Path, *, submission: Path, api: Path, rules: Path, api_doc: Path,
                  entry: str = "policy.py", kernel: Path | None = None) -> Path:
    """Freeze exact source and deployed submission bytes for a controller or FRP.

    A single policy.py retains its original capture bytes. Multiple files retain
    their paths in a sorted, uncompressed ZIP with fixed member timestamps.
    The public runtime is independently installed by build_bundle.
    """
    if Path(entry).name != entry or not entry.endswith(".py"):
        raise ValueError("entry must name a submitted Python file")
    archive.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive) as tmp:
        work = Path(tmp)
        source, frozen = work / "source", work / "frozen"
        source.mkdir()
        frozen.mkdir()
        if submission.is_file() and not submission.is_symlink():
            shutil.copyfile(submission, source / entry)
        else:
            for member in _files(submission, source=True):
                target = source / member.relative_to(submission)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(member, target)
        members = list(_files(source))
        capture = frozen / "capture"
        if members == [source / "policy.py"]:
            shutil.copyfile(members[0], capture)
        else:
            with ZipFile(capture, "x") as store:
                for member in members:
                    store.writestr(ZipInfo(member.relative_to(source).as_posix()), member.read_bytes())
        if kernel is not None:
            shutil.copyfile(kernel, frozen / "kernel.source")
            kernel = frozen / "kernel.source"
        bundle = build_bundle(work / "image", submission=source, api=api, rules=rules,
                              api_doc=api_doc, entry=entry, kernel=kernel)
        (bundle.root / "submission").rename(frozen / "submission")
        record = dict(capture_sha=sha256(capture.read_bytes()).hexdigest(), bundle_sha=bundle.bundle_sha,
                      kernel_source_sha=bundle.kernel_source_sha, kernel_vendored_sha=bundle.kernel_vendored_sha)
        data = canon(record)
        digest = sha256(data).hexdigest()
        (frozen / "deployment.json").write_bytes(data)
        destination = archive / digest
        try:
            frozen.rename(destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
        verify_deployment(destination, digest)
        return destination
