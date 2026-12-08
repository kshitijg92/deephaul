"""Put the repository's deephaul/ on sys.path and check which engine it is.

The runs played on the engine whose deephaul/core tree is ENGINE_CORE_TREE; in this repository that is deephaul/core at
commit ea232ce. This repository's later deephaul/core (SAME_UNDER_DH021) plays the same games under rules dh-0.2.1,
which is what the RL environment uses: its changes are guarded by the dh-0.3 recall cap. Both are accepted.
Set DH_ENGINE_ROOT to use another checkout, for example a worktree at ea232ce.

Import this module before any `deephaul` import. Nothing is pip-installed.
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DH_ENGINE_ROOT") or Path(__file__).resolve().parents[3])
ENGINE_COMMIT = "ea232ce54f85a16a8140367724e375f5416dd279"     # a commit of this repository with the pinned core
ENGINE_CORE_TREE = "6139024ad7c149e34e7ba6fb02e1b96b6f756100"  # git rev-parse ea232ce:deephaul/core
SAME_UNDER_DH021 = {"d8c6c370fe5762211cf758389bf30e6d36e9256a"}

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git_tree_sha(path: Path) -> str:
    """git's tree hash of a directory of regular files and subtrees, ignoring __pycache__."""
    entries = []
    for child in path.iterdir():
        if child.name == "__pycache__":
            continue
        if child.is_dir():
            entries.append((child.name + "/", b"40000", child.name, bytes.fromhex(_git_tree_sha(child))))
        else:
            mode = b"100755" if os.access(child, os.X_OK) else b"100644"
            entries.append((child.name, mode, child.name, bytes.fromhex(_git_blob_sha(child.read_bytes()))))
    entries.sort(key=lambda e: e[0])
    body = b"".join(mode + b" " + name.encode() + b"\0" + sha for _, mode, name, sha in entries)
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def core_tree_sha() -> str:
    return _git_tree_sha(ROOT / "deephaul" / "core")


def check_engine() -> str:
    """Raise unless deephaul/core on disk is the pinned core or a known equivalent. Returns the tree hash."""
    sha = core_tree_sha()
    if sha != ENGINE_CORE_TREE and sha not in SAME_UNDER_DH021:
        raise RuntimeError(f"deephaul/core tree {sha} is neither the pinned core {ENGINE_CORE_TREE} nor a known equivalent")
    return sha
