"""These tests load
api_backends.py from a throwaway repo and from a linked worktree of it and check where the paths point. Where git
cannot name the main tree, the module still imports and refuses only when the ledger, the keys or the runs folder is
used.
"""
import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

SRC = Path(__file__).resolve().parents[2] / "pilot"
ENV = ("DH_RUNS", "DH_API_LEDGER", "DH_API_KEYS", "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR",
       "DH_API_CAP_ANTHROPIC", "DH_API_CAP_OPENAI", "DH_API_CAP_OPENROUTER", "DH_API_CAP_PERPLEXITY")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@localhost", "-C", str(cwd), *args],
                   check=True, capture_output=True, text=True)


def load(checkout, name):
    spec = importlib.util.spec_from_file_location(name, checkout / "pilot" / "api_backends.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def repos(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    main = tmp_path / "main"
    (main / "pilot").mkdir(parents=True)
    shutil.copy(SRC / "api_backends.py", main / "pilot" / "api_backends.py")
    git(main, "init", "-q")
    git(main, "add", "pilot/api_backends.py")
    git(main, "commit", "-q", "-m", "x")
    git(main, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
    return main.resolve(), (tmp_path / "wt").resolve()


def test_worktree_uses_main_tree_paths(repos):
    main, wt = repos
    for checkout, name in ((main, "ab_main"), (wt, "ab_wt")):
        ab = load(checkout, name)
        assert ab.main_worktree() == main
        assert ab.runs_dir() == main / "runs_build" / "pilot"
        assert ab.LEDGER == main / "runs_build" / "pilot" / "api_ledger.jsonl"
        assert ab.KEYS == main / ".secrets" / "api.env"


def test_ledger_spend_seen_from_worktree(repos):
    main, wt = repos
    ab_main, ab_wt = load(main, "ab_main2"), load(wt, "ab_wt2")
    ab_main.LEDGER.parent.mkdir(parents=True)
    ab_main.LEDGER.write_text('{"provider": "openai", "model": "m", "usd": 12.5, "t": "2026-12-07T00:00:00"}\n')
    assert ab_wt._spent("openai") == 12.5


def test_environment_overrides(repos, monkeypatch, tmp_path):
    main, wt = repos
    monkeypatch.setenv("DH_RUNS", str(tmp_path / "runs"))
    ab = load(wt, "ab_env1")
    assert ab.runs_dir() == tmp_path / "runs"
    assert ab.LEDGER == tmp_path / "runs" / "api_ledger.jsonl"
    monkeypatch.setenv("DH_API_LEDGER", str(tmp_path / "ledger.jsonl"))
    assert load(wt, "ab_env2").LEDGER == tmp_path / "ledger.jsonl"


def refuses_on_use(ab):
    """Every use of the shared state stops with the message; nothing is read or written elsewhere."""
    for use in (ab.main_worktree, ab.runs_dir, ab.ledger_file, ab.keys_file, lambda: ab.LEDGER, lambda: ab.KEYS,
                lambda: ab._spent("openai"), lambda: ab._key("DH_OPENAI_API_KEY"),
                lambda: ab._log("openai", "m", {}, 0.0, {})):
        with pytest.raises(SystemExit, match="DH_RUNS or DH_API_LEDGER"):
            use()


def test_refuses_on_use_when_git_cannot_name_the_main_tree(repos, monkeypatch, tmp_path):
    main, wt = repos
    (wt / ".git").write_text("gitdir: " + str(main / ".git" / "worktrees" / "missing") + "\n")
    ab = load(wt, "ab_broken")          # the import itself works
    assert ab.CAP == {}                 # no spend cap unless DH_API_CAP_<PROVIDER> is set
    refuses_on_use(ab)
    assert not (wt / "runs_build").exists() and not (main / "runs_build").exists()
    monkeypatch.setenv("DH_RUNS", str(tmp_path / "runs"))
    assert ab.ledger_file() == tmp_path / "runs" / "api_ledger.jsonl"
    assert ab._spent("openai") == 0.0


def test_worktree_of_a_bare_repo_imports_and_refuses_on_use(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    src = tmp_path / "src"
    (src / "pilot").mkdir(parents=True)
    shutil.copy(SRC / "api_backends.py", src / "pilot" / "api_backends.py")
    git(src, "init", "-q")
    git(src, "add", "pilot/api_backends.py")
    git(src, "commit", "-q", "-m", "x")
    git(tmp_path, "clone", "-q", "--bare", str(src), str(tmp_path / "bare.git"))
    git(tmp_path / "bare.git", "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
    ab = load(tmp_path / "wt", "ab_bare")
    refuses_on_use(ab)
    monkeypatch.setenv("DH_API_LEDGER", str(tmp_path / "ledger.jsonl"))
    ab._log("openai", "m", {}, 1.25, {})
    assert ab._spent("openai") == 1.25


def test_plain_folder_uses_itself(tmp_path, monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))   # do not find a repo above the copy
    (tmp_path / "copy" / "pilot").mkdir(parents=True)
    shutil.copy(SRC / "api_backends.py", tmp_path / "copy" / "pilot" / "api_backends.py")
    ab = load(tmp_path / "copy", "ab_copy")
    assert ab.runs_dir() == (tmp_path / "copy").resolve() / "runs_build" / "pilot"

