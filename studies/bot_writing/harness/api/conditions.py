"""The fixed conditions of the authoring pilot, as content hashes, and the check a new session must pass.

`python conditions.py make PILOT_WT AUTHOR_RUNS_DIR` rebuilds conditions.json from the pilot worktree and verifies it
against every finished session folder (the files each author was actually given). `check_inputs` is called by
run_author_api.py before the first API call: a session whose inputs differ from the 23 pilot sessions does not start.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE = HERE / "conditions.json"
PY = __import__("os").environ.get("DH_PYTHON") or str(next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / ".venv/bin/python")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_sha(folder):
    """One hash for a package folder: relative path and bytes of every .py file, in sorted order."""
    h = hashlib.sha256()
    folder = Path(folder)
    for p in sorted(folder.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(folder)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def task_text(template_path, minutes):
    """sed "s/{MINUTES}/$MIN/" TASK.md, as run_author_full.sh does (first match on each line)."""
    m = str(int(minutes)) if float(minutes) == int(float(minutes)) else str(minutes)
    return "".join(line.replace("{MINUTES}", m, 1) for line in Path(template_path).read_text().splitlines(keepends=True))


def session_inputs(work):
    """Hashes of what is placed in a session's /work before the model starts."""
    work = Path(work)
    return dict(rules_md=sha(work / "RULES.md"), api_md=sha(work / "API.md"), devplay_py=sha(work / "devplay.py"),
                dh_api=tree_sha(work / "dh_api"))


def check_inputs(work, minutes, starter_path, task_path, devserver_path):
    """Compare a freshly prepared work folder with conditions.json. Returns (ok, list of differences)."""
    ref = json.loads(FILE.read_text())
    got = session_inputs(work)
    got["starter_policy_py"] = sha(starter_path)
    got["task_template"] = sha(task_path)
    got["devserver_py"] = sha(devserver_path)
    diffs = [f"{k}: {got[k][:16]} != {ref[k][:16]}" for k in got if got[k] != ref[k]]
    if float(minutes) == 60:
        t = hashlib.sha256((Path(work) / "TASK.md").read_bytes()).hexdigest()
        if t != ref["task_md_60"]:
            diffs.append(f"task_md_60: {t[:16]} != {ref['task_md_60'][:16]}")
    return not diffs, diffs, got


def make(pilot_wt, runs):
    pilot_wt, runs = Path(pilot_wt), Path(runs)
    tmp = HERE / "_cond_tmp"
    subprocess.run([PY, "-B", "-m", "deephaul", "build-dh-api", "--output", str(tmp / "api")], cwd=pilot_wt, check=True)
    ref = dict(
        rules_md=sha(pilot_wt / "docs/RULES.md"), api_md=sha(pilot_wt / "docs/API.md"),
        devplay_py=sha(pilot_wt / "pilot/author/devplay.py"), dh_api=tree_sha(tmp / "api/dh_api"),
        starter_policy_py=sha(pilot_wt / "pilot/author/starter_policy.py"),
        task_template=sha(pilot_wt / "pilot/author/TASK.md"), devserver_py=sha(pilot_wt / "pilot/author/devserver.py"),
        task_md_60=hashlib.sha256(task_text(pilot_wt / "pilot/author/TASK.md", 60).encode()).hexdigest(),
        clock_mcp_py=sha(pilot_wt / "pilot/author/clock_mcp.py"),
        eval_controller_py=sha(pilot_wt / "pilot/eval_controller.py"))
    subprocess.run(["rm", "-rf", str(tmp)], check=True)
    checked, differ = [], []
    for d in sorted(runs.iterdir()):
        if not (d / "work/RULES.md").is_file() or not (d / "eval_pilot.log").is_file():
            continue
        got = session_inputs(d / "work")
        got["dh_api"] = tree_sha(d / "api/dh_api")       # the copy outside the author's reach
        bad = [k for k in got if got[k] != ref[k]]
        (differ if bad else checked).append(d.name if not bad else f"{d.name}: {bad}")
    ref["verified_against_sessions"] = checked
    ref["sessions_that_differ"] = differ
    FILE.write_text(json.dumps(ref, indent=1) + "\n")
    print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
