"""Verify the phase-0 author handoff and freeze offline authoring-session outputs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from deephaul.core.canon import canon, strict_loads
from deephaul.schemas.validate import SchemaError, validate, validate_phase_result
from .bundle import freeze_bundle, verify_deployment
from .sandbox import _PIPE_SETUP, _store, namespace_args


SESSION_SECONDS = 2 * 60 * 60


def run_offline_session(image: Path, session_dir: Path, *, fake_vendor: str, prompt: bytes) -> Path:
    """Exercise a tool-enabled author in a fresh namespace using a local Python double.

    The task arrives on stdin, fd 3/4 lead only to a fresh S1 dev server, and
    both diagnostic streams go to the private transcript. The resulting source
    directory can be passed directly to author as one completed session.
    """
    session_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    submission = session_dir / "submission"
    shutil.copytree(image / "submission", submission)
    (session_dir / "prompt").write_bytes(prompt)
    dev = [sys.executable, "-B", "-m", "deephaul.server.main", "--role", "dev",
           "--run-id", "dev", "--run-dir", str(session_dir.resolve() / "dev")]
    with subprocess.Popen(dev, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as server:
        args = namespace_args(image, authoring=True, submission=submission)
        code = 'import sys\nsys.path[:0] = ["/opt/dh", "/opt/dh/submission"]\n' + fake_vendor
        pipes = (server.stdout.fileno(), server.stdin.fileno())
        cmd = [sys.executable, "-I", "-S", "-c", _PIPE_SETUP + "os.execv(sys.argv[3], sys.argv[3:])",
               *map(str, pipes), *args, "-c", code]
        try:
            with (session_dir / "transcript").open("xb") as log, (session_dir / "prompt").open("rb") as task:
                with subprocess.Popen(cmd, stdin=task, stdout=log, stderr=subprocess.STDOUT,
                                      pass_fds=pipes, env={}, cwd="/", start_new_session=True) as process:
                    try:
                        status = process.wait(timeout=SESSION_SECONDS)
                    finally:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGKILL)
                    if status:
                        raise RuntimeError(f"authoring session exited with status {status} (transcript at {log.name})")
        finally:
            server.stdin.close()
            server.stdout.close()
    if server.returncode:
        raise RuntimeError(f"dev server exited with status {server.returncode}")
    return submission


def _input(root, ref):
    data = (root / ref["path"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("authoring input digest mismatch")
    return strict_loads(data)


def author(job, *, completed_sessions=None, controller_registration=None,
           api=None, rules=None, api_doc=None):
    """completed_sessions supplies (registered candidate name, frozen file path) pairs.

    The offline driver accepts completed captures from the trusted authoring launcher.
    With no captures, leave the phase held for that launcher.
    """
    validate("phase_job", job)
    if job["operation"] != "author":
        raise ValueError("expected a phase-0 author job")
    root = Path(job["run_dir"])
    inputs = job["inputs"]
    for key in ("authority", "registry"):
        validate("job_registry", _input(root, inputs[key]))
    index = _input(root, inputs["preflight"])
    validate("phase_evidence", index)
    names = [f["name"] for f in index["files"]]
    if index["kind"] != "preflight" or names != ["calibration", "canary"]:
        raise ValueError("incomplete authoring preflight index")
    calibration, canary = [_input(root, f) for f in index["files"]]
    bindings = canary["bindings"]
    if not isinstance(calibration, dict) or not isinstance(bindings, list):
        raise ValueError("invalid authoring preflight report")
    for binding in bindings:
        validate("canary_binding", binding)
    keys = [(b["canary_run_id"], b["launcher_key"]) for b in bindings]
    if keys != sorted(set(keys)):
        raise ValueError("invalid canary binding order")
    if (not calibration or not bindings or any(not b["passed"] for b in bindings)
            or calibration.get("accepted") is False):
        return dict(status="blocked", reason="preflight_failed", outputs={}, next="none")
    omitted = False
    if controller_registration is not None:
        validate("controller_registration", controller_registration)
        omitted = controller_registration["controller_track"] == "omitted_controller_outage"
    if completed_sessions is None:
        if not omitted:
            return dict(status="blocked", reason="operational_hold", outputs={}, next="none")
        completed_sessions = ()
    captures = sorted(completed_sessions)
    names = [name for name, _ in captures]
    if len(names) != (0 if omitted else 4) or len(set(names)) != len(names):
        raise ValueError("candidate captures differ from the enabled authoring sessions")
    if any(not name or "/" in name or name in {".", "..", "expert"} for name in names):
        raise ValueError("invalid registered candidate name")
    entries = []
    docs = Path(__file__).resolve().parents[2] / "docs"
    with TemporaryDirectory() as tmp:
        if captures and api is None:
            subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", tmp],
                           check=True, stdout=subprocess.DEVNULL)
            api = Path(tmp) / "dh_api"
        for name, path in captures:
            frozen = freeze_bundle(root / "bundle", submission=Path(path), api=api,
                                   rules=rules or docs / "RULES.md", api_doc=api_doc or docs / "API.md")
            record = verify_deployment(frozen, frozen.name)
            entries.append(dict(name="bundle/" + name, path=(frozen / "capture").relative_to(root).as_posix(),
                                sha256=record["capture_sha"]))
    evidence = dict(schema="deephaul.phase_evidence/0.2", kind="controllers", files=entries)
    validate("phase_evidence", evidence)
    data = canon(evidence)
    digest = sha256(data).hexdigest()
    relative = f"bundle/controllers-{digest}.json"
    _store(root / relative, data)
    return dict(status="ok", reason=None, outputs=dict(controllers=dict(path=relative, sha256=digest)),
                next="none")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--capture", nargs=2, action="append", metavar=("NAME", "PATH"),
                        help="completed offline capture supplied by the trusted launcher")
    args = parser.parse_args(argv)
    output = None
    try:
        job = strict_loads(args.job.read_bytes())
        validate("phase_job", job)
        output = Path(job["run_dir"]) / job["output_path"]
        result = author(job, completed_sessions=args.capture)
        validate_phase_result(job, result)
    except (ValueError, OSError, KeyError, TypeError, SyntaxError, subprocess.SubprocessError, SchemaError):
        result = dict(status="error", reason="invalid_handoff", outputs={}, next="none")
    data = canon(result)
    if output is not None:
        _store(output, data)
    sys.stdout.buffer.write(data + b"\n")
    return int(result["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
