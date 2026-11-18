"""Verify the phase-0 author handoff and freeze offline authoring-session outputs."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from deephaul.core.canon import canon, strict_loads
from deephaul.schemas.validate import SchemaError, validate, validate_phase_result
from .sandbox import _store


def _input(root, ref):
    data = (root / ref["path"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("authoring input digest mismatch")
    return strict_loads(data)


def author(job, *, completed_sessions=None, controller_registration=None):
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
    for binding in bindings:
        validate("canary_binding", binding)
    if (not bindings or any(not b["passed"] for b in bindings)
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
    entries = []
    for name, path in captures:
        if not name or "/" in name or name in {".", ".."}:
            raise ValueError("invalid registered candidate name")
        path = Path(path)
        capture = path.read_bytes()
        digest = sha256(capture).hexdigest()
        relative = f"bundle/{digest}/submission"
        _store(root / relative, capture)
        entries.append(dict(name="bundle/" + name, path=relative, sha256=digest))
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
    args = parser.parse_args(argv)
    output = None
    try:
        job = strict_loads(args.job.read_bytes())
        validate("phase_job", job)
        output = Path(job["run_dir"]) / job["output_path"]
        result = author(job)
        validate_phase_result(job, result)
    except (ValueError, OSError, KeyError, TypeError, SchemaError):
        result = dict(status="error", reason="invalid_handoff", outputs={}, next="none")
    data = canon(result)
    if output is not None:
        _store(output, data)
    sys.stdout.buffer.write(data + b"\n")
    return int(result["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
