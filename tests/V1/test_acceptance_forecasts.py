"""P0-02: both acceptance entry points give the probe-capable expert public forecast providers."""
from deephaul.tools import acceptance, phase0


def test_standalone_cli_passes_paired_forecasts(tmp_path, monkeypatch):
    seen = {}
    class Stop(Exception):
        pass
    def fake_run(root, membership, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(acceptance, "frozen_policies", lambda root: {})
    monkeypatch.setattr(acceptance.seeds, "admission", lambda: None)
    monkeypatch.setattr(acceptance.seeds, "MeasuredRun", fake_run)
    try:
        acceptance.main(["--run-dir", str(tmp_path), "--seeds", "0"])
    except Stop:
        pass
    assert seen.get("forecasts") is phase0.forecasts


def test_phase_job_defaults_to_paired_forecasts(tmp_path, monkeypatch):
    seen = {}
    class Stop(Exception):
        pass
    def fake_run(root, snapshot, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(acceptance.run, "document", lambda root, ref: {})
    monkeypatch.setattr(acceptance.seeds, "MeasuredRun", fake_run)
    job = dict(run_dir=str(tmp_path), inputs=dict(seeds={}, registry={"sha256": "0"}, authority={"sha256": "0"}))
    try:
        acceptance.phase(job)
    except Stop:
        pass
    assert seen.get("forecasts") is phase0.forecasts
    seen.clear()
    custom = object()
    try:
        acceptance.phase(job, forecasts=custom)
    except Stop:
        pass
    assert seen.get("forecasts") is custom
