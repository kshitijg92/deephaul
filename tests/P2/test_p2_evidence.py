"""E-011 planner evidence on the real engine and server: dual replay, tools/replay.py, planner_run.

The same path p2_cold.py uses for the dev 0-7 cold runs, on one seed with a short search.
"""
import json

from deephaul.core import engine as E
from deephaul.planners.b.plan import plan, plan_state
from deephaul.schemas.validate import validate
from deephaul.testing.fixtures import _load, materialize

import p2_cold


def test_planner_runs_replay_valid_in_both_variants_through_the_server(tmp_path):
    out = tmp_path / "planner_b"
    out.mkdir()
    for variant in p2_cold.VARIANTS:
        r = plan(2, E.make_config("haul", variant), 60, stop_after_units=300)
        (out / f"{p2_cold.job_id(2, variant)}.json").write_text(json.dumps(r))
    summary = p2_cold.evidence(tmp_path, [2], 60)
    assert len(summary) == 2
    for row in summary:
        assert row["arrived"] and set(row["replay"].values()) == {"valid_final"}
        assert set(row["replay_haul"].values()) == {row["haul"]} and 0 < row["ratio"] < 1
    runs = json.loads((tmp_path / "planner_runs.json").read_text())
    for run in runs:
        validate("planner_run", run)
        assert run["planner"] == "P_B" and set(run["replays"]) == {"fog", "full"}
        variant = run["job_id"].rsplit("-", 1)[1]
        assert run["replays"][variant]["job_id"] == run["job_id"] and run["log"] == run["replays"][variant]["log"]
        assert run["replays"]["fog"]["initial_state_hash"] != run["replays"]["full"]["initial_state_hash"]


CERTIFIED = {"straight": 24}         # C0-13 / X1-04: X1's production solver, OPTIMAL in both variants


def test_check_one_equals_the_certified_tiny_optima():
    cases = {c["name"]: c for c in _load("tiny_cases")["cases"]}
    for name, optimum in CERTIFIED.items():
        for variant, units in (("fog", None), ("full", 400)):   # the search is variant-independent
            s = materialize(cases[name], backend=E, variant=variant)
            r = plan_state(s, 30, stop_after_units=units)      # §6.4 check 1: 30 CPU-seconds via plan_state
            assert r["arrived"] and r["haul"] == optimum and r["cpu_s"] <= 30 + 1
