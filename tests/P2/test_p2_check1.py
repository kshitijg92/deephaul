"""§6.4 check 1 regression: P_B reaches X1's certified optimum on every frozen tiny case.

The full check (30 CPU-seconds per case, both variants) is `tests/P2/p2_check1.py`; its last result
is pinned in `tests/P2/check1_frozen_suite.json`. This test runs the primary variant of every frozen
case under a deterministic work cap so the suite stays fast.
"""
import json
from pathlib import Path

import pytest

import p2_check1
from deephaul.core import engine as E
from deephaul.planners.b.plan import plan_state
from deephaul.testing.fixtures import tiny_world_cases

HERE = Path(__file__).resolve().parent
OPTIMA = p2_check1.optima()
CASES = tiny_world_cases(backend=E)


@pytest.mark.parametrize("name,state", CASES, ids=[n for n, _ in CASES])
def test_frozen_case_reaches_the_certified_optimum(name, state):
    r = plan_state(state, 30, stop_after_units=1000)
    assert r["arrived"] and r["haul"] == OPTIMA[name]


def test_pinned_full_check_one_record_is_exact_for_the_current_sources():
    from deephaul.planners.b.evidence import code_hash
    record = json.loads((HERE / "check1_frozen_suite.json").read_text())
    suite = json.loads((HERE.parents[1] / "deephaul/testing/fixtures/frozen_tiny_suite.json").read_text())
    assert [[c["fixture"], c["initial_state_hash"]] for c in record["cases"]] == suite
    assert record["exact"] == record["runs"] == 80 and record["budget_s"] == 30
    assert all(c["exact"] == {"fog": True, "full": True} and c["haul"] == {"fog": c["optimum"], "full": c["optimum"]}
               for c in record["cases"])
    assert record["code_hash"] == code_hash()          # rerun p2_check1.py after any planner change
