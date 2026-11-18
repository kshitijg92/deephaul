"""P0-01 / P2-29: the whole plan_state call fits budget_s on an OUTER process clock (§6.4 line 1762)."""
import json
import time

import pytest

from deephaul.core import engine as E
from deephaul.planners.b.plan import plan, plan_state, search_tail


@pytest.mark.parametrize("budget", [2.0, 5.0])
def test_outer_cpu_of_a_checkpointed_cold_call_fits_the_budget(budget, tmp_path):
    s = E.reset(0, E.make_config("haul", "fog"))
    t0 = time.process_time()
    r = plan_state(s, budget, checkpoint_out=tmp_path / "pb.bin")
    outer = time.process_time() - t0
    assert outer <= budget, (outer, r["cpu_s"])
    assert r["cpu_s"] <= outer and r["cpu_s"] <= budget and r["checkpoint_id"] is not None
    body = json.loads((tmp_path / "pb.bin").read_bytes())
    assert body["cpu_s_total"] <= r["cpu_s"]                # the checkpoint's clock stops at its own encode
    assert r["cpu_s"] >= budget - search_tail(budget) - 0.5  # the budget is used, less the reserved tail


def test_outer_cpu_of_a_resumed_audit_call_fits_the_budget(tmp_path):
    s = E.reset(1, E.make_config("haul", "fog"))
    first = plan_state(s, 3.0, checkpoint_out=tmp_path / "a.bin")
    t0 = time.process_time()
    r = plan_state(s, 2.0, schedule="audit", checkpoint_in=tmp_path / "a.bin", checkpoint_out=tmp_path / "b.bin")
    outer = time.process_time() - t0
    assert outer <= 2.0 and r["cpu_s"] <= outer
    assert r["checkpoint_parent_sha"] == first["checkpoint_id"] and r["haul"] >= first["haul"]


def test_outer_cpu_of_plan_includes_the_reset_and_fits_the_budget():
    t0 = time.process_time()
    r = plan(1, E.make_config("haul", "full"), 2.0)
    assert time.process_time() - t0 <= 2.0
    assert r["arrived"] or r["actions"] == [{"type": "end_run"}]    # a short budget may end as the failure record
