"""P0-01: V1 rejects planner results over their CPU grant (spec §6.4 line 1762)."""
import pytest

from deephaul.tools.seedsets import check_budget


@pytest.mark.parametrize("reported,outer", [(600, None), (599.9, 600), (0, 0)])
def test_within_budget_passes(reported, outer):
    check_budget("j", 600, {"cpu_s": reported}, outer)


@pytest.mark.parametrize("reported,outer", [(600.000001, None), (601.356605369, 601.4), (599, 600.01)])
def test_over_budget_rejected(reported, outer):
    with pytest.raises(ValueError, match="budget"):
        check_budget("j", 600, {"cpu_s": reported}, outer)
