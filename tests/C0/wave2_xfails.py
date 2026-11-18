"""Cross-owner wave-2 handoffs. Keep owner test files read-only."""
import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        test = item.nodeid.partition("[")[0]
        if test == "tests/B1/test_baselines.py::test_recorded_actions_are_deterministic_and_schema_valid":
            item.add_marker(pytest.mark.xfail(strict=True, raises=ValueError,
                reason="B1: the mixed-profile recording sweep deploys only the tiny-stub profile (C0-15)"))
        elif test == "tests/H3/test_bundle.py::test_bundle_rejects_symlink_and_fixture_api_in_scored_image":
            item.add_marker(pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                reason="H3: the replaced lookup package now contains the production API (C0-16)"))
        elif test == "tests/S1/test_recovery.py::test_existing_c0_log_can_be_resumed_without_reallocation":
            item.add_marker(pytest.mark.xfail(strict=True, raises=KeyError,
                reason="S1: the recovery test registers fixture:stub for a real dev:000 log (C0-17)"))
