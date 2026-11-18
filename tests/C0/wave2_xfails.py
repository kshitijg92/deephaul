"""Strict cross-owner fixture handoffs."""
import pytest


# Match complete node IDs including parameters so the rest of each sweep stays live.
HANDOFFS = {
}


def pytest_collection_modifyitems(items):
    for item in items:
        path, _, test = item.nodeid.partition("::")
        reason = HANDOFFS.get(path, {}).get(test)
        if reason:
            owner = path.split("/")[1]
            item.add_marker(pytest.mark.xfail(strict=True, reason=f"{owner} C0-20: {reason}"))
