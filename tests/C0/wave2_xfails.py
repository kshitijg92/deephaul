"""Cross-owner wave-2 handoffs. Keep owner test files read-only.

All three wave-2 handoffs (C0-15 B1, C0-16 H3, C0-17 S1) were fixed by their owners in wave 3;
entries removed by the orchestrator on 2026-11-18. Keep the hook for future handoffs.
"""


def pytest_collection_modifyitems(items):
    return None
