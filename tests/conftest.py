"""Expected failures: the tests listed in tests/legacy_dh021.txt.

They were written for the dh-0.2.1 rules and pin its values (rule constants, golden files, recorded fixtures,
hashes). The engine implements dh-0.3, so they fail on the current code; at the tag dh-0.2.1 they pass (one of them
also needs a file that is not in this repository, as its own reason says). Each one is marked xfail (not strict) with
its reason, so it still runs and is reported. A listed path without "::" is a module that fails at import; it is
reported as one expected failure, `<path>::import`.
"""
from pathlib import Path

import pytest

LIST = Path(__file__).with_name("legacy_dh021.txt")
REASON = "pins values of the dh-0.2.1 rules; the engine implements dh-0.3 (passes at tag dh-0.2.1)"


def _entries():
    """{node id: reason}; a line is a node id, optionally followed by a tab and a reason of its own."""
    out = {}
    for line in LIST.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            nodeid, _, reason = line.partition("\t")
            out[nodeid] = reason or REASON
    return out


LEGACY = _entries()
MODULES = {e for e in LEGACY if "::" not in e}
ROOT = Path(__file__).resolve().parents[1]


class _ImportFailure(pytest.Item):
    """Stands in for a listed module that fails at import, so the failure is reported as an expected one."""

    def __init__(self, *, error, **kw):
        super().__init__(**kw)
        self.error = error

    def runtest(self):
        raise self.error

    def reportinfo(self):
        return self.path, None, f"{self.parent.nodeid}::import"


class _LegacyModule(pytest.Module):
    def collect(self):
        try:
            self.obj   # imports the module
        except Exception as e:   # noqa: BLE001 - reported through the stand-in item below
            item = _ImportFailure.from_parent(self, name="import", error=e)
            item.add_marker(pytest.mark.xfail(strict=False, reason=LEGACY[self.nodeid]))
            return [item]
        return super().collect()


def pytest_pycollect_makemodule(module_path, parent):
    try:
        rel = module_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if rel in MODULES:
        return _LegacyModule.from_parent(parent, path=module_path)
    return None


def pytest_collection_modifyitems(items):
    for item in items:
        if item.nodeid in LEGACY:
            item.add_marker(pytest.mark.xfail(strict=False, reason=LEGACY[item.nodeid]))
