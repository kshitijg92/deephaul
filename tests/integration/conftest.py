import subprocess
import sys

import pytest

from v1_batch import ROOT


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: full 1,000-episode replay mutation campaign")


@pytest.fixture(scope="session")
def public_api(tmp_path_factory):
    target = tmp_path_factory.mktemp("v1-api")
    subprocess.run([sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", target],
                   cwd=ROOT, check=True)
    return target


@pytest.fixture
def random_policy(public_api, monkeypatch):
    # Other owners load the fixture dh_api in this pytest process. Isolate the
    # generated modules and restore the original module objects at teardown.
    names = [name for name in sys.modules if name == "dh_api" or name.startswith("dh_api.")]
    with monkeypatch.context() as patch:
        for name in names + ["deephaul.agents.random_agent"]:
            patch.delitem(sys.modules, name, raising=False)
        patch.syspath_prepend(str(public_api))
        from importlib import import_module
        try:
            yield import_module("deephaul.agents.random_agent").make_policy
        finally:
            for name in list(sys.modules):
                if name == "dh_api" or name.startswith("dh_api.") or name == "deephaul.agents.random_agent":
                    sys.modules.pop(name)
