import pytest

from b2_support import build_api, expert_modules


def pytest_configure(config):
    config.addinivalue_line("markers", "b2_sweep: B2 dev-episode sweep (run with -m b2_sweep)")


@pytest.fixture(scope="session")
def public_api(tmp_path_factory):
    """The production dh_api package, built once by C0's generator."""
    return build_api(tmp_path_factory.mktemp("b2-api"))


@pytest.fixture
def expert(public_api):
    # Other owners load the fixture dh_api in this process: isolate and restore it.
    with expert_modules(public_api) as module:
        yield module
