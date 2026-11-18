"""Exercise the exact flat source and rewritten imports produced by H3."""
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from deephaul.harness.bundle import build_bundle
from deephaul.tools.build_dh_api import build


@pytest.fixture(scope="module")
def frp(tmp_path_factory,request):
    root = Path(__file__).resolve().parents[2]
    tmp = tmp_path_factory.mktemp("frp")
    public = build(tmp/"public",active_profile=getattr(request,"param","tiny-stub"))
    bundle = build_bundle(tmp/"image",submission=root/"deephaul/baselines",entry="frp.py",api=public,
                          kernel=root/"deephaul/planners/a/trip_kernel.py",rules=root/"docs/RULES.md",
                          api_doc=root/"docs/API.md")
    names = ("dh_api","frp","frp_belief","frp_sampler","frp_model","frp_rollout","trip_kernel")
    def owned(name):
        return name.partition(".")[0] in names
    saved = {k:sys.modules.pop(k) for k in list(sys.modules) if owned(k)}
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(bundle.root))
        m.syspath_prepend(str(bundle.root/"submission"))
        yield SimpleNamespace(policy=import_module("frp"),belief=import_module("frp_belief"),
                              model=import_module("frp_model"),sampler=import_module("frp_sampler"),
                              kernel=import_module("trip_kernel"),rollout=import_module("frp_rollout"),
                              rules=import_module("dh_api.public_rules"),bundle=bundle)
    for key in list(sys.modules):
        if owned(key):
            sys.modules.pop(key)
    sys.modules.update(saved)
