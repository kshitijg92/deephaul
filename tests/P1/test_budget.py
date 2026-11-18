"""Whole-call process CPU, including durable checkpoint publication."""
from hashlib import sha256
import json
import os
from time import process_time

import pytest

from deephaul.core import engine
from deephaul.planners.a.plan import plan_state


@pytest.mark.parametrize(("budget", "publication_delay"), [(2, 0), (5, 0.025)])
def test_budget_includes_checkpoint_publication(tmp_path, monkeypatch, budget, publication_delay):
    state = engine.reset(0, engine.make_config())
    path = tmp_path / "cold.bin"
    replace = os.replace
    published = []

    def publish(source, target):
        if not published:
            until = process_time() + publication_delay
            while process_time() < until:
                pass
        replace(source, target)
        published.append(process_time())

    monkeypatch.setattr(os, "replace", publish)
    start = process_time()
    result = plan_state(state, budget, checkpoint_out=path)
    outer = process_time() - start

    assert outer <= budget and result["cpu_s"] <= budget
    assert published[-1] - start - 0.001 <= result["cpu_s"] <= outer + 0.010
    image = path.read_bytes()
    assert sha256(image).hexdigest() == result["checkpoint_id"]
    footer = json.loads(image.rsplit(b"\n", 1)[1])
    assert footer["cpu_s_total"] == footer["cpu_s"] == result["cpu_s"]
