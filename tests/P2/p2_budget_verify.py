"""P0-01 outer-clock verification (a P2 measurement script; dev 0 and dev 1 only).

    taskset -c 0,2,4,6,8,10,12,14 python tests/P2/p2_budget_verify.py OUT_DIR

In ONE process, measures time.process_time() around each whole plan_state call:
(a) 60 s on dev 0 and dev 1; (b) a 600 s standard cold run on dev 0 with a checkpoint; (c) an audit
continuation from (b)'s checkpoint with +1,800 s (the b -> 4b case). Writes OUT_DIR/budget_verify.json.
"""
import json
import sys
import time
from pathlib import Path

from deephaul.core import engine as E
from deephaul.planners.b.plan import plan_state, search_tail


def measured(label, budget, state, **kw):
    t0 = time.process_time()
    r = plan_state(state, budget, **kw)
    outer = time.process_time() - t0
    row = dict(run=label, budget_s=budget, outer_cpu_s=round(outer, 3), reported_cpu_s=round(r["cpu_s"], 3),
               margin_s=round(budget - outer, 3), tail_s=search_tail(budget), haul=r["haul"],
               arrived=r["arrived"], arrival_tick=r["arrival_tick"], calls=r["calls"], work_units=r["work_units"],
               schedule=r["schedule"], checkpoint_parent_sha=r["checkpoint_parent_sha"], code_hash=r["code_hash"])
    print(json.dumps(row), flush=True)
    assert outer <= budget, row
    return row


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cfg = E.make_config("haul", "fog")
    rows = [measured("a dev:000 60 s", 60, E.reset(0, cfg)),
            measured("a dev:001 60 s", 60, E.reset(1, cfg))]
    ck = out / "pb-dev000-cold.bin"
    rows.append(measured("b dev:000 600 s cold", 600, E.reset(0, cfg), checkpoint_out=ck))
    rows.append(measured("c dev:000 +1800 s audit", 1800, E.reset(0, cfg), schedule="audit", checkpoint_in=ck,
                         checkpoint_out=out / "pb-dev000-audit.bin"))
    (out / "budget_verify.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
