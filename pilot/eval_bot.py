"""Scripted bot (fc546ec acceptance configs) on any seeds, including fresh 64-bit ones (exploratory pilot).

usage: eval_bot.py OUTDIR SEEDS VARIANT     SEEDS as in eval_controller.py (e.g. random:16:R1)
Writes summary rows compatible with run_pilot.py / eval_controller.py.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests/B2"), str(Path(__file__).resolve().parent)]
import b2_support as S  # noqa: E402
from deephaul.core import constants as C  # noqa: E402
from deephaul.core import engine  # noqa: E402
from deephaul.core.rng import draw, stream  # noqa: E402
from eval_controller import seeds_of  # noqa: E402
from deephaul.core.worldgen import UnsolvableSeed  # noqa: E402

out, spec, variant = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
api = S.build_api(Path(tempfile.mkdtemp(prefix="bot_api_")) / "api")
with S.expert_modules(api) as ex:
    for seed in seeds_of(spec):
        vent = draw(stream(seed, "province"), 0, 999) < C.PROVINCE_VENT_PERMILLE
        for name in ("acceptance", "acceptance-scan-off"):
            try:
                st, acts, stats = S.run_inprocess(ex, engine.reset(seed, engine.make_config(variant=variant)),
                                                  S.config_by_name(ex, name))
                row = dict(outcome=st.outcome, haul=engine.haul(st), ticks=st.tick, calls=st.calls)
            except UnsolvableSeed as e:
                row = dict(outcome="unsolvable_seed", haul=None, ticks=None, calls=None, error=str(e)[:200])
            row.update(tag=f"expert_{name}_default_{seed}_{variant}", backend="expert", model=name, seed=seed,
                       variant=variant, province="vent" if vent else "dense", exploratory=True)
            with open(out / "summary.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
