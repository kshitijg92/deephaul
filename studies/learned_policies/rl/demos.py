"""Record the scripted bot's games as demonstrations in the RL action space, for behaviour cloning.

  python -m rl.demos --seeds A-B --out DIR [--workers N] [--no-save]

For each seed:
  1. play the designer's expert bot (acceptance config, the one that played R1exp) in process on the engine
     (haul mode, fog), exactly as tests/B2/b2_support.run_inprocess does;
  2. translate its calls into RL action indices with rl.interface_check.translate;
  3. replay the translation through DeepHaulEnv(recall_limit=1), recording (map, scalars, mask, action)
     before every action, and checking the state against the bot's after every bot call.
A game is kept only if all of these hold:
  - it arrived with at most 1 recall;
  - every call is expressible;
  - the mask allows every action;
  - the replay never diverges;
  - the RL outcome and Haul equal the bot's.
Kept games go to DIR/<seed>.npz (map uint8 (n,4,120,32), scal f32 (n,S), mask bool (n,A), act int16 (n,)).
DIR/index.jsonl has one row per seed, kept or not, with the reason.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from rl.interface_check import FIELDS, translate  # noqa: E402
from rl.replay_parity import row_view  # noqa: E402
from rl.vec import R1_SEEDS  # noqa: E402

ROOT = engine_path.ROOT   # the repository (or DH_ENGINE_ROOT) whose tests/B2 holds the expert bot's loader
_G = {}


def _init(api):
    sys.path.insert(0, str(ROOT / "tests" / "B2"))
    import b2_support as S
    ctx = S.expert_modules(Path(api))
    _G["expert"] = ctx.__enter__()
    _G["S"] = S
    _G["cfg"] = S.config_by_name(_G["expert"], "acceptance")


def record(seed: int, out: str | None):
    from deephaul.core import engine
    assert seed not in R1_SEEDS
    t0 = time.monotonic()
    S, expert = _G["S"], _G["expert"]
    cfg = engine.make_config(mode="haul", variant="fog")
    world = engine.generate_world(seed, cfg)
    s0 = engine.initial_state(world, cfg)
    final, actions, _ = S.run_inprocess(expert, s0, _G["cfg"])
    row = dict(seed=seed, bot_outcome=final.outcome, bot_haul=engine.haul(final) if final.outcome == "arrived" else 0,
               bot_calls=len(actions), bot_max_row=None)
    # replay the bot's calls to get (before, action, reply, after)
    s, logged, recalls, maxy = s0, [], 0, 0
    for a in actions:
        before = s
        s, reply = engine.step(s, a)
        logged.append((before, a, reply, s))
        maxy = max(maxy, s.rig.y)
        if a and a.get("type") == "use" and a.get("item") == "recall" and reply.get("ok"):
            recalls += 1
    row.update(bot_max_row=maxy, bot_recalls=recalls)
    if s.outcome != final.outcome:
        return dict(row, kept=False, why="bot replay mismatch", wall_s=round(time.monotonic() - t0, 1))
    if final.outcome != "arrived":
        return dict(row, kept=False, why="bot did not arrive", wall_s=round(time.monotonic() - t0, 1))
    if recalls > 1:
        return dict(row, kept=False, why="bot used 2+ recalls", wall_s=round(time.monotonic() - t0, 1))
    env = E.DeepHaulEnv(recall_limit=1)
    env.reset_world(world, seed)
    n_s = E.scalar_len()
    maps, scals, masks, acts = [], [], [], []
    why = None
    for before, action, reply, after in logged:
        idxs, issue = translate(before, action, reply, after, env.prof)
        if issue:
            why = f"inexpressible: {issue}"
            break
        for a in idxs:
            if env.kv.outcome != "running":
                break
            if not env.mask[a]:
                why = f"mask forbids {E.ACTION_NAMES[a]}"
                break
            mp = np.empty((E.MAP_CH, E.H, E.W), np.uint8)
            sc = np.empty((n_s,), np.float32)
            mk = np.empty((E.A,), bool)
            env.write_obs(mp, sc, mk)
            maps.append(mp); scals.append(sc); masks.append(mk); acts.append(a)
            env.step_engine(E.engine_action(a, env.kv, env.prof))
        if why:
            break
        want, got = row_view(after), row_view(env.state)
        bad = [k for k in FIELDS if want[k] != got[k]]
        if bad:
            why = f"replay diverged at call {len(acts)}: {bad}"
            break
    if why is None and (env.state.outcome != "arrived" or engine.haul(env.state) != row["bot_haul"]):
        why = f"RL replay ended {env.state.outcome} haul {engine.haul(env.state)}"
    if why:
        return dict(row, kept=False, why=why, wall_s=round(time.monotonic() - t0, 1))
    if out:
        np.savez_compressed(Path(out) / f"{seed}.npz", map=np.stack(maps), scal=np.stack(scals),
                            mask=np.stack(masks), act=np.array(acts, np.int16))
    return dict(row, kept=True, why=None, n_actions=len(acts), wall_s=round(time.monotonic() - t0, 1))


def _job(args):
    seed, out = args
    try:
        return record(seed, out)
    except Exception as e:  # report, never hide
        return dict(seed=seed, kept=False, why=f"exception {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="A-B inclusive")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-save", action="store_true", help="write only index.jsonl (bot reference runs)")
    args = ap.parse_args()
    engine_path.check_engine()
    a, b = (int(x) for x in args.seeds.split("-"))
    seeds = list(range(a, b + 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "tests" / "B2"))
    import b2_support as S
    api = S.build_api(Path(tempfile.mkdtemp(prefix="demos_api_")) / "api")
    t0 = time.monotonic()
    with Pool(args.workers, initializer=_init, initargs=(str(api),)) as pool, open(out / "index.jsonl", "a") as f:
        for r in pool.imap_unordered(_job, [(s, None if args.no_save else str(out)) for s in seeds]):
            f.write(json.dumps(r) + "\n")
            f.flush()
    rows = [json.loads(l) for l in open(out / "index.jsonl")]
    print(json.dumps(dict(seeds=len(rows), kept=sum(r["kept"] for r in rows),
                          bot_arrived=sum(r.get("bot_outcome") == "arrived" for r in rows),
                          wall_s=round(time.monotonic() - t0, 1))))


if __name__ == "__main__":
    main()
