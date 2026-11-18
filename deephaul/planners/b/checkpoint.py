"""P_B checkpoints (§6.4 Checkpoints): canonical JSON bytes, identified by their SHA-256.

A checkpoint holds the population and incumbent as rebuild instructions (intents,
exact action lists and checkpoint cut points), the RNG state, the search cursor
(iteration, restart start, next constructor seed, pending seeds), the per-operator
and beam counters, cumulative CPU and deterministic work, and the anytime curve.
Caches are not stored: every cache is exact-keyed, so rebuilding them by exact
replay changes no decision. Resuming continues the same search.
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from deephaul.core.canon import canon

from .construct import Traj, make_traj
from .exact import Label, Open, replay

FORMAT = "deephaul.planners.b.checkpoint/1"
LOGICAL_EXCLUDE = ("cpu_s_total", "curve_cpu")


def traj_record(t: Traj) -> dict:
    return {"intents": [list(i) for i in t.intents], "actions": t.actions, "starts": t.starts()}


def rebuild(ex, objective: str, root: Label, record: dict) -> Traj:
    actions = [dict(a) for a in record["actions"]]
    states = replay(ex, root.state, actions)
    marks = []
    for n, k in record["starts"]:
        if k == 0:
            marks.append(Label(states[n], tuple(actions[:n]), None))
        else:
            start = states[n - 1]
            trunc = {"type": "moves", "seq": actions[n - 1]["seq"][:k]}
            state, _ = ex.step(start, trunc, counted=False)
            marks.append(Label(state, tuple(actions[:n - 1]) + (trunc,), Open(start, trunc["seq"])))
    end = Label(states[-1], tuple(actions), None)
    return make_traj(objective, [list(i) for i in record["intents"]], marks, end)


def encode(search, meta: dict, cpu_s_total: float, curve: list) -> bytes:
    body = dict(meta)
    body.update(
        format=FORMAT,
        cpu_s_total=cpu_s_total,
        work_units_total=search.ctx.ex.units,
        rng=search.rng.bit_generator.state,
        population=[traj_record(t) for t in search.pop],
        best=None if search.best is None else traj_record(search.best),
        cursor={"iteration": search.iteration, "restart_start": search.restart_start,
                "next_seed": search.next_seed, "pending": search.pending, "dry": search.dry},
        op_stats={k: list(v) for k, v in search.stats.items()},
        beam={k: getattr(search.beam, k) for k in ("expanded", "children", "proved", "truncated", "pruned")},
        curve=curve,
    )
    return canon(body)


def logical_digest(data: bytes) -> str:
    """Digest of a checkpoint without its CPU fields: equal for equal logical search states."""
    body = json.loads(data)
    for k in LOGICAL_EXCLUDE:
        body.pop(k, None)
    body["curve"] = [{k: v for k, v in p.items() if k != "cpu_s"} for p in body["curve"]]
    return sha256(canon(body)).hexdigest()


def read(path: Path) -> tuple[dict, str]:
    data = Path(path).read_bytes()
    body = json.loads(data)
    if body.get("format") != FORMAT or body.get("planner") != "P_B":
        raise ValueError("not a P_B checkpoint")
    return body, sha256(data).hexdigest()


def write(path: Path, data: bytes) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return sha256(data).hexdigest()


def restore(search, body: dict) -> None:
    ex, objective, root = search.ctx.ex, search.ctx.objective, search.root
    search.pop = [rebuild(ex, objective, root, r) for r in body["population"]]
    search.best = None if body["best"] is None else rebuild(ex, objective, root, body["best"])
    search.rng.bit_generator.state = body["rng"]
    cur = body["cursor"]
    search.iteration, search.restart_start = cur["iteration"], cur["restart_start"]
    search.next_seed, search.pending, search.dry = cur["next_seed"], cur["pending"], cur["dry"]
    search.stats = {k: list(v) for k, v in body["op_stats"].items()}
    for k, v in body["beam"].items():
        setattr(search.beam, k, v)
    ex.units = body["work_units_total"]
