"""Literal conformance recordings and reproducible tiny solver openings."""
from functools import lru_cache
import json
from importlib.resources import files

import numpy as np

from deephaul.core.state import GameState, HiddenRules, World
from deephaul.core.types import Config, KnowledgeView, Rig


def _load(name: str):
    return json.loads(files(__package__).joinpath("fixtures", name + ".json").read_text(encoding="utf-8"))


def _array(record):
    return np.array(record["values"], dtype=record["dtype"]).reshape(record["shape"])


def _tuples(fields):
    return {k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}


@lru_cache(maxsize=1)
def _world_records():
    return {item["name"]: item["world"] for item in _load("tiny_worlds")["worlds"]}


def tiny_world(name: str) -> World:
    name = name.removeprefix("tiny-")
    records = _world_records()
    if name not in records:
        cases = _load("tiny_cases")
        name = next((c["world"] for c in cases["cases"] + cases["spares"] if c["name"] == name), name)
    if name not in records:
        raise ValueError(f"unknown tiny world {name!r}")
    return _world(records[name])


def _world(record):
    return World(**{k: _array(v) if isinstance(v, dict) and "dtype" in v else
                    HiddenRules(**_tuples(v)) if k == "rules" else v for k, v in record.items()})


def materialize(case, *, backend, variant=None):
    return _materialize(case, tiny_world(case["world"]), backend=backend, variant=variant)


def _materialize(case, world, *, backend, variant=None):
    config = Config(**(case["config"] | ({"variant": variant} if variant else {})))
    arrays = {k: _array(case[k]) if case[k] is not None else None for k in ("terrain", "ore", "hazard")}
    rig = Rig(**_tuples(case["rig"])) if case["rig"] is not None else None
    state = backend.initial_state(world, config, rig=rig, **arrays,
                                  tick=case["tick"], sold_surface=tuple(case["sold_surface"]))
    for action in case["prefix"]:
        state, reply = backend.step(state, action)
        if not reply["ok"] or state.outcome != "running":
            raise ValueError(f"illegal opening prefix in {case['name']}")
    return state


def _cases(group, backend):
    if backend is None:
        from deephaul.core import engine as backend
    return [(case["name"], materialize(case, backend=backend)) for case in _load("tiny_cases")[group]]


def tiny_world_cases(*, backend=None) -> list[tuple[str, GameState]]:
    return _cases("cases", backend)


def tiny_world_spares(*, backend=None) -> list[tuple[str, GameState]]:
    return _cases("spares", backend)


def recorded_views() -> list[KnowledgeView]:
    from deephaul.core.types import Knowledge
    result = []
    for raw in _load("recorded_views"):
        know = {k: _array(v) if isinstance(v, dict) else v for k, v in raw["know"].items()}
        result.append(KnowledgeView(**(_tuples(raw) | {"know": Knowledge(**_tuples(know)),
                                                      "rig": Rig(**_tuples(raw["rig"]))})))
    return result


def recorded_observations() -> list[dict]:
    return _load("recorded_observations")


def corpus(kind: str) -> list[dict]:
    return _load("corpus")[kind]
