from dataclasses import fields, is_dataclass
from hashlib import sha256

import numpy as np

from .canon import canon
from .state import GameState


def _record(value):
    if isinstance(value, np.ndarray):
        dtype = value.dtype.kind + str(value.dtype.itemsize)
        if dtype not in {"u1", "u2", "i2"}:
            raise ValueError(f"unsupported state array dtype {value.dtype}")
        return {"dtype": dtype, "shape": list(value.shape), "values": value.ravel(order="C").tolist()}
    if is_dataclass(value):
        return {f.name: _record(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_record(item) for item in value]
    return value


def state_record(state: GameState) -> dict:
    return _record(state)


def state_hash(state: GameState) -> str:
    return "sha256:" + sha256(canon(state_record(state))).hexdigest()


def obs_hash(obs: dict) -> str:
    return "sha256:" + sha256(canon(obs)).hexdigest()
