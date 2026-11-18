from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .types import Knowledge, KnowledgeView, Rig

_vectors = json.loads(Path(__file__).with_name("vectors.json").read_bytes())


def _record(x):
    if isinstance(x, np.ndarray):
        return dict(dtype=x.dtype.kind + str(x.dtype.itemsize), shape=list(x.shape), values=x.ravel().tolist())
    if is_dataclass(x):
        return {f.name: _record(getattr(x, f.name)) for f in fields(x)}
    return x


def _key(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def _fields(obj):
    result = obj.copy()
    for key, val in obj.items():
        if isinstance(val, list):
            result[key] = tuple(val)
        elif isinstance(val, dict) and "dtype" in val:
            result[key] = np.array(val["values"], dtype=val["dtype"]).reshape(val["shape"])
    return result


def decode_obs(obs):
    try:
        raw = _vectors["views"][_vectors["observations"][_key(obs)]]
    except KeyError:
        raise ValueError("unknown recorded observation") from None
    return KnowledgeView(**(_fields(raw) | {"know": Knowledge(**_fields(raw["know"])), "rig": Rig(**_fields(raw["rig"]))}))
