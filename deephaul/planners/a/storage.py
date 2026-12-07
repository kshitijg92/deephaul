"""Exact, invocation-local state interning for full-size planner checkpoints."""
from base64 import b64decode, b64encode
from dataclasses import fields
from functools import lru_cache
from hashlib import sha256
import zlib

import numpy as np

from deephaul.core.canon import canon
from deephaul.core.state import GameState, Ledger, Plan
from deephaul.core.types import Knowledge, Rig


def _slots(cls, record):
    return cls(**{f.name: tuple(record[f.name]) if isinstance(record[f.name], list) else record[f.name]
                  for f in fields(cls)})


class StateStore:
    """Config and World are bound by the opening. Every mutable field is indexed."""
    def __init__(self, root, initial):
        self.root, self.initial = root, initial
        self.records, self.arrays = {}, {}
        self.get = lru_cache(maxsize=64)(self._get)
        self.array = lru_cache(maxsize=128)(self._array)

    def freeze(self, value):
        if isinstance(value, np.ndarray):
            raw = value.tobytes()
            digest = sha256(raw).hexdigest()
            if digest not in self.arrays:
                self.arrays[digest] = b64encode(zlib.compress(raw, 1)).decode("ascii")
            return [value.dtype.str, value.shape, digest]
        if hasattr(value, "__dataclass_fields__"):
            return {f.name: self.freeze(getattr(value, f.name)) for f in fields(value)}
        return value

    def insert(self, s):
        data = {f.name: self.freeze(getattr(s, f.name)) for f in fields(s)
                if f.name not in ("world", "config")}
        node = sha256(canon(data)).hexdigest()
        self.records.setdefault(node, data)
        return node

    def _array(self, dtype, shape, digest):
        return np.frombuffer(zlib.decompress(b64decode(self.arrays[digest])), dtype=dtype).reshape(shape)

    def unpack(self, ref):
        dtype, shape, digest = ref
        return self.array(dtype, tuple(shape), digest)

    def _get(self, node):
        if node == self.root:
            return self.initial
        d = dict(self.records[node])
        know = dict(d["know"])
        for field in ("terrain_k", "ore_k", "hz_pos", "hz_tot"):
            know[field] = self.unpack(know[field])
        for field in ("terrain", "ore", "hazard"):
            d[field] = self.unpack(d[field])
        d.update(config=self.initial.config, world=self.initial.world, know=_slots(Knowledge, know),
                 ledger=_slots(Ledger, d["ledger"]), rig=_slots(Rig, d["rig"]),
                 plan=Plan(**d["plan"]) if d["plan"] is not None else None)
        return _slots(type(self.initial), d)      # a dh-0.3 GameState03 keeps recalls_used
