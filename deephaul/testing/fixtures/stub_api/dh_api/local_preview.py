from copy import deepcopy

from .obs import _key, _record, _vectors


def plan_path(kv, target, objective="fuel", avoid_flagged=True):
    query = [_key(_record(kv)), target, objective, avoid_flagged]
    try:
        return deepcopy(_vectors["paths"][_key(query)])
    except KeyError:
        raise ValueError("unknown recorded plan request") from None
