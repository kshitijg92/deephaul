"""Canonical UTF-8 JSON shared with standalone statistics consumers."""
import json


def canon(x) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")
