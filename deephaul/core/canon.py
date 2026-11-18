"""Canonical UTF-8 JSON shared with standalone statistics consumers."""
from decimal import Decimal
from hashlib import sha256
import json
import math


def canon(x) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _number(token):
    value = Decimal(token)
    # Keep enormous exponent tokens compact until positional bytes are requested.
    if value.adjusted() < max(4300, len(token)) and value == value.to_integral_value():
        return int(value)
    return value


DECODER = json.JSONDecoder(object_pairs_hook=_pairs, parse_int=_number,
                           parse_float=_number, parse_constant=_constant)


def _check_strings(value):
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, list):
        for item in value:
            _check_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_strings(key)
            _check_strings(item)


def strict_loads(data: bytes | str):
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    value = DECODER.decode(data)
    _check_strings(value)
    return value


def _encode_json(value, number) -> bytes:
    def encode(item):
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("JSON keys must be strings")
            return "{" + ",".join(encode(key) + ":" + encode(item[key]) for key in sorted(item)) + "}"
        if isinstance(item, (list, tuple)):
            return "[" + ",".join(map(encode, item)) + "]"
        if type(item) in (int, float, Decimal):
            return number(item)
        return json.dumps(item, ensure_ascii=False, allow_nan=False)
    return encode(value).encode("utf-8")


def _exact_number(item):
    numeric = Decimal(str(item)) if isinstance(item, float) else Decimal(item)
    if not numeric.is_finite():
        raise ValueError("nonfinite number")
    if numeric.is_zero():
        return "0"
    digits = format(numeric, "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def request_canon(value) -> bytes:
    return _encode_json(value, _exact_number)


def _ordinary_number(item):
    if type(item) is int:
        try:
            return str(item)
        except ValueError:
            return str(Decimal(item))
    if isinstance(item, float):
        return json.dumps(item, allow_nan=False)
    return _exact_number(item)


def ordinary_canon(value) -> bytes:
    """Ordinary JSONL bytes, with §4.9 float spellings and unbounded integers.

    Exact ingress Decimals retain their positional text on disk for request replay.
    Use ordinary_loads on those bytes for the ordinary chain's binary64 view.
    """
    return _encode_json(value, _ordinary_number)


def _ordinary_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite ordinary log number")
    return value


def ordinary_loads(data: bytes | str):
    """Strict UTF-8 JSON for an ordinary chain. Integral tokens retain every digit."""
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    value = json.loads(data, object_pairs_hook=_pairs, parse_int=lambda s: int(Decimal(s)),
                       parse_float=_ordinary_float, parse_constant=_constant)
    _check_strings(value)
    return value


def log_record_canon(record: dict) -> bytes:
    """JSONL payload without its LF, retaining original exact ingress numbers for replay."""
    return request_canon(record) if record["rec"] == "probe" else ordinary_canon(record)


def log_record_loads(data: bytes | str) -> dict:
    """Read a record for chain verification. strict_loads gives the exact replay view."""
    exact = strict_loads(data)
    if not isinstance(exact, dict) or "rec" not in exact:
        raise ValueError("missing log record discriminator")
    return exact if exact["rec"] == "probe" else ordinary_loads(data)


def _chain_number(item):
    token = _ordinary_number(item)
    if isinstance(item, Decimal) and "." in token:
        return _ordinary_number(_ordinary_float(token))
    return token


def log_record_hash(record: dict) -> str:
    """Hash a writer's record or one returned by log_record_loads, excluding hash itself."""
    fields = {k: v for k, v in record.items() if k != "hash"}
    data = request_canon(fields) if fields["rec"] == "probe" else _encode_json(fields, _chain_number)
    return sha256(data).hexdigest()
