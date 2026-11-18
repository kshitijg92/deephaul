"""Canonical UTF-8 JSON shared with standalone statistics consumers."""
from decimal import Decimal
import json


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


def request_canon(value) -> bytes:
    def encode(item):
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("JSON keys must be strings")
            return "{" + ",".join(encode(key) + ":" + encode(item[key]) for key in sorted(item)) + "}"
        if isinstance(item, (list, tuple)):
            return "[" + ",".join(map(encode, item)) + "]"
        if type(item) in (int, float, Decimal):
            numeric = Decimal(str(item)) if isinstance(item, float) else Decimal(item)
            if not numeric.is_finite():
                raise ValueError("nonfinite number")
            if numeric.is_zero():
                return "0"
            digits = format(numeric, "f")
            return digits.rstrip("0").rstrip(".") if "." in digits else digits
        return json.dumps(item, ensure_ascii=False, allow_nan=False)
    return encode(value).encode("utf-8")
