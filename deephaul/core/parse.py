import json
import math
import re
from decimal import Decimal, DecimalException

from deephaul.schemas.validate import validate, validate_action

from .types import Config, ParsedOutput, SchemaError


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _unicode_tree(value):
    if isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, list):
        for child in value:
            _unicode_tree(child)
    elif isinstance(value, dict):
        for key, child in value.items():
            key.encode("utf-8")
            _unicode_tree(child)


def _bad_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def _float(raw):
    exact = Decimal(raw)
    if not math.isfinite(float(exact)):
        raise ValueError("JSON number overflow")
    if exact == exact.to_integral_value():
        return int(exact)
    return exact


def _end(raw, start):
    depth = 0
    in_string = escaped = False
    for i in range(start, len(raw)):
        char = raw[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


_OPEN = re.compile(r"[\[{]")
_DECODER = json.JSONDecoder(object_pairs_hook=_object, parse_constant=_bad_constant, parse_float=_float)


def parse_envelope(raw: str, config: Config) -> ParsedOutput:
    last = None
    cursor = 0
    while match := _OPEN.search(raw, cursor):
        start = match.start()
        if raw[start] == "[":
            try:
                value, cursor = _DECODER.raw_decode(raw, start)
                _unicode_tree(value)
            except (ValueError, RecursionError, DecimalException):
                cursor = start + 1
            continue
        stop = _end(raw, start)
        cursor = stop if stop is not None else start + 1
        if stop is None:
            continue
        try:
            value = _DECODER.decode(raw[start:stop])
            validate("envelope", value)
            if validate_action(value["action"], config) is None:
                last = value
        except (ValueError, RecursionError, DecimalException, SchemaError):
            continue
    if last is None:
        return {"action": None, "notes": None, "valid": False, "error": "invalid_envelope"}
    return {"action": last["action"], "notes": last.get("notes"), "valid": True, "error": None}


def apply_envelope_notes(notes: str, raw: str, config: Config) -> str:
    parsed = parse_envelope(raw, config)
    return parsed["notes"] if parsed["notes"] is not None else notes
