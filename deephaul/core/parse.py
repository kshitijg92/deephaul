import re
from decimal import DecimalException

from deephaul.schemas.validate import validate, validate_action

from .canon import DECODER, strict_loads
from .types import Config, ParsedOutput, SchemaError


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


def parse_envelope(raw: str, config: Config) -> ParsedOutput:
    last = None
    cursor = 0
    while match := _OPEN.search(raw, cursor):
        start = match.start()
        if raw[start] == "[":
            try:
                _, cursor = DECODER.raw_decode(raw, start)
            except (ValueError, RecursionError, DecimalException):
                cursor = start + 1
            continue
        stop = _end(raw, start)
        cursor = stop if stop is not None else start + 1
        if stop is None:
            continue
        try:
            value = strict_loads(raw[start:stop])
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
