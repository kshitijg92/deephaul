"""dh-0.3 named rejection reasons: one fixed phrase per cause for a reply the harness rejects.

A rejected reply still gets the engine receipt error ``bad_action``. Under dh-0.3 the step
runner adds a ``reason`` field holding one of the phrases below. ``parse_envelope`` (core/parse.py)
is unchanged and stays the only judge of validity; ``reply_reason`` is called only for a reply it
rejected, and returns None when it finds a candidate that parse_envelope would have accepted.

Which object is described (parse_envelope keeps the last valid top-level object; it scans
top-level ``{...}`` spans and skips arrays and anything nested):
  1. the last top-level object that parses as JSON and has an "action" key;
  2. else, if an unparseable object's text contains "action", that it is not valid JSON;
  3. else the last object that parses (it has no action object);
  4. else, if any object failed to parse, that it is not valid JSON;
  5. else the reply is empty (whitespace only); or, with no balanced object at all, it is not valid
     JSON if the text contains "action" and otherwise holds no complete JSON object.
Within one envelope the checks run in this order: top-level fields, notes, then the action.
"""
import re
from decimal import Decimal, DecimalException

from deephaul.core import constants as C
from deephaul.core.canon import DECODER, strict_loads
from deephaul.core.parse import _OPEN, _end
from deephaul.core.types import Config, SchemaError
from deephaul.schemas.validate import validate, validate_action

SUFFIX = "; the whole reply was ignored"

# code -> cause. The receipt's reason is cause + SUFFIX. notes_long equals the reason arm's phrase
# word for word.
CAUSES = {
    "empty_reply": "the reply is empty",
    "no_json": "no complete JSON object found",
    "bad_json": "not valid JSON",
    "no_action": "no action object",
    "top_field": "only action and notes may appear at the top level",
    "notes_type": "notes must be a string",
    "notes_long": f"notes exceed {C.NOTES_MAX} Unicode code points",
    "unknown_type": "unknown action type",
    "missing_field": "a required field is missing",
    "extra_field": "a field this action does not take",
    "field_type": "a field has the wrong type",
    "seq_chars": "seq has a character other than U, D, L, R",
    "seq_length": f"seq must have 1 to {C.MOVES_MAX} letters",
    "bad_name": "a name not allowed in that field",
    "out_of_range": "a number is out of range",
    "items_empty": "items must name at least one ore",
    "commit_form": "a commit needs a valid plan_id and confirm true",
    "other": "the action matches no allowed form",
}
PHRASES = {code: cause + SUFFIX for code, cause in CAUSES.items()}

_ROUTE_OPTIONS = {"confirm": "bool", "objective": ("fuel", "ticks"), "avoid_flagged": "bool"}
_ITEM_BUYS = tuple(C.LINES) + tuple(C.BITS[1:])                     # no qty
_QTY_BUYS = tuple(C.ITEMS) + ("refuel", "repair")                    # optional qty
_PLAN_ID = re.compile(r"p-(?:(?!0000)[0-9]{4}|[1-5][0-9]{4}|6[0-4][0-9]{3}|65[0-4][0-9]{2}|655[0-2][0-9]|6553[0-5])")


def _is_int(v):
    # strict_loads turns integral numbers (1, 1.0, 1e2) into int, or into an integral Decimal when the
    # exponent is enormous; the schema counts both as integers. Booleans are not integers.
    return type(v) is int or isinstance(v, Decimal) and v.is_finite() and v == v.to_integral_value()


def _form(action):
    """(required, optional) field specs of the form an action of a known type is aiming at."""
    kind = action["type"]
    if kind in ("move_to", "return_to_base"):
        if "plan_id" in action:
            return "commit", {}, {}
        req = {"x": "coord", "y": "coord"} if kind == "move_to" else {}
        return "route", req, dict(_ROUTE_OPTIONS)
    if kind == "moves":
        return None, {"seq": "seq"}, {}
    if kind in ("scan", "end_run"):
        return None, {}, {}
    if kind == "sell":
        return None, {}, {"items": "items"}
    if kind == "jettison":
        return None, {"items": "items"}, {}
    if kind == "switch_bit":
        return None, {"bit": tuple(C.BITS)}, {}
    if kind == "buy":
        if action.get("item") in _ITEM_BUYS:
            return None, {"item": _ITEM_BUYS + _QTY_BUYS}, {}
        return None, {"item": _ITEM_BUYS + _QTY_BUYS}, {"qty": "pos"}
    if kind == "use":
        names = ("fuel_cell", "repair_kit", "charge", "recall")
        if action.get("item") == "charge":
            return None, {"item": names, "dir": tuple(C.DIRECTION_OFFSETS)}, {}
        return None, {"item": names}, {}
    raise ValueError(kind)


def _value(spec, v, key, config):
    if spec == "bool":
        return None if type(v) is bool else "field_type"
    if isinstance(spec, tuple):
        if type(v) is not str:
            return "field_type"
        return None if v in spec else "bad_name"
    if spec == "seq":
        if type(v) is not str:
            return "field_type"
        if any(ch not in "UDLR" for ch in v):
            return "seq_chars"
        return None if 1 <= len(v) <= C.MOVES_MAX else "seq_length"
    if spec in ("coord", "pos"):
        if not _is_int(v):
            return "field_type"
        if spec == "pos":
            return None if v >= 1 else "out_of_range"
        prof = C.profile(config.profile)
        size = prof.width if key == "x" else prof.height
        return None if 0 <= v < size else "out_of_range"
    if spec == "items":
        if type(v) is not dict:
            return "field_type"
        if not v:
            return "items_empty"
        for glyph, count in v.items():
            if glyph not in C.ORE_GLYPHS:
                return "bad_name"
            if not _is_int(count):
                return "field_type"
            if count < 1:
                return "out_of_range"
        return None
    raise ValueError(spec)


def action_code(action: object, config: Config) -> str | None:
    """The cause code for an action validate_action rejects; None when it accepts the action."""
    if validate_action(action, config) is None:
        return None
    if type(action) is not dict:
        return "no_action"
    kind = action.get("type")
    if type(kind) is not str or kind not in C.ACTION_OPCODES:
        return "unknown_type"
    form, required, optional = _form(action)
    if form == "commit":
        if "confirm" not in action:
            return "missing_field"
        if set(action) - {"type", "plan_id", "confirm"}:
            return "extra_field"
        pid = action["plan_id"]
        if type(pid) is not str or not _PLAN_ID.fullmatch(pid) or action["confirm"] is not True:
            return "commit_form"
        return "other"
    # buy/use: the item decides the form, so judge it first.
    if kind in ("buy", "use"):
        if "item" not in action:
            return "missing_field"
        bad = _value(required["item"], action["item"], "item", config)
        if bad:
            return bad
    if any(key not in action for key in required):
        return "missing_field"
    if set(action) - {"type", *required, *optional}:
        return "extra_field"
    for key, value in action.items():
        spec = required.get(key) or optional.get(key)
        if spec is not None:
            bad = _value(spec, value, key, config)
            if bad:
                return bad
    return "other"


def _candidates(raw: str):
    """The top-level objects parse_envelope examines, in order: (text, value or None)."""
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
        text = raw[start:stop]
        try:
            value = strict_loads(text)
        except (ValueError, RecursionError, DecimalException):
            value = None
        yield text, value


def envelope_code(value: dict, config: Config) -> str | None:
    """The cause code for one parsed top-level object with an "action" key; None if it is valid."""
    if set(value) - {"action", "notes"}:
        return "top_field"
    if "notes" in value:
        if type(value["notes"]) is not str:
            return "notes_type"
        if len(value["notes"]) > C.NOTES_MAX:
            return "notes_long"
    code = action_code(value["action"], config)
    if code is not None:
        return code
    try:
        validate("envelope", value)      # e.g. an unpaired surrogate or a non-finite number
    except SchemaError:
        return "other"
    return None


def reply_code(raw: str, config: Config) -> str | None:
    """The cause code for a reply parse_envelope rejected; None if a candidate is in fact valid."""
    try:
        return _reply_code(raw, config)
    except RecursionError:      # pathologically nested values; parse_envelope rejects these too
        return "other"


def _reply_code(raw: str, config: Config) -> str | None:
    cands = list(_candidates(raw))
    with_action = [v for _, v in cands if isinstance(v, dict) and "action" in v]
    for value in with_action:
        if envelope_code(value, config) is None:
            return None                  # parse_envelope would have accepted this reply
    if with_action:
        return envelope_code(with_action[-1], config)
    if any(v is None and '"action"' in t for t, v in cands):
        return "bad_json"
    if any(v is not None for _, v in cands):
        return "no_action"
    if cands:
        return "bad_json"
    if not raw.strip():
        return "empty_reply"
    # No balanced object: an unbalanced quote (e.g. code such as "...".replace(" ","") inside the JSON)
    # or a reply cut off mid-object. Name it invalid JSON when it was aiming at an envelope.
    return "bad_json" if '"action"' in raw else "no_json"


def reply_reason(raw: str, config: Config) -> str | None:
    code = reply_code(raw, config)
    return None if code is None else PHRASES[code]
