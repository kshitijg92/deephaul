"""Validator for the Draft 2020-12 constructs used by the contract schemas."""
import json
from decimal import Decimal
import math
import re
from functools import lru_cache
from importlib.resources import files

from deephaul.core.types import Config, SchemaError

_IDS = {
    "deephaul.obs/0.2": "observation",
    "deephaul.log/0.2": "log",
    "deephaul.run/0.2": "run_manifest",
    "deephaul.manifest/0.2": "seed_manifest",
    "deephaul.probe/0.2": "probe_payload",
    "dh-rpc/0.2": "rpc_request",
}


@lru_cache(maxsize=None)
def _load(name):
    name = _IDS.get(name, name)
    if name.startswith("deephaul.") and name.endswith("/0.2"):
        name = name[len("deephaul."):-len("/0.2")]
    if not name.endswith(".schema.json"):
        name += ".schema.json"
    if not re.fullmatch(r"[a-z0-9_.-]+\.schema\.json", name):
        raise SchemaError("", f"unknown schema {name!r}")
    try:
        return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SchemaError("", f"unknown schema {name!r}") from None


def _audit(schema):
    """Reject a schema extension before accepting any data under that schema."""
    if isinstance(schema, bool):
        return
    keywords = {
        "$schema", "$id", "$ref", "$defs", "type", "const", "enum", "properties",
        "patternProperties", "propertyNames", "required", "additionalProperties",
        "oneOf", "anyOf", "allOf", "not", "if", "then", "else", "items",
        "prefixItems", "uniqueItems", "minItems", "maxItems", "minProperties",
        "maxProperties", "minLength", "maxLength", "pattern", "minimum", "maximum",
    }
    unknown = schema.keys() - keywords
    if unknown:
        raise ValueError(f"unsupported schema keywords: {sorted(unknown)}")
    for key in ("properties", "patternProperties", "$defs"):
        for sub in schema.get(key, {}).values():
            _audit(sub)
    for key in ("oneOf", "anyOf", "allOf", "prefixItems"):
        for sub in schema.get(key, ()):
            _audit(sub)
    for key in ("propertyNames", "additionalProperties", "items", "not", "if", "then", "else"):
        if key in schema:
            _audit(schema[key])


def _pointer(path, key):
    return path + "/" + str(key).replace("~", "~0").replace("/", "~1")


def _number(value):
    return type(value) is int or type(value) is float and math.isfinite(value) or isinstance(value, Decimal) and value.is_finite()


def _is_type(value, kind):
    if kind == "integer":
        if isinstance(value, Decimal):
            return value.is_finite() and value == value.to_integral_value()
        return type(value) is int or type(value) is float and value.is_integer()
    if kind == "number":
        return _number(value)
    return type(value) is {
        "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)
    }[kind]


def _equals(a, b):
    if _number(a) and _number(b):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_equals(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equals(a[key], b[key]) for key in a)
    return a == b


def _branch_error(choices, value, path, root):
    errors = []
    for schema in choices:
        try:
            _check(schema, value, path, root)
        except SchemaError as exc:
            errors.append(exc)
    return errors


def _check(schema, value, path, root):
    if isinstance(schema, bool):
        if not schema:
            raise SchemaError(path, "value is not allowed")
        return
    if "$ref" in schema:
        name, _, pointer = schema["$ref"].partition("#")
        ref_root = _load(name) if name else root
        target = ref_root
        if pointer:
            for key in pointer.removeprefix("/").split("/"):
                target = target[key.replace("~1", "/").replace("~0", "~")]
        _check(target, value, path, ref_root)
    for sub in schema.get("allOf", ()):
        _check(sub, value, path, root)
    for keyword in ("oneOf", "anyOf"):
        if keyword in schema:
            choices = schema[keyword]
            errors = _branch_error(choices, value, path, root)
            successes = len(choices) - len(errors)
            if not successes:
                raise max(errors, key=lambda exc: exc.path.count("/"), default=SchemaError(path, "no schema matched"))
            if keyword == "oneOf" and successes != 1:
                raise SchemaError(path, "more than one schema matched")
    if "not" in schema and not _branch_error((schema["not"],), value, path, root):
        raise SchemaError(path, "value matches a forbidden schema")
    if "if" in schema:
        branch = "else" if _branch_error((schema["if"],), value, path, root) else "then"
        _check(schema.get(branch, True), value, path, root)

    if "type" in schema:
        kinds = schema["type"]
        if not isinstance(kinds, list):
            kinds = [kinds]
        if not any(_is_type(value, kind) for kind in kinds):
            raise SchemaError(path, f"expected {' or '.join(kinds)}")
    if "const" in schema and not _equals(value, schema["const"]):
        raise SchemaError(path, f"expected {schema['const']!r}")
    if "enum" in schema and not any(_equals(value, option) for option in schema["enum"]):
        raise SchemaError(path, "value is outside the allowed set")

    if isinstance(value, dict):
        _size(schema, len(value), "Properties", path)
        properties = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        for key in schema.get("required", ()):
            if key not in value:
                raise SchemaError(_pointer(path, key), "required property is missing")
        for key, item in value.items():
            if not isinstance(key, str):
                raise SchemaError(path, "object keys must be strings")
            child = _pointer(path, key)
            _check(schema.get("propertyNames", True), key, child, root)
            matching = [rule for pattern, rule in patterns.items() if re.search(pattern, key)]
            if key in properties:
                matching.append(properties[key])
            for rule in matching or [schema.get("additionalProperties", True)]:
                _check(rule, item, child, root)
    elif isinstance(value, list):
        _size(schema, len(value), "Items", path)
        prefix = schema.get("prefixItems", ())
        for index, item in enumerate(value):
            rule = prefix[index] if index < len(prefix) else schema.get("items", True)
            _check(rule, item, _pointer(path, index), root)
        if schema.get("uniqueItems"):
            for index, a in enumerate(value):
                if any(_equals(a, b) for b in value[:index]):
                    raise SchemaError(_pointer(path, index), "duplicate array item")
    elif isinstance(value, str):
        _size(schema, len(value), "Length", path)
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise SchemaError(path, "string does not match the required pattern")
    elif _number(value):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(path, f"minimum is {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(path, f"maximum is {schema['maximum']}")
    elif isinstance(value, float):
        raise SchemaError(path, "number must be finite")


def _size(schema, length, suffix, path):
    lower, upper = schema.get("min" + suffix), schema.get("max" + suffix)
    if lower is not None and length < lower:
        raise SchemaError(path, f"minimum {suffix.lower()} is {lower}")
    if upper is not None and length > upper:
        raise SchemaError(path, f"maximum {suffix.lower()} is {upper}")


def _json_value(value, path):
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise SchemaError(path, "unpaired surrogate") from None
    elif type(value) is list:
        for i, item in enumerate(value):
            _json_value(item, _pointer(path, i))
    elif type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise SchemaError(path, "object keys must be strings")
            _json_value(key, path)
            _json_value(item, _pointer(path, key))
    elif value is not None and type(value) is not bool and not _number(value):
        raise SchemaError(path, "expected a finite JSON value")


def validate(schema_id: str, value: object) -> None:
    _json_value(value, "")
    schema = _load(schema_id)
    _check(schema, value, "", schema)


@lru_cache(maxsize=1)
def _action_branches():
    """Compile the discriminator once from the shipped schema."""
    branches = {}
    for branch in _load("action")["oneOf"]:
        opcode = branch["properties"]["type"]["const"]
        branches.setdefault(opcode, []).append(branch)
    return {opcode: group[0] if len(group) == 1 else {"oneOf": group}
            for opcode, group in branches.items()}


def validate_action(value: object, config: Config) -> str | None:
    try:
        if type(value) is not dict or type(value.get("type")) is not str:
            raise SchemaError("/type", "expected action type")
        branch = _action_branches().get(value["type"])
        if branch is None:
            raise SchemaError("/type", "unknown action type")
        _json_value(value, "")
        _check(branch, value, "", _load("action"))
        if value["type"] == "move_to" and "x" in value:
            from deephaul.core.constants import profile
            prof = profile(config.profile)
            for key, size in (("x", prof.width), ("y", prof.height)):
                if value[key] >= size:
                    raise SchemaError("/" + key, f"coordinate must be less than {size}")
    except (SchemaError, ValueError) as exc:
        return str(exc)
    return None


for _file in files(__package__).iterdir():
    if _file.name.endswith(".schema.json"):
        _audit(_load(_file.name))


def validate_phase_result(job: dict, result: dict) -> None:
    """Apply the operation's closed result grammar in the context of its admitted job."""
    validate("phase_job", job)
    validate("phase_result_" + job["operation"], result)
