"""Selective JSON projection: decode ONLY the object fields asked for.

Every other value (hidden reasoning, raw replies, prompts, advice ...) is skipped
lexically: its bytes are stepped over by a tokenizer and are never decoded into a
Python string, never stored, never printed.  Adapted from the repo's own
results/site_data/export_site_data.py (projected_json), plus a
keys-only walker used to audit which fields a log has without reading them.
"""
import json
import re

STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
PUNCT = re.compile(r'["\[\]{}]')
DECODER = json.JSONDecoder()


def _ws(s, i):
    n = len(s)
    while i < n and s[i] in ' \t\r\n':
        i += 1
    return i


def _skip(s, i):
    """Step over one JSON value starting at s[i] without decoding it."""
    c = s[i]
    if c == '"':
        return STRING.match(s, i).end()
    if c in '[{':
        depth, i = 1, i + 1
        while depth:
            m = PUNCT.search(s, i)
            if m is None:
                raise ValueError('unterminated JSON container')
            t, i = m.group(), m.end()
            if t == '"':
                i = STRING.match(s, m.start()).end()
            else:
                depth += 1 if t in '[{' else -1
        return i
    n = len(s)
    while i < n and s[i] not in ',]} \r\n\t':
        i += 1
    return i


def _obj(s, i, wanted, keys=None, prefix=''):
    i = _ws(s, i)
    if s[i] != '{':
        return None, _skip(s, i)
    out, i = {}, _ws(s, i + 1)
    while s[i] != '}':
        key, i = DECODER.raw_decode(s, i)          # object KEYS are decoded; values only if wanted
        i = _ws(s, i)
        if s[i] != ':':
            raise ValueError('expected colon')
        i = _ws(s, i + 1)
        if keys is not None:
            keys.add(prefix + key)
        spec = wanted.get(key) if wanted else None
        if spec is True:
            out[key], i = DECODER.raw_decode(s, i)
        elif isinstance(spec, dict) or (keys is not None and s[i] == '{'):
            out[key], i = _obj(s, i, spec if isinstance(spec, dict) else {}, keys, prefix + key + '.')
        else:
            i = _skip(s, i)
        i = _ws(s, i)
        if s[i] == ',':
            i = _ws(s, i + 1)
        elif s[i] != '}':
            raise ValueError('expected comma')
    return out, i + 1


def project(line, fields):
    """Return {field: value} for the requested (possibly nested) fields only."""
    return _obj(line, 0, fields)[0]


def key_paths(line):
    """Return the set of dotted key paths of nested objects; NO value is decoded."""
    keys = set()
    _obj(line, 0, {}, keys)
    return keys
