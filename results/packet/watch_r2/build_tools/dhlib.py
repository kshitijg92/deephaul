"""Shared code for the Round 2 replay build (catalog .dhz files and highlight-card replays).

How the existing site catalog was made:
  pilot/make_play_package.py      replay(): logged actions -> engine -> one frame per call; one JSON file per map
                                   json.dumps(dict(seed=str(s), map=i+1, games=...), separators=(",", ":"))
  pilot/make_highlight_package.py the same per game, one JSON file per highlight game
  (outside site build)            .dhz = gzip of that JSON: zlib level 9, memLevel 8, header mtime 0, no file name
                                   == gzip.compress(data, compresslevel=9, mtime=0)

This module re-implements those steps with two deliberate differences:
  * the call log is read through a lexical projection (build_tools/projjson.py): only the keys in FRAME_KEYS are decoded.
    raw, reason, meta.* (reasoning/thinking/usage), journal and notes_written are stepped over, never decoded.
    `notes` is decoded only in legacy mode (the Round 1 byte-identity proof) and by the leak check.
  * in the default (public) mode a frame has no `notes` key at all.
Nothing here calls reveal() or reads state.terrain / state.ore / state.hazard.
"""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # the repo and the deploy folder are read-only: never leave __pycache__ there
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import projjson  # noqa: E402

import os  # noqa: E402
WT = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())  # the repo root
PILOT = Path(os.environ.get("DH_RUNS") or WT / "runs_build" / "pilot")
# The old game site layout (engine/, replays/, highlight_replays/, highlights.json): a scripts/export_site.py output
# folder, or the retired old game site folder. Only the tools that read it need DH_SITE.
SITE = Path(os.environ["DH_SITE"]) if os.environ.get("DH_SITE") else Path("DH_SITE-is-not-set")
PACKET = HERE.parents[1]  # the results packet folder that holds watch_r2/
RULES_VERSION = "dh-0.3"

# ---- what may be decoded from a calls.jsonl row ------------------------------------------------------------------
STATE_KEYS = ("tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome")
FRAME_KEYS = {k: True for k in ("i", "action", "valid", "error") + STATE_KEYS}
LEGACY_KEYS = {**FRAME_KEYS, "notes": True}                 # Round 1 proof only (the deployed files carry notes)
NEVER_DECODED = ("raw", "reason", "meta", "journal", "notes_written", "dt", "ok", "sys_bytes", "user_bytes")

# ---- allow-list for everything that goes into a public frame ------------------------------------------------------
ACTION_TYPES = ("moves", "move_to", "return_to_base", "scan", "sell", "buy", "use", "jettison", "end_run", "switch_bit")
BUY_ITEMS = ("tank", "hull", "hold", "shield", "scanner", "comb", "punch", "auger",
             "fuel_cell", "repair_kit", "charge", "recall", "refuel", "repair")
USE_ITEMS = ("fuel_cell", "repair_kit", "charge", "recall")
BITS = ("stock", "comb", "punch", "auger")
ORES = "hctaqn"
SEQ = re.compile(r"[UDLR]{1,64}")
PLAN_ID = re.compile(r"p-[0-9]{4,5}")
CODE = re.compile(r"[a-z][a-z_0-9]{0,39}")
OUTCOMES = ("running", "arrived", "destroyed", "abandoned", "stranded", "timeout", "invalid_streak", "call_cap")


def _int(v):
    return type(v) is int


def check_action(a):
    """Raise unless `a` is None (rejected reply) or a typed action made only of enum names, UDLR strings,
    plan ids, integers and booleans.  This is the guard that keeps free text out of a replay."""
    if a is None:
        return
    if type(a) is not dict or a.get("type") not in ACTION_TYPES:
        raise ValueError(f"action is not a typed action: keys {sorted(a) if isinstance(a, dict) else type(a).__name__}")
    for k, v in a.items():
        ok = (k == "type"
              or k in ("x", "y", "qty") and _int(v)
              or k in ("confirm", "avoid_flagged") and type(v) is bool
              or k == "seq" and type(v) is str and SEQ.fullmatch(v)
              or k == "item" and v in (BUY_ITEMS if a["type"] == "buy" else USE_ITEMS)
              or k == "bit" and v in BITS
              or k == "dir" and v in ("U", "D", "L", "R")
              or k == "objective" and v in ("fuel", "ticks")
              or k == "plan_id" and type(v) is str and PLAN_ID.fullmatch(v)
              or k == "items" and type(v) is dict and all(o in ORES and len(o) == 1 and _int(n) for o, n in v.items()))
        if not ok:
            raise ValueError(f"action field {k!r} is not allow-listed for type {a['type']!r}")


def check_frame_row(r):
    """Type checks on the decoded log fields (all numbers / enums, no free text)."""
    assert _int(r["i"]) and type(r["valid"]) is bool, "i/valid"
    assert r["error"] is None or (type(r["error"]) is str and CODE.fullmatch(r["error"])), "error is not a code"
    assert _int(r["tick"]) and _int(r["fuel"]) and _int(r["hull"]) and _int(r["credits"]), "numbers"
    assert type(r["pos"]) is list and len(r["pos"]) == 2 and all(_int(v) for v in r["pos"]), "pos"
    assert type(r["cargo"]) is list and len(r["cargo"]) == 6 and all(_int(v) for v in r["cargo"]), "cargo"
    assert type(r["tiers"]) is list and len(r["tiers"]) == 5 and all(_int(v) for v in r["tiers"]), "tiers"
    assert r["outcome"] in OUTCOMES, f"outcome {r['outcome']!r}"
    check_action(r["action"])


def read_calls(path, legacy_notes=False):
    """The call log as a list of rows holding ONLY the frame fields (see module docstring)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = projjson.project(line, LEGACY_KEYS if legacy_notes else FRAME_KEYS)
                check_frame_row(r)
                rows.append(r)
    return rows


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summary_rows(folder):
    """summary.jsonl rows (metadata only: tag, model, effort, seed, outcome, haul, ticks, calls ...) with line numbers."""
    out = []
    with open(PILOT / folder / "summary.jsonl", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                out.append((n, json.loads(line)))
    return out


def summary_row(folder, tag, line=None):
    """The row for a tag: the last one that is not a quota stop (make_highlight_package.summary_row); if the packet
    names a line number it must be that same row."""
    rows = [(n, r) for n, r in summary_rows(folder) if r["tag"] == tag and not str(r["outcome"]).startswith("quota_stop")]
    if not rows:
        raise SystemExit(f"no summary row for {folder}/{tag}")
    n, r = rows[-1]
    if line is not None and n != line:
        raise SystemExit(f"{folder}/{tag}: packet says summary line {line}, the last row for the tag is line {n}")
    return n, r


# ---- the engine ----------------------------------------------------------------------------------------------------
_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        sys.path.insert(0, str(WT))
        from deephaul.core import engine as E     # the same module make_play_package.py imports
        _ENGINE = E
    return _ENGINE


def state_of(st):
    rig = st.rig
    return dict(tick=st.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
                cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=st.outcome)


def replay(folder, tag, seed, summary, legacy=None, redact=None):
    """Re-play one logged game.  Returns dict(frames, haul, outcome, ticks, calls) exactly as make_play_package.replay
    does, checking tick, pos, fuel, hull, credits, cargo, tiers and outcome after every call against the log and the
    final haul / outcome / ticks / calls against the summary row.  Any mismatch aborts.

    legacy=None      public mode: frames carry no notes (the Round 2 deliverable)
    legacy="notes"   Round 1 proof: frames carry notes[:2000] like the deployed files (redact: optional regex sub)
    """
    E = engine()
    rows = read_calls(PILOT / folder / f"{tag}.calls.jsonl", legacy_notes=bool(legacy))
    st = E.reset(int(seed), E.make_config(variant="fog", rules_version=RULES_VERSION))
    frames, bad = [], []
    for r in rows:
        st, _full = E.step(st, r["action"])
        got = state_of(st)
        diff = [k for k in got if r[k] != got[k]]
        if diff:
            bad.append((r["i"], {k: (r[k], got[k]) for k in diff}))
        fr = dict(i=r["i"], action=r["action"], valid=bool(r.get("valid")), error=r.get("error"))
        if legacy:
            note = (r.get("notes") or "")[:2000]
            fr["notes"] = redact(note) if redact else note
        fr.update(got)
        frames.append(fr)
    h = int(E.haul(st))
    want = dict(haul=summary["haul"], outcome=summary["outcome"], ticks=summary["ticks"], calls=summary["calls"])
    have = dict(haul=h, outcome=st.outcome, ticks=st.tick, calls=len(rows))
    if bad or have != want or [f["i"] for f in frames] != list(range(1, len(frames) + 1)):
        raise SystemExit(f"replay mismatch {folder}/{tag}: frames {bad[:3]} final {have} vs summary {want}")
    return dict(frames=frames, haul=h, outcome=st.outcome, ticks=st.tick, calls=len(rows))


# ---- serialisation (byte-for-byte the existing writers) ------------------------------------------------------------
def compact(obj):
    return json.dumps(obj, separators=(",", ":")).encode("ascii")     # ensure_ascii default, no trailing newline


def dhz(data):
    return gzip.compress(data, compresslevel=9, mtime=0)


def map_file(seed, map_no, games):
    return compact(dict(seed=str(seed), map=map_no, games=games))
