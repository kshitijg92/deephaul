"""Regenerate the derived fields of deephaul/baselines/frp_public_prior.json.

The prior was hand-written by the B3 builder; no script produced it. Its derived fields are:

- rules_sha256: sha256 of docs/RULES.md;
- rules_manifest: a copy of docs/rules_manifest.json;
- kernel.source_sha256: sha256 of the vendored deephaul/planners/a/trip_kernel.py;
- terrain_surrogate.beta: the fit of tests/B3/fit_terrain.py (dev 0-63). _strata and BAND_MIX are
  unchanged since that fit, so it is kept frozen and not refitted here;
- province and sealed_ore (R2c): read from the RULES.md paragraph "Provinces and sealed ore" and
  the published VEIN_SPEC / SCATTER_PERMILLE only (the FRP uses only
  what RULES.md publishes). Facts the generator uses but RULES.md does not state are printed as
  differences and not used. dh_api does not export these names (they are not in
  docs/rules_manifest.json), so the FRP reads them from this file at run time.

Usage: python tests/B3/regen_public_prior.py [--check]
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from deephaul.core import constants as C  # noqa: E402

PRIOR = ROOT / "deephaul/baselines/frp_public_prior.json"
PROVINCE_HEADING = "## Provinces and sealed ore"


def _province_line(rules_text):
    lines = rules_text.splitlines()
    heading = next(i for i, line in enumerate(lines) if line.startswith(PROVINCE_HEADING))
    return heading + 2, lines[heading + 1]  # one-based line number of the paragraph


def _jsonable(value):
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    return value


def _search(pattern, text, number):
    match = re.search(pattern, text)
    if not match:
        raise SystemExit(f"RULES.md line {number} no longer matches {pattern!r}")
    return match


def province_entry(rules_text):
    """The vent province from the published text alone (RULES.md 'Provinces and sealed ore').

    The dense bands are the published VEIN_SPEC and SCATTER_PERMILLE (RULES 'Public world
    structure', also in dh_api). The paragraph gives the vent probability, the lean lode size, the
    removal of every core vein and of core scatter, and one all-Halvine seam vein by rows, count
    and size. It gives no minimum spine distance or centre column offset for the seam, so both
    are 0: no constraint beyond the general vein placement rules (solid, inside the rows, outside
    earlier blobs and their borders). The ring rule (RULES 'Eligible tiles ... of a lode blob ...
    Shelf rings ...') rings lode and shelf blobs only; the FRP follows it.
    """
    number, text = _province_line(rules_text)
    permille = int(_search(r"vent with probability (\d+) per thousand", text, number)[1])
    lode_size = tuple(map(int, _search(r"replaces the lode veins' size with \((\d+), (\d+)\) tiles", text, number).groups()))
    _search(r"has no core veins and no core scatter", text, number)
    seam = _search(r"adds one vent seam vein in rows (\d+)\D(\d+) of size \((\d+), (\d+)\) that is all (\w+)", text, number)
    ore_id = 1 + C.ORE_NAMES.index(seam[5])
    counts = _search(r"ore counts lie in \((\d+), (\d+)\) on dense maps and \((\d+), (\d+)\) on vent maps, "
                     r"with at least (\d+) and (\d+) lode ore", text, number)
    vent_spec = []
    for name, rows, count, size, mix, dist, offset in C.VEIN_SPEC:
        if "core" in name:
            continue  # "no core veins"
        vent_spec.append((name, rows, count, lode_size if name == "lode" else size, mix, dist, offset))
    vent_spec.append(("vent seam", (int(seam[1]), int(seam[2])), 1, (int(seam[3]), int(seam[4])),
                      ((ore_id, 1000),), 0, 0))
    bands = [name for name, _, _ in C.DEFAULT.bands]
    scatter = tuple(0 if name == "core" else rate for name, rate in zip(bands, C.SCATTER_PERMILLE))
    entry = {
        "rules_line": number,
        "facts": ("Each map draws a hidden province, vent with vent_permille per thousand, otherwise dense. "
                  "Dense maps use RULES VEIN_SPEC and SCATTER_PERMILLE. Vent maps use vent_spec (crust and shelf as "
                  "dense, lode size replaced, no core veins, one all-Halvine vent seam) and vent_scatter_permille "
                  "(no core scatter). Every number is read from the RULES.md text."),
        "vent_permille": permille,
        "vent_spec": _jsonable(tuple(vent_spec)),
        "vent_scatter_permille": _jsonable(scatter),
        "ore_count": {"dense": [int(counts[1]), int(counts[2])], "vent": [int(counts[3]), int(counts[4])]},
        "lode_ore_min": {"dense": int(counts[5]), "vent": int(counts[6])},
        "not_published": {
            "vent_seam_spine_distance": 0,
            "vent_seam_centre_offset": 0,
            "note": ("RULES.md gives no minimum spine distance or centre column offset for the vent seam. "
                     "0 means no constraint beyond the general vein placement rules (least informative). "
                     "The seam is appended after the lode; its rows do not interact with earlier blobs."),
        },
        "rings": ("RULES rings lode blobs (lode rate) and shelf blobs (half rate) only. Core veins and the vent "
                  "seam get no ring, although the generator rings them at the lode rate (unpublished; not used)."),
        "validation": ("The ore-count and lode-ore predicates are not modelled. On dev seeds "
                       "17,000,000-17,000,399 the generator rejected 0 attempts for any reason."),
        "reproduction": "tests/B3/regen_public_prior.py",
    }
    return entry


def generator_differences(entry):
    """Where the published-rules prior differs from deephaul/core (reported, not used)."""
    diffs = []
    for mine, theirs in zip(entry["vent_spec"], _jsonable(C.VEIN_SPEC_VENT)):
        for field, a, b in zip(("name", "rows", "count", "size", "mix", "spine distance", "centre offset"), mine, theirs):
            if a != b:
                diffs.append(f"{mine[0]} {field}: prior {a}, generator {b}")
    if entry["vent_permille"] != C.PROVINCE_VENT_PERMILLE:
        diffs.append("vent permille")
    if tuple(entry["vent_scatter_permille"]) != C.SCATTER_PERMILLE_VENT:
        diffs.append("vent scatter")
    diffs.append("rings: prior shelf and lode only; generator also rings core veins and the seam (veins >= 7)")
    return diffs


def sealed_entry(rules_text):
    number, text = _province_line(rules_text)
    phrase = "a dig into an ore tile in a heat row needs shield tier at least that row's heat level"
    if phrase not in text or "heat_lock" not in text:
        raise SystemExit(f"RULES.md line {number} does not publish the seal")
    return {
        "rules_line": number,
        "rule": "Ore at row y is sealed when heat_level(y) > shield tier; entering it is refused with heat_lock.",
        "uses": ("frp_model.Model.move, Model.stranded, safe_prefix and every rollout cost grid treat known "
                 "sealed ore as impassable; the vendored trip_kernel applies the same rule."),
    }


def regenerate(prior):
    rules = (ROOT / "docs/RULES.md").read_bytes()
    text = rules.decode("utf-8")
    out = dict(prior)
    out["rules_sha256"] = sha256(rules).hexdigest()
    out["rules_manifest"] = json.loads((ROOT / "docs/rules_manifest.json").read_bytes())
    out["kernel"] = dict(prior["kernel"],
                         source_sha256=sha256((ROOT / "deephaul/planners/a/trip_kernel.py").read_bytes()).hexdigest())
    out["province"] = province_entry(text)
    out["sealed_ore"] = sealed_entry(text)
    return out


def main(argv):
    prior = json.loads(PRIOR.read_bytes())
    fresh = regenerate(prior)
    for line in generator_differences(fresh["province"]):
        print("differs from the generator (unpublished, not used):", line)
    if "--check" in argv:
        if fresh != prior:
            stale = sorted(k for k in fresh if fresh[k] != prior.get(k))
            raise SystemExit(f"frp_public_prior.json is stale: {stale}")
        print("frp_public_prior.json is current")
        return
    PRIOR.write_text(json.dumps(fresh, indent=2) + "\n", encoding="utf-8")
    print("wrote", PRIOR)


if __name__ == "__main__":
    main(sys.argv[1:])
