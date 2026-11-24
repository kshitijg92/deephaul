"""Regenerate the derived fields of deephaul/baselines/frp_public_prior.json.

The prior was hand-written by the B3 builder; no script produced it. Its derived fields are:

- rules_sha256: sha256 of docs/RULES.md;
- rules_manifest: a copy of docs/rules_manifest.json;
- kernel.source_sha256: sha256 of the vendored deephaul/planners/a/trip_kernel.py;
- terrain_surrogate.beta: the fit of tests/B3/fit_terrain.py (dev 0-63). _strata and BAND_MIX are
  unchanged since that fit, so it is kept frozen and not refitted here;
- province and sealed_ore (R2c): the generator's vent-province constants, transcribed from
  deephaul/core/constants.py and cross-checked against the RULES.md paragraph that publishes them.
  dh_api does not export these names (they are not in docs/rules_manifest.json), so the FRP reads
  them from this file at run time.

Usage: python tests/B3/regen_public_prior.py [--check]
"""
from hashlib import sha256
import json
from pathlib import Path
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


def province_entry(rules_text):
    number, text = _province_line(rules_text)
    lode = next(row for row in C.VEIN_SPEC_VENT if row[0] == "lode")
    seam = C.VEIN_SPEC_VENT[-1]
    dense_names = [row[0] for row in C.VEIN_SPEC]
    vent_names = [row[0] for row in C.VEIN_SPEC_VENT]
    removed = [n for n in dense_names if n not in vent_names]
    halvine = C.ORE_NAMES[0] if hasattr(C, "ORE_NAMES") else "Halvine"
    published = {
        f"vent with probability {C.PROVINCE_VENT_PERMILLE} per thousand": True,
        f"size with ({lode[3][0]}, {lode[3][1]}) tiles": True,
        f"rows {seam[1][0]}–{seam[1][1]} of size ({seam[3][0]}, {seam[3][1]})": True,
        f"all {halvine}": seam[4] == ((1, 1000),),
        f"({C.ORE_COUNT_RANGE[0]}, {C.ORE_COUNT_RANGE[1]}) on dense maps": True,
        f"({C.ORE_COUNT_RANGE_VENT[0]}, {C.ORE_COUNT_RANGE_VENT[1]}) on vent maps": True,
        f"at least {C.LODE_ORE_MIN} and {C.LODE_ORE_MIN_VENT} lode ore": True,
        "no core veins and no core scatter": removed == ["upper core", "lower core"]
        and C.SCATTER_PERMILLE_VENT == C.SCATTER_PERMILLE[:4] + (0,),
    }
    missing = [phrase for phrase, ok in published.items() if not ok or phrase not in text]
    if missing:
        raise SystemExit(f"RULES.md line {number} does not publish: {missing}")
    if C.VEIN_SPEC_VENT[:2] != C.VEIN_SPEC[:2] or lode[1:3] + lode[4:] != C.VEIN_SPEC[2][1:3] + C.VEIN_SPEC[2][4:]:
        raise SystemExit("vent spec differs from the dense spec beyond what RULES.md states")
    return {
        "rules_line": number,
        "facts": ("Each map draws a hidden province, vent with vent_permille per thousand, otherwise dense. "
                  "Dense maps use RULES VEIN_SPEC and SCATTER_PERMILLE. Vent maps use vent_spec (crust and shelf as "
                  "dense, lode size replaced, no core veins, one Halvine vent seam appended after the lode) and "
                  "vent_scatter_permille (no core scatter). Ring replacement treats every blob after the shelf, "
                  "including core veins and the seam, as a lode blob, as the generator does."),
        "vent_permille": C.PROVINCE_VENT_PERMILLE,
        "vent_spec": _jsonable(C.VEIN_SPEC_VENT),
        "vent_scatter_permille": _jsonable(C.SCATTER_PERMILLE_VENT),
        "ore_count": {"dense": _jsonable(C.ORE_COUNT_RANGE), "vent": _jsonable(C.ORE_COUNT_RANGE_VENT)},
        "lode_ore_min": {"dense": C.LODE_ORE_MIN, "vent": C.LODE_ORE_MIN_VENT},
        "unpublished": {
            "vent_seam_spine_distance": seam[5],
            "vent_seam_centre_offset": seam[6],
            "core_and_seam_rings": "lode rate",
            "note": ("RULES.md gives the seam's rows, count, size and type but not its minimum spine distance "
                     "or centre column offset, and its ring sentence names only lode blobs. These three facts "
                     "are taken from deephaul/core (VEIN_SPEC_VENT, _hazards: veins >= 7) and are general "
                     "rules, not per-map information."),
        },
        "validation": ("The ore-count and lode-ore predicates are not modelled. On dev seeds "
                       "17,000,000-17,000,399 the generator rejected 0 attempts for any reason."),
        "reproduction": "tests/B3/regen_public_prior.py",
    }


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
