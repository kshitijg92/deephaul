"""Candidate E-005 edits for C0 review, applied BEFORE knowledge and prefix replay.

Each row gives the absolute tick/call budgets, rig field replacements, and
the rows already excavated in the rig's column in the proposed checkpoint.
The world, prices, sale counters, prefix and other descriptor fields come from C0.
"""
from dataclasses import asdict
import json
from pathlib import Path

from deephaul.core import engine
from deephaul.core.constants import profile
from deephaul.core.hashing import state_record
from deephaul.testing.fixtures import materialize, tiny_world

DATA = Path(__file__).resolve().parents[2] / "deephaul/testing/fixtures"
# The integer budgets refer to the whole episode, including any opening prefix.
EDITS = {
    "straight": (5, 1, {}, ()),
    "surface": (6, 1, {"x": 0, "credits": 0}, ()),
    "two-columns": (7, 1, {}, ()),
    "dig-one": (6, 1, {}, ()),
    "single-pickup": (7, 1, {}, ()),
    "two-pickups": (8, 1, {}, ()),
    "sell-rounding": (8, 2, {"cargo": (6, 0, 0, 0, 0, 0), "credits": 0}, (3,)),
    "lift-80": (9, 2, {"credits": 0}, ()),
    "partial-sale": (8, 2, {"credits": 0}, (4,)),
    "depot-cargo": (8, 2, {}, (3,)),
    "base-switch": (8, 2, {}, ()),
    "upgrade": (8, 2, {"tiers": (0, 0, 3, 0, 0), "cargo": (0, 0, 0, 0, 0, 9),
                        "credits": 16}, (4,)),
    "shield-two": (7, 2, {"tiers": (0, 0, 0, 1, 0), "credits": 10}, (2, 3, 4)),
    "gas-odd": (5, 2, {}, ()),
    "cave-stop": (6, 2, {"y": 3}, (3,)),
    "fuel-upper": (9, 2, {"credits": 2}, (3,)),
    "late-upgrades": (10, 3, {"tiers": (0, 0, 3, 0, 0), "credits": 16,
                               "bits_owned": 3, "bit_active": 1}, ()),
    "lift-400": (6, 1, {"y": 5}, (5,)),
    "saturation": (10, 1, {"cargo": (2, 0, 1, 0, 0, 0), "bits_owned": 3, "bit_active": 1}, ()),
    "retained-cargo": (6, 2, {"y": 5}, (5,)),
    "charge-gap": (8, 2, {"items": (0, 0, 1, 0)}, ()),
    "elective-recall": (33, 2, {"x": 2, "y": 8, "fuel": 9}, (8,)),
    "owned-bits": (9, 1, {"y": 4}, (4,)),
    "armour": (11, 2, {"y": 3, "tiers": (0, 1, 0, 0, 0), "hull": 45}, (3,)),
    "hot-kit": (12, 2, {}, ()),
    "hot-recall": (20, 1, {"fuel": 17}, (8,)),
    "tight-fuel": (6, 2, {"y": 5, "items": (1, 0, 0, 0)}, (5,)),
    "gas-interrupt": (9, 2, {"y": 3}, (3, 5, 6)),
    "cave-fall": (10, 2, {"y": 3, "hull": 65, "tiers": (0, 2, 0, 0, 0)}, (3,)),
    "ore-subsets": (6, 2, {"y": 5, "cargo": (2, 1, 1, 0, 0, 0)}, (5,)),
    "scanner-assay": (9, 2, {"y": 6, "fuel": 8, "tiers": (0, 0, 0, 0, 1)}, (6,)),
    "return-from-core": (6, 1, {"bits_owned": 5, "bit_active": 2, "fuel": 45,
                                "tiers": (1, 0, 0, 2, 0)}, (8,)),
    "spent-fuel": (17, 1, {}, ()),
    "damaged-hull": (18, 2, {"y": 3, "tiers": (0, 2, 0, 0, 0), "hull": 24}, (3, 5, 7)),
    "excavated": (20, 2, {}, (4,)),
    "cargo-aboard": (20, 1, {}, (5, 8)),
    "consumed-gas": (19, 1, {}, ()),
    "mid-episode-cash": (22, 1, {}, ()),
    "switched-bit": (23, 1, {}, (5, 8)),
    "hot-checkpoint": (25, 2, {}, ()),
}


def descriptors():
    cases = json.loads((DATA / "tiny_cases.json").read_bytes())["cases"]
    assert list(EDITS) == [case["name"] for case in cases]
    for case in cases:
        ticks, calls, rig_edits, cleared = EDITS[case["name"]]
        case["config"].update(tick_budget=ticks, call_cap=calls)
        if rig_edits:
            config = engine.make_config(profile=case["config"]["profile"])
            rig = case["rig"] or asdict(engine.initial_state(tiny_world(case["world"]), config).rig)
            case["rig"] = rig | rig_edits
        if case["name"] == "late-upgrades":
            case["prefix"] = [{"type": "buy", "item": "hold"}, {"type": "moves", "seq": "DDDD"}]
        if cleared:
            world = tiny_world(case["world"])
            x = (case["rig"] or {}).get("x", profile(case["config"]["profile"]).spawn[0])
            for field in ("terrain", "ore", "hazard"):
                array = case[field] or state_record(getattr(world, field + "0"))
                for row in cleared:
                    array["values"][row * array["shape"][1] + x] = int(field == "terrain")
                case[field] = array
        yield case


def openings():
    return [(case["name"], materialize(case, backend=engine)) for case in descriptors()]
