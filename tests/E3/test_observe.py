from copy import deepcopy
from dataclasses import replace
from importlib.resources import files
import json
import os
import subprocess
import sys

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from deephaul.core import constants as C
from deephaul.core import knowledge as K
from deephaul.core.hashing import canon, obs_hash
from deephaul.core.observe import decode_obs, render
from deephaul.core.wire import enrich_observation, knowledge_view_equal
from deephaul.schemas.validate import validate
from deephaul.testing import fixtures, stub_engine


def test_t8b_recorded_public_views():
    for frame, kv in zip(fixtures.recorded_observations(), fixtures.recorded_views(), strict=True):
        assert knowledge_view_equal(decode_obs(frame), kv)
        if "view" in frame:
            radius = int(frame["view"].split(" r=")[1].split()[0])
            fmt = "ascii_json"
        else:
            radius = max(max(abs(x - kv.rig.x), abs(y - kv.rig.y)) for x, y, *_ in frame["view_tiles"])
            fmt = "json"
        assert render(kv, fmt, radius) == dict(frame, last_receipt=None)
        for other in ("ascii_json", "json"):
            assert knowledge_view_equal(decode_obs(render(kv, other, radius)), kv)


@pytest.mark.parametrize("case", fixtures.corpus("observation"), ids=lambda c: c["id"])
def test_enriched_golden_renderings(case):
    obs = case["input"]
    plain = render(decode_obs(obs), "ascii_json" if "view" in obs else "json")
    assert plain["last_receipt"] is None
    delivered = enrich_observation(plain, obs["last_receipt"])
    assert delivered == obs
    assert obs_hash(delivered) == case["expected"]
    validate("observation", delivered)


def test_all_golden_observation_hashes_across_processes():
    golden = json.loads(files("deephaul.testing").joinpath("fixtures/golden_hashes.json").read_bytes())
    observations = [case["input"] for case in fixtures.corpus("observation")]
    digests = [case["expected"] for case in fixtures.corpus("observation")]
    observations.append(golden["observation"]["value"])
    digests.append(golden["observation"]["digest"])
    script = """
import json, sys
from deephaul.core.hashing import obs_hash
from deephaul.core.observe import decode_obs, render
from deephaul.core.wire import enrich_observation
for obs in json.load(sys.stdin):
    fmt = "ascii_json" if "view" in obs else "json"
    plain = render(decode_obs(obs), fmt)
    print(obs_hash(enrich_observation(plain, obs["last_receipt"])))
"""
    for seed in ("1", "23"):
        actual = subprocess.check_output([sys.executable, "-B", "-c", script], input=canon(observations),
                                         env={**os.environ, "PYTHONHASHSEED": seed})
        assert actual.decode().splitlines() == digests


@pytest.mark.parametrize("variant", ["fog", "full"])
@settings(derandomize=True, max_examples=60, deadline=None)
@given(data=st.data(), tier=st.integers(0, 4), radius=st.integers(0, 6))
def test_t8_counterfactual_hidden_fields(variant, data, tier, radius):
    # A completed scan supplies a nonempty public history. Change the physical
    # maps and hidden rules while preserving that history, including all counts.
    cfg = stub_engine.make_config(profile="tiny-receipt-example", variant=variant, call_cap=30)
    w = fixtures.tiny_world("receipt-example")
    ore = w.ore0.copy()
    ore[41, 7] = 3
    w = replace(w, ore0=ore)
    state = stub_engine.initial_state(w, cfg)
    rig = replace(state.rig, y=40, tiers=(0, 0, 0, 0, tier))
    initial = K.initial_knowledge(state.terrain, state.ore, rig, cfg)
    learned, _ = K.apply_scan(initial, state.terrain, state.ore, state.hazard, rig.x, rig.y,
                              tier, 0, w.noise_key, w.rules.price, w.rules.burn)
    state = replace(state, rig=rig, know=learned, calls=1, tick=C.SCAN_TICKS, scan_index=1)
    original = stub_engine.knowledge_view(state)

    terrain, ore = state.terrain.copy(), state.ore.copy()
    if variant == "fog":
        # Mutate an entire unseen region even if the renderer's radius covers it.
        unknown = learned.terrain_k == 0
        unknown[[0, -1]] = False
        terrain[unknown] = data.draw(st.integers(2, 4))
        ore[unknown] = data.draw(st.integers(1, 6))
    hazard = state.hazard.copy()
    eligible = (terrain >= 2) & (terrain <= 8) & (ore == 0)
    eligible[:4] = False
    hazard[eligible] = data.draw(st.integers(1, 2))

    def within(lows, highs):
        return tuple(data.draw(st.integers(a, b)) for a, b in zip(lows, highs))

    rules = replace(w.rules, price=within(learned.price_lo, learned.price_hi),
                    burn=within(learned.burn_lo, learned.burn_hi),
                    gas_dmg=data.draw(st.integers(*C.GAS_DMG_RANGE)),
                    cave_dmg=data.draw(st.integers(*C.CAVE_DMG_RANGE)),
                    gas_mult_pct=data.draw(st.integers(*C.MULT_RANGE)),
                    cave_mult_pct=data.draw(st.integers(*C.MULT_RANGE)),
                    heat_rate=data.draw(st.integers(*C.HEAT_RATE_RANGE)))
    cf_world = replace(w, terrain0=terrain, ore0=ore, hazard0=hazard, rules=rules,
                       noise_key=data.draw(st.integers(0, (1 << 63) - 1)))
    # Rebuild visibility and assays independently. For the historical scan,
    # the readings delivered previously are fixed by the counterfactual.
    cf_know = K.initial_knowledge(terrain, ore, rig, cfg)
    cf_know, _ = K.apply_scan(cf_know, terrain, ore, hazard, rig.x, rig.y, tier, 0,
                              cf_world.noise_key, rules.price, rules.burn)
    cf_know = replace(cf_know, hz_pos=learned.hz_pos, hz_tot=learned.hz_tot)
    cf_state = replace(state, world=cf_world, terrain=terrain, ore=ore, hazard=hazard, know=cf_know)
    counterfactual = stub_engine.knowledge_view(cf_state)
    assert knowledge_view_equal(original, counterfactual)
    for fmt in ("ascii_json", "json"):
        frame = render(original, fmt, radius)
        assert canon(frame) == canon(render(counterfactual, fmt, radius))
        assert knowledge_view_equal(decode_obs(frame), original)


@pytest.mark.parametrize("profile", ["default", "default-a4", "tiny-straight"])
def test_clipping_and_active_profile_geometry(profile):
    prof = C.profile(profile)
    cfg = stub_engine.make_config(profile=profile, variant="full")
    world = (fixtures.tiny_world("straight") if profile == "tiny-straight"
             else stub_engine.generate_world(1, replace(cfg, profile="default")))
    kv = stub_engine.knowledge_view(stub_engine.initial_state(world, cfg))
    for x, y in [(0, 0), prof.spawn, (prof.width - 1, prof.depot_row), (prof.width // 2, prof.height // 2)]:
        view = replace(kv, rig=replace(kv.rig, x=x, y=y))
        for radius in (0, 1, 5, max(prof.width, prof.height)):
            ascii_obs, json_obs = (render(view, fmt, radius) for fmt in ("ascii_json", "json"))
            assert ascii_obs["status"]["at_base"] == (y == 0 and prof.base_x[0] <= x <= prof.base_x[1])
            assert ascii_obs["status"]["fuel_cap"] == prof.tier_value[0][0]
            xs = range(max(0, x - radius), min(prof.width, x + radius + 1))
            ys = range(max(0, y - radius), min(prof.height, y + radius + 1))
            assert [(vx, vy) for vx, vy, *_ in json_obs["view_tiles"]] == [(vx, vy) for vy in ys for vx in xs]
            lines = ascii_obs["view"].splitlines()
            assert len(lines) == len(ys) + 4 and not ascii_obs["view"].endswith("\n")
            for i, (vx, vy, glyph, _, _, _) in enumerate(json_obs["view_tiles"]):
                line = lines[2 + i // len(xs)]
                assert line[5 + 4 * (i % len(xs))] == ("@" if (vx, vy) == (x, y) else glyph)
            assert knowledge_view_equal(decode_obs(ascii_obs), view)
            assert knowledge_view_equal(decode_obs(json_obs), view)


def test_t8b_large_counts_and_all_status_fields():
    kv = stub_engine.knowledge_view(stub_engine.reset(0, stub_engine.make_config(variant="full")))
    rig = replace(kv.rig, x=16, y=55, tiers=(2, 3, 4, 1, 2), cargo=(1, 2, 3, 4, 5, 6),
                  bits_owned=0b1101, bit_active=3, items=(1, 2, 3, 1))
    terrain, pos, tot = kv.know.terrain_k.copy(), kv.know.hz_pos.copy(), kv.know.hz_tot.copy()
    terrain[54, 14:19] = 4
    pos[54, 14:19] = [0, 0, 32767, 32767, 65535]
    tot[54, 14:19] = [0, 65535, 65535, 65534, 65535]
    know = replace(kv.know, terrain_k=terrain, hz_pos=pos, hz_tot=tot, dmg_seen=(27, 17), heat_rate_seen=8)
    view = replace(kv, rig=rig, know=know, calls=65535, call_cap=65535, sold_surface=(0, 1, 29, 30, 31, 100))
    for fmt in ("ascii_json", "json"):
        obs = render(view, fmt, 2)
        status = obs["status"]
        assert status["bits"] == {"owned": ["stock", "punch", "auger"], "active": "auger"}
        assert status["surface_market_pct"] == dict(zip(C.ORE_GLYPHS, (100, 98, 42, 40, 40, 40)))
        assert status["damage_seen"] == {"gas": 27, "cave": 17} and status["heat_rate_seen"] == 8
        if fmt == "ascii_json":
            assert "054  #-- #-0 #-? #-! #-!" in obs["view"].splitlines()
        restored = decode_obs(obs)
        assert knowledge_view_equal(view, restored)
        for a in (restored.know.terrain_k, restored.know.ore_k, restored.know.hz_pos, restored.know.hz_tot):
            assert not a.flags.writeable


@pytest.fixture(scope="module")
def interior():
    return next(c["input"] for c in fixtures.corpus("observation") if c["id"] == "interior_json")


@pytest.mark.parametrize(("path", "value"), [
    (("ores", 0), [26, 53, "a"]),            # duplicate
    (("ores", 0), [31, 55, "a"]),            # out of order
    (("ores", 0, 0), -1),
    (("ores", 0, 2), ""),
    (("ores", 0), [0, 1, "h"]),              # unknown terrain
    (("hz", 1), [25, 54, 2, 2]),             # duplicate
    (("hz", 1, 1), 120),
    (("hz", 0, 2), 3),                       # positive > total
    (("hz", 0, 2), 0),
    (("hz", 1, 2), True),
    (("scan_tot", "54", 25), 3),             # contradicts hz
    (("scan_tot", "054"), [1] * 32),
    (("scan_tot", "-1"), [1] * 32),
    (("scan_tot", "120"), [1] * 32),
    (("scan_tot", "54"), [1] * 31),
    (("scan_tot", "54"), [0] * 32),
    (("scan_tot", "54", 0), 65536),
    (("scan_tot", "54", 0), False),
    (("scan_tot", "1"), [1] + [0] * 31),    # unknown terrain
    (("known_terrain", 0), "." * 31),
    (("known_terrain", 0), "@" * 32),
    (("status", "depth"), 54),
    (("status", "at_base"), 0),
    (("status", "cargo_mass"), 123),
    (("status", "surface_market_pct", "a"), 99),
    (("status", "cargo_cap"), 229),
    (("status", "armour_pct"), 90),
    (("status", "burn", ":"), [2, 1]),
    (("status", "bits", "active"), "auger"),
    (("status", "bits", "owned"), ["comb", "stock"]),
    (("view_tiles",), []),
    (("view_tiles", 0, 5), 1),
    (("view_tiles", 0, 4), False),
    (("view_tiles", 1), [19, 50, "#", None, 0, 0]),
    (("view",), ""),
])
def test_decode_rejects_inconsistent_frame(interior, path, value):
    obs = deepcopy(interior)
    field = obs
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(ValueError):
        decode_obs(obs)


@pytest.mark.parametrize(("old", "new"), [(" r=5 ", " r=05 "), ("@--", ".--"), ("! majority", "! all")])
def test_decode_rejects_inconsistent_ascii(interior, old, new):
    obs = render(decode_obs(interior), "ascii_json")
    obs["view"] = obs["view"].replace(old, new)
    with pytest.raises(ValueError):
        decode_obs(obs)
