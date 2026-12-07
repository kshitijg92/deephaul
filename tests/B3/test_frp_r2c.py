"""R2c port checks on dev seeds 17,000,000-17,000,999: the heat_lock seal against the engine, and
province-aware proposals under seam, core-vein and lode-band evidence.

The evidence tests print the proposal acceptance rate and the chance that a rebuild's 8 geometry
attempts all fail; those rates are reported in docs/history/FRP_R2C.md, not bounded here.
Run: pytest -s tests/B3/test_frp_r2c.py"""
from dataclasses import replace

import numpy as np
import pytest

from deephaul.core import engine, physics
from deephaul.core.types import Rig

DEV0 = 17_000_000
BETA = 0.6219851147417046


def first_map(vent, start=DEV0):
    cfg = engine.make_config(variant="fog")
    for seed in range(start, DEV0 + 1000):
        world = engine.generate_world(seed, cfg)
        if (int(world.vein_id0.max()) == 13) == vent:
            return seed, world
    raise AssertionError("no such dev map")


def seam_site(world):
    """The topmost filled seam tile and a rig cell directly above it."""
    tiles = np.argwhere((world.vein_id0 == 13) & (world.ore0 > 0))
    y, x = map(int, min(tiles.tolist()))
    return x, y


def seal_state(world, shield, *, fuel=300, boxed=False):
    x, y = seam_site(world)
    terrain, ore = world.terrain0.copy(), world.ore0.copy()
    terrain[y - 1, x], ore[y - 1, x] = 1, 0
    if boxed:  # every other neighbour is keel: the sealed tile is the only possible move
        for nx, ny in ((x - 1, y - 1), (x + 1, y - 1), (x, y - 2)):
            if 0 <= nx < terrain.shape[1]:
                terrain[ny, nx], ore[ny, nx] = 9, 0
    rig = Rig(x, y - 1, fuel, 100, 0, (0,) * 6, (0, 0, 0, shield, 0), 1, 0, (0,) * 4)
    return engine.initial_state(world, engine.make_config(variant="fog"), rig=rig, terrain=terrain, ore=ore)


def frp_view_model(frp, state):
    from dh_api.obs import decode_obs
    view = decode_obs(engine.observe(state))
    w = state.world.rules
    scn = frp.kernel.Scenario("default", state.terrain, state.ore, state.hazard, w.price, w.burn,
                              w.gas_dmg, w.cave_dmg, w.heat_rate)
    return view, frp.model.Model(scn, frp.model.rig_state(view, "macro"))


@pytest.mark.parametrize("shield", [2, 3])
def test_seal_matches_engine(frp, shield):
    _, world = first_map(True)
    state = seal_state(world, shield)
    x, y = state.rig.x, state.rig.y + 1
    assert state.know.ore_k[y, x] == 1 and frp.rules.heat_level(y, frp.rules.profile("default")) == 3
    after, reply = engine.step(state, {"type": "moves", "seq": "D"})
    view, model = frp_view_model(frp, state)
    result = model.step({"type": "moves", "seq": "D"})
    prefix = frp.model.safe_prefix(view, "D")
    if shield < 3:
        assert reply["interrupted"] == "heat_lock" and reply["executed"] == 0 and after.rig == state.rig
        assert result.interrupted == "heat_lock" and result.executed == 0 and model.rig == view.rig
        assert prefix == ""
    else:
        assert reply["interrupted"] is None and after.rig.cargo[0] == 1
        assert result.interrupted is None and model.rig.cargo[0] == 1
        assert prefix == "D"
    assert frp.model.sealed_grid(view.know.ore_k, shield, frp.rules.profile("default"))[y, x] == (shield < 3)


@pytest.mark.parametrize("shield", [2, 3])
def test_stranded_matches_engine(frp, shield):
    """Boxed in beside sealed ore with too little fuel to dig: the engine does not count the sealed
    tile as a candidate move (not stranded at shield 2); at shield 3 it is one, unaffordable."""
    _, world = first_map(True)
    state = seal_state(world, shield, fuel=1, boxed=True)
    _, model = frp_view_model(frp, state)
    assert physics.stranded(state) == (shield >= 3)
    assert model.stranded() == physics.stranded(state)


def proposals(frp, world, known, n, q=None):
    p = frp.rules.profile("default")
    terrain = np.where(known, world.terrain0, 0).astype(np.uint8)
    ore = np.where(known, world.ore0, 0).astype(np.uint8)
    sampler = frp.sampler.Sampler(terrain, ore, p, BETA)
    if q is not None:
        sampler.q_vent = q
    rng = np.random.default_rng(11)
    draws = [sampler.draw(rng) for _ in range(n)]
    good = [g for g in draws if g is not None]
    for g in good:
        assert (g.terrain[known] == world.terrain0[known]).all() and (g.ore[known] == world.ore0[known]).all()
    return sampler, good, len(good) / n


def rows_known(shape, *bands):
    known = np.zeros(shape, bool)
    known[0:4] = True
    for lo, hi in bands:
        known[lo:hi + 1] = True
    return known


def weighted_vent(good):
    logs = np.array([g.log_weight for g in good])
    w = np.exp(logs - logs.max())
    return float(np.dot(w, [g.vent for g in good]) / w.sum()), float(w.sum() ** 2 / np.sum(w ** 2))


def test_seam_evidence_forces_vent(frp):
    _, world = first_map(True)
    sampler, good, rate = proposals(frp, world, rows_known(world.terrain0.shape, (76, 83)), 200)
    print(f"\nseam rows 76-83 revealed: acceptance {rate:.2f}, P(8 attempts all fail) {(1 - rate) ** 8:.3f}")
    assert sampler.forced == 1 and good and all(g.vent == 1 for g in good)


def test_core_vein_evidence_forces_dense(frp):
    _, world = first_map(False)
    sampler, good, rate = proposals(frp, world, rows_known(world.terrain0.shape, (84, 95)), 200)
    print(f"\nupper core rows 84-95 revealed: acceptance {rate:.2f}, P(8 attempts all fail) {(1 - rate) ** 8:.3f}")
    assert sampler.forced == 0 and good and all(g.vent == 0 for g in good)


@pytest.mark.parametrize("vent", [True, False])
def test_lode_band_evidence_weights_province(frp, vent):
    """Lode rows are open to both provinces; the importance weights must still tell them apart."""
    _, world = first_map(vent)
    sampler, good, rate = proposals(frp, world, rows_known(world.terrain0.shape, (44, 71)), 300, q=0.5)
    share, ess = weighted_vent(good)
    print(f"\nlode rows 44-71 revealed on a {'vent' if vent else 'dense'} map: acceptance {rate:.2f}, "
          f"proposed vent {np.mean([g.vent for g in good]):.2f}, weighted P(vent) {share:.3f}, ESS {ess:.1f}")
    assert sampler.forced is None
    assert share > 0.95 if vent else share < 0.05
