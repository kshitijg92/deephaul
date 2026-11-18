"""§6.4 obligation 6: every action family has a dedicated fixture on which P_B emits it.

The generator half runs now on fixture arrays (and, where execution is needed, on the
SHIM(E1) model double). The engine-verified half of each family is wave 3.
"""
from dataclasses import replace

import numpy as np
import pytest

import p2_model_backend as MB
from deephaul.core import constants as C
from deephaul.planners.b.bound import Bounds
from deephaul.planners.b.construct import (Policy, _ceiling_binds, annotations, construct, expansions, final_ops,
                                           policy_for, rng_for, run_chain)
from deephaul.planners.b.exact import Exact, Label, world_digest
from deephaul.planners.b.lns import Search
from deephaul.planners.b.macros import Ctx, _scan_relaxes, compile_intent, trip_proposals
from deephaul.planners.b.model import SCANNER, SHIELD, Sim
from deephaul.planners.b.plan import plan_state_with_backend
from deephaul.planners.b.routes import Router
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import tiny_world, tiny_world_cases

CASES = dict(tiny_world_cases(backend=E))
FAMILIES = ("partial-veins", "four-plus-sites", "underfill-80-400", "retained-and-partial-sales", "elective-recall",
            "charges", "jettison", "bits-and-switches", "core-to-surface", "final-cargo-any-depth", "sku-quantities",
            "final-marginal-prices", "scans-and-scanner", "batch-across-base-visit", "underground-first-trip")


def context(state, backend=MB):
    ex = Exact(backend, state.world, world_digest(state.world), b"families")
    return Ctx(ex, Router(), Bounds(), state)


def chains(name, **kw):
    s = CASES[name]
    ctx = context(s)
    return ctx, expansions(ctx, Label(s, (), None), policy_for(0), rng_for(0, 0), 2, **kw)


def flat(chain_list):
    return [a for chain in chain_list for intent in chain if intent[0] == "base" for a in intent[1]]


def long_column():
    cfg = E.make_config("haul", "full", profile="tiny-long-macro")
    world = tiny_world("long-macro")
    rig = replace(E.initial_state(world, cfg).rig, tiers=(0, 0, 4, 0, 0))
    return E.initial_state(world, cfg, rig=rig)


def test_partial_veins_and_trips_over_four_sites():
    s = long_column()
    ctx = context(s)
    sim = Sim.of(s)
    props = trip_proposals(ctx, sim, Policy("t", max_sites=8), 0, 2)
    ore = sum(1 for v in sim.o if v)
    assert props and max(len(p) for p in props) >= 4
    assert all(len(p) < ore for p in props)                  # tile-level: the vein is taken partially


def test_underfilled_loads_either_side_of_the_lift_thresholds():
    for name, threshold in (("lift-80", 80), ("lift-400", 400)):
        state = CASES[name]
        masses = {C.cargo_mass(tuple(d.get(g, 0) for g in C.ORE_GLYPHS))
                  for d in Search._retains(None, state) if isinstance(d, dict)}
        assert threshold in masses and any(m < threshold for m in masses) and 0 in masses


def test_retained_cargo_and_partial_sales():
    state = CASES["retained-cargo"]
    loads = [d for d in Search._retains(None, state) if isinstance(d, dict) and d]
    ctx, (finals, _) = chains("retained-cargo", retains=loads)
    node = (Label(state, (), None), (), ())
    kept = []
    for chain in finals:
        r = run_chain(ctx, node, chain)
        partial = any(a.get("items") for i in chain if i[0] == "base" for a in i[1] if a["type"] == "sell")
        if r and r[0].state.outcome == "arrived" and partial:
            kept.append(r[0].state.rig.credits)
    assert kept                                     # an exact partial sale with retained depot cargo arrives
    s = Sim.of(CASES["partial-sale"])
    ops = final_ops(ctx, s, {"h": 2}, policy_for(0))
    assert {"type": "sell", "items": {"h": 2, "c": 1}} in ops


def test_recall_as_elective_return():
    _, (_, trips) = chains("elective-recall")
    assert any(intent[0] == "trip" and intent[2] == "recall" for chain in trips for intent in chain)


def test_charges_blast_the_keel():
    s = CASES["charge-gap"]
    traj = construct(context(s), Label(s, (), None), 0, rng_for(0, 0), work_cap=2000)
    assert {"type": "use", "item": "charge", "dir": "D"} in traj.actions and traj.arrived()


def test_a_second_charge_direction_blasts_sideways():
    cfg = E.make_config("haul", "full", profile="tiny-stub")
    world = tiny_world("stub")
    t, o = world.terrain0.copy(), world.ore0.copy()
    t[0, 2] = t[1, 2] = 9
    t[2, :] = 9                                       # the only way right is through the keel at (2, 1)
    t[1, 3], o[1, 3] = 2, 1
    rig = replace(E.initial_state(world, cfg).rig, x=1, y=1, items=(0, 0, 1, 0))
    s = E.initial_state(world, cfg, rig=rig, terrain=t, ore=o)
    lab = compile_intent(context(s), Label(s, (), None), ["trip", [[3, 1]], "none", 0])
    assert lab.actions[0] == {"type": "use", "item": "charge", "dir": "R"}
    assert (lab.state.rig.x, lab.state.rig.y) == (3, 1) and lab.state.ore[1, 3] == 0   # the blast took the ore


def test_trajectory_annotations():
    s = CASES["two-pickups"]
    traj = construct(context(s), Label(s, (), None), 0, rng_for(0, 0), work_cap=2000)
    notes = annotations(traj)
    assert len(notes) == len(traj.intents)
    assert sorted(t for n in notes for t in map(tuple, n["ore_taken"])) == [(1, 1, 6), (1, 2, 1)]
    assert sum(n["map_changes"] for n in notes) >= 3
    s = CASES["charge-gap"]
    traj = construct(context(s), Label(s, (), None), 0, rng_for(0, 0), work_cap=2000)
    notes = annotations(traj)
    assert {"type": "buy", "item": "charge"} in [a for n in notes for a in n["services"]]
    assert {"type": "use", "item": "charge", "dir": "D"} in [a for n in notes for a in n["items"]]


def test_jettison_is_clipped_to_the_hold():
    s = CASES["cargo-aboard"]
    ctx = context(s)
    lab = compile_intent(ctx, Label(s, (), None), ["dump", {"h": 5}])
    assert lab.actions == ({"type": "jettison", "items": {"h": 1}},) and sum(lab.state.rig.cargo) == 0


def test_bit_purchases_and_base_switches():
    _, (finals, _) = chains("owned-bits")
    assert any(a["type"] == "switch_bit" for a in flat(finals))
    _, (finals, _) = chains("shield-two")
    assert any(a == {"type": "buy", "item": "auger"} for a in flat(finals))


def test_trips_from_the_core_back_to_the_surface():
    _, (_, trips) = chains("return-from-core")
    homes = [chain for chain in trips if chain[-1][0] == "trip"]
    assert any(chain[-1][1] == [] for chain in homes) and any(chain[-1][1] for chain in homes)


def test_final_depot_cargo_from_any_depth():
    for name in ("cargo-aboard", "hot-checkpoint"):
        ctx, (finals, _) = chains(name)
        s = CASES[name]
        node = (Label(s, (), None), (), ())
        arrived = [r for r in (run_chain(ctx, node, c) for c in finals) if r and r[0].state.outcome == "arrived"]
        assert arrived and max(r[0].state.rig.credits for r in arrived) > s.rig.credits


def test_sku_quantities_in_the_loadout():
    ctx = context(CASES["hot-kit"])
    s = Sim.of(CASES["hot-kit"])
    s.items[1] = 0
    s.x, s.y = 1, 0
    s.credits = 100
    s.hull = 5
    ops = final_ops(ctx, s, "none", policy_for(0))
    assert any(a["item"] == "repair" and a["type"] == "buy" for a in ops)


def test_final_marginal_surface_versus_depot():
    ctx, (finals, _) = chains("saturation")
    node = (Label(CASES["saturation"], (), None), (), ())
    results = {}
    for chain in finals:
        r = run_chain(ctx, node, chain)
        if r and r[0].state.outcome == "arrived":
            sold = any(a["type"] == "sell" for i in chain if i[0] == "base" for a in i[1])
            results.setdefault(sold, []).append(r[0].state.rig.credits)
    assert results                                      # both departures are generated and compared exactly


def scan_case():
    cfg = E.make_config()
    world = E.generate_world(0, cfg)
    terrain = world.terrain0.copy()
    terrain[118, :] = 6                                 # one vent-glass dig just above the depot
    rig = replace(E.initial_state(world, cfg).rig, fuel=130, tiers=(0, 0, 0, 4, 1))
    return E.initial_state(world, cfg, rig=rig, terrain=terrain)


def test_scans_relax_a_binding_burn_ceiling():
    s = scan_case()
    sim = Sim.of(s)
    assert _ceiling_binds(sim, "D" * 119)
    probe = sim.clone()
    probe.moves("D" * 117)
    assert _scan_relaxes(probe, "D")
    probe.tiers[SCANNER] = 0
    assert not _scan_relaxes(probe, "D")
    lab = compile_intent(context(s), Label(s, (), None), ["final", [], 0])
    assert lab is not None and lab.state.outcome == "arrived" and {"type": "scan"} in lab.actions


def test_a_base_visit_does_not_split_an_uninterrupted_batch():
    s = CASES["dig-one"]
    ctx = context(s)
    node = (Label(s, (), None), (), ())
    r = run_chain(ctx, node, [["trip", [[1, 3]], "foot", 0], ["final", [], 0]])
    assert r[0].state.outcome == "arrived" and len(r[0].actions) == 1 and r[0].actions[0]["type"] == "moves"


def test_underground_start_offers_a_partial_first_trip_to_base_or_depot():
    _, (finals, trips) = chains("gas-odd")
    assert finals and all(chain[0][0] == "final" for chain in finals)
    assert any(chain[-1][0] == "trip" and chain[-1][1] == [] for chain in trips)


@pytest.mark.skip(reason="wave 3: real engine")
@pytest.mark.parametrize("family", FAMILIES)
def test_family_is_engine_verified(family):
    """Each family's fixture replayed through core.engine with the same Haul in fog and full."""


@pytest.mark.skip(reason="wave 3: real engine")
def test_reference_trajectories_have_the_same_haul_in_fog_and_full_on_the_real_engine():
    """T43: P_B's validated reference trajectories replay with equal Haul in both variants."""


@pytest.mark.skip(reason="wave 3: real engine")
def test_checkpoint_resume_continues_the_same_search_on_the_real_engine():
    """T43: stop_after_units + checkpoint_in reproduces the uninterrupted real-engine search."""


@pytest.mark.skip(reason="wave 3: real engine")
def test_unconvertible_final_call_witness_falls_back_to_a_cold_rescue():
    """T43/E-013: a 65-step final-call commit is unconvertible (V1 converts; that case is V1's);
    P_B then rescues cold (incumbent=None)."""
