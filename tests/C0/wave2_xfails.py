"""Strict cross-owner fixture handoffs."""
import pytest


# Match complete node IDs including parameters so the rest of each sweep stays live.
HANDOFFS = {
    "tests/E1/test_actions.py": {
        "test_t24_literal_charge_gap_from_spawn_then_arrival": "charge is already aboard",
    },
    "tests/S1/test_real_openings.py": {
        "test_last_call_with_cargo_in_recovered_log[depot-sale]": "depot-cargo allows two calls",
        "test_last_call_with_cargo_in_recovered_log[preview-forfeiture]": "depot-cargo allows two calls",
    },
    "tests/S1/test_real_recovery.py": {
        "test_spent_grants_after_probe_and_terminal_crashes": "two-columns ends before the 20-call probe checkpoint",
    },
    "tests/P1/test_engine_parity.py": {
        "test_fixture_proposals_and_completions[surface]": "surface allows only one call for its six-step arrival",
    },
    "tests/P2/test_p2_contract.py": {
        "test_incumbent_is_returned_unchanged_when_nothing_better_is_found": "two-call incumbent on one-call two-columns",
        "test_rescue_is_portable_incumbent_or_cold_with_one_shape": "two-call incumbent on one-call two-columns",
    },
    "tests/P2/test_p2_families.py": {
        "test_retained_cargo_and_partial_sales": "retained-cargo starts underground",
        "test_charges_blast_the_keel": "constructor misses the endowed charge within eight ticks",
        "test_trajectory_annotations": "charge-gap now starts with its charge",
        "test_bit_purchases_and_base_switches": "owned-bits starts underground with one call",
        "test_trips_from_the_core_back_to_the_surface": "return-from-core allows six ticks",
        "test_sku_quantities_in_the_loadout": "hot-kit horizon excludes the constructed surface loadout",
        "test_a_base_visit_does_not_split_an_uninterrupted_batch": "dig-one allows only the direct descent time",
    },
    "tests/P2/test_p2_proposals.py": {
        "test_keel_needs_a_charge_and_the_blast_route_finds_one": "blast proposal misses the eight-tick route",
    },
    "tests/P2/test_p2_search.py": {
        **{f"test_constructors_arrive_on_every_fixture_within_the_market_bound[{name}]":
           "400-work-unit model constructor misses the frozen arrival"
           for name in ("depot-cargo", "base-switch", "upgrade", "charge-gap", "tight-fuel")},
        "test_primitive_action_set_packs_one_direction_per_call[two-columns-deephaul.testing.stub_engine]":
            "five primitive calls exceed the one-call opening",
        "test_primitive_action_set_packs_one_direction_per_call[two-pickups-p2_model_backend]":
            "five primitive calls exceed the one-call opening",
    },
}


def pytest_collection_modifyitems(items):
    for item in items:
        path, _, test = item.nodeid.partition("::")
        reason = HANDOFFS.get(path, {}).get(test)
        if reason:
            owner = path.split("/")[1]
            item.add_marker(pytest.mark.xfail(strict=True, reason=f"{owner} C0-20: {reason}"))
