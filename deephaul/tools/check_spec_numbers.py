"""Recalculate the §9.2 job graph and CLI reservations."""
import json

K1, K1X, K2, SPRINT, AUDIT = 96, 96, 26, 16, 24
PLANNERS, VARIANTS, RANDOM_ROLLOUTS, VENDORS = 2, 2, 8, 2
CONTROLLERS, ORACLES = VENDORS * 2, 2
DEV_CHECK, DEV_TUNE = 64, 64
EXPERT_CONFIGS = 8 * 2 * 2 * 2 * 2 * 3


def counts() -> dict[str, int]:
    stage_a = {
        "simple_policies": K1 * VARIANTS * 3,
        "frp": K1 * VARIANTS,
        "controllers": K1 * VARIANTS * CONTROLLERS,
        "oracle": K1 * VARIANTS * ORACLES,
        "expert_sprint": SPRINT,
    }
    random = K1 * VARIANTS * RANDOM_ROLLOUTS
    cold, sprint, convergence, polish = K1 * PLANNERS, SPRINT * PLANNERS, AUDIT * PLANNERS, K1
    a_haul = sum(stage_a.values()) - SPRINT
    extension = {
        "k1x_haul_cold": K1X * PLANNERS,
        "k1x_polish": K1X,
        "k1x_random": K1X * VARIANTS * RANDOM_ROLLOUTS,
        "k1x_selected_script": K1X * VARIANTS,
        "k1x_frp": K1X * VARIANTS,
        "k1x_oracle": K1X * VARIANTS * ORACLES,
    }
    # Three rungs and six cadences in tuning, ordinary, singleton and
    # selected-cadence policies on the independent checking seeds.
    frp_dev = VARIANTS * (DEV_TUNE * (3 + 6) + DEV_CHECK * 3)
    pairs = K2 * VENDORS
    return {
        "haul_cold": cold, "sprint_cold": sprint, "convergence": convergence, "polish": polish,
        "planner_trajectories_excluding_audit": cold + sprint + polish,
        "random_k1": random, **stage_a,
        "k1_non_sprint_policy_trajectories_including_phase_2_random": random + a_haul,
        "stage_a_non_sprint_policy_trajectories": a_haul,
        **extension, "k1x_trajectories": sum(extension.values()),
        "stage_b_episodes": pairs, "stage_b_expected_excluding_shared": pairs * 230,
        "stage_b_hard_max": pairs * (400 + 21) + 108,
        "a7_max": DEV_CHECK * VARIANTS * (3 + CONTROLLERS),
        "frp_ladder_and_checks": frp_dev,
        "expert_grid": DEV_TUNE * VARIANTS * EXPERT_CONFIGS,
    }


def main(argv=None) -> int:
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(counts(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
