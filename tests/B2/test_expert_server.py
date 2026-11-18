"""B2 dev episodes through the real S1 server, validated with tools/replay.py.

The default run plays the acceptance configuration on dev seeds 0-1 in both variants.
`-m b2_sweep` plays every representative configuration (B2-01) on dev seeds 0-7 in both
variants (192 episodes, at most 4 in parallel)."""
import pytest

from b2_support import FAMILIES, config_by_name, inprocess_sweep, server_sweep


def _check(results, expected):
    assert len(results) == expected
    for r in results:
        assert r["replay"] == "valid_final", r
        assert r["outcome"] != "running" and r["bad"] == 0 and r["repeats"] == 0, r
        assert r["calls"] <= 400 and r["ticks"] <= 3000 and r["cpu_max"] < 2.0, r


def test_dev_episodes_real_server_replay_valid_and_equal_to_inprocess(tmp_path, public_api, expert):
    cfg = config_by_name(expert, "acceptance")
    results = server_sweep(tmp_path, public_api, [cfg], (0, 1), ("fog", "full"))
    _check(results, 4)
    local = {(r["seed"], r["variant"]): r for r in inprocess_sweep(public_api, [cfg], (0, 1), ("fog", "full"))}
    for r in results:
        mine = local[(r["seed"], r["variant"])]
        assert (r["outcome"], r["haul"], r["ticks"], r["calls"]) == (
            mine["outcome"], mine["haul"], mine["ticks"], mine["calls"]), r
    assert {r["config_sha256"] for r in results} == {expert.config_sha256(cfg)}


@pytest.mark.b2_sweep
def test_every_configuration_family_completes_dev_seeds_0_7_both_variants(tmp_path, public_api, expert, request):
    if "b2_sweep" not in (request.config.option.markexpr or ""):
        pytest.skip("use -m b2_sweep for the 192-episode server sweep")
    configs = [config_by_name(expert, f) for f in FAMILIES]
    assert len({expert.config_sha256(c) for c in configs}) == len(FAMILIES)
    results = server_sweep(tmp_path, public_api, configs, range(8), ("fog", "full"))
    _check(results, len(FAMILIES) * 16)
    # The in-process engine loop reproduces every server episode (licenses in-process reports).
    local = {(r["config_sha256"], r["seed"], r["variant"]): r
             for r in inprocess_sweep(public_api, configs, range(8), ("fog", "full"))}
    for r in results:
        mine = local[(r["config_sha256"], r["seed"], r["variant"])]
        assert (r["outcome"], r["haul"], r["ticks"], r["calls"]) == (
            mine["outcome"], mine["haul"], mine["ticks"], mine["calls"]), r
