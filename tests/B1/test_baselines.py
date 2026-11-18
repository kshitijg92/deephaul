"""T17 and the simple-policy portion of T42."""

import ast
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deephaul.core import constants, engine
from deephaul.core.rng import stream
from deephaul.core.types import Config
from deephaul.schemas.validate import validate, validate_action
from deephaul.testing import fixtures
from deephaul.tools.build_dh_api import build


ROOT = Path(__file__).resolve().parents[2]
AGENTS = ROOT / "deephaul/agents"
NAMES = ("random_agent", "dive", "greedy")


@pytest.fixture(scope="session")
def public_api(tmp_path_factory):
    @lru_cache(maxsize=None)
    def deploy(profile):
        return build(tmp_path_factory.mktemp("b1-api"), active_profile=profile).parent

    return deploy


@pytest.fixture
def load_agents(public_api, monkeypatch):
    def owned_modules():
        return [name for name in sys.modules
                if name in NAMES or name == "dh_api" or name.startswith("dh_api.")]

    @contextmanager
    def load(profile):
        # Swap the package as a unit so its modules all use the same geometry.
        with monkeypatch.context() as patch:
            for name in owned_modules():
                patch.delitem(sys.modules, name)
            patch.syspath_prepend(str(AGENTS))
            patch.syspath_prepend(str(public_api(profile)))
            try:
                yield {name: import_module(name) for name in NAMES}
            finally:
                for name in owned_modules():
                    sys.modules.pop(name)

    return load


@pytest.fixture
def public_agents(load_agents):
    with load_agents("tiny-stub") as agents:
        yield agents


def _info(obs, action_set="macro", *, rollout=None):
    status = obs["status"]
    info = dict(mode=obs["mode"], variant=obs["variant"], profile=obs["profile"],
                width=len(obs["known_terrain"][0]), height=len(obs["known_terrain"]),
                action_set=action_set, tick_budget=status["tick_budget"],
                call_cap=status["call_cap"], rules_version=constants.RULES_VERSION)
    if rollout is not None:
        info["baseline_rng_state"] = stream(29, "policy", rollout).bit_generator.state
    return info


@lru_cache(maxsize=1)
def _recordings():
    observations = fixtures.recorded_observations()
    for case in fixtures.corpus("observation"):
        validate("observation", case["input"])
        if case["input"] not in observations:
            observations.append(case["input"])
    return observations


def _opening():
    config = Config(profile="tiny-stub", variant="full", obs_format="json")
    return engine.initial_state(fixtures.tiny_world(config.profile), config)


_obs = engine.observe


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("action_set", ("macro", "primitive"))
def test_recorded_actions_are_deterministic_and_schema_valid(load_agents, name, action_set):
    by_profile = {}
    for obs in _recordings():
        by_profile.setdefault(obs["profile"], []).append(obs)
    for profile, frames in by_profile.items():
        with load_agents(profile) as agents:
            policies = [agents[name].make_policy() for _ in range(2)]
            cfg = Config(profile=profile, action_set=action_set)
            for i, obs in enumerate(frames):
                if i == 0 or obs["status"]["calls_used"] == 0:
                    info = _info(obs, action_set, rollout=3 if name == "random_agent" else None)
                    for policy in policies:
                        policy.reset(info)
                first, second = (policy.act(obs) for policy in policies)
                assert first == second
                assert validate_action(first, cfg) is None
                if name == "random_agent" and action_set == "primitive":
                    assert first["type"] != "move_to"


def test_import_closure_has_only_public_dependencies():
    for name in NAMES:
        tree = ast.parse((AGENTS / f"{name}.py").read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0
                imports = [node.module]
            else:
                continue
            assert all(module.split(".")[0] in sys.stdlib_module_names | {"dh_api", "numpy"}
                       for module in imports)


@pytest.mark.parametrize("name", NAMES)
def test_flat_bundle_loads_in_isolated_process(tmp_path, public_api, name):
    source = AGENTS / f"{name}.py"
    (tmp_path / "policy.py").write_bytes(source.read_bytes())
    obs = _obs(_opening())
    info = _info(obs, rollout=0 if name == "random_agent" else None)
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", """
import json
import sys
sys.path[:0] = sys.argv[1:]
from policy import make_policy
data = json.load(sys.stdin)
policy = make_policy()
policy.reset(data['info'])
assert isinstance(policy.act(data['obs']), dict)
assert not any(name.split('.')[0] == 'deephaul' for name in sys.modules)
""", str(public_api(obs["profile"])), str(tmp_path)],
        input=json.dumps(dict(obs=obs, info=info)),
        cwd=tmp_path, text=True, check=True,
    )


def _moves(direction):
    return {"type": "moves", "seq": direction}


def _move_to(x, y, **options):
    return {"type": "move_to", "x": x, "y": y, "confirm": True, **options}


def _buy(item, **options):
    return {"type": "buy", "item": item, **options}


def _trace(module, *, rollout=None):
    state = _opening()
    policy = module.make_policy()
    policy.reset(_info(_obs(state), rollout=rollout))
    actions = []
    for _ in range(8):
        frame = _obs(state)
        action = policy.act(frame)
        assert validate_action(action, state.config) is None
        actions.append(action)
        state, _ = engine.step(state, action)
        if state.outcome != "running":
            break
    return actions


@pytest.mark.parametrize("name", ("dive", "greedy"))
def test_t42_open_fixture_golden_trace(public_agents, name):
    assert _trace(public_agents[name]) == [_moves("D")] * 5


@pytest.mark.parametrize(("rollout", "golden"), tuple(enumerate((
    "@43 D @00 D @31 R @21 U",
    "@22 U @03 U @45",
    "auger @23 L U scan D @00 @31",
    "@43 @00 @24 @20 punch @45",
    "@01 D @10 L @45",
    "@10 @13 @05",
    "fuel_cell scanner @30 @35",
    "@01 @12 @45",
))))
def test_t42_random_golden_trace(public_agents, rollout, golden):
    expected = []
    for token in golden.split():
        if token.startswith("@"):
            expected.append(_move_to(int(token[1]), int(token[2])))
        elif len(token) == 1:
            expected.append(_moves(token))
        elif token == "scan":
            expected.append({"type": "scan"})
        elif token in constants.ITEMS:
            expected.append(_buy(token, qty=1))
        else:
            expected.append(_buy(token))
    assert _trace(public_agents["random_agent"], rollout=rollout) == expected


def test_t42_random_candidates_order_and_default_fills(public_agents):
    module = public_agents["random_agent"]
    state = _opening()
    rig = replace(state.rig, hull=50, fuel=19, credits=800, cargo=(1, 1, 0, 0, 1, 0),
                  bits_owned=0b1101, bit_active=2, items=(1, 1, 1, 0))
    frame = _obs(replace(state, rig=rig))
    assert module._admissible_actions(module.decode_obs(frame), frame) == [
        _moves("D"), _moves("L"), _moves("R"), {"type": "scan"}, {"type": "sell"},
        *map(_buy, ("tank", "hull", "hold", "shield", "scanner", "comb")),
        *(_buy(item, qty=1) for item in constants.ITEMS), _buy("refuel"), _buy("repair"),
        {"type": "switch_bit", "bit": "stock"}, {"type": "switch_bit", "bit": "auger"},
        {"type": "use", "item": "fuel_cell"}, {"type": "use", "item": "repair_kit"},
        {"type": "use", "item": "charge", "dir": "D"},
        *({"type": "jettison", "items": {glyph: 1}} for glyph in "hcq"),
    ]
    poor = _obs(replace(state, rig=replace(rig, credits=19)))
    actions = module._admissible_actions(module.decode_obs(poor), poor)
    assert _buy("refuel") not in actions and _buy("repair") not in actions


def test_t42_random_movement_upper_cost_and_charge_centres(public_agents):
    module = public_agents["random_agent"]
    state = _opening()
    rig = replace(state.rig, y=2, fuel=3, cargo=(0, 0, 0, 0, 0, 2), items=(0, 0, 1, 1))
    terrain, ore = state.know.terrain_k.copy(), state.know.ore_k.copy()
    terrain[1, 2], terrain[2, 1], terrain[3, 2], ore[3, 2] = 8, 9, 2, 6
    know = replace(state.know, terrain_k=terrain, ore_k=ore)

    def actions(fuel):
        frame = _obs(replace(state, rig=replace(rig, fuel=fuel), know=know))
        return module._admissible_actions(module.decode_obs(frame), frame)

    tail = [
        *({"type": "use", "item": "charge", "dir": direction} for direction in "UDLR"),
        {"type": "use", "item": "recall"}, {"type": "jettison", "items": {"n": 1}},
    ]
    assert actions(3) == [_moves("R"), *tail]
    assert actions(4) == [_moves("U"), _moves("R"), {"type": "scan"}, *tail]


def test_t42_random_macro_targets_are_row_major_and_ignore_route_warnings(public_agents, monkeypatch):
    module = public_agents["random_agent"]
    _, _, frame, *_ = (case["input"] for case in fixtures.corpus("observation"))
    kv = module.decode_obs(frame)
    x, y = kv.rig.x, kv.rig.y
    terrain = np.zeros_like(kv.know.terrain_k)
    terrain[y, x] = 1
    earlier, unreachable, later = (x + 6, y - 6), (x - 1, y), (x - 6, y + 6)
    for tx, ty in (earlier, unreachable, later, (x - 7, y), (x, y + 7)):
        terrain[ty, tx] = 1
    terrain[y - 1, x] = 9
    kv = replace(kv, know=replace(kv.know, terrain_k=terrain))
    checked = []

    def route(view, target):
        assert view is kv
        checked.append(target)
        return None if target == unreachable else {"warnings": ["fuel_upper_exceeds_current", "budget"]}

    monkeypatch.setattr(module, "plan_path", route)
    assert module._targets(kv) == [earlier, later]
    assert checked == [earlier, unreachable, later]


@pytest.mark.parametrize("action_set", ("macro", "primitive"))
def test_t42_random_empty_list_has_no_second_draw(public_agents, action_set):
    state = _opening()
    frame = _obs(replace(state, rig=replace(state.rig, fuel=0, credits=0)))
    policy = public_agents["random_agent"].make_policy()
    info = _info(frame, action_set, rollout=0)
    generator = stream(29, "policy", 0)
    while generator.integers(0, 2, dtype=np.int64) == 0:
        info["baseline_rng_state"] = generator.bit_generator.state
    policy.reset(info)
    expected = {"type": "end_run"} if action_set == "primitive" else _move_to(2, 0, confirm=False)
    assert policy.act(frame) == expected
    assert policy._rng.bit_generator.state == generator.bit_generator.state


def test_t42_dive_gap_tie_and_kept_direction(public_agents):
    state = _opening()
    rig = replace(state.rig, y=1)
    terrain = state.know.terrain_k.copy()
    terrain[2, :] = (9, 2, 9, 2, 9)
    with_gaps = _obs(replace(state, rig=rig, know=replace(state.know, terrain_k=terrain)))
    terrain = terrain.copy()
    terrain[2, :] = 9
    state = replace(state, rig=rig, know=replace(state.know, terrain_k=terrain))
    policy = public_agents["dive"].make_policy()
    policy.reset(_info(with_gaps))
    assert policy.act(with_gaps) == _moves("L")
    assert policy.act(_obs(state)) == _moves("R")
    assert policy.act(_obs(replace(state, rig=replace(rig, x=4)))) == _moves("L")
    assert policy.act(_obs(state)) == _moves("L")


def test_t42_greedy_ranks_prior_price_route_steps_then_coordinates(public_agents):
    state = _opening()
    terrain, ore = state.know.terrain_k.copy(), state.know.ore_k.copy()
    terrain[1, 1:4] = 2
    ore[1, 1:4] = (6, 4, 6)
    know = replace(state.know, terrain_k=terrain, ore_k=ore,
                   price_lo=(5, 10, 12, 180, 20, 80), price_hi=(20, 40, 72, 180, 140, 80))
    policy = public_agents["greedy"].make_policy()
    frame = _obs(replace(state, know=know))
    policy.reset(_info(frame))
    assert policy.act(frame) == _move_to(1, 1)

    # Block both shortest routes to the ore on the left.
    terrain = terrain.copy()
    terrain[0, 1], terrain[1, 2] = 9, 9
    ore = ore.copy()
    ore[1, 2] = 0
    detour = replace(know, terrain_k=terrain, ore_k=ore)
    assert policy.act(_obs(replace(state, know=detour))) == _move_to(3, 1)


def test_t42_greedy_base_cycle_closes_when_nothing_is_available(public_agents):
    state = _opening()
    frame = _obs(replace(state, rig=replace(state.rig, fuel=0, credits=0)))
    policy = public_agents["greedy"].make_policy()
    policy.reset(_info(frame))
    assert policy.act(frame) == {"type": "end_run"}


def test_t42_greedy_phase_trace(public_agents):
    state = _opening()
    policy = public_agents["greedy"].make_policy()
    policy.reset(_info(_obs(state)))
    start = state.rig
    underground = replace(start, y=1, fuel=119)
    poor_base = replace(start, fuel=293, hull=90, credits=1, cargo=(1, 0, 0, 0, 0, 0))
    ready = replace(start, credits=1_200)
    tank_one = replace(ready, tiers=(1, 0, 0, 0, 0), fuel=390, credits=1_040)
    shield_one = replace(tank_one, tiers=(1, 0, 0, 1, 0), credits=590)
    injured = replace(shield_one, x=1, y=2, hull=35, items=(0, 1, 0, 0))
    assert [
        policy.act(_obs(replace(state, rig=rig, tick=tick)))
        for rig, tick in (
            (underground, 2400), (poor_base, 2401), (replace(poor_base, cargo=(0,) * 6), 2403),
            (replace(poor_base, cargo=(0,) * 6, fuel=300, credits=5), 2405),
            (ready, 2407), (replace(tank_one, credits=550), 2408), (shield_one, 2409),
            (injured, 2410), (replace(injured, hull=36), 2413),
        )
    ] == [
        {"type": "return_to_base", "confirm": True}, {"type": "sell"},
        _buy("refuel", qty=5), _buy("repair", qty=2), _buy("tank"), _buy("shield"),
        _move_to(2, 5, objective="ticks"), {"type": "use", "item": "repair_kit"},
        _move_to(1, 5, objective="ticks"),
    ]


def test_t17_no_arrival_on_all_128_dev_seeds(load_agents):
    configs = [Config(variant=variant, obs_format="json", view_radius=0) for variant in ("fog", "full")]
    locked = next(y for y in range(constants.DEFAULT.height)
                  if constants.heat_level(y, constants.DEFAULT) >= 2)
    moves = [_moves(direction) for direction in "DLRU"]
    with load_agents("default") as agents:
        for seed in range(128):
            world = engine.generate_world(seed, configs[0])
            for cfg in configs:
                state = engine.initial_state(world, cfg)
                policy = agents["dive"].make_policy()
                policy.reset(_info(_obs(state)))
                while state.outcome == "running":
                    action = policy.act(_obs(state))
                    assert action in moves, (seed, cfg.variant)
                    state, _ = engine.step(state, action)
                    assert state.rig.y < locked, (seed, cfg.variant)
                    assert state.rig.tiers[3] == 0
                assert engine.haul(state) == 0, (seed, cfg.variant)
