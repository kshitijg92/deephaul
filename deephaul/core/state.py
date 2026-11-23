from dataclasses import dataclass

from collections.abc import Sequence
from typing import Callable, Literal, Protocol, Unpack

import numpy as np

from .types import (Action, Config, ConfigOverrides, Direction, Event, Knowledge, KnowledgeView,
                    Mode, Obs, ObsFormat, Outcome, PrimitiveRefusal, ProbeTruth, ReplyFull, Rig,
                    SaleLine, ScanResult, Variant)


@dataclass(frozen=True, slots=True)
class HiddenRules:
    price: tuple[int, ...]
    burn: tuple[int, ...]
    gas_dmg: int
    cave_dmg: int
    gas_mult_pct: int
    cave_mult_pct: int
    heat_rate: int


@dataclass(frozen=True, slots=True)
class World:
    terrain0: np.ndarray
    ore0: np.ndarray
    hazard0: np.ndarray
    vein_id0: np.ndarray
    rules: HiddenRules
    spine: np.ndarray
    noise_key: int
    attempt: int

    def __post_init__(self) -> None:
        for array in (self.terrain0, self.ore0, self.hazard0, self.vein_id0, self.spine):
            array.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Ledger:
    fuel_burned: int
    fuel_added: int
    fuel_wasted: int
    hull_lost: int
    hull_restored: int
    credits_earned: int
    credits_spent: int
    ore_mined: tuple[int, ...]
    ore_sold: tuple[int, ...]
    ore_jettisoned: tuple[int, ...]
    ore_blasted: tuple[int, ...]
    ore_lost: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    plan_id: str
    seq: str
    tick: int
    know_rev: int


@dataclass(frozen=True, slots=True)
class GameState:
    config: Config
    world: World
    terrain: np.ndarray
    ore: np.ndarray
    hazard: np.ndarray
    rig: Rig
    know: Knowledge
    know_rev: int
    sold_surface: tuple[int, ...]
    tick: int
    calls: int
    scan_index: int
    invalid_streak: int
    max_depth: int
    outcome: Outcome
    plan: Plan | None
    ledger: Ledger

    def __post_init__(self) -> None:
        for array in (self.terrain, self.ore, self.hazard):
            array.flags.writeable = False


@dataclass(frozen=True, slots=True)
class GameState03(GameState):
    """A dh-0.3 state: GameState plus the recall uses so far (at most one per game).

    A subclass, not a new GameState field, so that dh-0.2.1 states, their records and
    hashes stay byte-identical. engine.initial_state builds it for a capped rules version.
    """
    recalls_used: int = 0


PrimitiveFn = Callable[[GameState, Direction], tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]]


class SeedStore(Protocol):
    def resolve(self, seed_ref: str) -> int: ...
    def commitment(self, seed_ref: str, *, config: Config | None = None) -> str: ...
    def fixture(self, seed_ref: str, *, config: Config | None = None) -> GameState | None: ...


class KnowledgeOps(Protocol):
    def initial_knowledge(self, terrain: np.ndarray, ore: np.ndarray, rig: Rig, config: Config) -> Knowledge: ...
    def reveal_passive(self, know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
                       x: int, y: int, radius: int) -> tuple[Knowledge, int]: ...
    def apply_scan(self, know: Knowledge, terrain: np.ndarray, ore: np.ndarray, hazard: np.ndarray,
                   x: int, y: int, scanner_tier: int, scan_index: int, noise_key: int,
                   price: tuple[int, ...], burn: tuple[int, ...]) -> tuple[Knowledge, ScanResult]: ...
    def sync_tiles(self, know: Knowledge, terrain: np.ndarray, ore: np.ndarray,
                   tiles: Sequence[tuple[int, int]], clear_readings: bool) -> Knowledge: ...
    def learn_price(self, know: Knowledge, ore_id: int, value: int) -> Knowledge: ...
    def learn_burn(self, know: Knowledge, terrain_code: int, value: int) -> Knowledge: ...
    def learn_damage(self, know: Knowledge, kind: Literal["gas", "cave"], raw_value: int) -> Knowledge: ...
    def learn_heat_rate(self, know: Knowledge, raw_value: int) -> Knowledge: ...


class SellFn(Protocol):
    def __call__(self, prices: tuple[int, ...], counts: tuple[int, ...],
                 sold: tuple[int, ...]) -> tuple[int, tuple[int, ...], list[SaleLine]]: ...


class EngineBackend(Protocol):
    def make_config(self, mode: Mode = "haul", variant: Variant = "fog", **overrides: Unpack[ConfigOverrides]) -> Config: ...
    def initial_state(self, world: World, config: Config, *, rig: Rig | None = None,
                      terrain: np.ndarray | None = None, ore: np.ndarray | None = None,
                      hazard: np.ndarray | None = None, tick: int = 0,
                      sold_surface: tuple[int, ...] | None = None) -> GameState: ...
    def generate_world(self, seed: int, config: Config) -> World: ...
    def reset(self, seed: int, config: Config) -> GameState: ...
    def knowledge_view(self, state: GameState) -> KnowledgeView: ...
    def observe(self, state: GameState, fmt: ObsFormat | None = None) -> Obs: ...
    def step(self, state: GameState, action: Action | None) -> tuple[GameState, ReplyFull]: ...
    def haul(self, state: GameState) -> int: ...
    def probe_truth(self, state: GameState, seq: str) -> ProbeTruth: ...


class SolverBackend(EngineBackend, Protocol):
    def primitive_step(self, state: GameState, direction: Direction) -> tuple[
            GameState, tuple[Event, ...], PrimitiveRefusal | None]: ...
