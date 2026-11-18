from dataclasses import dataclass

from typing import Callable, Protocol

import numpy as np

from .types import Config, Direction, Event, PrimitiveRefusal, Knowledge, Outcome, Rig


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


PrimitiveFn = Callable[[GameState, Direction], tuple[GameState, tuple[Event, ...], PrimitiveRefusal | None]]


class SeedStore(Protocol):
    def resolve(self, seed_ref: str) -> int: ...
    def commitment(self, seed_ref: str) -> str: ...
    def fixture(self, seed_ref: str) -> GameState | None: ...
