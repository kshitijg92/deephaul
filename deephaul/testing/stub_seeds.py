from dataclasses import replace

from deephaul.core.hashing import state_hash, state_record
from deephaul.core.rng import seed_commitment
from deephaul.core.state import GameState, SeedStore
from deephaul.core.types import Config


def make_store(*, physical: dict[str, int], fixtures: dict[tuple[str, Config], GameState]) -> SeedStore:
    physical, fixtures = physical.copy(), fixtures.copy()
    from .fixtures import _load
    suite = _load("tiny_cases")
    defaults = {"fixture:" + c["name"]: Config(**c["config"]) for c in suite["cases"] + suite["spares"]}
    originals = {}
    paired = {}
    for (name, config), state in fixtures.items():
        original = originals.setdefault(name, defaults.get(name, config))
        if replace(config, variant=original.variant) != original or state.config != config:
            raise ValueError("fixture config mismatch")
        if name in paired:
            other = paired[name]
            for field in ("world", "terrain", "ore", "hazard", "rig", "tick", "calls", "sold_surface"):
                if state_record(getattr(state, field)) != state_record(getattr(other, field)):
                    raise ValueError(f"fixture variants have different opening {field}")
        paired[name] = state

    class Store:
        def resolve(self, seed_ref: str) -> int:
            return physical[seed_ref]

        def fixture(self, seed_ref: str, *, config: Config | None = None) -> GameState | None:
            if not seed_ref.startswith("fixture:"):
                return None
            original = originals[seed_ref]
            try:
                return fixtures[seed_ref, config or original]
            except KeyError:
                raise ValueError("unregistered fixture config") from None

        def commitment(self, seed_ref: str, *, config: Config | None = None) -> str:
            state = self.fixture(seed_ref, config=config)
            return state_hash(state) if state is not None else seed_commitment(self.resolve(seed_ref))
    return Store()
