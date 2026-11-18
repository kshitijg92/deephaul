from typing import Any, NotRequired, Protocol, TypedDict

from .types import ActionSet

Obs = dict[str, Any]
Action = dict[str, Any]


class EpisodeInfo(TypedDict):
    mode: str
    variant: str
    profile: str
    width: int
    height: int
    action_set: ActionSet
    tick_budget: int
    call_cap: int
    rules_version: str
    oracle: NotRequired[dict]
    baseline_rng_state: NotRequired[dict]


class Policy(Protocol):
    def reset(self, info: EpisodeInfo) -> None: ...
    def act(self, obs: Obs) -> Action: ...
