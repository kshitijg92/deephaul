from dataclasses import fields

import numpy as np

from .constants import EVENTS_PUBLIC_MAX
from .state import GameState
from .types import ActionDelta, Obs, KnowledgeView, ORE_GLYPHS, ReplyFull, ReplyPublic


def public_reply(reply: ReplyFull) -> ReplyPublic:
    if reply["kind"] == "preview" or len(reply["events"]) <= EVENTS_PUBLIC_MAX:
        return reply
    kept = EVENTS_PUBLIC_MAX - 1
    return {**reply, "events": [*reply["events"][:kept],
                                {"e": "more", "count": len(reply["events"]) - kept}]}


def enrich_observation(obs: Obs, reply_public: ReplyPublic | None) -> Obs:
    return {**obs, "last_receipt": reply_public}


def state_delta(before: GameState, after: GameState) -> ActionDelta:
    a, b = before.rig, after.rig
    return {"ticks": after.tick - before.tick, "fuel": b.fuel - a.fuel,
            "hull": b.hull - a.hull, "credits": b.credits - a.credits,
            "cargo": {g: end - start for g, start, end in zip(ORE_GLYPHS, a.cargo, b.cargo) if start != end},
            "pos": [[a.x, a.y], [b.x, b.y]]}


def knowledge_view_equal(a: KnowledgeView, b: KnowledgeView) -> bool:
    for field in fields(a):
        if field.name != "know" and getattr(a, field.name) != getattr(b, field.name):
            return False
    for field in fields(a.know):
        left, right = getattr(a.know, field.name), getattr(b.know, field.name)
        if isinstance(left, np.ndarray):
            if not np.array_equal(left, right):
                return False
        elif left != right:
            return False
    return True
