"""Score episode outcomes and normalise Haul against its reference anchors."""

from fractions import Fraction

from .state import GameState


def haul(state: GameState) -> int:
    """Return the arrived rig's credits after the engine settles its cargo."""
    return state.rig.credits if state.outcome == "arrived" else 0


def sprint_score(arrived: bool, tick: int, max_depth: int, a_ref: int,
                 tick_budget: int, height: int) -> float:
    """Compute the Sprint diagnostic using the supplied budget and map height."""
    if height < 2 or tick_budget <= 0 or a_ref <= 0:
        raise ValueError("Sprint requires height >= 2, tick_budget > 0 and a_ref > 0")
    if arrived:
        if tick <= 0:
            raise ValueError("Sprint arrival requires tick > 0")
        # Compare against the exact cap, 1.15 = 23/20.
        numerator = min(20 * a_ref, 23 * tick)
        denominator = 20 * tick
        return numerator**2 / denominator**2

    denominator = tick_budget * (height - 1)
    return (a_ref * max_depth)**2 / (4 * denominator**2)


def normalise(agent: float, rand: float, ref: float) -> float:
    """Return the unclipped score using the exact values of the inputs."""
    try:
        agent_exact = Fraction(agent)
        rand_exact = Fraction(rand)
        ref_exact = Fraction(ref)
    except (ValueError, OverflowError) as exc:
        raise ValueError("normalise requires finite inputs") from exc
    if ref_exact <= rand_exact:
        raise ValueError("ref must be greater than rand")
    return float((agent_exact - rand_exact) / (ref_exact - rand_exact))
