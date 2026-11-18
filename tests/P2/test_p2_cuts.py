"""P2-06 / P2-18: exact checkpoints inside trips, at most every 32 movement primitives (§6.4)."""
from deephaul.core import engine as E
from deephaul.core.hashing import state_hash
from deephaul.planners.b.bound import Bounds
from deephaul.planners.b.checkpoint import rebuild, traj_record
from deephaul.planners.b.construct import CUT_STRIDE, complete, construct, make_traj, node_at_cut, policy_for, rng_for
from deephaul.planners.b.exact import Exact, Label, world_digest
from deephaul.planners.b.macros import Ctx
from deephaul.planners.b.routes import Router


def _ctx(s):
    return Ctx(Exact(E, s.world, world_digest(s.world), b"cuts"), Router(), Bounds(), s)


def _replay(s, actions):
    for a in actions:
        s, _ = E.step(s, a)
    return s


def _primitives(actions):
    return sum(len(a.get("seq", "")) for a in actions)


def test_every_cut_is_exact_and_no_checkpoint_gap_exceeds_32_primitives():
    s = E.reset(0, E.make_config("haul", "fog"))
    ctx = _ctx(s)
    traj = construct(ctx, Label(s, (), None), 2, rng_for(0, 2), work_cap=8000)
    acts = traj.end.actions
    cuts = traj.cuts()
    assert len(cuts) > len(traj.intents)                     # checkpoints exist inside intents
    positions = {_primitives(m.actions) - (len(m.actions[-1]["seq"]) - len(m.open.prefix) if m.open else 0)
                 for m in traj.marks} | {_primitives(acts)}
    opened = 0
    for i, n, k in cuts:
        lab, intents, marks = node_at_cut(ctx, traj, (i, n, k))
        last = dict(acts[n - 1])
        if last["type"] == "moves" and 0 < k < len(last["seq"]):
            last = {"type": "moves", "seq": last["seq"][:k]}
        assert list(lab.actions) == list(acts[:n - 1]) + [last]
        assert state_hash(lab.state) == state_hash(_replay(s, lab.actions))
        assert intents[-1][0] == "raw" and len(marks) == i + 1
        opened += lab.open is not None
        positions.add(_primitives(acts[:n - 1]) + (k if last["type"] == "moves" else 0))
    ordered = sorted(positions)
    assert max(b - a for a, b in zip(ordered, ordered[1:])) <= CUT_STRIDE
    assert opened > 0                                        # partial batches stay open for the repair


def test_a_repair_from_a_mid_trip_cut_round_trips_through_a_checkpoint():
    s = E.reset(2, E.make_config("haul", "fog"))
    ctx = _ctx(s)
    root = Label(s, (), None)
    parent = construct(ctx, root, 0, rng_for(0, 0), work_cap=8000)
    trip = next(i for i, it in enumerate(parent.intents) if it[0] == "trip" and len(it[1]) >= 2)
    cut = next(c for c in parent.cuts() if c[0] == trip)
    node = node_at_cut(ctx, parent, cut)
    rest = [list(parent.intents[trip])] + [list(it) for it in parent.intents[trip + 1:]]
    repaired = None
    from deephaul.planners.b.construct import run_chain
    res = run_chain(ctx, node, rest)
    if res is not None and res[0].state.outcome == "arrived":
        repaired = make_traj("haul", res[1], res[2], res[0])
    else:
        repaired = complete(ctx, res or node, policy_for(1), width=8, rng=rng_for(0, 9), work_cap=3000)
    assert repaired is not None and repaired.arrived()
    assert any(it[0] == "raw" for it in repaired.intents)    # the cut part of the trip is in the trajectory
    copy = rebuild(ctx.ex, "haul", root, traj_record(repaired))
    assert copy.actions == repaired.actions and copy.key == repaired.key
    assert [state_hash(m.state) for m in copy.marks] == [state_hash(m.state) for m in repaired.marks]
    assert [m.open.prefix if m.open else None for m in copy.marks] == \
           [m.open.prefix if m.open else None for m in repaired.marks]
    final = _replay(s, repaired.actions)
    assert final.outcome == "arrived" and E.haul(final) == repaired.haul()
