"""Differential check of P_B's model (planners/b/model.py) against the real engine (core.engine).

`compare(state, actions)` applies the same actions to the engine and to the model and returns the
first mismatch as (index, field, engine value, model value), or None. Fields compared: the error,
executed count and interrupt of each reply; then rig, tick, calls, outcome, sold counters, current
maps and burn knowledge.
"""
import numpy as np

from deephaul.core import constants as C
from deephaul.core import engine as ENGINE
from deephaul.planners.b.model import Sim

ALPHABET_ITEMS = ("tank", "hull", "hold", "shield", "scanner", "comb", "punch", "auger", "fuel_cell", "repair_kit",
                  "charge", "recall", "refuel", "repair")


def snapshot_engine(state):
    r = state.rig
    return {"rig": (r.x, r.y, r.fuel, r.hull, r.credits, tuple(r.cargo), tuple(r.tiers), r.bits_owned,
                    r.bit_active, tuple(r.items)),
            "tick": state.tick, "calls": state.calls, "outcome": state.outcome,
            "sold": tuple(state.sold_surface), "terrain": state.terrain.tobytes(), "ore": state.ore.tobytes(),
            "hazard": state.hazard.tobytes(), "burn": (tuple(state.know.burn_lo), tuple(state.know.burn_hi))}


def snapshot_model(s):
    return {"rig": (s.x, s.y, s.fuel, s.hull, s.credits, tuple(s.cargo), tuple(s.tiers), s.owned, s.bit,
                    tuple(s.items)),
            "tick": s.tick, "calls": s.calls, "outcome": s.outcome, "sold": tuple(s.sold),
            "terrain": bytes(s.t), "ore": bytes(s.o), "hazard": bytes(s.z), "burn": (tuple(s.blo), tuple(s.bhi))}


def compare(state, actions, engine=ENGINE):
    sim = Sim.of(state)
    for k, action in enumerate(actions):
        if state.outcome != "running":
            return None
        state, reply = engine.step(state, action)
        err, executed, interrupt = sim.act(action)
        got = (reply["error"], reply["executed"], reply["interrupted"])
        if got != (err, executed, interrupt):
            return k, "reply", got, (err, executed, interrupt)
        if state.outcome not in ("running", "arrived"):
            sim.cargo = [0] * 6                       # failed terminal outcomes forfeit cargo
        a, b = snapshot_engine(state), snapshot_model(sim)
        for field in a:
            if a[field] != b[field]:
                return k, field, a[field], b[field]
    return None


def random_actions(rng, n, *, at_base_bias=0.3):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.62:
            length = int(rng.integers(1, 24))
            seq = "".join(rng.choice(list("DDDDLRLRUU"), size=length))
            out.append({"type": "moves", "seq": seq})
        elif r < 0.62 + at_base_bias * 0.6:
            item = ALPHABET_ITEMS[int(rng.integers(len(ALPHABET_ITEMS)))]
            a = {"type": "buy", "item": item}
            if item in ("fuel_cell", "repair_kit", "charge") and rng.random() < 0.4:
                a["qty"] = int(rng.integers(2, 4))
            if item in ("refuel", "repair") and rng.random() < 0.5:
                a["qty"] = int(rng.integers(1, 120))
            out.append(a)
        elif r < 0.86:
            out.append({"type": "sell"} if rng.random() < 0.6 else
                       {"type": "sell", "items": {C.ORE_GLYPHS[int(rng.integers(6))]: int(rng.integers(1, 3))}})
        elif r < 0.92:
            item = ("fuel_cell", "repair_kit", "recall", "charge")[int(rng.integers(4))]
            a = {"type": "use", "item": item}
            if item == "charge":
                a["dir"] = "UDLR"[int(rng.integers(4))]
            out.append(a)
        elif r < 0.95:
            out.append({"type": "jettison", "items": {C.ORE_GLYPHS[int(rng.integers(6))]: 1}})
        elif r < 0.98:
            out.append({"type": "switch_bit", "bit": C.BITS[int(rng.integers(4))]})
        else:
            out.append({"type": "scan"})
    return out


def fuzz(states, cases_per_state, length, seed=0):
    """Mismatches as a list of (state index, case, mismatch)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    found = []
    for si, state in enumerate(states):
        for c in range(cases_per_state):
            m = compare(state, random_actions(rng, length))
            if m is not None:
                found.append((si, c, m))
    return found
