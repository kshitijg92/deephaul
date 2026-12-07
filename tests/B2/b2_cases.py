"""Hand-built public states for the expert's golden observation -> action pairs (T42).

Each case returns (state, prepare, expect): `prepare(policy)` sets latches that a
real episode would have set earlier; `expect(action)` is the branch's semantic check.
The exact actions are frozen in fixtures/golden_pairs.json.
"""
from dataclasses import replace

import numpy as np

from deephaul.core import engine
from deephaul.core.types import Rig

OPEN, ROCK, KEEL = 1, 4, 9
NYX, AUR, TESS = 6, 4, 3


def _world(seed):
    return engine.generate_world(seed, engine.make_config())


def _shaft(world, depth):
    """Spine cells down to `depth`: a keel-gap-respecting shaft from the spawn."""
    out = []
    for x, y in (tuple(map(int, c)) for c in world.spine):
        if y > depth:
            break
        out.append((x, y))
    return out


def make(seed=0, variant="full", *, depth=None, pos=None, fuel=300, hull=100, credits=400,
         cargo=(0,) * 6, tiers=(0, 0, 0, 0, 0), bits=1, active=0, items=(0, 0, 0, 0), tick=0,
         dig=(), place_ore=(), ore_above=None, keel_rows_solid=False, gap_ore=None, gap_rows=()):
    """A state on dev world `seed` whose rig stands at the end of a dug spine shaft."""
    world = _world(seed)
    config = engine.make_config(variant=variant)
    terrain, ore, hazard = world.terrain0.copy(), world.ore0.copy(), world.hazard0.copy()
    cells = (_shaft(world, depth) if depth is not None else []) + list(dig)
    for x, y in cells:
        if 0 < y < 119:
            terrain[y, x], ore[y, x] = OPEN, 0
        for yy in range(max(0, y - 1), min(120, y + 2)):
            for xx in range(max(0, x - 1), min(32, x + 2)):
                hazard[yy, xx] = 0
    if ore_above is not None:
        ore[:ore_above] = 0
    for x, y, o in place_ore:
        if terrain[y, x] in (OPEN, KEEL):
            terrain[y, x] = ROCK
        ore[y, x] = o
    for band in world_keel_rows():
        for y in band:
            for x in range(32):
                if keel_rows_solid:
                    terrain[y, x], ore[y, x] = KEEL, 0
                elif gap_ore is not None and y in gap_rows and terrain[y, x] != KEEL:
                    ore[y, x] = gap_ore
    x, y = pos if pos is not None else (cells[-1] if cells else (16, 0))
    rig = Rig(x, y, fuel, hull, credits, tuple(cargo), tuple(tiers), bits, active, tuple(items))
    state = engine.initial_state(world, config, rig=rig, terrain=terrain, ore=ore, hazard=hazard, tick=tick)
    if variant == "fog" and cells:
        # The rig dug these cells itself: passive light has revealed their surroundings.
        from deephaul.core import constants, knowledge
        know = state.know
        for cx, cy in cells:
            know, _ = knowledge.reveal_passive(know, terrain, ore, cx, cy, constants.PASSIVE_R[tiers[4]])
        state = replace(state, know=know)
    return state


def world_keel_rows():
    from deephaul.core import constants
    return constants.profile("default").keel_rows


def _type(*names):
    return lambda a: a["type"] in names


def _buy(item):
    return lambda a: a["type"] == "buy" and a["item"] == item


def _use(item):
    return lambda a: a["type"] == "use" and a["item"] == item


def _set(**latches):
    def prepare(policy):
        for k, v in latches.items():
            setattr(policy, k, v)
    return prepare


def _none(policy):
    return None


def cases():
    """name -> (builder, configuration family); builder() -> (state, prepare, expect)."""
    out = {}

    def case(name, config="acceptance"):
        def wrap(fn):
            out[name] = (fn, config)
            return fn
        return wrap

    @case("rule1-terminal-noop")
    def _():
        return (replace(make(), outcome="destroyed"), _none,
                lambda a: a == {"type": "move_to", "x": 16, "y": 0, "confirm": False})

    @case("rule2-repair-kit")
    def _():
        return make(depth=20, hull=30, items=(0, 1, 0, 0)), _none, _use("repair_kit")

    @case("rule2-fuel-cell")
    def _():
        return make(depth=60, fuel=20, items=(1, 0, 0, 0)), _none, _use("fuel_cell")

    @case("rule2-recall-low-hull")
    def _():
        return make(depth=50, hull=15, items=(0, 0, 0, 1)), _none, _use("recall")

    @case("rule3-return-full-hold-beside-ore")          # §6.5 policy fixture (b)
    def _():
        s = make(depth=48)
        return (make(depth=48, cargo=(0, 0, 0, 4, 0, 0), place_ore=((s.rig.x + 1, s.rig.y, NYX),)), _none,
                _type("moves", "return_to_base"))

    @case("rule3-return-low-reserve-profitable-target")  # §6.5 policy fixture (c)
    def _():
        s = make(depth=50)
        return (make(depth=50, fuel=60, place_ore=((s.rig.x + 1, s.rig.y, NYX),)), _none,
                _type("moves", "return_to_base"))

    @case("rule3-return-low-hull")
    def _():
        return make(depth=40, hull=40), _none, _type("moves", "return_to_base")  # EX3-01: at one hit from destruction the return walks open tiles

    @case("rule3-elective-recall-used")
    def _():
        return (make(depth=60, cargo=(0, 0, 0, 4, 0, 0), items=(0, 0, 0, 1)),
                _set(return_method="recall", left_base=True), _use("recall"))

    @case("rule4-sell")
    def _():
        return make(cargo=(2, 1, 0, 0, 0, 0)), _none, lambda a: a == {"type": "sell"}

    @case("rule4-repair")
    def _():
        return make(hull=50), _none, lambda a: a == {"type": "buy", "item": "repair", "qty": 50}

    @case("rule4-refuel")
    def _():
        return make(fuel=100), _none, lambda a: a == {"type": "buy", "item": "refuel", "qty": 200}

    @case("rule4-priority-buy")
    def _():
        return make(credits=1000), _none, _buy("tank")

    @case("rule4-priority-skips-satisfied-entries")
    def _():
        # A = tank hold hold punch tank tank ...: tank T1, hold T2 and punch held -> next is tank T2.
        return make(credits=2000, tiers=(1, 0, 2, 0, 0), bits=0b0101, active=2, fuel=390), _none, _buy("tank")

    @case("rule4-switch-bit")
    def _():
        return make(seed=3, credits=200, bits=0b0011, active=0), _none, _type("switch_bit")

    @case("rule4-buy-recall")
    def _():
        return (make(seed=0, credits=400, tiers=(2, 0, 2, 0, 0), fuel=540, ore_above=46), _none, _buy("recall"))

    @case("rule5-endgame-latch-sells-financing")
    def _():
        return (make(tick=2700, credits=200, cargo=(0, 2, 3, 0, 0, 0)), _none,
                lambda a: a["type"] == "sell" and "items" in a)

    @case("rule5-endgame-shield")
    def _():
        return make(tick=2700, credits=3000), _none, _buy("shield")

    @case("rule5-endgame-cells")
    def _():
        return make(tick=2700, credits=3000, tiers=(0, 0, 0, 3, 0)), _none, _buy("fuel_cell")

    @case("rule5-endgame-heat-tier")
    def _():
        # EX2-02: with the gate owned, the tier that removes the leg's heat is bought before
        # cells and kits when it costs no more than the kits the heat would consume.
        return make(tick=2700, credits=3000, tiers=(0, 0, 0, 2, 0)), _none, _buy("shield")

    @case("rule5-endgame-kits")
    def _():
        return make(tick=2700, credits=3000, tiers=(0, 0, 0, 3, 0), items=(3, 0, 0, 0)), _none, _buy("repair_kit")

    @case("rule5-endgame-charge-fog")
    def _():
        return (make(variant="fog", tick=2700, credits=3000, tiers=(0, 0, 0, 3, 0), items=(3, 3, 0, 0)), _none,
                _buy("charge"))

    @case("rule5-endgame-switch-bit")
    def _():
        return (make(tick=2700, credits=3000, tiers=(0, 0, 0, 2, 0), items=(3, 3, 0, 0), bits=0b0101, active=0),
                _none, lambda a: a == {"type": "switch_bit", "bit": "punch"})

    @case("rule5-descent-first-move")
    def _():
        return (make(tick=2700, credits=3000, tiers=(4, 0, 0, 3, 0), items=(3, 3, 0, 0), fuel=1100), _none,
                _type("moves"))

    @case("rule5-descent-heat-kit")
    def _():
        return (make(depth=77, tiers=(0, 0, 0, 2, 0), items=(0, 2, 0, 0), hull=40, tick=2600, fuel=300),
                _set(endgame="descend", left_base=True), _use("repair_kit"))

    @case("rule5-descent-scan")
    def _():
        return (make(variant="fog", depth=84, tiers=(0, 0, 0, 2, 0), tick=2500, fuel=500, items=(3, 3, 0, 0)),
                _set(endgame="descend", left_base=True), lambda a: a == {"type": "scan"})

    @case("rule5-descent-detour", config="acceptance-scan-off")
    def _():
        s = make(depth=90)
        x, y = s.rig.x + 2, s.rig.y + 1
        # EX2-08: a detour needs a kit aboard (or hull above the dive's hit budget) and must
        # leave the k1/k2 fuel reserve on the rest of the dive.
        # EX3-03: below the vent the candidates also include core vein ore farther off, so the
        # detour taken is the most profitable one, not necessarily the placed tile.
        return (make(depth=90, tiers=(4, 0, 0, 2, 0), items=(0, 1, 0, 0), tick=2400, fuel=1100, place_ore=((x, y, NYX),)),
                _set(endgame="descend", left_base=True),
                lambda a: a["type"] == "move_to" and a["confirm"] is True and a["objective"] == "ticks")

    @case("rule5-descent-no-detour-without-kit", config="acceptance-scan-off")
    def _():
        # EX2-08: no kit and no more hull than three estimated hits: the ore is left.
        s = make(depth=90)
        x, y = s.rig.x + 2, s.rig.y + 1
        return (make(depth=90, tiers=(0, 0, 0, 2, 0), tick=2400, fuel=600, place_ore=((x, y, NYX),)),
                _set(endgame="descend", left_base=True), _type("moves"))

    @case("rule5-descent-keel-charge", config="acceptance-scan-off")
    def _():
        # Spine shaft to row 85, then a separate column down to row 97 above keel, at least
        # three columns from both gaps of rows 98-99: no non-keel tile of that band is known.
        world = _world(0)
        sx = _shaft(world, 85)[-1][0]
        gaps = [g for g in range(32) if world.terrain0[98, g] != KEEL]
        x = min((k for k in range(32) if world.terrain0[98, k] == KEEL and all(abs(k - g) >= 3 for g in gaps)),
                key=lambda k: (abs(k - sx), k))
        dig = [(xx, 85) for xx in range(min(sx, x), max(sx, x) + 1)] + [(x, yy) for yy in range(86, 98)]
        return (make(variant="fog", depth=85, dig=dig, pos=(x, 97), tiers=(0, 0, 0, 2, 0), tick=2500,
                     fuel=500, items=(0, 0, 1, 0)),
                _set(endgame="descend", left_base=True),
                lambda a: a == {"type": "use", "item": "charge", "dir": "D"})

    @case("rule6-recon-buys-shield", config="A-S1-dip")
    def _():
        return (make(tick=1500, credits=3000, tiers=(4, 4, 4, 0, 4), bits=0b1111, active=2, fuel=1100,
                     hull=300, ore_above=120), _none, _buy("shield"))

    @case("rule6-recon-dip-move", config="A-S1-dip")
    def _():
        return (make(depth=40, tick=1500, tiers=(2, 0, 2, 1, 0), fuel=540, ore_above=46),
                _set(recon="pending", left_base=True), lambda a: a["type"] == "move_to" and a["y"] == 73)

    @case("rule7-scan-fog-at-reset")
    def _():
        return make(variant="fog"), _none, lambda a: a == {"type": "scan"}

    @case("rule8-target-move")
    def _():
        return make(seed=1), _none, _type("move_to", "moves")

    @case("rule9-explore-dig", config="acceptance-scan-off")
    def _():
        return make(variant="fog", depth=10, ore_above=120), _none, lambda a: a == {"type": "moves", "seq": "DDDDDD"}

    @case("rule9-no-target-away-returns")
    def _():
        return make(depth=20, ore_above=120), _none, _type("moves", "return_to_base")

    @case("e017-full-hold-gaps-blocked-sells")
    def _():
        # Every known gap tile holds Tessaline: a crossing collects five (60 kg), which the full
        # 100 kg hold cannot take but the emptied hold can.
        return (make(cargo=(0, 0, 0, 4, 0, 0), tick=2700, tiers=(0, 0, 0, 2, 0), credits=3000, gap_ore=TESS,
                     gap_rows=(30, 31, 57, 98, 99)),
                _set(endgame="procure"), lambda a: a == {"type": "sell"})

    @case("e017-scan-disabled-empty-end-run", config="acceptance-scan-off")
    def _():
        return (make(tick=2700, tiers=(0, 0, 0, 2, 0), credits=3000, ore_above=120, keel_rows_solid=True),
                _set(endgame="procure"), lambda a: a == {"type": "end_run"})

    @case("e017-full-known-gap-move")
    def _():
        # Rows 99 of both deepest gaps hold Nyxshard that cannot fit (80 kg aboard of 100), so no
        # route reaches the depot; the rig, latched in ENDGAME, steps onto a reachable gap tile.
        world = _world(0)
        x, y = _shaft(world, 90)[-1]
        s = make(depth=90, cargo=(0, 0, 0, 0, 0, 2), tick=2700, tiers=(4, 0, 0, 2, 0), credits=3000, fuel=1100,
                 ore_above=120, gap_ore=NYX, gap_rows=(99,))
        return (s, _set(endgame="procure", left_base=True),
                lambda a: a["type"] == "move_to" and a["y"] == 98)

    def _vein_beside(world, shaft_depth, gap):
        """A 3-tile Aurelith vein `gap` columns right of the shaft bottom (lode zone)."""
        x, y = _shaft(world, shaft_depth)[-1]
        vx = x + gap
        return x, y, ((vx, y, AUR), (vx, y + 1, AUR), (vx + 1, y, AUR))

    @case("rule7-ring-approach-scan")
    def _():
        x, y, vein = _vein_beside(_world(0), 50, 3)
        return (make(depth=50, ore_above=120, place_ore=vein), _none, lambda a: a == {"type": "scan"})

    @case("rule7-ring-approach-truncates-move")
    def _():
        x, y, vein = _vein_beside(_world(0), 50, 8)
        return (make(depth=50, ore_above=120, place_ore=vein), _none,
                lambda a: a["type"] == "moves" and 0 < len(a["seq"]) < 8)

    def _keel_rig(gap_offset):
        world = _world(0)
        gaps = [g for g in range(32) if world.terrain0[30, g] != KEEL]
        g = max(gaps)
        x = g + gap_offset if g + gap_offset < 32 else min(gaps) - gap_offset
        return x, [(x, yy) for yy in range(1, 30)]

    @case("rule9-keel-gap-move", config="acceptance-scan-off")
    def _():
        x, shaft = _keel_rig(2)
        return (make(variant="fog", dig=shaft, pos=(x, 29), ore_above=120), _none,
                lambda a: a["type"] == "move_to" and a["y"] in (30, 31))

    @case("rule9-keel-scan")
    def _():
        world = _world(0)
        gaps = [g for g in range(32) if world.terrain0[30, g] != KEEL]
        x = next(xx for xx in range(32) if all(abs(xx - g) > 6 for g in gaps))
        return (make(variant="fog", dig=[(x, yy) for yy in range(1, 30)], pos=(x, 29), ore_above=120),
                _none, lambda a: a == {"type": "scan"})

    @case("rule9-lode-stub", config="acceptance-scan-off")
    def _():
        s = make(variant="fog", depth=52, ore_above=120)
        return (s, _set(explore=dict(pos=(s.rig.x, s.rig.y), phase="stub")),
                lambda a: a["type"] == "moves" and set(a["seq"]) <= {"L", "R"} and len(a["seq"]) == 6)

    @case("rule9-lode-bottom-sweep", config="acceptance-scan-off")
    def _():
        return (make(variant="fog", depth=69, ore_above=120), _none,
                lambda a: a["type"] == "moves" and set(a["seq"]) <= {"L", "R"})

    @case("rule6-recon-sample-into-row-74", config="A-S1-dip")
    def _():
        return (make(depth=73, tick=1500, tiers=(2, 0, 2, 1, 0), fuel=540, ore_above=46),
                _set(recon="active", recon_step="sample", left_base=True),
                lambda a: a == {"type": "moves", "seq": "D"})

    @case("rule6-recon-scan-in-row-74", config="A-S1-dip")
    def _():
        return (make(depth=74, tick=1500, tiers=(2, 0, 2, 1, 0), fuel=540, ore_above=46),
                _set(recon="active", recon_step="at_b", left_base=True), lambda a: a == {"type": "scan"})

    @case("rule6-recon-step-back-from-row-74", config="A-S1-dip")
    def _():
        return (make(depth=74, tick=1500, tiers=(2, 0, 2, 1, 0), fuel=540, ore_above=46),
                _set(recon="active", recon_step="at_b", recon_scanned={"b"}, left_base=True),
                lambda a: a == {"type": "moves", "seq": "U"})

    @case("rule6-s2-dip-move", config="A-S2-dip")
    def _():
        return (make(depth=40, tick=1500, tiers=(2, 0, 2, 2, 1), fuel=540, ore_above=46),
                _set(recon="pending", left_base=True), lambda a: a["type"] == "move_to" and a["y"] == 77)

    @case("rule5-finance-repairs-after-gate-shortfall")
    def _():
        # Shield T1 is owned, T2 (800) is unaffordable: financing is short, so the rig is serviced.
        return (make(tick=2700, credits=500, hull=60, tiers=(0, 0, 0, 1, 0)), _set(endgame="procure"),
                lambda a: a == {"type": "buy", "item": "repair", "qty": 40})

    @case("rule3-deadline-intent-latched-across-the-return")
    def _():
        # The deadline fired underground; on arrival ENDGAME starts before ordinary base service,
        # even though the inequality no longer holds at the base (tick 1000).
        return (make(tick=1000, credits=3000, cargo=(0, 1, 2, 0, 0, 0)),
                _set(deadline_intent=True, left_base=True), _buy("shield"))

    @case("rule2-cell-would-overflow-not-used")
    def _():
        # 240 kg of Nyxshard: the return needs more than the 250 fu aboard, but a 150 fu cell
        # would overflow the 300 fu tank by 100 (> half a cell), so rule 2 keeps it.
        return (make(depth=60, fuel=250, items=(1, 0, 0, 0), cargo=(0, 0, 0, 0, 0, 6), tiers=(0, 0, 3, 0, 0)),
                _none, _type("moves", "return_to_base"))

    return out
