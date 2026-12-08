"""DeepHaul RL environment: public observation, action table, legality mask, shaped reward.

Information rule: `encode` and `legal_mask` take a KnowledgeView (engine.knowledge_view(state)),
the public Config/RulesProfile, and the wrapper's own public counters (recalls used, deepest row
reached, credits earned from sales). They never see GameState, so the true terrain, ore, hazards
and hidden rules cannot leak. rl/tests/test_env.py checks this by perturbing hidden state.

The engine is this worktree's deephaul/ (the R2c engine at aa496b3; see rl/engine_path.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from rl import engine_path  # noqa: F401  (sys.path + pin)
from deephaul.core import constants as C
from deephaul.core import engine
from deephaul.core.types import BITS, ITEMS, LINES, KnowledgeView

# ---------------------------------------------------------------- action table
DIRS = "UDLR"
ACTIONS: list[tuple[str, dict | None]] = []
for _d in DIRS:
    ACTIONS.append((f"move_{_d}", {"type": "moves", "seq": _d}))
ACTIONS.append(("scan", {"type": "scan"}))
ACTIONS.append(("sell_all", {"type": "sell"}))
for _l in LINES:
    ACTIONS.append((f"buy_{_l}", {"type": "buy", "item": _l}))
for _b in BITS[1:]:
    ACTIONS.append((f"buy_{_b}", {"type": "buy", "item": _b}))
for _it in ITEMS:
    ACTIONS.append((f"buy_{_it}", {"type": "buy", "item": _it, "qty": 1}))
ACTIONS.append(("buy_refuel_max", None))   # qty = min(missing, 5 * credits): never refused for credits
ACTIONS.append(("buy_repair_max", None))   # qty = min(missing, credits // 2)
for _it in ("fuel_cell", "repair_kit", "recall"):
    ACTIONS.append((f"use_{_it}", {"type": "use", "item": _it}))
for _d in DIRS:
    ACTIONS.append((f"use_charge_{_d}", {"type": "use", "item": "charge", "dir": _d}))
for _b in BITS:
    ACTIONS.append((f"switch_{_b}", {"type": "switch_bit", "bit": _b}))
ACTIONS.append(("return_to_base", {"type": "return_to_base", "confirm": True}))
for _g in C.ORE_GLYPHS:
    ACTIONS.append((f"jettison_1{_g}", {"type": "jettison", "items": {_g: 1}}))
for _g in C.ORE_GLYPHS:
    ACTIONS.append((f"jettison_all{_g}", None))   # every held unit of one ore: 1 tick, like a multi-unit call
ACTION_NAMES = [n for n, _ in ACTIONS]
A = len(ACTIONS)
IDX = {n: i for i, n in enumerate(ACTION_NAMES)}
MOVE0 = IDX["move_U"]
I_SCAN, I_SELL = IDX["scan"], IDX["sell_all"]
I_BUY_LINE0, I_BUY_BIT0, I_BUY_ITEM0 = IDX["buy_tank"], IDX["buy_comb"], IDX["buy_fuel_cell"]
I_REFUEL, I_REPAIR = IDX["buy_refuel_max"], IDX["buy_repair_max"]
I_USE_CELL, I_USE_KIT, I_USE_RECALL = IDX["use_fuel_cell"], IDX["use_repair_kit"], IDX["use_recall"]
I_CHARGE0, I_SWITCH0, I_RTB, I_JET0 = IDX["use_charge_U"], IDX["switch_stock"], IDX["return_to_base"], IDX["jettison_1h"]
I_JETALL0 = IDX["jettison_allh"]
REC = ITEMS.index("recall")

# ---------------------------------------------------------------- observation layout
H, W = 120, 32
MAP_CH = 4          # terrain code, ore code, min(hz_pos,255), min(hz_tot,255)
N_TCODE = 13        # 0..11 terrain codes, 12 = out of bounds (used on the GPU)
N_OCODE = 7
TABLE_LEN = N_TCODE * 3 + N_OCODE * 2   # per-code dig ticks, fuel lo, fuel hi; per-ore value, mass


def _scalar_len() -> int:
    return len(_scalars_template())


@dataclass
class Counters:
    """Wrapper-side public history (derivable from the sequence of knowledge views/receipts)."""
    recalls_used: int = 0
    max_row: int = 0
    earned: int = 0          # credits received from sales (surface or depot)
    recall_limit: int | None = None
    rtb_blocked_tick: int = -1   # return_to_base was refused at this tick (no route): retry only after time passes
    home: tuple = ()             # public route-home estimate (see home_estimate); refreshed by the env
    home_key: tuple = ()         # (tick, x, y, lift, bit, tank, shield) when `home` was computed


def _known_fuel(kv: KnowledgeView, tile: int) -> int:
    if 2 <= tile <= 8:
        return C.dig_fuel(kv.know.burn_hi[C.burn_slot(tile)], tile, kv.rig.bit_active)
    return C.OPEN_MOVE_FUEL


def _at_base(kv: KnowledgeView, prof) -> bool:
    return kv.rig.y == 0 and prof.base_x[0] <= kv.rig.x <= prof.base_x[1]


def move_legal(kv: KnowledgeView, prof, direction: str) -> bool:
    """Mirror of physics._primitive_step's admission (bounds, keel, heat lock, sealed ore, hold,
    fuel at the known upper burn, tick budget) using public knowledge only."""
    rig = kv.rig
    dx, dy = C.DIRECTION_OFFSETS[direction]
    x, y = rig.x + dx, rig.y + dy
    if not (0 <= x < prof.width and 0 <= y < prof.height):
        return False
    tile = int(kv.know.terrain_k[y, x])
    if tile == 9:
        return False
    shield = rig.tiers[3]
    if C.heat_level(y, prof) - shield >= 2:
        return False
    ore_id = int(kv.know.ore_k[y, x])
    if ore_id and C.ore_sealed(y, shield, prof):
        return False
    mass = C.cargo_mass(rig.cargo) if dy == -1 or ore_id else 0
    if ore_id and mass + C.ORE_MASS[ore_id - 1] > prof.tier_value[2][rig.tiers[2]]:
        return False
    lift = C.lift_fuel(mass) if dy == -1 else 0
    if rig.fuel < _known_fuel(kv, tile) + lift:
        return False
    ticks = C.dig_ticks(tile, rig.bit_active) if 2 <= tile <= 8 else C.OPEN_MOVE_TICKS
    if dy == -1:
        ticks += C.lift_ticks(mass)
    return kv.tick + ticks <= kv.tick_budget


def legal_mask(kv: KnowledgeView, prof, ctr: Counters) -> np.ndarray:
    m = np.zeros(A, dtype=bool)
    if kv.outcome != "running":
        return m
    rig = kv.rig
    left = kv.tick_budget - kv.tick
    for i, d in enumerate(DIRS):
        m[MOVE0 + i] = move_legal(kv, prof, d)
    m[I_SCAN] = rig.fuel >= C.SCAN_FUEL and left >= C.SCAN_TICKS
    base = _at_base(kv, prof)
    cr = rig.credits
    if base:
        m[I_SELL] = any(rig.cargo) and left >= C.SELL_TICKS
        if left >= C.BUY_TICKS:
            for i in range(len(LINES)):
                tiers = prof.tier_value[i]
                t = rig.tiers[i] + 1
                m[I_BUY_LINE0 + i] = len(tiers) > 1 and t < len(tiers) and prof.tier_price[i][t] <= cr
            for j, b in enumerate(range(1, len(BITS))):
                price = prof.bit_price[b]
                m[I_BUY_BIT0 + j] = price >= 0 and not (rig.bits_owned >> b) & 1 and price <= cr
            for i in range(len(ITEMS)):
                ok = (prof.item_max[i] > 0 and rig.items[i] < prof.item_max[i]
                      and prof.item_price[i] <= cr)
                if i == REC and ctr.recall_limit is not None:
                    ok = ok and rig.items[REC] + ctr.recalls_used < ctr.recall_limit
                m[I_BUY_ITEM0 + i] = ok
        if left >= C.SERVICE_TICKS:
            m[I_REFUEL] = prof.tier_value[0][rig.tiers[0]] > rig.fuel and cr >= 1
            m[I_REPAIR] = prof.tier_value[1][rig.tiers[1]] > rig.hull and cr >= C.REPAIR_CREDITS_PER_HP
        if left >= C.SWITCH_TICKS:
            for b in range(len(BITS)):
                m[I_SWITCH0 + b] = bool((rig.bits_owned >> b) & 1) and rig.bit_active != b
    else:
        # zero-tick refusal guard: knowledge cannot change without ticks, so a route that was
        # unreachable stays unreachable until the tick changes
        m[I_RTB] = ctr.rtb_blocked_tick != kv.tick
    m[I_USE_CELL] = rig.items[0] > 0 and rig.fuel < prof.tier_value[0][rig.tiers[0]] and left >= C.USE_TICKS[0]
    m[I_USE_KIT] = rig.items[1] > 0 and rig.hull < prof.tier_value[1][rig.tiers[1]] and left >= C.USE_TICKS[1]
    rec_ok = rig.items[REC] > 0 and left >= C.USE_TICKS[REC]
    if ctr.recall_limit is not None:
        rec_ok = rec_ok and ctr.recalls_used < ctr.recall_limit
    m[I_USE_RECALL] = rec_ok
    if rig.items[2] > 0 and left >= C.USE_TICKS[2]:
        for i, d in enumerate(DIRS):
            dx, dy = C.DIRECTION_OFFSETS[d]
            x, y = rig.x + dx, rig.y + dy
            m[I_CHARGE0 + i] = 0 <= x < prof.width and 0 < y < prof.depot_row
    if left >= C.JETTISON_TICKS:
        for k in range(len(C.ORE_GLYPHS)):
            m[I_JET0 + k] = m[I_JETALL0 + k] = rig.cargo[k] > 0
    return m


def engine_action(i: int, kv: KnowledgeView, prof) -> dict:
    name, act = ACTIONS[i]
    if act is not None:
        return act
    rig = kv.rig
    if name.startswith("jettison_all"):
        k = C.ORE_GLYPHS.index(name[-1])
        return {"type": "jettison", "items": {name[-1]: int(rig.cargo[k])}}
    if name == "buy_refuel_max":
        missing = prof.tier_value[0][rig.tiers[0]] - rig.fuel
        return {"type": "buy", "item": "refuel", "qty": int(min(missing, C.REFUEL_FU_PER_CREDIT * rig.credits))}
    missing = prof.tier_value[1][rig.tiers[1]] - rig.hull
    return {"type": "buy", "item": "repair", "qty": int(min(missing, rig.credits // C.REPAIR_CREDITS_PER_HP))}


# ---------------------------------------------------------------- encoding
_PR = C.PRICE_RANGE
_BR = C.BURN_RANGE
_LOGP = math.log1p(max(hi for _, hi in _PR))


_TABLE_CACHE: dict = {}


def code_tables(kv: KnowledgeView) -> list[float]:
    k = kv.know
    key = (kv.rig.bit_active, k.burn_lo, k.burn_hi, k.price_lo, k.price_hi)
    out = _TABLE_CACHE.get(key)
    if out is None:
        if len(_TABLE_CACHE) > 4096:
            _TABLE_CACHE.clear()
        out = _TABLE_CACHE[key] = _code_tables(kv)
    return out


def _code_tables(kv: KnowledgeView) -> list[float]:
    """Per terrain code (0..12): dig ticks/7, known fuel lo/20, fuel hi/20 with the active bit
    (open-like codes cost 1 tick 1 fu; unknown/keel/OOB are 0). Per ore code (0..6): log value of
    the known price midpoint, mass/65."""
    bit = kv.rig.bit_active
    out = []
    for code in range(N_TCODE):
        if 2 <= code <= 8:
            s = C.burn_slot(code)
            out += [C.dig_ticks(code, bit) / 7.0,
                    C.dig_fuel(kv.know.burn_lo[s], code, bit) / 20.0,
                    C.dig_fuel(kv.know.burn_hi[s], code, bit) / 20.0]
        elif code in (1, 10, 11):
            out += [1 / 7.0, 1 / 20.0, 1 / 20.0]
        else:
            out += [0.0, 0.0, 0.0]
    out += [0.0, 0.0]
    for i in range(6):
        mid = (kv.know.price_lo[i] + kv.know.price_hi[i]) / 2
        out += [math.log1p(mid) / _LOGP, C.ORE_MASS[i] / 65.0]
    return out


HOME_LEN = 10
HOME_REFRESH_TICKS = 16
HOME_REFRESH_TILES = 6


def home_estimate(kv: KnowledgeView, prof) -> tuple:
    """The engine's own route preview to spawn (plan_path on the knowledge view, fuel objective,
    avoid_flagged) - the estimate a model gets from a return_to_base preview. Public only."""
    rig = kv.rig
    if _at_base(kv, prof):
        return (1.0, 0.0, 0.0, 0.0, 0.0, rig.fuel / 300.0, (kv.tick_budget - kv.tick) / 3000.0, 0.0, 0.0, 0.0)
    est = engine.plan_path(kv, prof.spawn, "fuel", True)
    if est is None:
        return (0.0,) * HOME_LEN
    f, t = est["est_fuel"], est["est_ticks"]
    return (1.0, f["mid"] / 1100.0, f["hi"] / 1100.0, t["hi"] / 3000.0, est["est_heat_dmg"]["hi"] / 100.0,
            max(-1.0, min(1.0, (rig.fuel - f["hi"]) / 300.0)),
            max(-1.0, min(1.0, (kv.tick_budget - kv.tick - t["hi"]) / 3000.0)),
            min(est["unknown_tiles"], 20) / 20.0, min(est["flagged_tiles"], 10) / 10.0, est["steps"] / 200.0)


def _home_key(kv: KnowledgeView) -> tuple:
    rig = kv.rig
    return (kv.tick, rig.x, rig.y, C.lift_fuel(C.cargo_mass(rig.cargo)), rig.bit_active, rig.tiers[0], rig.tiers[3])


def refresh_home(kv: KnowledgeView, prof, ctr: Counters) -> None:
    """Recompute the route-home estimate when it may be stale: 16 ticks elapsed, 6 tiles moved, a
    change of lift class, bit, tank or shield, or arrival at/departure from base."""
    key = _home_key(kv)
    old = ctr.home_key
    if (not old or key[0] - old[0] >= HOME_REFRESH_TICKS or abs(key[1] - old[1]) + abs(key[2] - old[2]) >= HOME_REFRESH_TILES
            or key[3:] != old[3:] or (key[2] == 0) != (old[2] == 0)):
        ctr.home = home_estimate(kv, prof)
        ctr.home_key = key


def _scalars(kv: KnowledgeView, prof, ctr: Counters) -> list[float]:
    rig = kv.rig
    fuel_cap = prof.tier_value[0][rig.tiers[0]]
    hull_cap = prof.tier_value[1][rig.tiers[1]]
    hold_cap = prof.tier_value[2][rig.tiers[2]]
    mass = C.cargo_mass(rig.cargo)
    s = [rig.x / 31.0, rig.y / 119.0, float(_at_base(kv, prof)),
         rig.fuel / 1100.0, rig.fuel / fuel_cap, fuel_cap / 1100.0,
         rig.hull / 300.0, rig.hull / hull_cap, hull_cap / 300.0,
         rig.credits / 10000.0, math.log1p(max(rig.credits, 0)) / 11.0,
         mass / max(hold_cap, 1), hold_cap / 680.0, mass / 680.0,
         C.lift_fuel(mass) / 10.0, C.lift_ticks(mass) / 2.0,
         rig.y * (1 + C.lift_fuel(mass)) / 300.0,                  # fuel to climb straight up an open shaft
         kv.tick / kv.tick_budget, (kv.tick_budget - kv.tick) / 3000.0]
    s += [c / 20.0 for c in rig.cargo]
    for i in range(len(LINES)):
        s += [1.0 if rig.tiers[i] == t else 0.0 for t in range(5)]
    s += [float((rig.bits_owned >> b) & 1) for b in range(4)]
    s += [1.0 if rig.bit_active == b else 0.0 for b in range(4)]
    s += [rig.items[i] / max(prof.item_max[i], 1) for i in range(4)]
    for i, (lo, hi) in enumerate(_PR):
        span = hi - lo
        s += [(kv.know.price_lo[i] - lo) / span, (kv.know.price_hi[i] - lo) / span,
              float(kv.know.price_lo[i] == kv.know.price_hi[i])]
    for i, (lo, hi) in enumerate(_BR):
        span = hi - lo
        s += [(kv.know.burn_lo[i] - lo) / span, (kv.know.burn_hi[i] - lo) / span]
    gas, cave = kv.know.dmg_seen
    s += [float(gas >= 0), max(gas, 0) / 45.0, float(cave >= 0), max(cave, 0) / 30.0,
          float(kv.know.heat_rate_seen >= 0), max(kv.know.heat_rate_seen, 0) / 9.0]
    s += [min(n, 50) / 50.0 for n in kv.sold_surface]
    shield = rig.tiers[3]
    for dy in (0, 1, 2, 4, 8):
        yy = min(rig.y + dy, prof.height - 1)
        s.append(max(0, C.heat_level(yy, prof) - shield) / 3.0)
    lim = ctr.recall_limit
    s += [ctr.recalls_used / 4.0, float(lim is not None),
          0.0 if lim is None else max(lim - ctr.recalls_used, 0) / 1.0,
          ctr.max_row / 119.0, ctr.earned / 10000.0, math.log1p(ctr.earned) / 11.0]
    # route home: the engine's preview estimate, its age, and the fuel/ticks spent since it was taken
    home = ctr.home or (0.0,) * HOME_LEN
    hk = ctr.home_key or _home_key(kv)
    s += list(home)
    s += [(kv.tick - hk[0]) / HOME_REFRESH_TICKS, (abs(rig.x - hk[1]) + abs(rig.y - hk[2])) / HOME_REFRESH_TILES]
    s += code_tables(kv)
    return s


def _scalars_template():
    cfg = engine.make_config(mode="haul", variant="fog", call_cap=65535)
    st = engine.reset(10_000_000, cfg)   # a training seed (layout only)
    return _scalars(engine.knowledge_view(st), C.profile(cfg.profile), Counters())


def encode(kv: KnowledgeView, prof, ctr: Counters, map_out: np.ndarray, scal_out: np.ndarray) -> None:
    """Write the observation into preallocated buffers: map_out (4,120,32) uint8, scal_out (S,) f32."""
    k = kv.know
    map_out[0] = k.terrain_k
    map_out[1] = k.ore_k
    np.minimum(k.hz_pos, 255, out=map_out[2], casting="unsafe")
    np.minimum(k.hz_tot, 255, out=map_out[3], casting="unsafe")
    scal_out[:] = _scalars(kv, prof, ctr)


S = None  # set lazily (needs an engine reset); use scalar_len()


def scalar_len() -> int:
    global S
    if S is None:
        S = _scalar_len()
    return S


# ---------------------------------------------------------------- reward
@dataclass
class RewardCfg:
    gamma: float = 0.999
    w_depth: float = 1.0       # potential: w_depth * deepest_row / 119
    w_earn: float = 1e-4       # potential: w_earn * credits earned from sales
    haul_scale: float = 1e-4   # terminal: haul_scale * Haul (0 unless arrived)
    # "zero": Phi(terminal) = 0, potential-based, policy-invariant (the default design).
    # "keep": the potential is NOT removed at terminals, so depth and sales are rewarded even on
    #         failure. Not policy-invariant: a labelled diagnostic only.
    terminal_potential: str = "zero"
    # "potential" (above) or "econ" (NOT policy-invariant):
    #   r = econ_kappa * sale credits this step (surface or depot, kept at any terminal)
    #     + depth potential with weight econ_w_depth and Phi(terminal) = 0
    #     + econ_arrival_bonus on arrival
    mode: str = "potential"
    econ_kappa: float = 1e-3
    econ_w_depth: float = 0.3
    econ_arrival_bonus: float = 2.0


def potential(ctr: Counters, rc: RewardCfg) -> float:
    if rc.mode == "econ":
        return rc.econ_w_depth * ctr.max_row / 119.0
    return rc.w_depth * ctr.max_row / 119.0 + rc.w_earn * ctr.earned


# ---------------------------------------------------------------- env
@dataclass
class EpisodeStats:
    seed: int = 0
    steps: int = 0
    shaped_return: float = 0.0
    rejected: dict = field(default_factory=dict)


class DeepHaulEnv:
    """Single-letter-move macro-set environment. step() returns (reward, done, info)."""

    def __init__(self, recall_limit: int | None = None, reward: RewardCfg | None = None,
                 variant: str = "fog", call_cap: int = 65535, action_set: str = "macro"):
        self.cfg = engine.make_config(mode="haul", variant=variant, call_cap=call_cap, action_set=action_set)
        self.prof = C.profile(self.cfg.profile)
        self.rc = reward or RewardCfg()
        self.recall_limit = recall_limit
        self.state = None
        self.kv = None
        self.mask = None

    # -- episode control
    def reset_world(self, world, seed: int):
        self.state = engine.initial_state(world, self.cfg)
        self.kv = engine.knowledge_view(self.state)
        self.ctr = Counters(recall_limit=self.recall_limit, max_row=self.kv.rig.y)
        self.ep = EpisodeStats(seed=seed)
        self.phi = potential(self.ctr, self.rc)
        refresh_home(self.kv, self.prof, self.ctr)
        self.mask = legal_mask(self.kv, self.prof, self.ctr)

    def reset(self, seed: int):
        self.reset_world(engine.generate_world(seed, self.cfg), seed)

    def write_obs(self, map_out, scal_out, mask_out):
        encode(self.kv, self.prof, self.ctr, map_out, scal_out)
        mask_out[:] = self.mask

    def step(self, a: int):
        if not self.mask[a]:
            raise ValueError(f"masked action {ACTION_NAMES[a]}")
        return self.step_engine(engine_action(a, self.kv, self.prof))

    def step_engine(self, act: dict | None):
        """Apply one engine action dict (tests use this to replay logged games)."""
        self.kv_tick_before = self.kv.tick
        self.state, reply = engine.step(self.state, act)
        kv = self.kv = engine.knowledge_view(self.state)
        ep = self.ep
        ep.steps += 1
        # rejection of a mask-allowed action: an error, or a movement that executed nothing
        why = None
        if reply.get("kind") != "result":
            why = "preview"
        elif reply["error"] is not None:
            why = reply["error"]
        elif act is not None and act["type"] in ("moves", "return_to_base") and reply["executed"] == 0 and kv.outcome == "running":
            why = "refused:" + str(reply["interrupted"])
        ctr = self.ctr
        if why is not None:
            why = f"{act['type'] if act else 'none'}:{why}"
            ep.rejected[why] = ep.rejected.get(why, 0) + 1
            if act is not None and act["type"] == "return_to_base" and kv.tick == self.kv_tick_before:
                ctr.rtb_blocked_tick = kv.tick
        if act is not None and act["type"] == "use" and act["item"] == "recall" and reply.get("ok"):
            ctr.recalls_used += 1
        # sale proceeds are public (receipt events); depot sale happens at arrival
        sale = 0
        for e in reply.get("events", ()):
            if e.get("e") == "sell":
                sale += e["credits"]
        ctr.earned += sale
        ctr.max_row = max(ctr.max_row, kv.rig.y)
        if kv.outcome == "running":
            refresh_home(kv, self.prof, ctr)
        done = kv.outcome != "running"
        stuck = False
        if not done:
            self.mask = legal_mask(kv, self.prof, ctr)
            if not self.mask.any():
                done = stuck = True
        else:
            self.mask = np.zeros(A, dtype=bool)
        rc = self.rc
        if rc.mode == "econ":
            r = rc.econ_kappa * sale
            if done:
                r += (rc.econ_arrival_bonus if kv.outcome == "arrived" else 0.0) - self.phi
                self.phi = 0.0
            else:
                phi1 = potential(ctr, rc)
                r += rc.gamma * phi1 - self.phi
                self.phi = phi1
        elif done:
            haul = engine.haul(self.state) if kv.outcome == "arrived" else 0
            phi_end = 0.0 if rc.terminal_potential == "zero" else rc.gamma * potential(ctr, rc)
            r = rc.haul_scale * haul + phi_end - self.phi
            self.phi = 0.0
        else:
            phi1 = potential(ctr, rc)
            r = rc.gamma * phi1 - self.phi
            self.phi = phi1
        ep.shaped_return += r
        info = None
        if done:
            info = dict(seed=ep.seed, outcome="stuck" if stuck else kv.outcome,
                        haul=engine.haul(self.state) if kv.outcome == "arrived" else 0,
                        ticks=kv.tick, steps=ep.steps, max_row=ctr.max_row, earned=ctr.earned,
                        recalls_used=ctr.recalls_used, shaped_return=ep.shaped_return,
                        rejected=dict(ep.rejected), credits_end=kv.rig.credits,
                        tiers=list(kv.rig.tiers))
        return r, done, info
