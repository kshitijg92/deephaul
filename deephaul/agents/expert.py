"""The frozen scripted expert (spec dh-0.2.1 §6.5 and E-017): a latched state machine.

Agent-side bundle entry point. It reads the observation JSON only, prices routes with
``dh_api.local_preview`` at no call cost and imports nothing but ``dh_api`` and its
own helper module. The configuration comes from ``expert_configs.json`` next to this
file: ``selected[variant]`` names a configuration by its SHA-256, and the §8.3
acceptance configuration is the default until tuning freezes a selection.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dh_api.obs import Knowledge, KnowledgeView, decode_obs
from dh_api.policy import Action, EpisodeInfo, Obs, Policy
from dh_api.public_rules import (
    BITS, CELL_FU, HAZARD_MIN_ROW, KIT_HP, LINES, MOVES_MAX, ORE_GLYPHS, ORE_MASS, RING_DIST, SCAN_FUEL, SCAN_R,
    SCAN_TICKS, USE_TICKS, VEIN_SPEC, armour, burn_slot, dig_fuel, dig_ticks, heat_level, lift_fuel, lift_ticks,
    profile, unit_price,
)

from .expert_helpers import (
    OPEN_MOVE_FUEL, RECON_S1_TIER, RECON_S2_TIER, CELL, RECON_HULL_PCT, RECON_S1_SCANNER, RECON_S2_SCANNER, CELL_OVERFLOW_DIVISOR, CHARGE, CHARGE_RADIUS, DETOUR_MARGIN_TICKS, DETOUR_RADIUS,
    DEADLINE_MARGIN_TICKS, DIRS, DIVE_AVOID_PERMILLE, SCAN_DISC_NUM, SCAN_DISC_DEN, HOLD_FREIGHT_TIER, STOCK_DIVISOR, LEAN_BLOB_MAX, LEAN_KNOWN_PCT, LEAN_ORE_PERMILLE, DIVE_PROSPECT_STEPS, PRICE_MID_DIVISOR, DIVE_DETOUR_MAX, DIVE_DETOUR_RADIUS, DIVE_EXTRA_HITS, DIVE_SPARE_WEALTH, PERMILLE, ENDGAME_CELLS_MAX, ENDGAME_KIT_HITS, ENDGAME_KITS_MAX,
    EXPLORE_DIG_ROWS, EXPLORE_STUB_ROWS, EXPLORE_STUB_TILES, FUEL_VALUE_DIVISOR, HAZARD_WEIGHT, HOLD,
    HULL, KEEL, KIT, KIT_HULL_PCT, LATE_GAME_PCT, NATURAL, NO_TARGET_TRIP_TICKS, OPENISH, PERCENT,
    RECALL, RECALL_BUY_USE_TICKS, RECALL_HULL_PCT, RECALL_USE_TICKS, REFUEL_FU_PER_CREDIT,
    REPAIR_BELOW_PCT, REPAIR_CREDITS_PER_HP, RETURN_CARGO_PCT, RETURN_HULL_PCT, RUBBLE, SCANNER,
    SCAN_UNKNOWN_PCT, SHIELD, SWITCH_SAVING_TICKS, TANK, UNKNOWN, Beliefs, Geometry, Mods,
    MultEstimator, Router, TripContext, best_target, cargo_mass, trip_estimate, ceil_div, find_clusters,
    financing_sale, fuel_low, fuel_ok, geometry, hazard_probability_map, largest_cluster, last_leg, make_beliefs,
    map_digest, pct_le, planning_view, probe_answer, ring_class_map, root_mods, route_cells, seam_cluster, shaft,
)

CONFIG_PATH = Path(__file__).with_name("expert_configs.json")


@dataclass(frozen=True)
class Last:
    """The previous call's emitted action, its rule, and the state it was chosen in."""
    action: Action
    purpose: tuple
    pos: tuple[int, int]
    tick: int
RECON_MODES = ("off", "S1-dip", "S2-dip")


# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------

def config_sha256(config: dict) -> str:
    """Bare SHA-256 of the canonical JSON of one configuration (agent.config_sha256)."""
    data = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExpertConfig:
    name: str
    priority: tuple[str, ...]
    R: int
    k1: Fraction
    k2: int
    k_end: Fraction
    recon: str
    scan: bool

    @classmethod
    def from_dict(cls, data: dict) -> "ExpertConfig":
        if data["recon"] not in RECON_MODES:
            raise ValueError("unknown reconnaissance mode")
        return cls(data["name"], tuple(data["priority"]), int(data["R"]), Fraction(data["k1"]),
                   int(data["k2"]), Fraction(data["k_end"]), data["recon"], bool(data["scan"]))


def load_configs(path: Path = CONFIG_PATH) -> dict:
    data = json.loads(path.read_bytes())
    records = {}
    for record in [*data["grid"], data["acceptance"], data["acceptance_scan_disabled"]]:
        if config_sha256(record["config"]) != record["config_sha256"]:
            raise ValueError("expert configuration digest mismatch")
        records[record["config_sha256"]] = record["config"]
    data["by_sha"] = records
    return data


def selected_config(variant: str, path: Path = CONFIG_PATH) -> ExpertConfig:
    data = load_configs(path)
    return ExpertConfig.from_dict(data["by_sha"][data["selected"][variant]])


# ----------------------------------------------------------------------------------
# Per-call context: every estimate is a lazy function of the public observation
# ----------------------------------------------------------------------------------

class Ctx:
    def __init__(self, policy: "ExpertPolicy", obs: Obs, kv0: KnowledgeView):
        self.p = policy
        self.obs = obs
        self.kv0 = kv0
        self.kv = planning_view(kv0, policy.oracle)
        self.geo: Geometry = policy.geometry(kv0.profile)
        self.prof = self.geo.prof
        self.rig = kv0.rig
        self.pos = (self.rig.x, self.rig.y)
        self.bel: Beliefs = make_beliefs(kv0, policy.oracle)
        self.digest = map_digest(self.kv)
        tiers = self.rig.tiers
        self.fuel_cap = self.prof.tier_value[TANK][tiers[TANK]]
        self.hull_cap = self.prof.tier_value[HULL][tiers[HULL]]
        self.cap = self.prof.tier_value[HOLD][tiers[HOLD]]
        self.mass = cargo_mass(self.rig.cargo)
        self.at_base = self.geo.at_base(*self.pos)
        self.fog = kv0.variant == "fog"
        self.cfg: ExpertConfig = policy.cfg
        self.root = root_mods(self.kv)
        # dh-0.3 allows one recall use per game and shows status.recalls_used (absent under dh-0.2.1).
        # Once it is spent, the engine refuses every recall use and purchase.
        self.recall_spent = kv0.recalls_used is not None and kv0.recalls_used > 0

    def plan(self, target, objective="fuel", mods: Mods | None = None, avoid=True):
        return self.p.router.plan(self.kv, self.digest, mods or self.root, target, objective, avoid)

    @cached_property
    def clusters(self):
        return find_clusters(self.kv, self.geo)

    @cached_property
    def rings(self):
        return ring_class_map(self.kv, self.clusters)

    @cached_property
    def pmap(self):
        return hazard_probability_map(self.kv, self.geo, self.rings, self.p.mult.value, self.bel)

    @cached_property
    def dive_pmap(self):
        """Tile hazard probabilities with every vein ring identified so far, mined out or not (EX2-10)."""
        return hazard_probability_map(self.kv, self.geo, self.p.ring_memory, self.p.mult.value, self.bel)

    @cached_property
    def dive_view(self):
        """EX2-10: the planning view for dive routes. Tiles whose hazard estimate reaches
        DIVE_AVOID_PERMILLE (vein rings, in practice) carry a positive reading, so plan_path's
        flagged-tile penalty steers the dive around them where a route exists."""
        risky = self.dive_pmap * PERMILLE >= DIVE_AVOID_PERMILLE
        if self.geo.vent_rows is not None:
            # Below the vent the core veins are the dive's cargo: there a tile with a reading
            # follows its reading, and only unread tiles carry the prior (EX4-01).
            top = self.geo.vent_rows[0]
            risky[top:] &= self.kv.know.hz_tot[top:] == 0
        return self._marked(risky)

    @cached_property
    def hazard_view(self):
        """EX4-01: the planning view for working trips. An unread tile whose prior hazard
        estimate reaches DIVE_AVOID_PERMILLE carries a positive reading; a tile that has been
        read follows its readings. With no scan information the expert so routes on its
        priors; a scan replaces the prior tile by tile."""
        risky = (self.dive_pmap * PERMILLE >= DIVE_AVOID_PERMILLE) & (self.kv.know.hz_tot == 0)
        for y in range(self.kv.height):
            if heat_level(y, self.prof) > self.rig.tiers[SHIELD]:
                risky[y, :] = True      # plan_path does not price heat: a working trip keeps out of hot rows
        return self._marked(risky)

    def _marked(self, risky):
        """The planning view with a positive reading on every `risky` tile, and its digest."""
        know = self.kv.know
        risky = (risky | self.sealed) & (know.hz_pos == 0)
        if not risky.any():
            return self.kv, self.digest
        hz_pos = know.hz_pos.copy()
        hz_pos[risky] = 1
        marked = Knowledge(know.terrain_k, know.ore_k, hz_pos, np.maximum(know.hz_tot, hz_pos), know.price_lo,
                           know.price_hi, know.burn_lo, know.burn_hi, know.dmg_seen, know.heat_rate_seen)
        return replace(self.kv, know=marked), sha256(self.digest + risky.tobytes()).digest()

    @cached_property
    def sealed(self):
        """EX5-01: known ore the shield cannot cut. plan_path does not know the seal, so every
        marked view carries these tiles as positive readings and routes go round them."""
        know = self.kv.know
        mask = np.zeros(know.ore_k.shape, dtype=bool)
        for lo, hi, level in self.prof.heat_bands:
            if level > self.rig.tiers[SHIELD]:
                mask[lo:hi + 1] = (know.ore_k[lo:hi + 1] > 0) & (know.terrain_k[lo:hi + 1] != UNKNOWN)
        return mask

    def crosses_sealed(self, start, seq: str) -> bool:
        return any(self.sealed[y, x] for x, y in route_cells(start[0], start[1], seq))

    @cached_property
    def safe_return(self):
        """EX3-01: the fuel-objective route home on a view where every tile that can hold a
        hazard is marked, so plan_path digs fresh rock only where no open way exists."""
        kv, digest = self._marked(self.pmap > 0)
        # EX6-14: vent glass holds no hazard and so is never marked; a return that tunnels through
        # it to spare marked rock takes the row's heat. Rows hotter than the shield are closed in
        # the planning copy unless the rig stands in one.
        hot = [y for y in range(kv.height) if heat_level(y, self.prof) > self.rig.tiers[SHIELD]]
        if hot and self.rig.y not in hot:
            k = kv.know
            terrain = k.terrain_k.copy()
            terrain[hot] = KEEL
            closed = Knowledge(terrain, k.ore_k, k.hz_pos, k.hz_tot, k.price_lo, k.price_hi, k.burn_lo, k.burn_hi,
                               k.dmg_seen, k.heat_rate_seen)
            route = self.p.router.plan(replace(kv, know=closed), sha256(digest + bytes(hot)).digest(), self.root,
                                       self.geo.spawn, "fuel", True)
            if route is not None:
                return route
        return self.p.router.plan(kv, digest, self.root, self.geo.spawn, "fuel", True)

    @cached_property
    def dive_wall_view(self):
        """EX6-10: the dive view with every tile read positive (and still at the avoidance
        threshold after all its readings) made impassable in the planning copy. plan_path's
        flagged-tile penalty is worth about fifty ticks; a tile read positive is a near-certain
        hit, so the dive goes round it wherever a route exists."""
        know = self.kv.know
        wall = (know.hz_pos > 0) & (self.dive_pmap * PERMILLE >= DIVE_AVOID_PERMILLE)
        kv, digest = self.dive_view
        if not wall.any():
            return None
        terrain = kv.know.terrain_k.copy()
        terrain[wall] = KEEL
        k = kv.know
        walled = Knowledge(terrain, k.ore_k, k.hz_pos, k.hz_tot, k.price_lo, k.price_hi, k.burn_lo, k.burn_hi,
                           k.dmg_seen, k.heat_rate_seen)
        return replace(kv, know=walled), sha256(digest + wall.tobytes()).digest()

    def plan_dive(self, target, objective="ticks", mods: Mods | None = None, marked: bool = True,
                  walls: bool = True):
        mods = mods or self.root
        if marked and walls and self.dive_wall_view is not None:
            kv, digest = self.dive_wall_view
            route = self.p.router.plan(kv, digest, mods, target, objective, True)
            if route is not None:
                return route
        kv, digest = self.dive_view if marked else (self.kv, self.digest)
        return self.p.router.plan(kv, digest, mods, target, objective, True)

    def dive_risk(self, start, seq: str) -> float:
        """Expected hazard hits on the tiles a route digs."""
        return sum(float(self.dive_pmap[y, x]) for x, y in route_cells(start[0], start[1], seq))

    @cached_property
    def shaft(self):
        return shaft(self.kv, self.geo)

    @cached_property
    def ret_route(self):
        """The rig -> spawn fuel preview (the route return_to_base would take)."""
        return self.plan(self.geo.spawn, "fuel")

    @cached_property
    def return_fuel(self) -> int | None:
        """Actual rig->base upper fuel estimate: 0 at base, None (+inf) without a route."""
        if self.at_base:
            return 0
        return None if self.ret_route is None else self.ret_route["est_fuel"]["hi"]

    def recall_ok(self) -> bool:
        items = self.rig.items
        return not self.recall_spent and (
            bool(items[RECALL]) or (self.at_base and self.rig.credits >= self.prof.item_price[RECALL]
                                    and items[RECALL] < self.prof.item_max[RECALL]))

    def trip_context(self, bit: int | None = None) -> TripContext:
        base, digest = self.hazard_view        # EX4-01: trips are routed on the prior-marked view
        kv = base
        if bit is not None and bit != self.rig.bit_active:
            kv = self.p.router.view(base, Mods(self.rig.x, self.rig.y, self.rig.cargo, self.rig.tiers, bit))
        ret = self.p.router.plan(base, digest, root_mods(kv), self.geo.spawn, "fuel", True)
        items, price = self.rig.items, self.prof.item_price[RECALL]
        seam_recall = not self.recall_spent and (bool(items[RECALL]) or (
            self.at_base and items[RECALL] < self.prof.item_max[RECALL]
            and self.rig.credits - price >= ceil_div(self.fuel_cap, REFUEL_FU_PER_CREDIT)))
        return TripContext(kv, digest, self.geo, self.bel, self.p.router, self.pmap, self.cap,
                           self.rig.fuel, self.cfg.k1, self.cfg.k2, ret, self.recall_ok(),
                           seam_recall_ok=seam_recall)

    def invalid_keys(self):
        sig = (self.rig.cargo, self.digest)
        return frozenset(k for k, s in self.p.invalid.items() if s == sig)

    @cached_property
    def best_trip(self):
        return best_target(self.trip_context(), self.clusters, self.invalid_keys())

    @cached_property
    def est_next_trip(self) -> int:
        return self.best_trip.ticks if self.best_trip is not None else NO_TARGET_TRIP_TICKS

    @cached_property
    def last_leg(self):
        return last_leg(self.kv, self.digest, self.geo, self.p.router, self.shaft[0], self.at_base)

    @cached_property
    def deadline(self) -> bool:
        """tick + est_next_trip + k_end * est_last_leg.ticks + 60 > tick_budget (E-017: needs the leg)."""
        leg = self.last_leg
        if leg is None:
            return False
        k = self.cfg.k_end
        lhs = (self.kv.tick + self.est_next_trip + DEADLINE_MARGIN_TICKS) * k.denominator + k.numerator * leg.ticks
        return lhs > self.kv.tick_budget * k.denominator

    @cached_property
    def fuel_supply(self) -> int:
        """Fuel aboard plus carried cells that rule 2 can ever use (a cell may not overflow
        the tank by more than half, so a tank below half a cell never uses one)."""
        usable = CELL_OVERFLOW_DIVISOR * self.fuel_cap >= CELL_FU
        return self.rig.fuel + (CELL_FU * self.rig.items[CELL] if usable else 0)

    @cached_property
    def late(self) -> bool:
        return PERCENT * self.kv.tick >= LATE_GAME_PCT * self.kv.tick_budget

    def dive_funded(self, price: int) -> bool:
        """EX2-09: before the late-game reserve applies, a rule-4 purchase must leave the dive
        bill within reach: the credits after it, plus the net earnings rate so far (credits
        plus equipment bought, less the starting credits, per tick) over the ticks left before
        the rule-5 deadline, cover R plus the gate and the last-leg consumables."""
        leg, rig, prof = self.last_leg, self.rig, self.prof
        if self.late or leg is None or not self.kv.tick:
            return True
        paid = sum(sum(prof.tier_price[i][:t + 1]) for i, t in enumerate(rig.tiers))
        paid += sum(prof.bit_price[b] for b in range(len(BITS)) if rig.bits_owned & (1 << b))
        earned = rig.credits + paid - prof.start_credits
        k = self.cfg.k_end
        left = (self.kv.tick_budget - self.kv.tick - DEADLINE_MARGIN_TICKS) * k.denominator - k.numerator * leg.ticks
        bill = (self.cfg.R + self.unpaid_gate + self.cool_shield
                + max(0, self.cells_needed(leg) - rig.items[CELL]) * prof.item_price[CELL]
                + max(0, self.kits_needed(leg) - rig.items[KIT]) * prof.item_price[KIT])
        return earned * left >= (bill - rig.credits + price) * self.kv.tick * k.denominator

    # --- endgame quantities (rule 5) ---
    def heat_per_tick(self, y: int) -> int:
        """Applied heat per tick in row y at the current shield and hull (estimated rate)."""
        if heat_level(y, self.prof) - self.rig.tiers[SHIELD] != 1:
            return 0
        return armour(self.bel.heat, self.rig.tiers[HULL])

    def cells_needed(self, leg) -> int:
        fuel = leg.fuel
        if self.at_base:
            # EX3-02: the dive follows the ring-marked route, which can be longer than est_last_leg's.
            route = self.plan_dive((self.shaft[0], self.prof.depot_row), "ticks")
            if route is not None:
                fuel = max(fuel, route["est_fuel"]["hi"])
        return min(ENDGAME_CELLS_MAX, self.prof.item_max[CELL],
                   ceil_div(max(0, fuel - self.fuel_cap), CELL_FU))

    def kits_for(self, heat: int) -> int:
        """Uncapped kits covering `heat` plus the hit allowance on a full hull (rule 5.4; EX2-03)."""
        need = heat + (ENDGAME_KIT_HITS + DIVE_EXTRA_HITS + self.blind_hits) * self.bel.hit_hp - (self.hull_cap - 1)
        return ceil_div(max(0, need), KIT_HP)

    @cached_property
    def blind_hits(self) -> int:
        """EX4-03: expected hazard hits, rounded up, on the tiles of the dive route from the
        base that carry no reading (the prior where nothing has been read). Zero away from
        the base, where the kit list cannot change."""
        if not self.at_base:
            return 0
        route = self.plan_dive((self.shaft[0], self.prof.depot_row), "ticks")
        if route is None:
            return 0
        tot = self.kv.know.hz_tot
        cells = route_cells(self.rig.x, self.rig.y, route["seq"])
        return int(np.ceil(sum(float(self.dive_pmap[y, x]) for x, y in cells if tot[y, x] == 0)))

    @cached_property
    def kit_max(self) -> int:
        return min(ENDGAME_KITS_MAX, self.prof.item_max[KIT])

    @cached_property
    def cool_shield(self) -> int:
        """Price of the shield tier above the gate that removes the leg's heat, when that is
        cheaper than the kits the heat would consume or no kit load covers the heat (EX2-02);
        0 when the heat is carried on kits."""
        leg, tier, price = self.last_leg, self.geo.mandatory + 1, self.prof.tier_price[SHIELD]
        if (tier < len(price) and self.rig.tiers[SHIELD] <= self.geo.mandatory
                and (self.seam_level > self.geo.mandatory or self.p.lean)):
            return price[tier]      # EX5-05: sealed ore is known, or the lode is lean: the dive may meet a seam
        if leg is None or not leg.heat or self.rig.tiers[SHIELD] > self.geo.mandatory or tier >= len(price):
            return 0
        hot, cool = self.kits_for(leg.heat), self.kits_for(0)
        if hot > self.kit_max or price[tier] <= (hot - cool) * self.prof.item_price[KIT]:
            return price[tier]
        return 0

    def kits_needed(self, leg, cooled: bool | None = None) -> int:
        cooled = bool(self.cool_shield) if cooled is None else cooled
        return min(self.kit_max, self.kits_for(0 if cooled else leg.heat))

    def charge_needed(self) -> bool:
        if not self.fog or not self.prof.keel_rows or self.prof.item_max[CHARGE] == 0:
            return False
        rows = self.prof.keel_rows[-1]
        known = self.kv.know.terrain_k[min(rows):max(rows) + 1]
        return not np.any((known != UNKNOWN) & (known != KEEL))

    @cached_property
    def seam_level(self) -> int:
        """EX5-01: the highest heat level of a row in which ore is known (0 if none). Ore in a
        heat row is sealed: it is cut only at a shield tier of at least that level."""
        know, level = self.kv.know, 0
        for lo, hi, lv in self.prof.heat_bands:
            rows = slice(lo, hi + 1)
            if np.any((know.ore_k[rows] > 0) & (know.terrain_k[rows] != UNKNOWN)):
                level = max(level, lv)
        return min(level, len(self.prof.tier_value[SHIELD]) - 1)

    @cached_property
    def lean_lode(self) -> bool:
        """EX5-04: observable evidence of a lean lode. At least LEAN_KNOWN_PCT of the lode band
        is known, the ore tiles ever seen in it number fewer than LEAN_ORE_PERMILLE per thousand
        known tiles, and no lode cluster larger than LEAN_BLOB_MAX tiles has ever been seen."""
        rows = next(((lo, hi) for name, lo, hi in self.prof.bands if name == "lode"), None)
        if rows is None or self.p.ore_seen is None or not self.prof.heat_bands:
            return False
        band = slice(rows[0], rows[1] + 1)
        terrain = self.kv.know.terrain_k[band]
        known = int(np.count_nonzero(terrain != UNKNOWN))
        ore = int(np.count_nonzero(self.p.ore_seen[band]))
        return (self.p.lode_blob <= LEAN_BLOB_MAX and PERCENT * known >= LEAN_KNOWN_PCT * terrain.size
                and PERMILLE * ore < LEAN_ORE_PERMILLE * known)

    @cached_property
    def ore_stock(self) -> int:
        """EX6-09: surface sale value, at estimated prices and with the market's saturation, of
        the ore the rig knows of and can cut above the vent band."""
        top = self.geo.vent_rows[0] if self.geo.vent_rows is not None else self.prof.depot_row
        counts = [0] * len(ORE_GLYPHS)
        shield = self.rig.tiers[SHIELD]
        for cl in self.clusters:
            if cl.key[0] >= top or any(heat_level(y, self.prof) > shield for _, y in cl.tiles):
                continue
            counts[cl.ore - 1] += len(cl.tiles)
        sold = self.kv.sold_surface
        return sum(unit_price(p, s0 + k) for p, n, s0 in zip(self.bel.price, counts, sold) for k in range(n))

    def stock_funded(self, price: int) -> bool:
        """EX6-09: the credits left after `price`, plus one part in STOCK_DIVISOR of the known ore's
        sale value (trips cost fuel and repairs, and not every tile is reached), cover R, the
        unpaid gate kit and the last-leg consumables."""
        return self.rig.credits - price + self.ore_stock // STOCK_DIVISOR >= self.dive_reserve

    @cached_property
    def near_ore(self):
        """EX6-01: tiles within the ring distance of any known ore tile in the bands whose veins
        carry rings. Rule 7 and the ring prior know a vein only as a cluster of three or more
        tiles; a lean vein shows one or two, and its ring is as full of hazards as any."""
        know = self.kv.know
        first = self.geo.shelf_rows[0] if self.geo.shelf_rows is not None else self.geo.lode_first
        out = np.zeros(know.ore_k.shape, dtype=bool)
        if first is None:
            return out
        d = RING_DIST[-1]
        ore = (know.ore_k > 0) & (know.terrain_k != UNKNOWN)
        ore[:first] = False
        for y, x in zip(*np.nonzero(ore)):
            out[max(0, y - d):y + d + 1, max(0, x - d):x + d + 1] = True
        return out

    @cached_property
    def scanner_pays(self) -> bool:
        """EX6-02: a scanner tier widens the scan disc. It is worth its price while the rock above
        the vent band still hides at least one disc of the next tier's radius; on a map that is
        already known (the full variant) it buys nothing the readings do not already give."""
        tier = self.rig.tiers[SCANNER]
        if tier + 1 >= len(SCAN_R):
            return False
        top = self.geo.vent_rows[0] if self.geo.vent_rows is not None else self.prof.depot_row
        unknown = int(np.count_nonzero(self.kv.know.terrain_k[1:top] == UNKNOWN))
        r = SCAN_R[tier + 1]
        return SCAN_DISC_NUM * unknown >= SCAN_DISC_DEN * r * r

    @cached_property
    def unpaid_gate(self) -> int:
        tier = self.rig.tiers[SHIELD]
        return sum(self.prof.tier_price[SHIELD][k] for k in range(tier + 1, self.geo.mandatory + 1))

    @cached_property
    def reserve(self) -> int:
        """R, raised after 0.45 budget by the unpaid gate kit and the last-leg consumables."""
        return self._reserve(self.late)

    @cached_property
    def dive_reserve(self) -> int:
        """EX6-09: R plus the unpaid gate kit and the last-leg consumables, at any time."""
        return self._reserve(True)

    def _reserve(self, late: bool) -> int:
        r = self.cfg.R
        if late:
            r += self.unpaid_gate
            leg = self.last_leg
            if leg is not None:
                price = self.prof.item_price
                r += self.cool_shield
                r += max(0, self.cells_needed(leg) - self.rig.items[CELL]) * price[CELL]
                r += max(0, self.kits_needed(leg) - self.rig.items[KIT]) * price[KIT]
                if self.charge_needed() and not self.rig.items[CHARGE]:
                    r += price[CHARGE]
        return r


# ----------------------------------------------------------------------------------
# The policy
# ----------------------------------------------------------------------------------

def _buy(item: str, qty: int | None = None) -> Action:
    return {"type": "buy", "item": item} if qty is None else {"type": "buy", "item": item, "qty": qty}


def _use(item: str, direction: str | None = None) -> Action:
    return {"type": "use", "item": item} if direction is None else {"type": "use", "item": item, "dir": direction}


SCAN: Action = {"type": "scan"}


class ExpertPolicy:
    """§6.5 expert. One instance plays one episode (reset is called once)."""

    def __init__(self, config: ExpertConfig | None = None):
        self._fixed = config
        self.cfg = config
        self.oracle = None
        self.router = Router()
        self._geo = {}

    # --- Policy API ---
    def reset(self, info: EpisodeInfo) -> None:
        self.info = dict(info)
        self.cfg = self._fixed or selected_config(info["variant"])
        self.oracle = info.get("oracle")
        self.macro = info["action_set"] == "macro"
        self.mult = MultEstimator()
        self.router = Router()
        self.returning = False
        self.return_method = None
        self.endgame = None             # None | "procure" | "finance" | "descend"
        self.recon = "off" if self.cfg.recon == "off" else "idle"   # idle | pending | active | done
        self.recon_step = None
        self.recon_scanned = set()
        self.invalid = {}
        self.last = None
        self.explore = None
        self.declined = set()
        self.left_base = False
        self.switched_at_base = False
        self.deadline_intent = False
        self.seam_seen = False          # sealed ore has been seen on this map (EX5-01)
        self.seam_trip = False          # the current trip is a recall-backed seam trip (EX5-02)
        self.ore_seen = None            # every tile on which ore has ever been seen (EX5-04)
        self.lean = False               # the lode looks lean at the last base visit (EX5-04)
        self.lode_blob = 0              # the largest lode cluster ever seen (EX5-04)
        self.ore_ever = None            # the ore id last seen on every tile (EX6-04)
        self.finance_elective = False   # the gate is paid for; the trip tops up the dive bill (EX2-01)
        self.ring_memory = None         # the largest ring class seen per tile (EX2-10)
        self.prospected = set()         # core vein bands the dive has finished prospecting (EX3-06)
        self.scan_at = None             # where a truncated exploration move stopped to scan (EX6-01)
        self.errand = None              # the keel-gap tile the explorer is heading for (EX6-01)
        self.shaft_done = False         # the exploration shaft has reached its floor (EX6-07)
        self.survey = None              # the side station the rig is heading for (EX6-07)
        self.surveyed = set()           # side stations scanned or given up (EX6-07)
        self.prospect_steps = {}
        self.prospect_scan = None

    def geometry(self, name: str) -> Geometry:
        if name not in self._geo:
            self._geo[name] = geometry(profile(name))
        return self._geo[name]

    def act(self, obs: Obs) -> Action:
        kv = decode_obs(obs)
        if kv.outcome != "running":
            return {"type": "move_to", "x": kv.rig.x, "y": kv.rig.y, "confirm": False}
        c = Ctx(self, obs, kv)
        self._ingest(c)
        action, purpose = self._decide(c)
        if not self.macro:
            action = self._primitive(c, action)
        self.last = Last(action, purpose, c.pos, c.kv.tick)
        return action

    def answer_probe(self, obs: Obs, probe: dict) -> dict | None:
        kv = decode_obs(obs)
        geo = self.geometry(kv.profile)
        mult = self.mult.copy()
        clusters = find_clusters(kv, geo)
        rings = ring_class_map(kv, clusters)
        mult.update(kv, geo, rings)
        bel = make_beliefs(kv, self.oracle)
        pmap = hazard_probability_map(kv, geo, rings, mult.value, bel)
        return probe_answer(planning_view(kv, self.oracle), geo, bel, pmap, probe["seq"])

    # --- bookkeeping from the public reply ---
    def _ingest(self, c: Ctx) -> None:
        self.mult.update(c.kv0, c.geo, c.rings)
        self.ring_memory = c.rings if self.ring_memory is None else np.maximum(self.ring_memory, c.rings)
        seen = (c.kv.know.ore_k > 0) & (c.kv.know.terrain_k != UNKNOWN)
        fresh = self.ore_seen is None or bool(np.any(seen & ~self.ore_seen))
        self.ore_seen = seen if self.ore_seen is None else self.ore_seen | seen    # EX5-04
        lode = next(((lo, hi) for name, lo, hi in c.prof.bands if name == "lode"), None)
        if lode is not None and fresh:
            # EX6-04: the largest lode cluster over every ore tile ever seen, so that a blob the rig
            # mines while it uncovers it is still measured whole.
            ore = np.where(seen, c.kv.know.ore_k, 0)
            self.ore_ever = ore if self.ore_ever is None else np.where(seen, ore, self.ore_ever)
            self.lode_blob = max(self.lode_blob, largest_cluster(self.ore_ever, lode[0], lode[1]))
        receipt = c.obs.get("last_receipt") or {}
        if self.last is not None and receipt:
            purpose = self.last.purpose
            if purpose and purpose[0] == "target" and (
                    receipt.get("error") == "unreachable"
                    or receipt.get("interrupted") in ("hold_full", "fuel_low", "heat_lock")):
                self.invalid[purpose[1]] = (c.rig.cargo, c.digest)
            if purpose and purpose[0] == "recon" and receipt.get("ok") is False:
                self.recon = "done"
        if not c.at_base:
            self.switched_at_base = False
        if c.at_base:
            if self.left_base:
                # Back in the base zone: RETURN and the trip's return method are released.
                self.returning = False
                self.return_method = None
                self.seam_trip = False
                if self.endgame in ("descend", "finance") or (self.endgame is None and self.deadline_intent):
                    self.endgame = "procure"
                self.deadline_intent = False
            self.left_base = False
        else:
            self.left_base = True

    # --- decision order ---
    def _decide(self, c: Ctx):
        a = self._emergency(c)
        if a:
            return a, ("emergency",)
        if (self.endgame is None or (self.endgame == "finance" and self.finance_elective)) and c.deadline:
            if c.at_base:
                self.endgame = "procure"
            else:
                # Latch the deadline intent: ENDGAME starts on arrival, before base service.
                self.returning = True
                self.deadline_intent = True
        if not c.at_base and self.endgame != "descend":
            if not self.returning and self._return_triggers(c):
                self.returning = True
            if self.endgame == "procure" and c.last_leg is not None:
                self.returning = True
            if self.returning:
                a = self._return_action(c)
                if a:
                    return a, ("return",)
        if self.endgame is not None and not self._leg_available(c):
            return self._guard(c)
        if c.at_base:
            if self.endgame == "procure":
                a = self._procure(c)
                if a:
                    return a
            if self.endgame == "finance":
                a = self._base_service(c, finance=True)
                if a:
                    return a, ("finance",)
            elif self.endgame is None:
                a = self._base_service(c)
                if a:
                    return a, ("base",)
        if self.endgame == "descend":
            a = self._descent(c)
            if a:
                return a, ("descend",)
            return self._guard(c)
        return self._field(c)

    def _leg_available(self, c: Ctx) -> bool:
        """E-017's availability test: the live descent route once descending, else est_last_leg."""
        if self.endgame == "descend" and not c.at_base:
            return self._descent_route(c) is not None or self._ore_exit(c, None) is not None
        return c.last_leg is not None

    def _field(self, c: Ctx, guard: bool = False):
        """Rules 6-9: reconnaissance, scan, target and explore."""
        if not guard:
            a = self._recon(c)
            if a:
                return a, ("recon",)
            at, self.scan_at = self.scan_at, None
            if at == c.pos and self._scan_allowed(c):
                return SCAN, ("scan",)      # EX6-01: the stop of a truncated exploration move
            if self._scan_allowed(c) and c.fog and self._unknown_disk(c):
                return SCAN, ("scan",)
        move = self._target_move(c)
        if move is None and c.fog:
            move = self._explore(c)
        if move is None:
            if guard:
                return None
            if self.endgame == "finance":
                # Financing failed and nothing is left to mine: bring any cargo home, then stop.
                if not c.at_base and any(c.rig.cargo):
                    self.returning = True
                    a = self._return_action(c)
                    if a:
                        return a, ("return",)
                return self._guard(c)
            if self.endgame is None and not c.at_base:
                # No feasible target from here: return, sell and refuel, then re-plan (B2-07).
                self.returning = True
                a = self._return_action(c)
                if a:
                    return a, ("return",)
            # Rule 9: nothing to explore (fog) or no feasible target (full): latch ENDGAME.
            if self.endgame is None:
                self.endgame = "procure"
            if c.last_leg is None:
                return self._guard(c)
            if c.at_base:
                a = self._procure(c)
                return a if a else self._guard(c)
            self.returning = True
            a = self._return_action(c)
            return (a, ("return",)) if a else self._guard(c)
        action, purpose, cells = move
        k = None if guard or not self.cfg.scan else self._scan_stop(c, cells, purpose[0] == "explore")
        if k == 0 and self._scan_allowed(c):
            return SCAN, ("scan",)
        if k is not None and k > 0:
            seq = _seq_of(c.pos, cells[:k])
            action = {"type": "moves", "seq": seq[:MOVES_MAX]}
            if purpose[0] == "explore" and len(seq) <= MOVES_MAX:
                self.scan_at = cells[k - 1]
                if move[0]["type"] == "move_to":
                    self.errand = (move[0]["x"], move[0]["y"])     # the move goes on after the scan
        if purpose[0] == "target" and c.at_base:
            self.return_method = self._elective(c, c.best_trip, carried=True)
            # EX5-02: a seam trip that can only come home by recall, with the recall aboard
            self.seam_trip = bool(c.best_trip.recall_only and self.return_method == "recall"
                                  and seam_cluster(c.geo, c.best_trip.cluster))
        return action, purpose

    # --- rule 2 ---
    def _emergency(self, c: Ctx) -> Action | None:
        rig, items = c.rig, c.rig.items
        if items[KIT] and rig.hull < c.hull_cap and pct_le(rig.hull, KIT_HULL_PCT, c.hull_cap):
            if rig.hull > USE_TICKS[KIT] * c.heat_per_tick(rig.y):
                return _use("repair_kit")
        if self.endgame == "descend":
            route = self._descent_route(c)
            need = None if route is None else route["est_fuel"]["hi"]
        else:
            need = c.return_fuel
        unaffordable = need is None or rig.fuel < need
        if items[CELL] and unaffordable and need is not None and rig.fuel < c.fuel_cap:
            # EX2-04: a cell is used when its whole charge fits the tank and the row is not
            # hot, or once the engine has refused a step for fuel; never topped off early.
            refused = (c.obs.get("last_receipt") or {}).get("interrupted") == "fuel_low"
            if refused or (rig.fuel + CELL_FU <= c.fuel_cap and not c.heat_per_tick(rig.y)):
                return _use("fuel_cell")
        if items[RECALL] and not c.at_base and not c.recall_spent:
            # EX5-02: on a trip planned to come home by recall, fuel short of the walk home is
            # the plan, not an emergency; the recall is used when the trip ends.
            planned = self.seam_trip and self.endgame is None and not self.returning
            if ((unaffordable and not planned and (need is None or not items[CELL]))
                    or pct_le(rig.hull, RECALL_HULL_PCT, c.hull_cap)):
                return _use("recall")
        return None

    # --- rule 3 ---
    def _return_triggers(self, c: Ctx) -> bool:
        if PERCENT * c.mass >= RETURN_CARGO_PCT * c.cap:
            return True
        planned = self.seam_trip and c.rig.items[RECALL]     # EX5-02
        if not planned and (c.return_fuel is None or fuel_low(c.rig.fuel, self.cfg.k1, c.return_fuel, self.cfg.k2)):
            return True
        # EX2-06: also when one more estimated hazard hit would destroy the rig.
        return pct_le(c.rig.hull, RETURN_HULL_PCT, c.hull_cap) or c.rig.hull <= c.bel.hit_hp

    def _return_action(self, c: Ctx) -> Action | None:
        if c.rig.items[RECALL] and not c.recall_spent and (self.return_method == "recall" or c.ret_route is None):
            return _use("recall")
        if c.ret_route is None:
            return None
        # EX3-01, EX4-04: walk home through open tiles wherever the fuel allows, at any hull.
        safe = c.safe_return
        if safe is not None and safe["seq"] and safe["est_fuel"]["hi"] <= c.rig.fuel:
            return {"type": "moves", "seq": safe["seq"][:MOVES_MAX]}
        action = {"type": "return_to_base", "confirm": True}
        if self._no_progress(c, action):
            return {"type": "end_run"}
        return action

    # --- rule 4 ---
    def _priority_next(self, c: Ctx):
        """The first unsatisfied entry of the priority list, skipping unavailable ones."""
        counts = {}
        rig, prof = c.rig, c.prof
        for item in self.cfg.priority:
            counts[item] = counts.get(item, 0) + 1
            if item in LINES:
                i = LINES.index(item)
                if rig.tiers[i] >= counts[item]:
                    continue
                if item == "hold" and (self.seam_seen or self.lean):
                    continue        # EX5-01: a sealed seam is a compact prize; the hold is skipped
                if self.seam_seen and not (item == "tank" and counts[item] == 1):
                    continue        # EX5-06: on a seam map only the first tank tier is still bought
                if (item == "scanner" and not self.cfg.scan) or rig.tiers[i] + 1 >= len(prof.tier_value[i]):
                    continue
                if item == "scanner" and not c.scanner_pays:
                    continue        # EX6-02: a scanner tier is bought for the rock it would still reveal
                price = prof.tier_price[i][rig.tiers[i] + 1]
                working = item == "tank" or (item == "hold" and counts[item] <= HOLD_FREIGHT_TIER)
                if not working and not c.stock_funded(price):
                    continue        # EX6-09: beyond the working kit, only when the known ore funds the dive
                return item, price
            b = BITS.index(item)
            if rig.bits_owned & (1 << b) or prof.bit_price[b] < 0 or self.seam_seen:
                continue
            if not c.stock_funded(prof.bit_price[b]):
                continue            # EX6-09
            return item, prof.bit_price[b]
        return None

    def _base_service(self, c: Ctx, finance: bool = False) -> Action | None:
        """Rule 4, one action per call. While financing the gate kit (B2-17) only the
        servicing steps run: the rig leaves for feasible mining repaired and refuelled."""
        rig = c.rig
        if any(rig.cargo):
            return {"type": "sell"}
        if PERCENT * rig.hull < REPAIR_BELOW_PCT * c.hull_cap:
            qty = min(c.hull_cap - rig.hull, rig.credits // REPAIR_CREDITS_PER_HP)
            if qty >= 1:
                return _buy("repair", qty)
        if rig.fuel < c.fuel_cap:
            qty = min(c.fuel_cap - rig.fuel, REFUEL_FU_PER_CREDIT * rig.credits)
            if qty >= 1:
                return _buy("refuel", qty)
        if finance:
            return None
        if c.seam_level:
            self.seam_seen = True
        self.lean = c.lean_lode
        entry = self._priority_next(c)
        # EX5-04: a lean lode asks for the gate early, so the rig can look into the vent rows.
        if max(c.seam_level, c.geo.mandatory if self.lean else 0) > rig.tiers[SHIELD]:
            # EX5-01: sealed ore is known and the shield cannot cut it yet. The shield comes
            # before the priority list, and is bought as soon as it leaves one repair of an
            # estimated hit plus a full tank.
            # EX6-06: the tiers up to the one wanted are bought together, when the whole set leaves
            # the service reserve; a lone lower tier opens nothing and leaves the rig short of fuel.
            want = max(c.seam_level, c.geo.mandatory if self.lean else 0)
            price = sum(c.prof.tier_price[SHIELD][k] for k in range(rig.tiers[SHIELD] + 1, want + 1))
            service = c.bel.hit_hp * REPAIR_CREDITS_PER_HP + ceil_div(c.fuel_cap, REFUEL_FU_PER_CREDIT)
            if c.seam_level > rig.tiers[SHIELD] and not rig.items[RECALL] and not c.recall_spent:
                service += c.prof.item_price[RECALL]    # EX6-06: and the recall the first seam trip rides home on
            if rig.credits - price >= service:
                return _buy("shield")
            if not (entry and entry[0] == "tank" and not rig.tiers[TANK]):
                entry = None        # the first tank tier is what reaches the seam; it is not held back
        if entry is not None and rig.credits - entry[1] >= c.reserve and c.dive_funded(entry[1]):
            return _buy(entry[0])
        a = self._switch_for_trip(c)
        if a:
            return a
        if (not rig.items[RECALL] and c.best_trip is not None and c.recall_ok()
                and self._elective(c, c.best_trip, carried=False) == "recall"
                and (not c.best_trip.recall_only
                     or rig.credits - c.prof.item_price[RECALL] >= ceil_div(c.fuel_cap, REFUEL_FU_PER_CREDIT))):
            # EX5-02: a recall bought to reach a seam must leave the price of a full tank.
            return _buy("recall", 1)
        return None

    def _switch_for_trip(self, c: Ctx) -> Action | None:
        """Rule 4: the owned bit minimising the next trip's est_round_trip_ticks (the trip
        rule 8 picks now, re-estimated per bit), if it saves >= 6 ticks; once per visit (B2-20)."""
        rig = c.rig
        owned = [b for b in range(len(BITS)) if rig.bits_owned & (1 << b)]
        trip = c.best_trip
        if len(owned) <= 1 or trip is None or self.switched_at_base:
            return None
        ticks = {rig.bit_active: trip.ticks}
        for b in owned:
            if b != rig.bit_active:
                other = trip_estimate(c.trip_context(b), trip.cluster)
                if other is not None:
                    ticks[b] = other.ticks
        best, b = min((t, k) for k, t in ticks.items())
        if b != rig.bit_active and trip.ticks - best >= SWITCH_SAVING_TICKS:
            self.switched_at_base = True
            return {"type": "switch_bit", "bit": BITS[b]}
        return None

    def _elective(self, c: Ctx, trip, *, carried: bool) -> str:
        """Rule 8 elective recall: recall iff cost < walk cost; walk on equality."""
        if trip is None or c.recall_spent:
            return "walk"
        if trip.recall_only:
            return "recall" if c.rig.items[RECALL] or not carried else "walk"
        v = Fraction(trip.v)
        walk = Fraction(trip.walk_fuel, FUEL_VALUE_DIVISOR) + trip.walk_ticks * v
        if carried:
            return "recall" if c.rig.items[RECALL] and RECALL_USE_TICKS * v < walk else "walk"
        return "recall" if c.prof.item_price[RECALL] + RECALL_BUY_USE_TICKS * v < walk else "walk"

    # --- rule 5 at the base ---
    def _dive_bill(self, c: Ctx, leg, credits: int | None = None):
        """Rule 5 purchases in the order their absence ends the run (EX2-01): the gate, fuel,
        the heat shield tier, hull, cells, kits, the charge. Returns (gate credits, steps) with
        steps of (item, quantity, credits). With `credits` the bill is the affordable one: a
        heat tier that cannot be paid is dropped and the kits cover the heat instead."""
        rig, prof, price = c.rig, c.prof, c.prof.item_price
        steps = [("shield", 1, prof.tier_price[SHIELD][k])
                 for k in range(rig.tiers[SHIELD] + 1, c.geo.mandatory + 1)]
        gate = sum(cost for _, _, cost in steps)
        fuel = min(c.fuel_cap, leg.fuel) - rig.fuel      # the leg's upper fuel first, the top-off last
        if fuel > 0:
            steps.append(("refuel", fuel, ceil_div(fuel, REFUEL_FU_PER_CREDIT)))
        cooled = bool(c.cool_shield)
        if cooled and credits is not None and credits < sum(cost for _, _, cost in steps) + c.cool_shield:
            cooled = False
        if cooled:
            steps.append(("shield", 1, c.cool_shield))
        hp = c.hull_cap - rig.hull
        if hp > 0:
            steps.append(("repair", hp, hp * REPAIR_CREDITS_PER_HP))
        n = c.cells_needed(leg) - rig.items[CELL]
        if n > 0:
            steps.append(("fuel_cell", n, n * price[CELL]))
        n = c.kits_needed(leg, cooled or not leg.heat) - rig.items[KIT]
        if n > 0:
            steps.append(("repair_kit", n, n * price[KIT]))
        if c.charge_needed() and not rig.items[CHARGE]:
            steps.append(("charge", 1, price[CHARGE]))
        rest = c.fuel_cap - rig.fuel - max(0, fuel)
        if rest > 0:
            steps.append(("refuel", rest, ceil_div(rest, REFUEL_FU_PER_CREDIT)))
        return gate, steps

    def _dive_buy(self, c: Ctx, steps) -> Action | None:
        """The first step of the bill the credits can pay, in part where it divides."""
        credits = c.rig.credits
        for item, qty, cost in steps:
            if item == "refuel":
                qty = min(qty, REFUEL_FU_PER_CREDIT * credits)
            elif item == "repair":
                qty = min(qty, credits // REPAIR_CREDITS_PER_HP)
            elif item in ("shield", "charge"):
                if credits >= cost:
                    return _buy(item) if item == "shield" else _buy(item, qty)
                continue
            else:
                qty = min(qty, credits // (cost // qty))
            if qty >= 1:
                return _buy(item, qty)
        return None

    def _dive_spare(self, c: Ctx, leg) -> Action | None:
        """EX2-03: with the bill paid, the n-th spare kit or cell is bought while its price
        is at most 1/DIVE_SPARE_WEALTH of the credits per spare carried."""
        rig, prof = c.rig, c.prof
        for item, idx, planned, most in (
                ("repair_kit", KIT, c.kits_needed(leg), c.kit_max),
                ("fuel_cell", CELL, c.cells_needed(leg), min(ENDGAME_CELLS_MAX, prof.item_max[CELL]))):
            spares = max(0, rig.items[idx] - planned) + 1
            if rig.items[idx] < most and rig.credits >= spares * DIVE_SPARE_WEALTH * prof.item_price[idx]:
                return _buy(item, 1)
        return None

    def _procure(self, c: Ctx):
        rig, leg = c.rig, c.last_leg
        gate, steps = self._dive_bill(c, leg)
        need = sum(cost for _, _, cost in steps) - rig.credits
        if need > 0 and any(rig.cargo):
            sel = financing_sale(rig.cargo, c.bel.price, c.kv.sold_surface, need)
            if any(sel):
                return {"type": "sell", "items": {g: n for g, n in zip(ORE_GLYPHS, sel) if n}}, ("procure",)
        if rig.credits < gate or (need > 0 and gate and not c.deadline and c.best_trip is not None):
            # Short after selling the available cargo: return to feasible mining. No gate tier
            # is bought until the whole gate is affordable; with the gate affordable the trip
            # is elective and the deadline still bounds it (EX2-01). Once the gate is bought the
            # rig only dives: no working trip is planned through the vent.
            self.finance_elective = rig.credits >= gate
            self.endgame = "finance"
            a = self._base_service(c, finance=True)
            return (a, ("finance",)) if a else None
        a = self._dive_buy(c, self._dive_bill(c, leg, rig.credits)[1])
        if a is None and need <= 0:
            a = self._dive_spare(c, leg)
        if a:
            return a, ("procure",)
        active = dict(leg.by_bit).get(rig.bit_active)
        frugal = self._frugal_bit(c, leg)
        if frugal is not None:
            if frugal != rig.bit_active:
                return {"type": "switch_bit", "bit": BITS[frugal]}, ("procure",)
        elif leg.bit != rig.bit_active and (active is None or active - leg.ticks >= SWITCH_SAVING_TICKS):
            return {"type": "switch_bit", "bit": BITS[leg.bit]}, ("procure",)
        self.endgame = "descend"
        a = self._descent(c)
        return (a, ("descend",)) if a else None

    def _frugal_bit(self, c: Ctx, leg) -> int | None:
        """EX6-15: fuel first at the base too. When the fuel and cells aboard do not cover the dive
        with the bit rule 5.6 would take, the owned bit is taken whose dive they do cover, within
        the clock and with no more heat (fastest first); None when rule 5.6 stands."""
        rig, supply = c.rig, c.fuel_supply
        fuel = {b: f for b, _, f, _ in leg.costs}
        heat = {b: h for b, _, _, h in leg.costs}
        chosen = leg.bit
        active = dict(leg.by_bit).get(rig.bit_active)
        if active is not None and active - leg.ticks < SWITCH_SAVING_TICKS:
            chosen = rig.bit_active
        if chosen not in fuel or fuel[chosen] <= supply:
            return None
        ok = [(t, b) for b, t, f, h in leg.costs
              if f <= supply and h <= heat[chosen] and c.kv.tick + t + DEADLINE_MARGIN_TICKS <= c.kv.tick_budget]
        return min(ok)[-1] if ok else None

    # --- rule 5 descent ---
    def _descent_target(self, c: Ctx):
        self._descent_route(c)
        return c._descent_target

    def _descent_route(self, c: Ctx):
        """The rule-5 descent route (objective ticks). When its upper fuel exceeds the fuel
        and cells aboard, the fuel-objective route is used if it is cheaper (B2-13). Candidates
        are the shaft-column depot tile and, below the base, the depot tile under the rig, each
        planned with and without the vein-ring marking (EX2-05, EX2-10). The route the fuel and
        the clock cover is taken, then the least expected hull loss (heat plus expected hazard
        hits), then the fewest ticks."""
        if not hasattr(c, "_descent"):
            supply = c.fuel_supply
            best = None
            # EX6-10, EX6-11: the route round read-positive tiles is a third candidate. It counts as
            # covered only with rule 8's reserve on its upper fuel, so a detour never spends the
            # fuel the plain way down needs.
            kinds = ([(True, True)] if c.dive_wall_view is not None else []) + [(True, False), (False, False)]
            for x in dict.fromkeys((c.shaft[0],) if c.at_base else (c.shaft[0], c.rig.x)):
                target = (x, c.prof.depot_row)
                for marked, walls in kinds:
                    route = c.plan_dive(target, "ticks", marked=marked, walls=walls)
                    if route is not None and route["est_fuel"]["hi"] > supply:
                        alt = c.plan_dive(target, "fuel", marked=marked, walls=walls)
                        if alt is not None and alt["est_fuel"]["hi"] < route["est_fuel"]["hi"]:
                            route = alt
                    if route is None:
                        continue
                    route = self._cool_exit(c, route, target, supply, marked, walls)
                    if c.crosses_sealed(c.pos, route["seq"]):
                        continue        # EX5-01: the move into sealed ore would be refused
                    late = c.kv.tick + route["est_ticks"]["hi"] + DEADLINE_MARGIN_TICKS > c.kv.tick_budget
                    loss = route["est_heat_dmg"]["hi"] + c.bel.hit_hp * c.dive_risk(c.pos, route["seq"])
                    fuel = route["est_fuel"]["hi"]
                    short = fuel > supply or late or (walls and not fuel_ok(supply, self.cfg.k1, fuel, self.cfg.k2))
                    key = (short, loss, route["est_ticks"]["hi"])
                    if best is None or key < best[0]:
                        best = (key, route, target)
                if best is not None and not best[0][0] and not best[1]["est_heat_dmg"]["hi"]:
                    break       # EX3-04: the shaft-column route is covered and cool: no second target
            c._descent = None if best is None else best[1]
            c._descent_target = (c.shaft[0], c.prof.depot_row) if best is None else best[-1]
        return c._descent

    def _cool_exit(self, c: Ctx, route, target, supply: int, marked: bool = False, walls: bool = False):
        """EX2-05: plan_path prices ticks and fuel, not heat, so a route may run sideways along
        a hot row (around a flagged tile, say). When it does, routes through each tile of the
        first cool row below the route's heat within DETOUR_RADIUS columns of the rig are
        priced, and the least-heat one replaces it if the fuel covers it no worse."""
        rig = c.rig
        cells = route_cells(rig.x, rig.y, route["seq"])
        hot = [cell for prev, cell in zip([c.pos] + cells, cells)
               if c.heat_per_tick(cell[1]) and cell[1] == prev[1]]
        if not hot:
            return route
        y = max(cell[1] for cell in cells if c.heat_per_tick(cell[1])) + 1
        if y <= rig.y or y > c.prof.depot_row:
            return route
        best = ((route["est_heat_dmg"]["hi"], route["est_ticks"]["hi"]), route)
        for x in sorted(range(max(0, rig.x - DETOUR_RADIUS), min(c.kv.width, rig.x + DETOUR_RADIUS + 1)),
                        key=lambda x: (abs(x - rig.x), x)):
            a = c.plan_dive((x, y), "ticks", marked=marked, walls=walls)
            if a is None or not a["seq"]:
                continue
            path = route_cells(rig.x, rig.y, a["seq"])
            cargo = list(rig.cargo)
            for g, n in a["ore_on_path"].items():
                cargo[ORE_GLYPHS.index(g)] += n
            mods = Mods(x, y, tuple(cargo), rig.tiers, rig.bit_active,
                        tuple(sorted(set(path), key=lambda t: (t[1], t[0]))))
            b = c.plan_dive(target, "ticks", mods, marked, walls)
            if b is None:
                continue
            both = dict(seq=a["seq"] + b["seq"], steps=a["steps"] + b["steps"],
                        **{k: {q: a[k][q] + b[k][q] for q in a[k]} for k in ("est_ticks", "est_fuel", "est_heat_dmg")})
            key = (both["est_heat_dmg"]["hi"], both["est_ticks"]["hi"])
            if key < best[0] and both["est_fuel"]["hi"] <= max(supply, route["est_fuel"]["hi"]):
                best = (key, both)
        return best[1]

    def _ore_exit(self, c: Ctx, route) -> Action | None:
        """EX6-13: below the vent band a full hold turns the ore around the rig into walls (a dig
        that would overflow the hold is refused), and the way round can cost more fuel than is
        aboard. When the fuel does not cover the descent route (or there is none), the least-fuel
        route on a copy without ore is priced; if the fuel covers that one, the rig follows it a
        step at a time and, before an ore tile that does not fit, jettisons the cargo worth least
        per kilogram until it does."""
        rig, know = c.rig, c.kv.know
        if c.at_base or c.geo.vent_rows is None or rig.y <= c.geo.vent_rows[1] or not any(rig.cargo):
            return None
        supply = c.fuel_supply
        if route is not None and route["est_fuel"]["hi"] <= supply:
            return None
        bare = Knowledge(know.terrain_k, np.zeros_like(know.ore_k), know.hz_pos, know.hz_tot, know.price_lo,
                         know.price_hi, know.burn_lo, know.burn_hi, know.dmg_seen, know.heat_rate_seen)
        kv, digest = replace(c.kv, know=bare), sha256(c.digest + know.ore_k.tobytes()).digest()
        best = None
        for x in dict.fromkeys((c.shaft[0], rig.x)):
            alt = self.router.plan(kv, digest, c.root, (x, c.prof.depot_row), "fuel", True)
            if alt is not None and alt["seq"] and (best is None or alt["est_fuel"]["hi"] < best["est_fuel"]["hi"]):
                best = alt
        if best is None or best["est_fuel"]["hi"] > supply:
            return None
        if route is not None and best["est_fuel"]["hi"] >= route["est_fuel"]["hi"]:
            return None
        x, y = route_cells(rig.x, rig.y, best["seq"][:1])[0]
        o = int(know.ore_k[y, x]) if know.terrain_k[y, x] != UNKNOWN else 0
        need = c.mass + ORE_MASS[o - 1] - c.cap if o else 0
        if need > 0:
            cargo, drop = list(rig.cargo), [0] * len(rig.cargo)
            for i in sorted((i for i, n in enumerate(cargo) if n), key=lambda i: (Fraction(c.bel.price[i], ORE_MASS[i]), i)):
                while cargo[i] and need > 0:
                    cargo[i] -= 1
                    drop[i] += 1
                    need -= ORE_MASS[i]
            if need > 0:
                return None
            return {"type": "jettison", "items": {g: n for g, n in zip(ORE_GLYPHS, drop) if n}}
        return {"type": "moves", "seq": best["seq"][:1]}

    def _no_progress(self, c: Ctx, action: Action) -> bool:
        """The same action as last call from an unchanged state, after a zero-step reply."""
        receipt = c.obs.get("last_receipt") or {}
        return (self.last is not None and self.last.action == action and self.last.pos == c.pos
                and self.last.tick == c.kv.tick and receipt.get("executed") == 0
                and (receipt.get("interrupted") is not None or receipt.get("error") is not None))

    def _entry_ticks(self, c: Ctx, cell, direction) -> int:
        x, y = cell
        t = int(c.kv.know.terrain_k[y, x])
        lift = lift_ticks(c.mass) if direction == "U" else 0
        if t in OPENISH or (t == UNKNOWN and y in (0, c.prof.depot_row)):
            return 1 + lift
        codes = (t,) if t != UNKNOWN else c.geo.band_terrains(y)
        return max(dig_ticks(code, c.rig.bit_active) for code in codes) + lift

    def _descent(self, c: Ctx) -> Action | None:
        rig = c.rig
        if rig.tiers[SHIELD] < c.geo.mandatory:
            return None
        route = self._descent_route(c)
        a = self._ore_exit(c, route)
        if a is not None:
            return a
        if route is None:
            return self._charge(c)
        cells = route_cells(rig.x, rig.y, route["seq"])
        if not cells:
            return None
        # Descent emergencies on the projected hull of the next primitive (B2-10): a kit
        # before a hot primitive that would leave hull <= 35% of cap, or before a dig on
        # which one estimated hazard hit would be fatal.
        if self._descent_kit(c, c.pos, cells[0], route["seq"][0]) or self._heat_top_up(c, cells[0], route):
            return _use("repair_kit")
        if self._descent_scan_point(c, c.pos, cells, route) or self._dive_scan(c, cells[0], route):
            return SCAN
        a = self._detour(c, route) or self._prospect(c, route)
        if a:
            return a
        if self._breach_point(c, c.pos):
            a = self._charge(c)
            if a:
                return a
        stop = None
        for i, cell in enumerate(cells):
            if i >= MOVES_MAX:
                stop = i
                break
            prev = c.pos if i == 0 else cells[i - 1]
            if i > 0 and (self._descent_scan_point(c, prev, cells[i:], route) or self._detour_point(c, prev, cells)
                          or self._prospect_band(c, prev[1]) is not None
                          or self._breach_point(c, prev) or self._descent_kit(c, prev, cell, route["seq"][i])
                          or self._dive_scan(c, cell, route)):
                stop = i
                break
            if c.heat_per_tick(cell[1]):
                stop = i if i > 0 else 1
                break
        if stop is None and route["seq"][:MOVES_MAX] != route["seq"]:
            stop = MOVES_MAX
        action = {"type": "moves", "seq": route["seq"] if stop is None else route["seq"][:stop]}
        if self._no_progress(c, action):
            # Nothing moves the rig on (E-017 item 3, then item 4).
            return self._charge(c) or {"type": "end_run"}
        return action

    def _heat_top_up(self, c: Ctx, cell, route) -> bool:
        """EX2-07: at the last cool tile a kit that fits the hull whole is used when the
        route's heat would otherwise bring the hull to the rule-2 kit threshold inside the band."""
        rig = c.rig
        if not rig.items[KIT] or c.heat_per_tick(rig.y) or not c.heat_per_tick(cell[1]):
            return False
        return (rig.hull + KIT_HP <= c.hull_cap
                and pct_le(rig.hull - route["est_heat_dmg"]["hi"], KIT_HULL_PCT, c.hull_cap))

    def _descent_kit(self, c: Ctx, pos, cell, direction) -> bool:
        rig = c.rig
        if not rig.items[KIT] or rig.hull >= c.hull_cap or rig.hull <= USE_TICKS[KIT] * c.heat_per_tick(pos[1]):
            return False
        heat = self._entry_ticks(c, cell, direction) * c.heat_per_tick(cell[1])
        if heat and pct_le(rig.hull - heat, KIT_HULL_PCT, c.hull_cap):
            return True
        x, y = cell
        t = int(c.kv.know.terrain_k[y, x])
        risky = (t == UNKNOWN and c.geo.band_terrains(y) and not c.geo.in_vent(y)) or c.pmap[y, x] > 0
        return bool(risky) and rig.hull - heat <= c.bel.hit_hp

    def _dive_unread(self, c: Ctx, cell) -> bool:
        """EX6-05: the tile carries no reading and can hold a hazard: known rock with a hazard
        estimate, or unknown rock of a hazard-bearing row. A dive that can scan reads it first."""
        if self.oracle and "hazards" in self.oracle:
            return False
        x, y = cell
        know = c.kv.know
        if know.hz_tot[y, x] > 0:
            return False
        if know.terrain_k[y, x] == UNKNOWN:
            return (HAZARD_MIN_ROW <= y < c.prof.depot_row and not c.geo.in_vent(y)
                    and y not in c.geo.keel_rows and bool(c.geo.band_terrains(y)))
        return c.dive_pmap[y, x] > 0

    def _dive_scan(self, c: Ctx, cell, route) -> bool:
        """Rule 7 on the dive and EX6-05: scan before entering `cell` when rule 7's ring stop
        fires or the tile is unread and can hold a hazard. The scan must leave the route's upper
        fuel; before a tile at the avoidance threshold (a vein ring) the midpoint estimate is
        enough, since digging that tile blind is the larger risk."""
        ring = self._ring_stop(c, [cell]) == 0
        if not ring and not self._dive_unread(c, cell):
            return False
        risky = ring or self._unread_stop(c, [cell], DIVE_AVOID_PERMILLE) is not None
        return self._descent_scan_ok(c, route, risky)

    def _descent_scan_ok(self, c: Ctx, route, risky: bool = False) -> bool:
        rig = c.rig
        if not self._scan_enabled() or c.heat_per_tick(rig.y) or rig.fuel < SCAN_FUEL:
            return False
        if c.fuel_supply - SCAN_FUEL < route["est_fuel"]["mid" if risky else "hi"]:
            return False
        return c.kv.tick + SCAN_TICKS + route["est_ticks"]["hi"] <= c.kv.tick_budget

    def _descent_scan_point(self, c: Ctx, pos, ahead, route) -> bool:
        if not self._scan_enabled() or c.heat_per_tick(pos[1]):
            return False
        r = SCAN_R[c.rig.tiers[SCANNER]]
        x, y = pos
        if not any(y < cy <= y + r and c.kv.know.terrain_k[cy, cx] not in OPENISH for cx, cy in ahead):
            return False
        know = c.kv.know
        for cy in range(y + 1, min(c.kv.height, y + r + 1)):
            for cx in range(max(0, x - r), min(c.kv.width, x + r + 1)):
                if (cx - x) * (cx - x) + (cy - y) * (cy - y) <= r * r and know.hz_tot[cy, cx] > 0:
                    return False
        if route is not None:
            cells_fuel = c.fuel_supply - SCAN_FUEL
            if cells_fuel < route["est_fuel"]["hi"]:
                return False
            if c.kv.tick + SCAN_TICKS + route["est_ticks"]["hi"] > c.kv.tick_budget:
                return False
            if c.rig.fuel < SCAN_FUEL:
                return False
        return True

    def _detour_candidates(self, c: Ctx, pos):
        know = c.kv.know
        x, y = pos
        out = []
        # EX3-03: below the vent band the dive's cargo is the core ore, so the detour search
        # reaches DIVE_DETOUR_RADIUS and keeps the DIVE_DETOUR_MAX nearest tiles.
        deep = c.geo.vent_rows is not None and y > c.geo.vent_rows[1]
        if c.geo.vent_rows is not None and c.geo.vent_rows[0] <= y <= c.geo.vent_rows[1] and c.seam_level:
            deep = True         # EX5-05: a known seam in the vent rows is dive cargo at any column
        shield = c.rig.tiers[SHIELD]
        r = DIVE_DETOUR_RADIUS if deep else DETOUR_RADIUS
        for cy in range(max(0, y - r), min(c.kv.height, y + r + 1)):
            for cx in range(0 if deep else max(0, x - r), c.kv.width if deep else min(c.kv.width, x + r + 1)):
                o = int(know.ore_k[cy, cx])
                if (o and know.terrain_k[cy, cx] != UNKNOWN and (cx, cy) not in self.declined
                        and heat_level(cy, c.prof) <= shield and c.mass + ORE_MASS[o - 1] <= c.cap):
                    out.append((cx, cy))
        if deep:
            # dearest ore first, then nearest
            out = sorted(out, key=lambda t: (-c.bel.price[int(know.ore_k[t[1], t[0]]) - 1],
                                             max(abs(t[0] - x), abs(t[1] - y)), t[1], t[0]))[:DIVE_DETOUR_MAX]
        return out

    def _detour_point(self, c: Ctx, pos, cells) -> bool:
        on_route = set(cells)
        return any(t not in on_route for t in self._detour_candidates(c, pos))

    def _detour(self, c: Ctx, route) -> Action | None:
        if c.rig.hull <= (ENDGAME_KIT_HITS + DIVE_EXTRA_HITS) * c.bel.hit_hp and not c.rig.items[KIT]:
            return None     # EX2-08: no kit and no more hull than the dive's hit budget: no optional digs
        cells = set(route_cells(c.rig.x, c.rig.y, route["seq"]))
        target = self._descent_target(c)
        remaining = route["est_ticks"]["hi"]
        best = None
        for tile in self._detour_candidates(c, c.pos):
            if tile in cells:
                continue
            to = c.plan(tile, "ticks")
            if to is None:
                self.declined.add(tile)
                continue
            path = route_cells(c.rig.x, c.rig.y, to["seq"])
            cargo = list(c.rig.cargo)
            o = int(c.kv.know.ore_k[tile[1], tile[0]])
            for g, n in to["ore_on_path"].items():
                cargo[ORE_GLYPHS.index(g)] += n
            mods = Mods(tile[0], tile[1], tuple(cargo), c.rig.tiers, c.rig.bit_active,
                        tuple(sorted(set(path), key=lambda p: (p[1], p[0]))))
            after = c.plan_dive(target, "ticks", mods)
            if after is None:
                self.declined.add(tile)
                continue
            detour = to["est_ticks"]["hi"] + after["est_ticks"]["hi"] - remaining
            slack = c.kv.tick_budget - c.kv.tick - remaining - DETOUR_MARGIN_TICKS
            # EX3-08: and the dive after the detour must fit the clock at rule 5's own safety
            # factor (k_end on the upper ticks, plus the deadline margin).
            k = self.cfg.k_end
            timely = ((c.kv.tick_budget - c.kv.tick - DEADLINE_MARGIN_TICKS) * k.denominator
                      >= k.numerator * (to["est_ticks"]["hi"] + after["est_ticks"]["hi"]))
            # EX2-08: the detour keeps rule 8's reserve on the rest of the dive and adds no heat.
            fuel_ok_ = (fuel_ok(c.fuel_supply - to["est_fuel"]["hi"], self.cfg.k1, after["est_fuel"]["hi"], self.cfg.k2)
                        and to["est_heat_dmg"]["hi"] + after["est_heat_dmg"]["hi"] <= route["est_heat_dmg"]["hi"])
            value = unit_price(c.bel.price[o - 1], c.rig.cargo[o - 1])
            extra_fuel = to["est_fuel"]["mid"] + after["est_fuel"]["mid"] - route["est_fuel"]["mid"]
            hz = sum(float(c.pmap[py, px]) for px, py in path
                     if int(c.kv.know.terrain_k[py, px]) in NATURAL)
            profit = value - extra_fuel / FUEL_VALUE_DIVISOR - HAZARD_WEIGHT * c.bel.hit_hp * hz
            if detour > slack or not timely or not fuel_ok_ or profit <= 0:
                self.declined.add(tile)
                continue
            key = (-profit, tile[1], tile[0])
            if best is None or key < best[0]:
                best = (key, tile)
        if best is None:
            return None
        x, y = best[1]
        return {"type": "move_to", "x": x, "y": y, "confirm": True, "objective": "ticks"}

    # --- EX3-06 core prospecting ---
    def _prospect_band(self, c: Ctx, y: int):
        """Index of a vein band below the vent band whose middle row is y and which the dive
        has not prospected, else None. Rows come from the public VEIN_SPEC."""
        if c.geo.vent_rows is None:
            return None
        for i, spec in enumerate(VEIN_SPEC):
            lo, hi = spec[1]
            if lo > c.geo.vent_rows[1] and y == (lo + hi) // PRICE_MID_DIVISOR and i not in self.prospected:
                return i
        return None

    def _prospect(self, c: Ctx, route) -> Action | None:
        """EX3-06: in fog the dive meets a core vein only if its column happens to pass one.
        At the middle row of each core vein band, while no ore of the band is known there, the
        rig scans, then digs up to DIVE_DETOUR_RADIUS tiles sideways toward the side with more
        unknown tiles and scans again, at most twice per band. Each step must keep the fuel
        (upper route estimate plus k2), the clock (rule 5's detour margin) and the hull (the
        detour guard). Found ore is then collected by the ordinary detour pricing."""
        rig = c.rig
        if self.prospect_scan == c.pos:
            self.prospect_scan = None
            if self._scan_enabled() and rig.fuel >= SCAN_FUEL and c.fuel_supply - SCAN_FUEL >= route["est_fuel"]["hi"]:
                return SCAN
        i = self._prospect_band(c, rig.y)
        if i is None:
            return None
        _, (lo, hi), _, _, mix, *_ = VEIN_SPEC[i]
        ores = [o for o, _ in mix]
        ore = ores[0]
        know = c.kv.know
        rows = slice(lo, hi + 1)
        steps = self.prospect_steps.get(i, 0)
        unknown = know.terrain_k[rows] == UNKNOWN
        if i not in self.prospect_steps:
            self.prospect_steps[i] = 0
            if self._scan_enabled() and rig.fuel >= SCAN_FUEL and c.fuel_supply - SCAN_FUEL >= route["est_fuel"]["hi"]:
                return SCAN
        if (steps >= DIVE_PROSPECT_STEPS or c.mass + ORE_MASS[ore - 1] > c.cap or not unknown.any()
                or np.any(np.isin(know.ore_k[rows], ores) & ~unknown)
                or (rig.hull <= (ENDGAME_KIT_HITS + DIVE_EXTRA_HITS) * c.bel.hit_hp and not rig.items[KIT])):
            self.prospected.add(i)
            return None
        left, right = int(unknown[:, :rig.x].sum()), int(unknown[:, rig.x + 1:].sum())
        d = "L" if left > right else "R"
        dx = DIRS[d][0]
        n = 0
        while n < DIVE_DETOUR_RADIUS:
            nx = rig.x + dx * (n + 1)
            if not (0 <= nx < c.kv.width) or know.terrain_k[rig.y, nx] == KEEL or not self._fits(c, nx, rig.y):
                break
            n += 1
        seq = d * n
        fuel, _ = self._move_cost(c, seq) if n else (0, 0)
        ticks = sum(self._entry_ticks(c, (rig.x + dx * (k + 1), rig.y), d) for k in range(n))
        if (not n or not fuel_ok(c.fuel_supply - fuel - SCAN_FUEL, self.cfg.k1, route["est_fuel"]["hi"], self.cfg.k2)
                or (c.kv.tick_budget - c.kv.tick - DEADLINE_MARGIN_TICKS - DETOUR_MARGIN_TICKS) * self.cfg.k_end.denominator
                < self.cfg.k_end.numerator * (ticks + SCAN_TICKS + route["est_ticks"]["hi"])):
            self.prospected.add(i)
            return None
        self.prospect_steps[i] = steps + 1
        self.prospect_scan = (rig.x + dx * n, rig.y)
        return {"type": "moves", "seq": seq}

    def _breach_point(self, c: Ctx, pos) -> bool:
        x, y = pos
        if not c.rig.items[CHARGE] or y + 1 not in c.geo.keel_rows or y + 1 >= c.prof.depot_row:
            return False
        row = c.kv.know.terrain_k[y + 1]
        return int(row[x]) == KEEL and not np.any((row != UNKNOWN) & (row != KEEL))

    def _charge(self, c: Ctx) -> Action | None:
        """Use a carried charge on the first legal adjacent centre (D, L, R, U) whose
        footprint clears a known keel tile of the next keel band below (E-017 item 3)."""
        rig = c.rig
        if not rig.items[CHARGE]:
            return None
        below = sorted(r for r in c.geo.keel_rows if r > rig.y)
        if not below:
            return None
        band = [below[0]]
        while band[-1] + 1 in c.geo.keel_rows:
            band.append(band[-1] + 1)
        terrain = c.kv.know.terrain_k
        for d in "DLRU":
            dx, dy = DIRS[d]
            cx, cy = rig.x + dx, rig.y + dy
            if not (0 <= cx < c.kv.width and 0 < cy < c.prof.depot_row):
                continue
            if any(terrain[yy, xx] == KEEL for yy in range(cy - CHARGE_RADIUS, cy + CHARGE_RADIUS + 1)
                   for xx in range(cx - CHARGE_RADIUS, cx + CHARGE_RADIUS + 1)
                   if yy in band and 0 <= xx < c.kv.width):
                return _use("charge", d)
        return None

    def _gap_move(self, c: Ctx):
        """Step toward a known non-keel tile of the next keel band below (rule 9, E-017 item 2):
        the smallest (route steps, y, x) among nonempty public paths that pass the reserve."""
        below = sorted(r for r in c.geo.keel_rows if r > c.rig.y)
        if not below:
            return None
        band = [below[0]]
        while band[-1] + 1 in c.geo.keel_rows:
            band.append(band[-1] + 1)
        terrain = c.kv.know.terrain_k
        best = None
        for gy in band:
            for gx in range(c.kv.width):
                if terrain[gy, gx] in (UNKNOWN, KEEL):
                    continue
                est = c.plan((gx, gy), "fuel")
                if est is None or not est["seq"]:
                    continue
                if not self._reserve_ok(c, est["seq"], est["est_fuel"]["hi"], est["mass_after"]):
                    continue
                key = (est["steps"], gy, gx)
                if best is None or key < best[0]:
                    best = (key, est)
        if best is None:
            return None
        (_, gy, gx), est = best
        return ({"type": "move_to", "x": gx, "y": gy, "confirm": True, "objective": "fuel"},
                ("explore",), route_cells(c.rig.x, c.rig.y, est["seq"]))

    # --- E-017 guard ---
    def _guard(self, c: Ctx):
        if c.at_base and any(c.rig.cargo):
            return {"type": "sell"}, ("guard",)
        r = self._field(c, guard=True)
        if r is not None:
            return r
        if not c.fog:
            move = self._gap_move(c)
            if move is not None:
                return move[0], move[1]
        a = self._charge(c)
        if a:
            return a, ("guard",)
        return {"type": "end_run"}, ("guard",)

    # --- rule 6 reconnaissance ---
    def _recon_rows(self, c: Ctx):
        """(row_a, row_b, scan tier, shield tier) of the configured dip from the heat bands:
        the last row safe at the dip tier, and the first row one level hotter."""
        tier = RECON_S1_TIER if self.cfg.recon == "S1-dip" else RECON_S2_TIER
        bands = {level: (lo, hi) for lo, hi, level in c.prof.heat_bands}
        if tier not in bands or tier + 1 not in bands:
            return None
        scan = RECON_S1_SCANNER if tier == RECON_S1_TIER else RECON_S2_SCANNER
        return bands[tier][1], bands[tier + 1][0], scan, tier

    def _recon(self, c: Ctx) -> Action | None:
        """Rule 6: buy the dip's shield tier(s) late, then dip on the next lode trip, once."""
        if self.cfg.recon == "off" or self.recon == "done" or self.endgame is not None:
            return None
        rows = self._recon_rows(c)
        if rows is None:
            self.recon = "done"
            return None
        row_a, row_b, scan_tier, tier = rows
        rig = c.rig
        if self.recon == "idle":
            if rig.tiers[SHIELD] < tier:
                if not (c.at_base and c.late):
                    return None
                unpaid = sum(c.prof.tier_price[SHIELD][k] for k in range(rig.tiers[SHIELD] + 1, tier + 1))
                if rig.credits - unpaid >= c.reserve:
                    return _buy("shield")
                return None
            self.recon = "pending"
        if self.recon == "pending" or (self.recon == "active" and c.at_base):
            trip = c.best_trip
            lode = c.geo.lode_first
            if trip is None or lode is None or trip.cluster.key[0] < lode:
                self.recon = "pending"
                return None
            self.recon, self.recon_step = "active", "descend"
            self.recon_scanned = set()
        return self._recon_step(c, row_a, row_b, scan_tier)

    def _recon_step(self, c: Ctx, row_a: int, row_b: int, scan_tier: int) -> Action | None:
        rig = c.rig
        heat_hi = armour(c.bel.heat, rig.tiers[HULL])
        while True:
            step = self.recon_step
            if step == "descend":
                if rig.y == row_a:
                    self.recon_step = "sample"
                    continue
                target = (c.shaft[0], row_a)
                est = c.plan(target, "fuel")
                if est is None or not self._reserve_ok(c, est["seq"], est["est_fuel"]["hi"], est["mass_after"]):
                    break
                return {"type": "move_to", "x": target[0], "y": row_a, "confirm": True, "objective": "fuel"}
            if rig.y not in (row_a, row_b):
                self.recon_step = "descend"
                continue
            if step == "sample":
                want_b = c.kv.know.heat_rate_seen == -1 or (self.cfg.recon == "S1-dip"
                                                             and rig.tiers[SCANNER] < scan_tier)
                cell = (rig.x, row_b)
                if want_b and 0 <= row_b < c.kv.height and c.kv.know.terrain_k[row_b, rig.x] != KEEL:
                    # Recheck the safe upper heat of the hot primitive before sampling.
                    if not pct_le(rig.hull - self._entry_ticks(c, cell, "D") * heat_hi, RECON_HULL_PCT, c.hull_cap):
                        self.recon_step = "at_b"
                        return {"type": "moves", "seq": "D"}
                self.recon_step = "scan_a"
                continue
            if step == "at_b":
                if rig.y != row_b:
                    self.recon_step = "scan_a"
                    continue
                if (self.cfg.recon == "S1-dip" and rig.tiers[SCANNER] < scan_tier and "b" not in self.recon_scanned
                        and self._scan_enabled() and rig.fuel >= SCAN_FUEL
                        and PERCENT * (rig.hull - SCAN_TICKS * heat_hi) >= RECON_HULL_PCT * c.hull_cap):
                    self.recon_scanned.add("b")
                    return SCAN
                self.recon_step = "scan_a"
                return {"type": "moves", "seq": "U"}
            if step == "scan_a":
                if rig.y != row_a:
                    self.recon_step = "descend"
                    continue
                if (rig.tiers[SCANNER] >= scan_tier and "a" not in self.recon_scanned and self._scan_enabled()
                        and rig.fuel >= SCAN_FUEL):
                    self.recon_scanned.add("a")
                    return SCAN
            break
        self.recon, self.recon_step = "done", None
        return None

    # --- rule 7 ---
    def _scan_enabled(self) -> bool:
        return self.cfg.scan

    def _scan_allowed(self, c: Ctx) -> bool:
        if not self.cfg.scan or c.rig.fuel < SCAN_FUEL:
            return False
        if self.seam_trip and c.rig.items[RECALL] and not self.returning:
            # EX6-12: a recall-backed seam trip does not keep the walk-home reserve (EX5-02), so
            # its scans are held to the outbound fuel instead; without them it dug its way to the
            # seam through unread vein rings.
            trip = c.best_trip
            return trip is None or c.rig.fuel - SCAN_FUEL >= trip.out["est_fuel"]["hi"]
        ret = c.return_fuel
        return ret is not None and fuel_ok(c.rig.fuel - SCAN_FUEL, self.cfg.k1, ret, self.cfg.k2)

    def _unknown_disk(self, c: Ctx) -> bool:
        r = SCAN_R[c.rig.tiers[SCANNER]]
        x, y = c.pos
        know = c.kv.know
        total = unknown = 0
        for cy in range(max(0, y - r), min(c.kv.height, y + r + 1)):
            for cx in range(max(0, x - r), min(c.kv.width, x + r + 1)):
                if (cx - x) * (cx - x) + (cy - y) * (cy - y) <= r * r:
                    total += 1
                    unknown += int(know.terrain_k[cy, cx] == UNKNOWN)
        return PERCENT * unknown >= SCAN_UNKNOWN_PCT * total

    def _ring_stop(self, c: Ctx, cells) -> int | None:
        """Index of the first entered tile near a vein cluster whose solid neighbourhood
        has no reading (rule 7, both variants)."""
        if self.oracle and "hazards" in self.oracle:
            return None
        know = c.kv.know
        vein_tiles = [t for cl in c.clusters if cl.vein for t in cl.tiles]
        if not vein_tiles:
            return None
        near = np.zeros((c.kv.height, c.kv.width), dtype=bool)
        d = RING_DIST[1]
        for x, y in vein_tiles:
            near[max(0, y - d):y + d + 1, max(0, x - d):x + d + 1] = True
        readable = np.isin(know.terrain_k, NATURAL + (RUBBLE,))
        for i, (x, y) in enumerate(cells):
            if not near[y, x]:
                continue
            box = (slice(max(0, y - d), y + d + 1), slice(max(0, x - d), x + d + 1))
            solid = readable[box]
            if solid.any() and not (know.hz_tot[box][solid] > 0).any():
                return i
        return None

    def _unread_stop(self, c: Ctx, cells, permille: int) -> int | None:
        """EX6-01: index of the first entered tile that carries no reading and whose prior hazard
        estimate reaches `permille`. A rig that can scan reads such a tile before it digs it."""
        if self.oracle and "hazards" in self.oracle:
            return None
        tot, p = c.kv.know.hz_tot, c.dive_pmap
        for i, (x, y) in enumerate(cells):
            if tot[y, x] == 0 and p[y, x] > 0 and p[y, x] * PERMILLE >= permille:
                return i
        return None

    def _scan_stop(self, c: Ctx, cells, explore: bool = False) -> int | None:
        """Rule 7 and EX6-01: the first tile of a field move before which the rig scans. A working
        trip stops before an unread tile at the avoidance threshold (vein rings, in practice) and
        before unknown rock; an exploration move stops before any unread tile that can hold a
        hazard, known or unknown."""
        stops = [self._ring_stop(c, cells)]
        if explore:
            stops.append(next((i for i, cell in enumerate(cells) if self._dive_unread(c, cell)), None))
        else:
            stops.append(self._unread_stop(c, cells, DIVE_AVOID_PERMILLE))
            terrain, near = c.kv.know.terrain_k, c.near_ore
            stops.append(next((i for i, (x, y) in enumerate(cells)
                               if (terrain[y, x] == UNKNOWN or near[y, x]) and self._dive_unread(c, (x, y))), None))
        stops = [k for k in stops if k is not None]
        return min(stops) if stops else None

    # --- rule 8 ---
    def _target_move(self, c: Ctx):
        trip = c.best_trip
        if trip is None:
            return None
        x, y = trip.target
        action = {"type": "move_to", "x": x, "y": y, "confirm": True, "objective": "fuel", "avoid_flagged": True}
        if trip.out["seq"]:
            # EX4-01: the route was planned on the prior-marked view, so it is sent as moves.
            action = {"type": "moves", "seq": trip.out["seq"][:MOVES_MAX]}
        return action, ("target", trip.cluster.key), route_cells(c.rig.x, c.rig.y, trip.out["seq"])

    # --- rule 9 ---
    def _fits(self, c: Ctx, x: int, y: int) -> bool:
        """A known ore tile on an explore path must fit the hold (no hold_full refusal)."""
        know = c.kv.know
        o = int(know.ore_k[y, x]) if know.terrain_k[y, x] != UNKNOWN else 0
        return not o or c.mass + ORE_MASS[o - 1] <= c.cap

    def _move_cost(self, c: Ctx, seq: str) -> tuple[int, int]:
        """(upper fuel, mass after) of a primitive sequence over public terrain."""
        x, y = c.pos
        mass, fuel = c.mass, 0
        know = c.kv.know
        for d in seq:
            dx, dy = DIRS[d]
            x, y = x + dx, y + dy
            t = int(know.terrain_k[y, x])
            lift = lift_fuel(mass) if d == "U" else 0
            if t in OPENISH or (t == UNKNOWN and y in (0, c.prof.depot_row)):
                fuel += OPEN_MOVE_FUEL + lift
                continue
            codes = (t,) if t != UNKNOWN else c.geo.band_terrains(y)
            fuel += max(dig_fuel(know.burn_hi[burn_slot(k)], k, c.rig.bit_active) for k in codes) + lift
            o = int(know.ore_k[y, x]) if t != UNKNOWN else 0
            if o and mass + ORE_MASS[o - 1] <= c.cap:
                mass += ORE_MASS[o - 1]
        return fuel, mass

    def _reserve_ok(self, c: Ctx, seq: str, fuel_hi: int | None = None, mass: int | None = None) -> bool:
        """Rule 8's reserve applied to a field move (B2-11): after the move the rig keeps
        fuel >= k1 * (upper return estimate) + k2, walking the move back through its tiles."""
        if fuel_hi is None:
            fuel_hi, mass = self._move_cost(c, seq)
        ret = c.ret_route
        if ret is None:
            return False
        ups = ret["seq"].count("U")
        bound = (ret["est_fuel"]["hi"] + ups * (lift_fuel(mass) - lift_fuel(c.mass))
                 + len(seq) * OPEN_MOVE_FUEL + seq.count("D") * lift_fuel(mass))
        return fuel_ok(c.rig.fuel - fuel_hi, self.cfg.k1, bound, self.cfg.k2)

    def _explore(self, c: Ctx):
        receipt = c.obs.get("last_receipt") or {}
        if (self.last is not None and self.last.purpose == ("explore",) and self.last.pos == c.pos
                and receipt.get("executed") == 0 and receipt.get("interrupted")):
            self.explore_blocked = (c.pos, c.kv.tick)
            self.errand = None
            if self.survey is not None:
                self.surveyed.add(self.survey)      # EX6-07: a refused survey move gives the station up
                self.survey = None
        if getattr(self, "explore_blocked", None) == (c.pos, c.kv.tick):
            return None
        move = self._explore_move(c)
        if move is not None:
            action, _, cells = move
            if action["type"] in ("moves", "move_to") and cells and not self._reserve_ok(c, _seq_of(c.pos, cells)):
                return None
        return move

    def _explore_floor(self, c: Ctx, y: int) -> bool:
        """Row y is closed to exploration. The shaft stops above the first row hotter than the
        shield (EX5-03: a rig that owns shield tiers explores the vent rows they keep cool),
        and never leaves the vent band downward before the dive."""
        if y >= c.prof.depot_row or heat_level(y, c.prof) > c.rig.tiers[SHIELD]:
            return True
        return c.geo.vent_rows is not None and y > c.geo.vent_rows[1]

    def _explore_move(self, c: Ctx):
        """Rule 9 with EX6-07: once the shaft has reached its floor, the side stations of the
        bands above the vent are surveyed before the bottom sweep."""
        if self.errand is not None:
            # EX6-01: a coordinate move (toward a keel gap) that stopped to scan goes on from there
            gx, gy = self.errand
            est = None if c.pos == self.errand or c.kv.know.terrain_k[gy, gx] == KEEL else c.plan(self.errand, "fuel")
            if est is not None and est["seq"]:
                return ({"type": "move_to", "x": gx, "y": gy, "confirm": True, "objective": "fuel"},
                        ("explore",), route_cells(c.rig.x, c.rig.y, est["seq"]))
            self.errand = None
        if self.shaft_done or self.survey is not None:
            move = self._survey_move(c)
            if move is not None:
                return move
        move = self._explore_shaft(c)
        if move is None and not self.shaft_done:
            self.shaft_done = True      # the shaft can go no further: survey from here on
            move = self._survey_move(c)
        return move

    def _survey_rows(self, c: Ctx, r: int) -> list[int]:
        """Station rows: each band above the vent band is cut into slices about one scan disc
        tall and a station row runs through the middle of each (never a keel row)."""
        rows = []
        for name, lo, hi in c.prof.bands:
            if c.geo.vent_rows is None or lo >= c.geo.vent_rows[0]:
                break
            span = hi - lo + 1
            n = max(1, (span + r) // (r + r))
            for k in range(n):
                y = lo + ((k + k + 1) * span) // (n + n)
                while y in c.geo.keel_rows and y < hi:
                    y += 1
                if y not in c.geo.keel_rows:
                    rows.append(y)
        return rows

    def _disc_unknown(self, c: Ctx, centre, r: int) -> bool:
        """At least SCAN_UNKNOWN_PCT of the scan disc at `centre` is unknown (rule 7's test)."""
        x, y = centre
        terrain = c.kv.know.terrain_k
        total = unknown = 0
        for cy in range(max(0, y - r), min(c.kv.height, y + r + 1)):
            for cx in range(max(0, x - r), min(c.kv.width, x + r + 1)):
                if (cx - x) * (cx - x) + (cy - y) * (cy - y) <= r * r:
                    total += 1
                    unknown += int(terrain[cy, cx] == UNKNOWN)
        return PERCENT * unknown >= SCAN_UNKNOWN_PCT * total

    def _survey_move(self, c: Ctx):
        """EX6-07 (fog income): the shaft and its scans show the columns within one scan radius
        of the shaft; ore further out in the bands above the vent is never seen. A rig that can
        scan visits side stations, one scan diameter (less the overlap of the ring distance) to
        either side of the spawn column on each station row, cheapest route first, and scans
        there. A station is pending while rule 7's share of its disc is unknown."""
        if not self._scan_enabled() or c.geo.vent_rows is None:
            return None
        r = SCAN_R[c.rig.tiers[SCANNER]]
        if self.survey is not None and c.pos == self.survey:
            self.surveyed.add(self.survey)
            self.survey = None
            if self._scan_allowed(c):
                return SCAN, ("explore",), []
        sx = c.geo.spawn[0]
        reach = r + r - RING_DIST[-1]
        cols = [x for x in (max(0, sx - reach), min(c.kv.width - 1, sx + reach)) if x != sx]
        stations = [(x, y) for y in self._survey_rows(c, r) for x in cols]
        if self.survey is not None and self.survey in stations:
            stations = [self.survey]        # keep heading for the station already chosen
        best = None
        for st in stations:
            if st in self.surveyed or not self._disc_unknown(c, st, r):
                continue
            if c.kv.know.terrain_k[st[1], st[0]] == KEEL:
                continue
            est = c.plan(st, "fuel")
            if est is None or not est["seq"]:
                continue
            seq = est["seq"][:MOVES_MAX]
            if not self._reserve_ok(c, seq):
                continue
            key = (est["est_fuel"]["hi"], st[1], st[0])
            if best is None or key < best[0]:
                best = (key, st, seq)
        if best is None:
            self.survey = None
            return None
        _, self.survey, seq = best
        return {"type": "moves", "seq": seq}, ("explore",), route_cells(c.rig.x, c.rig.y, seq)

    def _explore_shaft(self, c: Ctx):
        sx, depth = c.shaft
        rig = c.rig
        if self.explore == ("exhausted", (sx, depth)):
            return None
        if rig.y < depth:
            est = c.plan((sx, depth), "fuel")
            if est is None or not est["seq"]:
                return None
            return ({"type": "move_to", "x": sx, "y": depth, "confirm": True, "objective": "fuel"},
                    ("explore",), route_cells(rig.x, rig.y, est["seq"]))
        state = self.explore if isinstance(self.explore, dict) and self.explore.get("pos") == c.pos else None
        phase = state["phase"] if state else "dig"
        x, y = c.pos
        terrain = c.kv.know.terrain_k
        lode = c.geo.band(y) == "lode" or c.geo.in_vent(y)     # EX5-03: the vent rows are swept too
        if phase in ("scan", "stub_scan", "keel_scan"):
            nxt = {"scan": "stub" if lode else "dig", "stub_scan": "dig", "keel_scan": "keel_stub"}[phase]
            self.explore = dict(pos=c.pos, phase=nxt)
            if self._scan_allowed(c):
                return SCAN, ("explore",), []
            return self._explore_shaft(c)
        if phase in ("stub", "sweep", "keel_stub"):
            rows = (y + 1, y + 1) if phase == "keel_stub" else (y - EXPLORE_STUB_ROWS, y + EXPLORE_STUB_ROWS)
            lo, hi = max(0, rows[0]), min(c.kv.height - 1, rows[1])
            left = int(np.count_nonzero(terrain[lo:hi + 1, :x] == UNKNOWN))
            right = int(np.count_nonzero(terrain[lo:hi + 1, x + 1:] == UNKNOWN))
            if left or right:
                for d in ("LR" if left >= right else "RL"):
                    dx = DIRS[d][0]
                    # A stub digs new tiles: cross this row's open run first (B2-08).
                    run = 0
                    while 0 <= x + dx * (run + 1) < c.kv.width and terrain[y, x + dx * (run + 1)] in OPENISH:
                        run += 1
                    n = 0
                    while n < EXPLORE_STUB_TILES and run + n < MOVES_MAX:
                        nx = x + dx * (run + n + 1)
                        if not (0 <= nx < c.kv.width) or terrain[y, nx] in (KEEL,) + OPENISH or not self._fits(c, nx, y):
                            break
                        if c.kv.know.hz_pos[y, nx] > 0 and c.pmap[y, nx] > 0:
                            break       # EX6-03: a lateral stub stops short of a tile read positive
                        n += 1
                    if n:
                        end = x + dx * (run + n)
                        self.explore = dict(pos=(end, y), phase="dig" if phase == "keel_stub" else "stub_scan")
                        cells = [(x + dx * (i + 1), y) for i in range(run + n)]
                        return {"type": "moves", "seq": d * (run + n)}, ("explore",), cells
            if phase != "stub":
                # No unknown tile is left within lateral reach of the shaft bottom (B2-08).
                self.explore = ("exhausted", c.shaft)
                return None
            self.explore = dict(pos=c.pos, phase="dig")
            return self._explore_shaft(c)
        # phase "dig"
        below = y + 1
        if self._explore_floor(c, below):
            if not self.shaft_done:
                self.shaft_done = True      # EX6-07: the side stations come before the bottom sweep
                move = self._survey_move(c)
                if move is not None:
                    return move
            if not lode:
                self.explore = ("exhausted", c.shaft)
                return None
            # Shaft bottom above the vent band: sweep the lode zone laterally (B2-08).
            self.explore = dict(pos=c.pos, phase="sweep")
            return self._explore_shaft(c)
        if below in c.geo.keel_rows and terrain[below, x] == KEEL:
            move = self._gap_move(c)
            if move is not None:
                return move
            self.explore = dict(pos=c.pos, phase="keel_scan")
            return self._explore_shaft(c)
        n = 0
        while n < EXPLORE_DIG_ROWS:
            yy = y + n + 1
            if (self._explore_floor(c, yy)
                    or terrain[yy, x] == KEEL or not self._fits(c, x, yy)):
                break
            n += 1
        if n == 0:
            self.explore = ("exhausted", c.shaft)
            return None
        self.explore = dict(pos=(x, y + n), phase="scan")
        return self._explore_clear(c, ({"type": "moves", "seq": "D" * n}, ("explore",),
                                       [(x, y + i + 1) for i in range(n)]))

    def _explore_clear(self, c: Ctx, move):
        """EX6-03: a shaft dig that would enter a tile read positive follows the fuel route to
        the same end tile instead, when that route is a sidestep (known, unflagged tiles within
        the ring distance of the straight dig). Otherwise the dig stops short of the tile."""
        action, purpose, cells = move
        pos, terrain = c.kv.know.hz_pos, c.kv.know.terrain_k
        flagged = [i for i, (x, y) in enumerate(cells) if pos[y, x] > 0 and c.pmap[y, x] > 0]
        if not flagged:
            return move
        est = c.plan(cells[-1], "fuel")
        if est is not None and est["seq"] and len(est["seq"]) <= MOVES_MAX:
            path = route_cells(c.rig.x, c.rig.y, est["seq"])
            near = all(min(max(abs(x - cx), abs(y - cy)) for cx, cy in cells) <= RING_DIST[-1] for x, y in path)
            if (near and not any(self._explore_floor(c, y) for _, y in path)
                    and all(terrain[y, x] != UNKNOWN and self._fits(c, x, y) for x, y in path)
                    and not any(pos[y, x] > 0 and c.pmap[y, x] > 0 for x, y in path)):
                return {"type": "moves", "seq": est["seq"]}, purpose, path
        k = flagged[0]
        if not k:
            return move
        self.explore = None
        return {"type": "moves", "seq": action["seq"][:k]}, purpose, cells[:k]

    # --- primitive action-set ablation (B2-12) ---
    def _primitive(self, c: Ctx, action: Action) -> Action:
        kind = action["type"]
        if kind == "moves":
            return {"type": "moves", "seq": action["seq"][:1]}
        if kind in ("move_to", "return_to_base"):
            target = c.geo.spawn if kind == "return_to_base" else (action["x"], action["y"])
            est = c.plan(target, action.get("objective", "fuel"))
            if est is not None and est["seq"]:
                return {"type": "moves", "seq": est["seq"][0]}
        return action


def _seq_of(start, cells) -> str:
    out = []
    x, y = start
    for cx, cy in cells:
        out.append(next(d for d, (dx, dy) in DIRS.items() if (x + dx, y + dy) == (cx, cy)))
        x, y = cx, cy
    return "".join(out)


def make_policy() -> Policy:
    return ExpertPolicy()


def expert_forecast(obs: Obs, payload: dict, history: list | None = None) -> dict:
    """The expert's §6.5 public probe forecast for a trusted parent (E-008).

    ``history`` is the job's earlier public observations in order; the multiplier
    estimate is rebuilt from their reading counts (B2-09).
    """
    policy = ExpertPolicy(ExpertConfig("forecast", (), 0, Fraction(1), 0, Fraction(1), "off", True))
    policy.reset(dict(variant=obs["variant"], action_set="macro"))
    for frame in history or ():
        kv = decode_obs(frame)
        geo = policy.geometry(kv.profile)
        policy.mult.update(kv, geo, ring_class_map(kv, find_clusters(kv, geo)))
    return policy.answer_probe(obs, payload)
