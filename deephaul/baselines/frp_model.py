"""Public physical model for counterfactual trips. Arrays are (row, column)."""
from dataclasses import dataclass, replace

import numpy as np

from dh_api import public_rules as R
from trip_kernel import RigState, Scenario

OFFSETS = {"D": (0, 1), "L": (-1, 0), "R": (1, 0), "U": (0, -1)}
EMPTY = (0,) * len(R.ORE_GLYPHS)


def sealed(y, ore, tier, p):
    """RULES R2c: ore in a heat row is cut free only at a shield tier of at least the row's level."""
    return bool(ore) and R.heat_level(y, p) > tier


def sealed_grid(ore, tier, p):
    """Known or sampled ore that the current shield tier cannot cut (entry is refused, heat_lock)."""
    rows = np.array([R.heat_level(y, p) for y in range(ore.shape[0])]) > tier
    return (ore > 0) & rows[:, None]


def slot(values, i, value):
    return values[:i] + (value,) + values[i+1:]


def sale(price, cargo, counters):
    return sum(R.unit_price(p, j) for p, n, k in zip(price, cargo, counters)
               for j in range(k, k+n))


def rig_state(view, action_set):
    return RigState(view.rig, view.tick, view.calls, view.tick_budget, view.call_cap,
                    action_set, view.sold_surface, view.know.burn_hi)


@dataclass
class Result:
    executed: int = 0
    interrupted: str | None = None
    error: str | None = None


class Model:
    """One synthetic world. The caller owns its knowledge and sensor-noise tape."""
    def __init__(self, scenario, rs):
        self.scenario, self.rs = scenario, rs
        self.profile = R.profile(scenario.profile)
        self.terrain, self.ore, self.hazard = scenario.terrain, scenario.ore, scenario.hazard
        self.private = False
        self.rig, self.tick, self.calls = rs.rig, rs.tick, rs.calls
        self.sold, self.burn_hi = rs.sold_surface, rs.burn_hi
        self.outcome = "running"
        self.visits = []
        self.excavated = []
        self.scanned = False

    def writable(self):
        if not self.private:
            self.terrain, self.ore, self.hazard = (a.copy() for a in (self.terrain, self.ore, self.hazard))
            self.private = True

    def at_base(self):
        x0, x1 = self.profile.base_x
        return self.rig.y == 0 and x0 <= self.rig.x <= x1

    def cap(self, line):
        return self.profile.tier_value[line][self.rig.tiers[line]]

    def hit(self, raw, count=1):
        hp = max(0, self.rig.hull - count * R.armour(raw, self.rig.tiers[1]))
        self.rig = replace(self.rig, hull=hp)
        if hp == 0:
            self.outcome = "destroyed"

    def heat(self, y, ticks):
        if R.heat_level(y, self.profile) == self.rig.tiers[3] + 1:
            self.hit(self.scenario.heat_rate, ticks)

    def move(self, direction):
        r, p = self.rig, self.profile
        dx, dy = OFFSETS[direction]
        x, y = r.x+dx, r.y+dy
        if not (0 <= x < p.width and 0 <= y < p.height) or self.terrain[y, x] == 9:
            return "blocked"
        if R.heat_level(y, p) > r.tiers[3]+1:
            return "heat_lock"
        tile, ore = int(self.terrain[y, x]), int(self.ore[y, x])
        if sealed(y, ore, r.tiers[3], p):
            return "heat_lock"
        mass = R.cargo_mass(r.cargo)
        cargo = r.cargo
        if ore:
            if mass + R.ORE_MASS[ore-1] > self.cap(2):
                return "hold_full"
            cargo = slot(cargo, ore-1, cargo[ore-1]+1)
        lift = mass if dy == -1 else 0
        solid = 2 <= tile <= 8
        i = R.burn_slot(tile) if solid else 0
        upper = R.dig_fuel(self.burn_hi[i], tile, r.bit_active) if solid else 1
        if r.fuel < upper + R.lift_fuel(lift):
            return "fuel_low"
        ticks = (R.dig_ticks(tile, r.bit_active) if solid else 1) + R.lift_ticks(lift)
        if self.tick + ticks > self.rs.tick_budget:
            return "budget"
        cost, hazard = upper, 0
        if solid:
            self.writable()
            burn = self.scenario.burn[i]
            self.burn_hi = slot(self.burn_hi, i, burn)
            cost = R.dig_fuel(burn, tile, r.bit_active)
            hazard = int(self.hazard[y, x])
            self.excavated.append((y,x,tile,ore,hazard))
            self.terrain[y, x], self.ore[y, x], self.hazard[y, x] = 1, 0, 0
        self.tick += ticks
        self.rig = replace(r, x=x, y=y, fuel=r.fuel-cost-R.lift_fuel(lift), cargo=cargo)
        if hazard == 1:
            self.hit(R.gas_after_shield(self.scenario.gas_dmg, r.tiers[3]))
        if hazard == 2:
            self.hit(self.scenario.cave_dmg)
            if self.outcome == "running":
                for row in range(y-1, max(0, y-1-R.RUBBLE_MAX), -1):
                    if self.terrain[row, x] != 1:
                        break
                    self.terrain[row, x] = 8
                for row in range(y+1, min(y+1+R.FALL_MAX, p.depot_row)):
                    if (self.tick == self.rs.tick_budget or self.terrain[row, x] != 1
                            or R.heat_level(row, p) > r.tiers[3]+1):
                        break
                    self.tick += 1
                    self.rig = replace(self.rig, y=row)
                    self.hit(R.FALL_DMG)
                    if self.outcome != "running":
                        break
        for row in range(y, self.rig.y+1):
            if self.outcome != "running":
                break
            self.heat(row, ticks if row == y else 1)
        if y == p.depot_row and self.outcome == "running":
            value = sale(self.scenario.price, cargo, EMPTY)
            self.rig = replace(self.rig, cargo=EMPTY, credits=r.credits+value)
            self.outcome = "arrived"
        self.visits.append((self.rig.y,self.rig.x))
        return "hazard_damage" if hazard else None

    def transaction(self, a):
        r, p, kind = self.rig, self.profile, a["type"]
        if kind == "end_run":
            self.outcome = "abandoned"
            return None
        cost = fuel = 0
        ticks, items, changes, sold, blast = 1, r.items, {}, None, None
        if kind == "buy":
            name = a["item"]
            if ((name in R.LINES and len(p.tier_price[R.LINES.index(name)]) == 1)
                    or (name in R.BITS and p.bit_price[R.BITS.index(name)] < 0)
                    or (name in R.ITEMS and not p.item_max[R.ITEMS.index(name)])):
                return "not_available"
        if kind in ("buy", "sell", "switch_bit") and not self.at_base():
            return "not_at_base"
        if kind == "buy":
            if name in R.LINES:
                i = R.LINES.index(name)
                tier = r.tiers[i] + 1
                if tier >= len(p.tier_price[i]):
                    return "tier_max"
                changes["tiers"], cost = slot(r.tiers, i, tier), p.tier_price[i][tier]
            elif name in R.BITS:
                i = R.BITS.index(name)
                if r.bits_owned & (1 << i):
                    return "already_owned"
                changes.update(bit_active=i, bits_owned=r.bits_owned | (1 << i))
                cost = p.bit_price[i]
            elif name in R.ITEMS:
                i, n = R.ITEMS.index(name), a.get("qty", 1)
                if r.items[i]+n > p.item_max[i]:
                    return "item_max"
                changes["items"], cost, ticks = slot(items, i, items[i]+n), n*p.item_price[i], n
            else:
                refuel = name == "refuel"
                field = "fuel" if refuel else "hull"
                value = getattr(r, field)
                missing = self.cap(0 if refuel else 1)-value
                n = min(missing, a.get("qty", missing))
                if not n:
                    return "already_full"
                changes[field], ticks = value+n, R.SERVICE_TICKS
                cost = (n+4)//5 if refuel else 2*n
            if cost > r.credits:
                return "insufficient_credits"
        elif kind in ("sell", "jettison"):
            counts = (tuple(a["items"].get(g, 0) for g in R.ORE_GLYPHS) if "items" in a else r.cargo)
            if any(n > h for n, h in zip(counts, r.cargo)):
                return "insufficient_cargo"
            if not any(counts):
                return "nothing_to_sell"
            changes["cargo"] = tuple(h-n for h, n in zip(r.cargo, counts))
            if kind == "sell":
                changes["credits"] = r.credits + sale(self.scenario.price, counts, self.sold)
                sold = tuple(k+n for k, n in zip(self.sold, counts))
                ticks = R.SELL_TICKS
        elif kind == "switch_bit":
            bit = R.BITS.index(a["bit"])
            if not r.bits_owned & (1 << bit):
                return "not_owned"
            if bit == r.bit_active:
                return "already_active"
            changes["bit_active"], ticks = bit, R.SWITCH_TICKS
        elif kind == "scan":
            ticks, fuel = R.SCAN_TICKS, R.SCAN_FUEL
            if fuel > r.fuel:
                return "insufficient_fuel"
        elif kind == "use":
            i = R.ITEMS.index(a["item"])
            if not items[i]:
                return "no_item"
            items, ticks = slot(items, i, items[i]-1), R.USE_TICKS[i]
            if i < 2:
                field = ("fuel", "hull")[i]
                if getattr(r, field) == self.cap(i):
                    return "already_full"
                if i == 0:
                    changes[field] = min(self.cap(i), r.fuel+R.CELL_FU)
            elif i == 2:
                dx, dy = OFFSETS[a["dir"]]
                x, y = r.x+dx, r.y+dy
                if not (0 <= x < p.width and 0 < y < p.depot_row):
                    return "blocked"
                blast = np.s_[max(1,y-1):min(p.depot_row,y+2), max(0,x-1):min(p.width,x+2)]
            else:
                changes["x"], changes["y"] = p.spawn
        else:
            raise ValueError(f"unsupported physical action {kind!r}")
        if self.tick + ticks > self.rs.tick_budget:
            return "budget"
        self.tick += ticks
        self.rig = replace(r, fuel=r.fuel-fuel, credits=r.credits-cost, items=items)
        self.heat(r.y, ticks)
        if self.outcome == "running":
            if kind == "scan":
                self.scanned = True
            if kind == "use" and i == 1:
                changes["hull"] = min(self.cap(1), self.rig.hull+R.KIT_HP)
            self.rig = replace(self.rig, **changes)
            if sold is not None:
                self.sold = sold
            if blast:
                self.writable()
                self.terrain[blast], self.ore[blast], self.hazard[blast] = 1, 0, 0
        return None

    def stranded(self):
        r, p = self.rig, self.profile
        if self.at_base() or r.items[0] or r.items[3]:
            return False
        candidate = False
        for dx, dy in OFFSETS.values():
            x, y = r.x+dx, r.y+dy
            if not (0 <= x < p.width and 0 <= y < p.height):
                continue
            t = int(self.terrain[y, x])
            if t == 9 or R.heat_level(y, p) > r.tiers[3]+1 or sealed(y, self.ore[y, x], r.tiers[3], p):
                continue
            candidate = True
            cost = R.dig_fuel(self.burn_hi[R.burn_slot(t)], t, r.bit_active) if 2 <= t <= 8 else 1
            if r.fuel >= cost:
                return False
        return candidate

    def step(self, action):
        res = Result()
        if self.outcome != "running":
            res.error = "episode_over"
            return res
        self.calls += 1
        if action["type"] == "moves" and self.rs.action_set=="primitive" and len(action["seq"])!=1:
            res.error = "not_available"
        elif action["type"] == "moves":
            for d in action["seq"]:
                res.interrupted = self.move(d)
                if res.interrupted is None or res.interrupted == "hazard_damage":
                    res.executed += 1
                if res.interrupted or self.outcome != "running" or self.tick == self.rs.tick_budget:
                    break
        else:
            res.error = self.transaction(action)
        if self.outcome == "running":
            if self.stranded():
                self.outcome = "stranded"
            elif self.tick == self.rs.tick_budget or "budget" in (res.error, res.interrupted):
                self.outcome = "timeout"
            elif self.calls == self.rs.call_cap:
                self.outcome = "call_cap"
        if self.outcome not in ("running", "arrived"):
            self.rig = replace(self.rig, cargo=EMPTY)
        return res


def safe_prefix(view, seq, action_set="macro"):
    """Compile a public route into a batch; the map and budgets bound every prefix."""
    r, k, p = view.rig, view.know, R.profile(view.profile)
    x, y = r.x, r.y
    fuel, hp, time = r.fuel, r.hull, view.tick_budget-view.tick
    mass, cap = R.cargo_mass(r.cargo), p.tier_value[2][r.tiers[2]]
    gas, cave = k.dmg_seen
    impact = max(R.armour(R.gas_after_shield(gas if gas >= 0 else R.GAS_DMG_RANGE[1], r.tiers[3]), r.tiers[1]),
                 R.armour(cave if cave >= 0 else R.CAVE_DMG_RANGE[1], r.tiers[1])
                 + R.FALL_MAX*R.armour(R.FALL_DMG, r.tiers[1]))
    end, dug = "", set()
    previous_hot = R.heat_level(r.y,p)>r.tiers[3]
    for d in seq[:1 if action_set == "primitive" else R.MOVES_MAX]:
        dx, dy = OFFSETS[d]
        x, y = x+dx, y+dy
        if not (0 <= x < p.width and 0 <= y < p.height):
            break
        t, ore = (1, 0) if (x, y) in dug else (int(k.terrain_k[y,x]), int(k.ore_k[y,x]))
        if t in (0, 9) or R.heat_level(y, p) > r.tiers[3]+1 or sealed(y, ore, r.tiers[3], p):
            break
        solid = 2 <= t <= 8
        ticks = R.dig_ticks(t, r.bit_active) if solid else 1
        fu = R.dig_fuel(k.burn_hi[R.burn_slot(t)], t, r.bit_active) if solid else 1
        if dy < 0:
            ticks += R.lift_ticks(mass)
            fu += R.lift_fuel(mass)
        hot = R.heat_level(y, p) > r.tiers[3]
        heat = ticks*R.armour(k.heat_rate_seen if k.heat_rate_seen >= 0 else R.HEAT_RATE_RANGE[1], r.tiers[1]) if hot else 0
        eligible = solid and t != 8 and not ore and y >= R.HAZARD_MIN_ROW and t != 6
        important = solid and (k.burn_lo[R.burn_slot(t)] != k.burn_hi[R.burn_slot(t)] or
                               hot and (k.heat_rate_seen < 0 or not previous_hot))
        if end and (hot and not previous_hot or important or eligible and
                    (not last_eligible or hp <= impact+heat or
                     fuel <= fu and not (r.items[0] or r.items[3]))):
            break
        if (fuel < fu or time < ticks or hp <= heat or
                ore and mass+R.ORE_MASS[ore-1] > cap):
            break
        time -= ticks
        fuel -= fu
        hp -= heat
        mass += R.ORE_MASS[ore-1] if ore else 0
        previous_hot = hot
        last_eligible = eligible
        end += d
        if solid:
            dug.add((x,y))
        if (important or eligible and (hp <= impact+heat or not fuel) or
                y == p.depot_row or not time):
            break
    return end


def fallback(view, action_set="macro", cached="", *, allow_scan=True):
    p, r = R.profile(view.profile), view.rig
    if r.y+1 == p.depot_row and safe_prefix(view, "D", action_set):
        return {"type":"moves", "seq":"D"}
    for seq in (cached, *OFFSETS):
        batch = safe_prefix(view, seq, action_set)
        if batch:
            return {"type":"moves", "seq":batch}
    if r.items[0] and r.fuel < p.tier_value[0][r.tiers[0]]:
        return {"type":"use", "item":"fuel_cell"}
    if r.items[3] and view.tick+R.USE_TICKS[3] <= view.tick_budget:
        return {"type":"use", "item":"recall"}
    if allow_scan and r.fuel >= R.SCAN_FUEL and view.tick+R.SCAN_TICKS <= view.tick_budget:
        return {"type":"scan"}
    return {"type":"moves", "seq":"D"}
