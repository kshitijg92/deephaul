"""Compile a hand-specified DeepHaul policy into the supplied feed-forward layers."""
import os
from pathlib import Path

import numpy as np


weights = {k: np.zeros_like(v) for k, v in np.load("original.npz").items()}
directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
U, D, L, R = range(4)


def constant(width, value=1):
    expr = np.zeros(width + 1, dtype=np.float32)
    expr[-1] = value
    return expr


def channel(width, index):
    expr = constant(width, 0)
    expr[index] = 1
    return expr


class Dense:
    def __init__(self, name):
        self.w = weights[name + ".weight"]
        self.b = weights[name + ".bias"]
        self.width, self.inputs = self.w.shape
        self.one = constant(self.width)
        self.n = 0
        self.name = name

    def relu(self, expr):
        i = self.n
        assert i < self.width, self.name
        self.w[i] = expr[:-1]
        self.b[i] = expr[-1]
        self.n += 1
        return channel(self.width, i)

    def clip(self, expr):
        return self.relu(expr) - self.relu(expr - constant(self.inputs))

    def any(self, count):
        # The input is a nonnegative integer count.
        return self.one - self.relu(constant(self.inputs) - count)


def conv(name, out, inp, dy=0, dx=0, coef=1):
    weights[name + ".weight"][out, inp, dy + 1, dx + 1] += coef


# The local convolutional channels retain exact ore locations, local obstacle
# flags, and scan coverage. The two strided layers rearrange spatial phases
# into channels so individual tiles can be addressed by the crop dense layer.
groups = {
    "ore": list(range(13, 19)), "lode": list(range(13, 19)), "gap": [1, 4],
    "flagged": [21], "open": [1, 10, 11], "keel": [9],
    "unread": [0, 2, 3, 4, 5, 6, 7, 8], "nyx": [18],
}
first = {}
for i, (name, channels) in enumerate(groups.items()):
    first[name] = i
    for c in channels:
        conv("crop.0", i, c)
    if name == "unread":
        conv("crop.0", i, 19, coef=-1)
    if name == "flagged":
        weights["crop.0.weight"][i] *= 64
        weights["crop.0.bias"][i] = -32
        conv("crop.0", i, 12, coef=64)  # map edge
        for c in groups["ore"]:
            conv("crop.0", i, c, coef=-64)
flag_clip = len(first)
f = first["flagged"]
weights["crop.0.weight"][flag_clip] = weights["crop.0.weight"][f]
weights["crop.0.bias"][flag_clip] = weights["crop.0.bias"][f] - 1

# Use a large marker to retain Halvine and ore mass in one spatial channel.
# Ordinary ore is a very small fractional signal in the Halvine-only field.
H_MARK = 65536
masses = (65, 20, 12, 25, 18, 40)
for c, m in zip(groups["ore"], masses):
    weights["crop.0.weight"][first["ore"], c, 1, 1] = m + (H_MARK if c == 13 else 0)
before_lode, after_lode, lower_h = flag_clip+1, flag_clip+2, flag_clip+3
conv("crop.0", before_lode, 29, coef=-119)
weights["crop.0.bias"][before_lode] = 46
conv("crop.0", after_lode, 29, coef=119)
weights["crop.0.bias"][after_lode] = -69
# The lode and lower core are farther apart than the full local window.
# Reuse the lode channel in the lower core for the later Halvine hunt.
conv("crop.0", lower_h, 13, coef=140)
conv("crop.0", lower_h, 29, coef=119)
weights["crop.0.bias"][lower_h] = -239

high_value, high_clip = lower_h+1, lower_h+2
for j, index in enumerate((high_value, high_clip)):
    conv("crop.0", index, 25, coef=400)
    weights["crop.0.bias"][index] = -400*0.54-j

adjacent = {(dy % 4, dx % 4) for dy, dx in directions}
full = {(dy, dx) for dy in range(4) for dx in range(4)}
phases = {
    "ore": full, "lode": full,
    "gap": {(dy, dx) for dy in (1, 3) for dx in range(4)},
    "flagged": adjacent | {(y, x) for y in (0, 1) for x in range(4)},
    "keel": {(3, 0), (1, 0)},
    "open": adjacent | {(y, x) for y in (0, 1) for x in range(4)},
}
second, third = {}, {}
for name, residues in phases.items():
    for dy, dx in sorted(residues):
        key = name, dy % 2, dx % 2
        if key not in second:
            second[key] = len(second)
            conv("crop.2", second[key], first[name], dy % 2, dx % 2)
            if name == "lode":
                conv("crop.2", second[key], high_value, dy % 2, dx % 2, coef=1024)
                conv("crop.2", second[key], high_clip, dy % 2, dx % 2, coef=-1024)
                conv("crop.2", second[key], before_lode, dy % 2, dx % 2, coef=-2048)
                conv("crop.2", second[key], after_lode, dy % 2, dx % 2, coef=-2048)
                lower_key = ("lower",dy%2,dx%2)
                second[lower_key] = len(second)
                conv("crop.2", second[lower_key], lower_h, dy%2, dx%2)
            if name == "flagged":
                conv("crop.2", second[key], flag_clip, dy % 2, dx % 2, coef=-1)
        third[name, dy, dx] = len(third)
        conv("crop.4", third[name, dy, dx], second[key], dy // 2, dx // 2)
        if name == "lode":
            conv("crop.4", third[name, dy, dx], second["lower", dy%2, dx%2], dy//2, dx//2, coef=1024)

# 2x2 counts for scan coverage and the secondary deep ore.
for name in ("unread",):
    second[name] = len(second)
    for dy in (0, 1):
        for dx in (0, 1):
            conv("crop.2", second[name], first[name], dy, dx)
    for dy in (0, 2):
        for dx in (0, 2):
            third[name, dy, dx] = len(third)
            conv("crop.4", third[name, dy, dx], second[name], dy // 2, dx // 2)
assert len(third) <= 64
crop = Dense("crop.7")


def tile(name, dy, dx):
    y, x = dy + 12, dx + 12
    assert 0 <= y < 25 and 0 <= x < 25
    c = third[name, y % 4, x % 4]
    return channel(crop.inputs, c * 49 + (y // 4) * 7 + x // 4)


def ore_distances(name, radius, divisor=1, cheap_penalty=0):
    # Each prefix answers whether there is an ore within Manhattan distance r
    # of the proposed next position. Their sum decreases by one per step from
    # the nearest target, independently of the number of ore tiles in a vein.
    potential = []
    for dy, dx in directions:
        within = constant(crop.inputs, 0)
        crossings = []
        history = []
        for r in range(radius + 1):
            for y in range(-12, 13):
                for x in range(-12, 13):
                    if abs(dy - y) + abs(dx - x) == r:
                        within += tile(name, y, x)
            history.append(within.copy())
            if r % 2 == 0:
                seen = within/divisor
                if cheap_penalty and r >= cheap_penalty:
                    seen = seen + history[r-cheap_penalty]
                crossings.append(2*crop.any(seen))
        potential.append(sum(crossings))
    return potential


ore_potential = ore_distances("ore", 16)
halvine_potential = ore_distances("ore", 15, H_MARK)
lode_potential = ore_distances("lode", 16, 1024, 4)
local_ore = crop.any(sum(tile("ore", y, x) for y in range(-12, 13)
                         for x in range(-12, 13) if abs(x) + abs(y) <= 16))
in_view = [(y,x) for y in range(-12,13) for x in range(-12,13) if abs(x)+abs(y)<=13]
local_lode = crop.any(sum(tile("lode", y, x) for y,x in in_view))
# Orbiting a rich but impassable tile wastes fuel. Decode its mass so a
# full rig can exchange one chunk and keep advancing.
raw_below = tile("ore", 1, 0)
h_below = crop.clip(raw_below - (H_MARK-1)*constant(crop.inputs))
mass_below = crop.relu(raw_below) - H_MARK*h_below
near_halvine = crop.clip(sum(tile("ore", y, x) for y,x in in_view)
                         - (H_MARK-1)*constant(crop.inputs))
near_ore = crop.any(sum(tile("ore", y, x) for y in range(-6, 7)
                        for x in range(-6, 7) if abs(x) + abs(y) <= 6))
scan_area = sum(tile("unread", y, x) for y in range(-8, 8, 2)
                for x in range(-8, 8, 2)
                if max(y*y, (y+1)**2) + max(x*x, (x+1)**2) <= 7**2)
scan_fresh = crop.any(scan_area)
scan_ten = crop.clip(scan_area - 9*constant(crop.inputs))
scan_many = crop.clip(scan_area - 19 * constant(crop.inputs))
scan_wide = crop.clip(scan_area - 31 * constant(crop.inputs))
is_open = [crop.relu(tile("open", y, x)) for y, x in directions]
is_flagged = [crop.relu(tile("flagged", y, x)) for y, x in directions]
is_keel = {d: crop.relu(tile("keel", *directions[d])) for d in (U, D)}
gap_known, gap_prefer = {}, {}
for d in (U, D):
    y = directions[d][0]
    scores = [sum((2.0**(12-k))*tile("gap", y, sign*k) for k in range(1, 13))
              for sign in (-1, 1)]
    gap_known[d] = crop.any(sum(scores))
    left_nearer = crop.clip(2*(scores[0]-scores[1]) + constant(crop.inputs))
    gap_prefer[d] = (left_nearer, crop.one-left_nearer)

shaft_score = []
bypass_score = []
for sign in (-1, 1):
    shaft = constant(crop.width, 0)
    bypass = constant(crop.width, 0)
    solid_steps = constant(crop.inputs, 0)
    flagged_steps = constant(crop.inputs, 0)
    for k in range(1, 9):
        dx = sign*k
        solid_steps += constant(crop.inputs)-tile("open", 0, dx)
        flagged_steps += tile("flagged", 0, dx)
        shaft += (2.0**(8-k))*crop.relu(tile("open", 1, dx)-solid_steps)
        bypass += (2.0**(8-k))*crop.relu(constant(crop.inputs)-tile("flagged", 1, dx)-flagged_steps)
    shaft_score.append(shaft)
    bypass_score.append(bypass)
# Adjacent ore can be collected even during a detour around a keel.
adj_ore = [crop.any(tile("ore", y, x)) for y, x in directions]


# Global convs count unknown and ore tiles in 8x8 blocks. Form binary flags
# for known clusters, any remaining ore, and territory still worth surveying.
for i, src in enumerate((4, 0)):
    conv("glob.0", i, src, coef=16)
kind_info = (("cluster", 0, 3, -21), ("ore", 0, 1, 3), ("survey", 1, 12, 8))
for i, (_, src, cutoff, _) in enumerate(kind_info):
    for j in range(2):
        for dy in (0, 1):
            for dx in (0, 1):
                conv("glob.2", 2*i+j, src, dy, dx)
        weights["glob.2.bias"][2*i+j] = 1 - cutoff - j
glob = Dense("glob.5")


def waypoint(rows):
    priorities = []
    for row in rows:
        for col in range(4):
            y, x = 8*row+4, 8*col+4
            for i, (kind, _, _, adjustment) in enumerate(kind_info):
                score = y + 0.6 * abs(x-16) + adjustment
                flag = (channel(glob.inputs, (2*i)*60+row*4+col)
                        - channel(glob.inputs, (2*i+1)*60+row*4+col))
                priorities.append((score, y, x, i, flag))
    target_x = constant(glob.width, 0)
    target_y = constant(glob.width, 0)
    earlier = constant(glob.inputs, 0)
    for _, y, x, kind, flag in sorted(priorities, key=lambda p: p[:4]):
        selected = glob.relu(flag - earlier)
        target_x += x * selected
        target_y += y * selected
        earlier += flag
    return target_x, target_y


shallow_waypoint = waypoint(range(6))
lode_waypoint = waypoint(range(6, 9))


# Survey the horizontal transect through the guaranteed lower-core vein.
# The coarse map selects an unfinished 8x8 region at rows 104..111.
survey_x = constant(glob.width, 0)
survey_exists = constant(glob.width, 0)
prior = constant(glob.inputs, 0)
for col in range(4):
    flag = channel(glob.inputs, 4*60+13*4+col) - channel(glob.inputs, 5*60+13*4+col)
    choice = glob.relu(flag-prior)
    survey_x += (8*col+4)*choice
    survey_exists += choice
    prior += flag

# Scalar thresholds use integer game units. All inventory and phase flags reach
# the trunk as explicit 0/1 features.
s0, s1 = Dense("scal.0"), Dense("scal.2")
unit = constant(s0.inputs)
s = [channel(s0.inputs, i) for i in range(s0.inputs)]
x = 31*s[0]
y = 119*s[1]
fuel = 1100*s[3]
hp = 300*s[6]
free = 680*(s[12]-s[13])
mass = 680*s[13]
cells = 3*s[58]
kits = 3*s[59]
credit = 10000*s[9]
ticks = 3000*s[18]


def ge(expr, cutoff):
    # A half-unit tolerance accommodates normalized float32 integers.
    return s0.clip(2 * (expr - (cutoff-0.5)*unit))


def forward(expr):
    return s1.relu(expr)


def conjunction(layer, *signals):
    return layer.relu(sum(signals) - (len(signals)-1) * constant(layer.inputs))


launch0 = s[43] + s[44]
launch = forward(s0.relu(launch0))
xpos, ypos = forward(s0.relu(x)), forward(s0.relu(y))
in_base = forward(s0.relu(s[2]))
has_cargo = ge(mass, 1)
mining0 = s0.one - s0.relu(launch0)
nonempty_wallet = ge(credit, 5)
some_cargo = forward(has_cargo)
has_cell = ge(cells, 1)
has_kit = ge(kits, 1)
no_kit = forward(s0.one - has_kit)
shield0 = forward(s0.relu(s[40]))
shield2 = forward(s0.relu(s[42]))
few_kits = forward(s0.one - ge(kits, 2))
hull_low0 = s0.one - ge(hp, 50)
hull_low = forward(hull_low0)
near_empty = forward(s0.one - ge(fuel, 15))
# Outside the vent the home planner supplies an upper fuel estimate. Also keep
# a simple vertical reserve if the estimate is stale or not yet available.
fuel_short = s0.one - ge(fuel - 1100*s[117], 23)
climb_short = s0.one - ge(fuel - 300*s[16], 22)
return_fuel = forward(fuel_short)
# A single ore can add a whole fuel unit per upward tile at the next
# 80 kg boundary. Keep that additional lift in reserve without a cell.
lift_reserve = conjunction(s1, s0.one-has_cell,
                           s0.one-ge(fuel - 1100*s[117] - y, 17))
cannot_lift = conjunction(s1, s0.one-has_cell, ge(mass, 80),
                          s0.one-ge(fuel - 300*s[16], 3), mining0)
empty_cells = forward(s0.one-has_cell)
auger_owned = forward(s0.relu(s[53]))
shield3 = forward(s0.relu(s[43]))
no_charge = forward(s0.one-ge(3*s[60],1))
scanner_small = forward(s0.relu(s[45]+s[46]))
return_climb = forward(climb_short)
# Only force an early health return if there will be something to pay for it.
return_hull = conjunction(s1, hull_low0, s0.one-has_kit,
                          s0.clip(2*(mass+credit)-unit), mining0)
shallow_space = s0.one - ge(free, 20)
deep_space = s0.one - ge(free, 40)
at_lode = ge(y, 45)
return_full = conjunction(s1, shallow_space, mining0)
return_lode = conjunction(s1, deep_space, at_lode, mining0)
keep_mining = forward(mining0)
second_kit = forward(s0.one - ge(kits, 2))
left_of_five = forward(s0.one - ge(x, 5))

# Fuel and time margins for a short optional diversion with the auger.
max_y = 119*s[112]
rich_margin0 = ge(fuel + 150*cells + 7*max_y, 7*119 + 100)
time_margin0 = ge(ticks + 6*max_y, 6*119 + 120)
in_core0 = ge(max_y, 75)
room_h0 = ge(free, 65)
can_make_room0 = ge(680*s[12] - 65*20*s[19], 65)
rich_phase = conjunction(s1, s0.relu(launch0), rich_margin0, time_margin0, in_core0)
seek_h = conjunction(s1, s0.relu(launch0), rich_margin0, time_margin0, in_core0, room_h0)
clear_for_h = conjunction(s1, s0.relu(launch0), rich_margin0, time_margin0, in_core0,
                          s0.one-room_h0, can_make_room0)
survey_hazards = conjunction(s1, ge(y, 14), s0.one-ge(y, 70))
in_core = forward(in_core0)
launch_room = forward(room_h0)
shield1_or_0 = forward(s0.relu(s[40]+s[41]))
# If cheap cargo blocks the next tile during descent, it may be jettisoned.
cramped = forward(s0.one - ge(free, 40))
hold_small = forward(s0.relu(s[35]+s[36]))


# Long trips change their destination to the valuable lode after the most
# accessible surface income has been collected.
lode_mode = s1.any(ge(3000*s[17], 900) + ge(50*(s[99]+s[100]), 32))
below_shelf = forward(ge(y, 45))
small_hold = forward(s0.relu(s[35]+s[36]))
starter_hold = forward(s0.relu(s[35]))
refill_due = forward(ge(1100*(s[5]-s[3]), 15))
deep_refill = conjunction(s1, ge(y, 40), s0.one-ge(fuel, 150), fuel_short, mining0)
need_revenue = forward(s0.one - ge(credit+mass, 1))
boundary = {}
for d, rows in ((D, (29, 30, 56, 97, 98)), (U, (31, 32, 58, 99, 100))):
    boundary[d] = forward(sum(ge(y,n)-ge(y,n+1) for n in rows))


free_space = forward(s0.relu(free))
past_keel = forward(ge(max_y, 99))
patrol = conjunction(s1, s0.relu(launch0), ge(max_y, 105), can_make_room0,
                     ge(fuel+150*cells, 195), ge(ticks, 235))
# Field work below the shelf can use the carried cells. Reserve the loaded
# climb, including the next lift increment, across the whole supply.
total_short = forward(s0.one-ge(fuel+150*cells-1100*s[117]-y, 20))
out_of_cells = forward(s0.one-has_cell)
repair_reserve = forward(ge(credit, 195))
cell_reserve = forward(ge(credit, 145))


tank_start = forward(s0.relu(s[25]))
tank_first = forward(s0.relu(s[26]))
lode_mode = forward(s0.relu(s[27]+s[28]+s[29]))
tank_large = lode_mode
owned_auger = forward(s0.relu(s[53]))
kit_available = forward(has_kit)
# A larger tank replaces a carried cell in the required descent supply.
desired_cells = 3*s[25]+2*s[26]+s[27]
missing_cells0 = s0.relu(desired_cells-cells)
want_cell = forward(ge(desired_cells-cells,1))
shield_bill = 1230*s[40]+880*s[41]+180*s[42]
balance0 = s0.relu(credit) - s0.relu(shield_bill) - 110*missing_cells0 - 160*(s0.one-has_kit)
outfit = s1.clip(2*balance0+s0.one)
need_big_income = s1.clip(-balance0-340*s0.one)
poor_shallow = s1.any(ge(50*(s[99]+s[100]),36) + ge(3000*s[17],875))
long_shallow = forward(ge(3000*s[17],1250))
has_buffer_cash = forward(ge(credit,235))
late_departure = conjunction(s1, ge(3000*s[17],1900), ge(1100*s[5]+150*cells,530))
final_supplies = conjunction(s1, s0.one-ge(desired_cells-cells,1), has_kit)
hold_at_base = forward(s0.relu(s[35]+s[36]))
# The emergency threshold follows the observed damage. A rig with 40 hp can
# finish a small load safely on a map with weak gas and cave events.
gas = 45*(s[93]+unit-s[92])
cave = 30*(s[95]+unit-s[94])
armour = 3*(s[41]+2*s[42]+3*s[43]+4*s[44])
fragile0 = ge(gas+6*unit-armour-hp,0)+ge(cave+6*unit-armour-hp,0)
fragile = s1.any(fragile0)
home_pays = s1.any(has_cargo+ge(credit,32))
# A return initiated with no emergency supply needs the next lift increment.
unbacked_home = conjunction(s1, s0.one-has_cell,
                            s0.one-ge(fuel - 1100*s[117] - y,20))
mining_limit = forward(s0.one-ge(fuel-1100*s[117],25))
high_mass = forward(ge(mass,80))
repair_needed = forward(s0.one-ge(hp,58))
to_lode = conjunction(s1, s0.relu(s[27]+s[28]+s[29]), s0.one-ge(y,45))
trunk = Dense("trunk.0")
one = constant(trunk.inputs)
out_one = trunk.one


def to_trunk(expr, offset):
    v = constant(trunk.inputs, expr[-1])
    v[offset:offset+len(expr)-1] = expr[:-1]
    return v


def C(expr):
    return to_trunk(expr, 0)


def G(expr):
    return to_trunk(expr, 256)


def S(expr):
    return to_trunk(expr, 384)


def both(*signals):
    return conjunction(trunk, *signals)


def yes(expr):
    return trunk.relu(expr)


def cap(expr):
    return trunk.clip(expr)


is_launch = S(launch)
is_mining = one - is_launch
shallow_delta = [G(v)-S(p) for v,p in zip(shallow_waypoint, (xpos, ypos))]
deep_delta = [G(v)-S(p) for v,p in zip(lode_waypoint, (xpos, ypos))]
local = []
deep = []
move = []
for i in range(4):
    axis, sign = ((1,-1), (1,1), (0,-1), (0,1))[i]
    local_shallow = yes(C(ore_potential[i])-20*(is_launch+S(lode_mode)))
    local_deep = yes(C(lode_potential[i])-20*(is_launch+one-S(lode_mode)))
    local.append(local_shallow+local_deep)
    deep.append(yes(C(halvine_potential[i])-20*(one-S(seek_h)+S(past_keel)))
                + yes(C(lode_potential[i])-20*(2*one-S(seek_h)-S(past_keel))))
    sh = sign*shallow_delta[axis] - 150*(is_launch+S(lode_mode))
    ld = sign*deep_delta[axis] - 150*(is_launch+one-S(lode_mode))
    # Strong steering for distant waypoints. When ore is in sight, the
    # Manhattan gradient selects moves and the waypoint only breaks ties.
    goal = cap(sh) + cap(ld)
    distant = cap(sh-150*C(local_ore)) + cap(ld-150*C(local_lode))
    move.append(goal + 9*distant + 2.5*yes(C(is_open[i])) - 4.5*yes(C(is_flagged[i])))
local_avg = sum(local)/4
deep_avg = sum(deep)/4
for i in range(4):
    move[i] += 5.5*(local[i]-local_avg) + 6.0*(deep[i]-deep_avg)
move[D] += 12*yes(is_launch) - 9*both(S(seek_h), C(near_halvine))
# The survey stops when its coverage is complete, a vein comes into view,
# the hold is full of Halvine, or the fixed fuel/time reserve is reached.
for i,delta in enumerate((S(ypos)-108*one, 108*one-S(ypos),
                          S(xpos)-G(survey_x), G(survey_x)-S(xpos))):
    available = 2*one-S(patrol)-G(survey_exists)+C(local_lode)
    move[i] += 22*cap(delta-150*available)
# Cross the whole thickness of a keel. Once over a gap its rock is diggable
# and the vertical action takes precedence, even if the quartz-like gap tile
# has a positive hazard reading.
for d, sign in ((D, 1), (U, -1)):
    at_edge = S(boundary[d])
    blocked = C(is_keel[d])
    cases = []
    for potential, goal, mode, present in (
        (ore_potential, shallow_delta, one-S(lode_mode), C(local_ore)),
        (lode_potential, deep_delta, S(lode_mode), C(local_lode)),
    ):
        # Only pursue a visible ore behind the wall when the ore navigator
        # is actually steering toward that side. Otherwise follow the waypoint.
        ore_vertical = sign*(C(potential[D])-C(potential[U]))
        cases.append((ore_vertical-150*(one-present), is_mining, mode))
        cases.append((sign*goal[1]-150*present, is_mining, mode))
    if d == D:
        cases.append((2*one, is_launch, one))
    for vertical, phase, destination in cases:
        disabled = 150*(3*one-at_edge-phase-destination)
        move[d] += 55*cap(vertical-disabled-150*blocked)
        for j, a in enumerate((L, R)):
            gap = C(gap_known[d])
            selected = C(gap_prefer[d][j])
            move[a] += 48*cap(vertical-disabled-150*(3*one-blocked-gap-selected))
            fallback = one-S(left_of_five) if a == L else S(left_of_five)
            move[a] += 48*cap(vertical-disabled-150*(2*one-blocked+gap-fallback))
# Following an existing open shaft is cheap and avoids the ring hazards.
# If the next dig has a credible positive reading, select a safe horizontal
# corridor with a clear tile below its end.
for j, a in enumerate((L, R)):
    other = 1-j
    for scores, gate, reward, extra in (
        (shaft_score, one-C(is_open[D]), 30, S(in_core)),
        (bypass_score, C(is_flagged[D]), 26, 0*one),
    ):
        own = C(scores[j])
        advantage = 512*(own-C(scores[other]))
        if a == L:
            advantage += own  # positive tie, both-zero remains zero
        # An open shaft is an entirely safe bypass. It retains precedence
        # until the rig reaches its next open downward step.
        if scores is bypass_score:
            no_shaft = C(shaft_score[0]+shaft_score[1])
            move[a] += reward*cap(advantage-200000*(2*one-is_launch-gate+no_shaft))
            move[a] += reward*cap(advantage-200000*(3*one-is_launch-gate-S(in_core)))
        else:
            move[a] += reward*cap(advantage-200000*(2*one-is_launch-gate+extra))
            move[a] += reward*cap(advantage-200000*(3*one-is_mining-S(to_lode)-gate))
# Reuse the excavated shaft on the outward leg of a lode trip.
move[D] += 27*both(is_mining, S(to_lode), C(is_open[D]))
# An adjacent safe ore is a reasonable stop on the way to a mine waypoint.
for i in range(4):
    move[i] += 2.4*both(is_mining, C(adj_ore[i]))
actions = [(-1000)*out_one for _ in range(44)]
actions[:4] = move
# Scanning uses an inscribed set of 2x2 cells. A scan clears every unread
# counted cell in that set, so the condition switches off after one action.
scan_mine = both(is_mining, C(scan_many))
scan_sparse = both(is_mining, one-C(near_ore), C(scan_ten))
scan_barrier = both(C(is_keel[D]), C(scan_fresh))
scan_barrier_up = both(is_mining, C(is_keel[U]), C(scan_fresh))
scan_risk = both(is_launch, S(survey_hazards), C(scan_wide))
scan_rich = both(S(rich_phase), C(scan_wide))
scan_patrol = both(S(patrol), G(survey_exists), C(scan_fresh), one-C(local_lode))
scan_rules = (scan_patrol, scan_mine, scan_sparse, scan_barrier, scan_barrier_up, scan_risk, scan_rich)
# A single active rule suffices. Repeated rules should stay below service and
# survival actions, so use a small shared range relative to the off-state.
actions[4] = -38*out_one + 135*sum(scan_rules)

# All purchases and consumable uses are also subject to the game's legal mask.
actions[5] = 1300*out_one
actions[19] = 1200*out_one
actions[18] = -90*out_one + 1340*yes(S(refill_due))
actions[13] = 1180*out_one
# A 390 fu tank plus the auger fits the starting 400 cr. Its permanent
# capacity is also credited toward the final consumable requirement.
upgrade_trip = both(S(tank_first), S(poor_shallow), S(need_big_income), S(kit_available), S(has_buffer_cash))
upgrade_late = both(S(tank_first), S(long_shallow), one-S(outfit), S(kit_available), S(has_buffer_cash))
actions[6] = -1000*out_one + 2170*yes(S(tank_start)) + 2050*upgrade_trip + 2040*upgrade_late
# Spend on the final loadout when the wallet covers its whole outstanding
# bill. Until then, keep a repair kit and build armour with surplus income.
actions[14] = -1000*out_one + 2020*both(S(outfit), S(want_cell))
actions[15] = -1000*out_one + 2100*yes(S(no_kit)) + 1950*both(is_launch, S(few_kits))
actions[9] = -1000*out_one + 1990*yes(S(shield1_or_0)) + 1980*both(S(shield2), S(final_supplies))
actions[9] += 1960*both(S(shield2), S(late_departure)) + 1940*yes(S(shield3))
actions[16] = -1000*out_one + 1920*both(is_launch, S(no_charge))
actions[10] = -1000*out_one + 1910*both(is_launch, S(scanner_small))
actions[8] = -1000*out_one + 1930*both(is_launch, S(hold_at_base))
actions[24] = -1000*out_one + 1800*both(is_launch, C(is_keel[D]))
actions[21] = -1000*out_one + 2050*yes(S(hull_low))
actions[20] = -1000*out_one + 2060*cap(S(near_empty)+S(deep_refill))

# Macro home when the hold or return reserve warrants a sale and refit.
home_due = S(return_full)+S(return_lode)+S(unbacked_home)+S(mining_limit)
home = cap(home_due - 10*(is_launch+S(need_revenue)))
medical_home = both(is_mining, S(fragile), S(no_kit), S(home_pays))
actions[31] = -100*out_one + 550*home + 500*medical_home
overflow = cap(C(mass_below)-S(free_space)+0.01*one-150*is_mining)
actions[32] = -100*out_one + 360*overflow
# Make room for a known Halvine chunk by dropping low-value cargo first.
dropping = both(S(clear_for_h), C(near_halvine))
for priority, a in enumerate((39, 40, 42, 41, 43)):
    actions[a] = (-100 - 2*priority)*out_one + 400*dropping

# Drop the cheapest single chunk first if excess lift would strand a loaded rig.
for priority, a in enumerate((33, 34, 36, 35, 37)):
    actions[a] = (-100-2*priority)*out_one + 1100*yes(S(cannot_lift)) + 390*overflow

for a, expr in enumerate(actions):
    weights["pi.weight"][a] = expr[:-1]
    weights["pi.bias"][a] = expr[-1]

assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in weights.values())
tmp = Path("submission/weights.next.npz")
np.savez_compressed(tmp, **weights)
os.replace(tmp, "submission/weights.npz")
print("Used units", {layer.name: layer.n for layer in (crop, glob, s0, s1, trunk)})
