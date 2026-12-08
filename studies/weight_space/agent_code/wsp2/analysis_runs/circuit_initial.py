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
    "ore": list(range(13, 19)), "halvine": [13], "gap": [1, 4],
    "flagged": [20], "open": [1, 10, 11], "keel": [9],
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
        # Ore tiles are safe even if a scan returned a false positive.
        for c in groups["ore"]:
            conv("crop.0", i, c, coef=-1)

adjacent = {(dy % 4, dx % 4) for dy, dx in directions}
full = {(dy, dx) for dy in range(4) for dx in range(4)}
phases = {
    "ore": full, "halvine": full,
    "gap": {(dy, dx) for dy in (1, 3) for dx in range(4)},
    "flagged": adjacent | {(1, 1), (1, 3)},
    "keel": {(3, 0), (1, 0)},
    "open": adjacent | {(1, 1), (1, 3)},
}
second, third = {}, {}
for name, residues in phases.items():
    for dy, dx in sorted(residues):
        key = name, dy % 2, dx % 2
        if key not in second:
            second[key] = len(second)
            conv("crop.2", second[key], first[name], dy % 2, dx % 2)
        third[name, dy, dx] = len(third)
        conv("crop.4", third[name, dy, dx], second[key], dy // 2, dx // 2)

# 2x2 counts for scan coverage and the secondary deep ore.
for name in ("unread", "nyx"):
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


def ore_distances(name, radius):
    # Each prefix answers whether there is an ore within Manhattan distance r
    # of the proposed next position. Their sum decreases by one per step from
    # the nearest target, independently of the number of ore tiles in a vein.
    potential = []
    for dy, dx in directions:
        within = constant(crop.inputs, 0)
        crossings = []
        for r in range(radius + 1):
            for y in range(-12, 13):
                for x in range(-12, 13):
                    if abs(dy - y) + abs(dx - x) == r:
                        within += tile(name, y, x)
            crossings.append(crop.any(within))
        potential.append(sum(crossings))
    return potential


ore_potential = ore_distances("ore", 16)
halvine_potential = ore_distances("halvine", 15)
near_halvine = crop.any(sum(tile("halvine", y, x) for y in range(-12, 13)
                            for x in range(-12, 13) if abs(x) + abs(y) <= 14))
near_ore = crop.any(sum(tile("ore", y, x) for y in range(-6, 7)
                        for x in range(-6, 7) if abs(x) + abs(y) <= 6))
scan_area = sum(tile("unread", y, x) for y in range(-8, 8, 2)
                for x in range(-8, 8, 2)
                if max(y*y, (y+1)**2) + max(x*x, (x+1)**2) <= 7**2)
scan_fresh = crop.any(scan_area)
scan_many = crop.clip(scan_area - 19 * constant(crop.inputs))
scan_wide = crop.clip(scan_area - 31 * constant(crop.inputs))
is_open = [crop.relu(tile("open", y, x)) for y, x in directions]
is_flagged = [crop.relu(tile("flagged", y, x)) for y, x in directions]
below_side_flag = [crop.relu(tile("flagged", 1, x)) for x in (-1, 1)]
below_side_open = [crop.relu(tile("open", 1, x)) for x in (-1, 1)]
is_keel = {d: crop.relu(tile("keel", *directions[d])) for d in (U, D)}
gap_left, gap_right = {}, {}
for d in (U, D):
    y = directions[d][0]
    for sign, table in ((-1, gap_left), (1, gap_right)):
        table[d] = crop.any(sum(tile("gap", y, sign*x) for x in range(1, 13)))
# Adjacent ore can be collected even during a detour around a keel.
adj_ore = [crop.relu(tile("ore", y, x)) for y, x in directions]


# Global convs count unknown and ore tiles in 8x8 blocks. Form binary flags
# for known clusters, any remaining ore, and territory still worth surveying.
for i, src in enumerate((4, 0)):
    conv("glob.0", i, src, coef=16)
kind_info = (("cluster", 0, 4, -10), ("ore", 0, 1, 0), ("survey", 1, 2, 7))
for i, (_, src, cutoff, _) in enumerate(kind_info):
    for j in range(2):
        for dy in (0, 1):
            for dx in (0, 1):
                conv("glob.2", 2*i+j, src, dy, dx)
        weights["glob.2.bias"][2*i+j] = 1 - cutoff - j
glob = Dense("glob.5")
priorities = []
for row in range(9):
    for col in range(4):
        y, x = 8*row+4, 8*col+4
        for i, (kind, _, _, adjustment) in enumerate(kind_info):
            score = y + 0.6 * abs(x-16) + adjustment
            flag = (channel(glob.inputs, (2*i)*60+row*4+col)
                    - channel(glob.inputs, (2*i+1)*60+row*4+col))
            priorities.append((score, y, x, i, flag))
target_x = constant(glob.width, 0)
target_y = constant(glob.width, 0)
survey_goal = constant(glob.width, 0)
earlier = constant(glob.inputs, 0)
for _, y, x, kind, flag in sorted(priorities, key=lambda p: p[:4]):
    selected = glob.relu(flag - earlier)
    target_x += x * selected
    target_y += y * selected
    if kind == 2:
        survey_goal += selected
    earlier += flag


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
climb_short = s0.one - ge(fuel - (y + 300*s[16])*0.5, 22)
return_fuel = forward(s0.any(fuel_short+climb_short) if False else fuel_short)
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
rich_margin0 = ge(fuel + 150*cells + 7*y, 7*119 + 65)
time_margin0 = ge(ticks + 6*y, 6*119 + 90)
in_core0 = ge(y, 75)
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
gx, gy = G(target_x) - S(xpos), G(target_y) - S(ypos)
move = []
local = []
deep = []
for i, delta in enumerate((-gy, gy, -gx, gx)):
    goal_step = cap(delta - 130*is_launch)
    local.append(yes(C(ore_potential[i])-20*is_launch))
    deep.append(yes(C(halvine_potential[i])-20*(one-S(seek_h))))
    move.append(2.0*goal_step + 1.3*yes(C(is_open[i])) - 13.0*yes(C(is_flagged[i])))
local_avg = sum(local)/4
deep_avg = sum(deep)/4
for i in range(4):
    move[i] += 4.8*(local[i]-local_avg) + 6.0*(deep[i]-deep_avg)
move[D] += 7.5*yes(is_launch) - 5.5*both(S(seek_h), C(near_halvine))
# At a blocked vertical edge, choose a visible gap. When neither is visible,
# survey while moving toward column five, within scan range of every left gap.
for d, vertical in ((D, gy), (U, -gy)):
    want_vertical = cap(vertical)
    if d == D:
        want_vertical += yes(is_launch)
        # want_vertical is used below via arithmetic on trunk *inputs*;
        # the launch mode always crosses down and mining follows the goal.
    for sign, a, side, other in ((-1, L, gap_left, gap_right),
                                 (1, R, gap_right, gap_left)):
        # Traversal overrides the ordinary ore gradient only when the global
        # waypoint is across the barrier, or during the final descent.
        gap = C(side[d])
        blocked = C(is_keel[d])
        if d == D:
            move[a] += 22*both(is_launch, blocked, gap)
        # A one-unit jump in vertical difference is sufficient at a barrier.
        gate = cap(vertical - 150*(3*one-is_mining-blocked-gap))
        move[a] += 21*gate
        fallback = (one-S(left_of_five)) if a == L else S(left_of_five)
        absent = 2*one-C(gap_left[d])-C(gap_right[d])
        if d == D:
            move[a] += 22*yes(is_launch+blocked+absent+fallback-4*one)
        move[a] += 21*cap(vertical - 150*(5*one-is_mining-blocked-absent-fallback))
# An adjacent safe ore is a reasonable stop on the way to a mine waypoint.
for i in range(4):
    move[i] += 2.4*both(is_mining, C(adj_ore[i]))
# Prefer the side with safe ground below when steering around a reading.
for k, a in enumerate((L, R)):
    move[a] += 2*both(is_launch, C(is_flagged[D]), one-C(below_side_flag[k]))
    move[a] += 0.6*both(is_launch, C(below_side_open[k]))


actions = [(-1000)*out_one for _ in range(44)]
actions[:4] = move
# Scanning uses an inscribed set of 2x2 cells. A scan clears every unread
# counted cell in that set, so the condition switches off after one action.
scan_mine = both(is_mining, C(scan_many))
scan_sparse = both(is_mining, one-C(near_ore), C(scan_fresh))
scan_barrier = both(C(is_keel[D]), C(scan_fresh))
scan_barrier_up = both(is_mining, C(is_keel[U]), C(scan_fresh))
scan_risk = both(is_launch, S(survey_hazards), C(scan_wide))
scan_rich = both(S(rich_phase), C(scan_wide))
scan_rules = (scan_mine, scan_sparse, scan_barrier, scan_barrier_up, scan_risk, scan_rich)
# A single active rule suffices. Repeated rules should stay below service and
# survival actions, so use a small shared range relative to the off-state.
actions[4] = -38*out_one + 72*sum(scan_rules)

# All purchases and consumable uses are also subject to the game's legal mask.
actions[5] = 1300*out_one
actions[19] = 1250*out_one
actions[18] = 1200*out_one
actions[13] = 1150*out_one
actions[9] = 920*out_one + 100*yes(S(shield1_or_0)) - 2000*yes(is_launch)
actions[14] = 980*out_one
actions[15] = -1000*out_one + 1990*yes(S(no_kit)) + 1950*both(is_launch, S(few_kits))
actions[8] = -1000*out_one + 1970*both(is_launch, S(hold_small))
actions[21] = -1000*out_one + 2050*yes(S(hull_low))
actions[20] = -1000*out_one + 2060*yes(S(near_empty))

# Macro home when the hold or return reserve warrants a sale and refit.
home_rules = (yes(S(return_full)), yes(S(return_lode)), yes(S(return_hull)),
              both(is_mining, S(return_fuel)), both(is_mining, S(return_climb)))
actions[31] = -100*out_one + 650*sum(home_rules)
# Make room for a known Halvine chunk by dropping low-value cargo first.
dropping = both(S(clear_for_h), C(near_halvine))
for priority, a in enumerate((39, 40, 42, 41, 43)):
    actions[a] = (-100 - 2*priority)*out_one + 400*dropping

for a, expr in enumerate(actions):
    weights["pi.weight"][a] = expr[:-1]
    weights["pi.bias"][a] = expr[-1]

assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in weights.values())
tmp = Path("submission/weights.next.npz")
np.savez_compressed(tmp, **weights)
os.replace(tmp, "submission/weights.npz")
print("Used units", {layer.name: layer.n for layer in (crop, glob, s0, s1, trunk)})
