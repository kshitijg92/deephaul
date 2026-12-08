"""Write NETWORK.md for the WSP sandbox: architecture, the 180 scalar inputs by index, map channels, actions."""
import sys, os, inspect
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "learned_policies"))
from rl import env as E
from rl import model as M
from deephaul.core import constants as C
n = ["x/31", "y/119", "at_base", "fuel/1100", "fuel/fuel_cap", "fuel_cap/1100", "hull/300", "hull/hull_cap", "hull_cap/300",
     "credits/10000", "log1p(credits)/11", "cargo_mass/hold_cap", "hold_cap/680", "cargo_mass/680", "lift_fuel(mass)/10",
     "lift_ticks(mass)/2", "y*(1+lift_fuel)/300 (fuel to climb straight up)", "tick/tick_budget", "ticks_left/3000"]
n += [f"cargo[{g}]/20" for g in C.ORE_GLYPHS]
for line in ("tank", "hull", "hold", "shield", "scanner"):
    n += [f"{line}_tier=={t}" for t in range(5)]
n += [f"owns_bit[{b}]" for b in C.BITS] + [f"active_bit=={b}" for b in C.BITS]
n += [f"items[{i}]/item_max" for i in C.ITEMS]
for g in C.ORE_GLYPHS:
    n += [f"price_lo[{g}] (scaled)", f"price_hi[{g}] (scaled)", f"price_known[{g}]"]
for t in ("snowpack", "blue_ice", "silicate_rock", "slab", "vent_glass", "core_rock"):
    n += [f"burn_lo[{t}] (scaled)", f"burn_hi[{t}] (scaled)"]
n += ["gas_dmg_seen", "gas_dmg/45", "cave_dmg_seen", "cave_dmg/30", "heat_rate_seen", "heat_rate/9"]
n += [f"sold_surface[{g}]/50" for g in C.ORE_GLYPHS]
n += [f"heat_deficit(row y+{d})/3" for d in (0, 1, 2, 4, 8)]
n += ["recalls_used/4", "recall_limited", "recalls_left", "max_row/119", "earned/10000", "log1p(earned)/11"]
n += ["home_route_ok", "home_fuel_mid/1100", "home_fuel_hi/1100", "home_ticks_hi/3000", "home_heat_dmg_hi/100",
      "fuel_minus_home_fuel_hi/300 (clipped)", "ticks_left_minus_home_ticks/3000 (clipped)", "home_unknown_tiles/20",
      "home_flagged_tiles/10", "home_steps/200", "home_estimate_age_ticks/16", "home_estimate_age_tiles/6"]
n += [f"code_table[{i}] (per terrain code: dig ticks, fuel lo/hi; per ore code: value, mass)" for i in range(E.TABLE_LEN)]
assert len(n) == E.scalar_len(), (len(n), E.scalar_len())
src = inspect.getsource(M.Agent)
doc = f"""# The network you are editing

`weights.npz` holds every learned weight of a trained policy network for DeepHaul: {sum(1 for _ in n)} scalar inputs plus a map, and {E.A} actions. It was trained by behaviour cloning on 2,956 games of the designer's scripted bot. On sampled play it arrives in about 1 game in 10. The full model code is `model.py`, and its Agent class is below.

## How it plays

- **Each step:** `logits, value = Agent(map, scalars)`. Masked actions get a logit of -1e9, the action is sampled from softmax(logits), and the value is not used for play.
- **Inputs:** a (4, 120, 32) uint8 map of known terrain code, known ore code, and hazard readings (positive and total), plus the 180 scalars below.
- **Features:**
  - `_features` cuts a 25×25 window around the rig (one-hot terrain and ore, scan readings, dig cost and ore value per tile, heat deficit, sealed ore and depth);
  - it also pools the whole known map 4×4 into a 30×8 global map.
- **Branches:** crop (3 convs, then a 256-unit linear layer), glob (2 convs, then 128), scal (180 → 256 → 128). They are concatenated (512), passed through trunk (512 → 512, ReLU), and then pi (512 → 44) for the logits and v (512 → 1).

## Actions (index: name)

{chr(10).join(f"- {i}: {a}" for i, a in enumerate(E.ACTION_NAMES))}

`move_*` digs or moves one tile. `return_to_base` walks the planned route home. `buy_refuel_max` and `buy_repair_max` buy as much as is affordable. `sell_all` sells the hold at base. The one-recall-per-game cap applies.

## Scalar inputs (index: meaning)

{chr(10).join(f"- {i}: {s}" for i, s in enumerate(n))}

## Agent class (from model.py)

```python
{src}
```
"""
open(sys.argv[1], "w").write(doc)
print("ok", len(n))
