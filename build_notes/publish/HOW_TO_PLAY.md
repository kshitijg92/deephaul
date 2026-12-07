# How to play DeepHaul

## The goal

Drill from the surface of an ice moon down to the **Floor Depot** at the very bottom, row 119, before time runs out. Bring the most valuable cargo you can.

**Your score (Haul)** = the credits you hold when you reach the depot, **plus** whatever the depot pays for your cargo.

If you don't make it (your rig is destroyed, you run out of fuel, or you run out of time), you score **0**. Arriving with little beats not arriving at all.

## Your limits

| | You start with | If it runs out |
|---|---|---|
| **Time** | 3,000 ticks. Most commands cost time; route previews and refused commands don't. | Game over, score 0 |
| **Actions** | 400 per game. Every command counts, including route previews and refused commands. Sending several moves at once counts as one. | Game over, score 0 |
| **Fuel** | 300. Moving and digging burn it. | Stranded, score 0 |
| **Hull** | 100 hp. Hazards and heat damage it. | Destroyed, score 0 |
| **Cargo hold** | 100 kg | You can't dig ore that won't fit |
| **Credits** | 400 | Spend them at the base |

## The map

- **Size:** 32 tiles wide and 120 deep, **hidden until you get close** or scan. Your rig lights up the tiles around it.
- **Layers, from the top:**
  - **Crust**, rows 1–17;
  - **Shelf**, rows 18–45;
  - **Lode**, rows 46–69: the main ore deposits;
  - **Vent**, rows 70–81: hot;
  - **Core**, rows 82–118: the richest ore.
- **Keel rock** forms three hard bands: rows 30–31, row 57 and rows 98–99. You can't dig keel. Each band has **two narrow gaps** (2 tiles wide) you can dig through, or you can blast through with a charge.
- **Rock types,** from easy to hard: open space, snowpack, blue ice, silicate rock, slab, vent glass, core rock. Rubble appears after cave-ins and digs like snowpack. Harder rock takes more time and fuel.

## Moving and digging

- **Arrow keys or WASD** move the rig. Quick presses go together as one action (up to 64); **Enter** sends them straight away. Moving into rock digs it.
- **Going up while carrying cargo** costs extra fuel and time (see "Climbing with cargo" below). Moving down or sideways doesn't.
- **The route planner:** click a tile to **preview** a route (costs 1 action, no time), then **confirm** it to drive there.
- **The rig stops by itself** if something goes wrong on the way, for example a hazard.

**Climbing with cargo.** Each step up costs extra, based on the weight you're carrying, not on how full your hold is. That's +1 fuel for every full 80 kg, and +1 tick for every full 400 kg. A normal step up through open space costs 1 fuel and 1 tick.

| Cargo you carry | Extra fuel per step up | Extra time per step up |
|---|---|---|
| under 80 kg | none | none |
| 80–159 kg | +1 | none |
| 160–239 kg | +2 | none |
| 400 kg | +5 | +1 tick |
| 680 kg (biggest hold, full) | +8 | +1 tick |

## Ore

Each ore tile holds one chunk. Prices are fixed for the whole game but hidden. You learn them by scanning or by selling.

| Ore | Weight | Price range |
|---|---|---|
| **Halvine**: the jackpot, found deep | 65 kg | 350–1,850 |
| **Nyxshard** | 40 kg | 80–480 |
| **Aurelith** | 25 kg | 30–180 |
| **Quorzel** | 18 kg | 20–140 |
| **Tessaline** | 12 kg | 12–72 |
| **Corrite** | 20 kg | 10–40 |

- **Selling at the base** pays a little less for each extra chunk of the same ore you've already sold there (down to 40%). That never resets.
- **The depot** buys your whole hold when you arrive. Your earlier sales at the base don't lower its prices, but extra chunks of the same ore still step down 2% each within the depot sale.
- **You can jettison cargo anywhere** to make room. It's thrown away for nothing.

## Dangers

- **Hidden hazards:** gas pockets and cave-ins hide inside rock from row 4 down, except in the hot vent layer. Digging into one damages your hull. They get **more common the deeper you go**, and are **especially common around ore deposits**. A cave-in can also drop you down a few tiles and fill the gap above you with rubble.
- **Scanning** (Shift+S, 3 ticks, 4 fuel) reveals tiles and ore in a circle around you. It also gives **hazard readings**: how many of your scans flagged each rock as a possible hazard. Readings are occasionally wrong, so scan before digging near ore.
- **Heat:** the vent layer (rows 70–81) is hot. Its heat level rises from 1 to 3 as you go down. Compare your **shield** level with each row's heat:
  - **shield at or above the heat:** no damage;
  - **shield 1 below:** you take damage every tick you spend there;
  - **shield 2 or more below:** the rig can't enter.

  So **shield 2** gets you through, taking some damage, and **shield 3** gets you through safely. Ore inside hot rows can only be dug with a shield at least as high as that row's heat.

## The base (wellhead)

The base sits at the top centre of the map, on row 0.

| Service | Cost |
|---|---|
| Sell ore | (see "Ore" above) |
| Refuel | 1 credit per 5 fuel |
| Repair | 2 credits per hp |
| **Fuel cell** (carry up to 3): use anywhere for up to +150 fuel | 110 |
| **Repair kit** (carry up to 3): use anywhere for up to +70 hp | 160 |
| **Charge** (carry up to 3): blasts a 3×3 area next to you, including keel. It destroys any ore and hazards in it. | 200 |
| **Recall** (once per game): teleports you and your cargo back to base | 220 |

**Upgrades,** bought one level at a time:

| Upgrade | Levels | Prices |
|---|---|---|
| **Tank** (max fuel) | 300 → 390 → 540 → 780 → 1,100 | 160, 200, 280, 580 |
| **Hull** (max hp, and you take less damage) | 100 → 130 → 170 → 225 → 300 hp; damage taken 100% → 60% | 120, 160, 220, 340 |
| **Hold** (cargo space) | 100 → 140 → 420 → 550 → 680 kg | 360, 240, 330, 650 |
| **Shield** (heat protection) | levels 1–4 | 350, 700, 180, 220 |
| **Scanner** (bigger, more accurate scans) | levels 1–4 | 260, 160, 180, 280 |

Buying a bigger tank or hull doesn't fill it, so refuel or repair afterwards.

**Drill bits:**

| Bit | Price | Good for |
|---|---|---|
| **Stock cutter** | free | all-round |
| **Frazil comb** | 165 | fast through snow and ice |
| **Seam punch** | 390 | fast through hard rock, but uses more fuel |
| **Metered auger** | 210 | half the fuel everywhere, but slower |

## Tips

- **Keep enough fuel to get home,** or carry a fuel cell. Running dry away from base ends the game.
- **Halvine is found deep,** usually in the core, and on some maps in a seam inside the hot vent layer instead. It's worth far more than anything near the surface. You need a big hold and shield 2 or 3 to bring it down.
- **Your score is what you arrive with.** A full, valuable hold on the final trip down is the usual way to score big.
- **Watch the clock.** Arriving early with room to spare leaves points on the table, and arriving late scores nothing.

These are simplified rules for people. The AI players got the full technical rulebook, which is on the Rules page. The game itself is the same.
