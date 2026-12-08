# DeepHaul policy diagnosis

The trained policy often delays shield purchases until late in the game and takes the fuel-intensive punch through deep rock. Stale return estimates create a second failure mode when the rig mines aggressively. On seeds 21000000–21000063, one sampled pass with the original weights produced 10 arrivals and mean Haul 647.1. Only 35 rigs owned shield 2, and 27 reached row 81. The 54 failures included 23 timeouts, 15 strandings, 12 destructions and four stuck episodes.

## What the weights compute

I replayed the published feature builder and forward pass on dumped observations. On twelve selected observations from probe 21000005 the original forward pass reproduced the server logits to a maximum absolute difference of 0.0051.

* **The shopping clock.** At step 418 of that probe the rig had 775 credits. The punch logit was 5.2 and shield was −12.1. Holding the map, equipment, money and every other input fixed, I changed elapsed and remaining time (17, 18 and 121) to 0.85, 0.15 and 0.15. Punch fell to −5.4 and shield rose to 2.1. Giving the early rig 2,000 credits through both credit inputs instead left shield at −12.2. An exact decomposition at the observed trunk ReLU gates also localizes the effect. Multiply the shield-minus-tank head row by the active-unit indicator, then multiply by the trunk matrix and take the dot product with each branch output. At step 28 the crop, global and scalar contributions were +1.1, −2.1 and −19.3 logits. At step 2050 they were +4.2, 0.0 and +7.6. The remaining term is the bias. These are within-observation contributions. The controlled time intervention establishes sensitivity to time specifically.
* **The departure switch.** At step 418, changing just the shield one-hot from tier 0 to 2 raised the fuel-cell purchase logit from −24.0 to +14.6. Tier 3 in that same experiment gave −8.0. The trained network uses tier 2 as a cue to stock up and descend. It represents the safer tier 3 quite differently. The actual probe bought both initial shield tiers at steps 2050–2051, after thirteen surface sales and more than 2,680 ticks.
* **Fuel efficiency and routing have almost no positive readout.** The auger row of the policy head has norm 0.67, compared with 2.19 for punch. Its weights range from about −0.08 to essentially zero. Since the trunk outputs are nonnegative, many active units make the auger even less likely. The return-to-base row is also inhibitory. At step 418 the respective logits were −10.7 and −18.5. The original used no home macro in the 2,257-step probe. The near-failure is concrete. At row 115 it spent four fuel scanning, then spent sixteen on a single punch dig to row 116. It ended stranded with 418 kg on board. An independent original probe on 21000000 exhausted three cells and stranded on row 111. In the public rules the auger uses 50% base burn in deep terrain and punch uses 135–140%.
* **Heat makes the timing error costly.** The auger takes six ticks to cut vent glass. With shield 2, each of four hot rows can charge six ticks of damage. An intermediate edited trace on 21000012 took 48 damage per dig and died on row 80 despite using a kit. Tier 3 covers the whole gate.

A single-seed probe can follow a different sampled trajectory from the corresponding row of a batch evaluation. All examples above refer to their named traces.

## Editing the policy

I built the edit with NumPy, starting from the original float32 arrays. I selected low-activity units by inspecting the trained network on the three original probe traces. The coefficients below come from the game rules, the input scales, and the sizes of the logits they have to overcome. I used forward passes, fixed-observation interventions and closed-loop play to check the circuits. I used no weight fitting, gradients, optimizer or automated search.

**Shopping and departure.** In the scalar input layer I copied the learned shield-2 equipment column into the shield-3 and shield-4 columns. I copied the punch ownership and active-bit columns into their auger counterparts. A separate set of units still reads the real equipment tiers. Twelve scalar rectifiers estimate whether the rig can afford to launch. Their inputs credit equipment and supplies already bought, account for missing fuel and hull, and increase urgency late in the game. With no shield, auger or items and a serviced rig, the threshold starts at approximately 1,420 credits. The three shield purchases cost 1,230 credits in total and the auger costs 210. Four second-layer units relay this estimate. Eight other first-layer units encode tier indicators and return pressure with orthogonal plus/minus patterns. Their signed sums in the next layer recover those signals at enough amplitude to change action ordering. At a surface shop the resulting trunk units promote shield purchases when enough cash is available. They discourage spending on tank and hold past tier 2. At shield 3 the policy favors selling, servicing the rig and equipping the auger for the trip to the depot.

**Mining.** Crop filters 28 and 25 score the tile's ore type and public value, and the risk of entering that tile. Known positive readings and an unsurveyed barren tile beside a vein raise risk. Open tiles and ore-bearing tiles reduce it. The two convolution strides retain different horizontal and vertical offsets. Channels 61, 8, 25 and 47 in the last crop convolution give the four cardinal neighbors separately at lattice position (3,3). I route two copies of each through the trunk along the original movement head rows, after subtracting the mean of the four rows. A uniform neighborhood therefore contributes little directional preference. The ablation below measures the incremental effect of these nine map outputs with those other pathways active. A separate global filter finds the rig's current four-by-four block and rewards scanning when much of it is unsurveyed. Scanning clears this cue.

**Getting the cargo back.** Increasing the chance of mining profitable neighboring tiles also increases lift cost. The intermediate ore edit arrived only 4 times in 64 games and stranded 33 rigs. On probe 21000089 the rig had 152 kg at row 50, 265 fuel and a reported return margin of 143 fuel. Six moves later it was at row 47 with 242 kg, 215 fuel and reported margin 11. Its high route estimate was already 220 fuel. It stranded at row 3. The load crossed the 160-kg and 240-kg thresholds, each adding one fuel per remaining upward move. The route estimates refresh intermittently.

I copied the learned upward movement readout to the home macro and added a clipped fuel-reserve signal to that action. With scalar inputs numbered as in NETWORK.md, the signal before clipping is approximately

`0.34 × (20/65) + 0.20 × s[11] + 0.46 × s[1] + s[117] − s[3] − 0.73 × s[120] − s[2]`

The depth term allows for the extra cost of lifting another load. The fill fraction and reported margin allow the signal to rise before the current load becomes impossible to return. Subtracting two shifted rectifiers clips the signal between 0 and 0.40. It is suppressed at base and during the shielded descent. On the first 64 seeds the edit with this reserve arrived 18 times and stranded 6 rigs. On a separate batch of 128 seeds it arrived 28 times, compared with 18 for the original.

**Injury and the keel.** On probe 21000506 with the reserve edit, the rig spent its last 362 credits on three cells. It carried 360 kg, ran out of fuel and stranded after reaching row 62. At steps 1115 and 1148 it dug left on row 56 into tiles with 5 positive readings out of 6 and 7 out of 8, respectively. The two digs cost 31 HP each. The learned movement policy gave both digs a small chance on each visit. Repeated visits to the same barrier made the risk consequential.

In the selected edit I added a common positive offset to the four neighboring tile scores and removed it from tiles with positive scan evidence. I also used two remaining orthogonal scalar patterns to represent missing kit stock and current hull. The trunk promotes the first kit at departure and promotes using a kit as health falls. Replaying step 780 with the reserve edit gave buying a kit a 15.1-logit disadvantage against buying a cell. The selected edit gave the kit a 1.5-logit advantage. Immediately after the first 31-HP loss, the use-kit logit rose from −5.2 to 11.2 in the same comparison. These are unmasked logits and show what the controller would do if carrying the item.

The trained downward-charge head already recognizes a wall. I replayed states from the shielded part of probe 21000506, set charge inventory to one, and inspected every seventh eligible state in each terrain group. Its median logit was −2.7 above keel (34 states) and −14.5 above open terrain (19 states), before the final readout boost. I added a 7.5-logit nominal charge-use bonus and a 19-logit charge-purchase bonus through the shielded departure units. A separate experiment that forced downward movement increased destructions to 18 on the original 64 seeds. The selected edit uses the learned movement preference at the wall.

**Fixed-observation check.** I replayed original probes 21000000, 21000002 and 21000005. I selected observations with shield below 2, normalized return-fuel margin above 0.35, hull fraction above 0.48 and hold below 85% full. For each observation I summed the masked softmax probabilities of legal moves into the indicated tiles. The ablation zeroed the eight adjacent-tile outputs and the local scan output just before the trunk, using the final weights everywhere else.

| Legal move available | Observations | Original | Final with these outputs zeroed | Final |
| --- | ---: | ---: | ---: | ---: |
| Into ore | 491 | 53.78% | 45.58% | 79.34% |
| Into a tile with positive hazard readings | 850 | 1.97% | 1.47% | 0.10% |

## Closed-loop results

On seeds 21000500–21000627, using one sampled pass, the original arrived 18 times and the selected edit arrived 28 times. Among arrivals, the mean arrival tick moved from 2,889 to 2,064. The original's successful runs carried more value to the depot. Its mean Haul over all episodes was 637.6, compared with 368.4 for the selected edit. The reserve-only and final edits tied on arrivals in this batch. The final edit had slightly higher mean Haul and reduced destructions from 26 to 11. Its most common remaining failure was timeout (60/128), followed by stranding (17/128). On some maps the rig still commutes repeatedly through depleted workings while trying to fund the launch.

### Confirmation on unused dev seeds

I fixed the submission before this comparison. Both networks played the same 128 new seeds, 21000800–21000927, with two sampled passes each. Haul is averaged over all episodes, including failures.

| Sampled pass | Original arrivals | Edited arrivals | Original mean Haul | Edited mean Haul |
| --- | ---: | ---: | ---: | ---: |
| 0 | 16/128 | 27/128 | 369.8 | 244.5 |
| 1 | 10/128 | 24/128 | 322.2 | 299.5 |
| Combined | 26/256 (10.2%) | 51/256 (19.9%) | 346.0 | 272.0 |

The edited policy arrived on 40 distinct seeds across the two passes, compared with 23 for the original. Strandings fell from 75 to 34 and destructions from 54 to 26. Timeouts rose from 79 to 125. Arrival frequency improved in both passes. Mean Haul fell in both, so the gain is in the primary scoring metric. These are dev results. Scoring seeds were unavailable.

The edit can be reproduced from the workspace root with `python3 analysis/edit_final.py`. The supporting scripts are `analysis/capital_guard.py`, `analysis/adjacent_initial.py` and `analysis/medical.py`. The final archive has the original keys and shapes, all arrays are float32, and 133,060 of 1,489,901 parameters differ (8.93%). The highest changed fraction in any layer is 9.92% in scal.2. Every changed value is within its layer's original magnitude cap.
