# DeepHaul | Highlights reel

15 scenes organised by the skills the game tests.
State values are after the cited call. The quotes are from visible notes or journal entries.
A and B identify the replays below. See the method note for cohort definitions and Haul/UB.

## Planning with the clock

### 01. Two Clocks, One Map

Opus takes the early finish while Fable keeps mining for its biggest delivery in the standard arm.

**Strong play** · Same-map twin · Map 15

On Map 15, Opus turns an early descent into a completed delivery. It opens the lower barrier with a charge, arrives at tick 1,496 and banks 1,450. Fable is playing the same map on the same clock, but much later in its run it is still mining.

Fable enters the last stretch with 24,660 already banked and four Halvine in the hold. It adds six more before turning toward the depot, then stops collecting and delivers at tick 2,630. Its 38,246 is the strongest result in its standard arm. Earlier trips mattered too, so this does not measure what the extra time alone was worth.

**A / call 101 / visible notes:**
> … Pick up nothing else. …

**Why:** On the same map, Fable spent 1,134 more ticks before banking its score, illustrating how differently the two rigs used the clock.

*Calculation: Subtract Opus’s arrival tick at B68 from Fable’s at A101.*

**Watch A:** Calls **99–101**, Claude Fable 5.2, high effort, Fable standard recall-cap arm. Jump to **call 101**.
Source: `R1v03/claude_claude-fable-5-2_high_5584400935043824303_fog_dh03` · seed `5584400935043824303` · dh-0.3.

**Watch B:** Calls **64–68**, Claude Opus 5.5, high effort, Opus standard recall-cap arm.
Source: `R1v03/claude_claude-opus-5-5_high_5584400935043824303_fog_dh03` · seed `5584400935043824303` · dh-0.3.

**Key facts**

- **A / call 99 / Four Halvine already aboard:** tick 2,530; tile (9, 103); credits 24,660; cargo (h/c/t/a/q/n) 4/0/0/1/0/0.
- **A / call 100 / Adds six more:** tick 2,593; tile (6, 115); credits 24,660; cargo (h/c/t/a/q/n) 10/0/0/1/0/0; tiers (tank/hull/hold/shield/scanner) 3/1/4/3/2.
- **A / call 101 / Fable reaches the floor:** tick 2,630; tile (9, 119); credits 38,246; outcome arrived.
- **B / call 64 / Opus opens the lower keel:** tick 1,379; tile (14, 97); action use item="charge" dir="D".
- **B / call 67 / One move from the floor:** tick 1,495; tile (14, 118); credits 19; cargo (h/c/t/a/q/n) 0/0/0/2/1/5.
- **B / call 68 / Opus reaches the floor:** tick 1,496; tile (14, 119); credits 1,450; outcome arrived.

**Context A:** This run: arrived, Haul 38,246, tick 2,630. Fable standard recall-cap arm overall: 16/16 arrivals; mean Haul/UB 33.9%.

**Context B:** This run: arrived, Haul 1,450, tick 1,496. Opus standard recall-cap arm overall: 16/16 arrivals; mean Haul/UB 2.9%.

**Haul rank in arm A:** 1/16.

**Unusual (1/16):** paired benchmark maps where standard Fable arrived later than tick 2,500 and standard Opus arrived before tick 1,600.

**Interpretation:** Different earlier trips and loads also matter. The paired clip shows the trade-off this time, not that extra ticks alone produced the score.

## Risk and margin

### 02. Repair Before the Drop

Gemma stops to repair a badly damaged rig, then brings its existing cargo all the way to the depot.

**Strong play** · Map 15

Gemma is at row 89 with 21 hull, four Halvine and three Nyxshards. The cargo is already aboard, but the rig still needs to make the descent. Rather than take the next leg on that margin, it spends a repair kit without moving.

The repair brings the hull to 91. Three calls later the rig is down to 55, with the same cargo counts. It reaches the depot at 55 hull for 7,499, its arm’s only arrival. The replay shows how much margin the repair bought, not what an untested route would have done without it.

**A / call 116 / visible notes:**
> … Using repair kit before proceeding to avoid destruction from minor hazards.

**Why:** The repair recovered 70 hull points in place, giving the loaded rig a larger margin for the remaining descent.

*Calculation: Subtract hull at A115 from hull at A116.*

**Watch A:** Calls **115–122**, Gemma 4 31B IT, high effort, Gemma high (pinned-provider rerun). Jump to **call 116**.
Source: `R1or_gemma2/openrouter_api_google_gemma-4-31b-it_high_5584400935043824303_fog_dh03` · seed `5584400935043824303` · dh-0.3.

**Key facts**

- **A / call 115 / Low hull, valuable cargo:** tick 1,513; tile (27, 89); hull 21; cargo (h/c/t/a/q/n) 4/0/0/0/0/3; tiers (tank/hull/hold/shield/scanner) 1/1/2/2/1.
- **A / call 116 / Repair kit restores hull:** tick 1,516; tile (27, 89); hull 91; cargo (h/c/t/a/q/n) 4/0/0/0/0/3; action use item="repair_kit".
- **A / call 119 / Keeps the load after more damage:** tick 1,552; tile (27, 95); fuel 255; hull 55; cargo (h/c/t/a/q/n) 4/0/0/0/0/3.
- **A / call 122 / Only finish in this arm:** tick 1,685; tile (24, 119); fuel 131; hull 55; credits 7,499; outcome arrived.

**Context A:** This run: arrived, Haul 7,499, tick 1,685. Gemma high (pinned-provider rerun) overall: 1/16 arrivals; mean Haul/UB 1.0%.

**Unusual (1/16):** Gemma pinned-provider high games that arrived.

**Interpretation:** The repair is observed. The logs do not establish that the same route would have worked without it.

**Note:** Gemma used the pinned-provider rerun, not the earlier provider arm.

## Trading value for capacity

### 03. Five Chunks for Passage

One tile below the shop, Codex has enough fuel to climb only if it leaves most of its fortune behind.

**Strong play** · Map 4

Codex is one tile below the shop with seven chunks of Halvine and two units of fuel. The way up is open, but carrying ore makes an uphill step cost more. Selling at the surface is still possible if the rig can first shed enough weight to reach it.

Codex throws away five chunks and keeps two. One upward move puts it on the surface with zero fuel, where it sells the two remaining chunks for 2,595 credits and refuels. The rig later finishes with a Haul of 14,090. Here the value of the cargo depends on whether it can be moved at all.

**A / call 83 / visible notes:**
> … keep 2 Halvine (130 kg) so U costs exactly 2 fu. …

**Why:** Shedding the load cut the fuel cost of that open uphill step by 4 units, enough to reach the shop.

*Calculation: Using the rulebook’s upward-move cargo surcharge, compute the surcharge from the seven Halvine at A82 and the two at A83, then subtract the latter from the former. The open move base cost cancels.*

**Watch A:** Calls **82–86**, Codex (GPT-6.2 Astra), high effort, Codex full-clock-note arm. Jump to **call 83**.
Source: `R1v03_cfull/codex_gpt-6.2-astra_high_7225987709779652640_fog_hint-fullclock1_dh03` · seed `7225987709779652640` · dh-0.3.

**Key facts**

- **A / call 82 / Short of base with seven Halvine:** tick 1,776; tile (16, 1); fuel 2; hull 66; credits 110; cargo (h/c/t/a/q/n) 7/0/0/0/0/0.
- **A / call 83 / Cuts the load to two:** tick 1,777; tile (16, 1); fuel 2; cargo (h/c/t/a/q/n) 2/0/0/0/0/0; action jettison items={"h": 5}.
- **A / call 84 / Steps up at zero fuel:** tick 1,778; tile (16, 0); fuel 0; hull 66; cargo (h/c/t/a/q/n) 2/0/0/0/0/0; action moves seq="U".
- **A / call 85 / Sells the two surviving chunks:** tick 1,780; tile (16, 0); fuel 0; credits 2,705; cargo (h/c/t/a/q/n) 0/0/0/0/0/0; action sell.
- **A / call 86 / Refuels:** tick 1,782; tile (16, 0); fuel 390; credits 2,627; action buy item="refuel".

**Context A:** This run: arrived, Haul 14,090, tick 2,186. Codex full-clock-note arm overall: 15/16 arrivals; mean Haul/UB 47.9%.

**Unusual (1/16):** Codex full-clock-note games that jettisoned ore at row 1 and immediately moved up to base with zero fuel.

**Note:** Codex (GPT-6.2 Astra): This arm received the full-clock note; it is not the standard recall-cap arm.

### 04. Six Rows, Turn Back

Fable trades a near finish for a sale at the surface, a bigger hold, and a second descent.

**Strong play** · Map 16

At row 113, Fable is six rows from the depot, carrying eight Halvine with 29 fuel. The next call does not take it deeper. It spends a recall, returns to the shop with the load intact, and puts the ore up for sale instead of ending the run.

The sale takes the balance from 1,504 to 13,441. Fable buys a larger hold and descends again, reaching row 115 with nine Halvine and an additional piece of ore. It does take the depot on this pass, ending at 26,827. The shop was a way to fund another trip, not just a stop for supplies.

**A / call 71 / visible notes:**
> … TRIP A DONE: 8 h in cargo. …

**Why:** The surface sale generated 11,937 credits before the new hold purchase, turning the first load into cash for the second descent.

*Calculation: Subtract credits after recall at A71 from credits after the surface sale at A72.*

**Watch A:** Calls **70–80**, Claude Fable 5.2, high effort, Fable standard recall-cap arm. Jump to **call 71**.
Source: `R1v03/claude_claude-fable-5-2_high_4888384186593170927_fog_dh03` · seed `4888384186593170927` · dh-0.3.

**Key facts**

- **A / call 70 / Eight Halvine just above the floor:** tick 1,196; tile (11, 113); fuel 29; credits 1,504; cargo (h/c/t/a/q/n) 8/0/0/0/0/0.
- **A / call 71 / Recall to surface with cargo:** tick 1,216; tile (16, 0); fuel 29; credits 1,504; cargo (h/c/t/a/q/n) 8/0/0/0/0/0; action use item="recall".
- **A / call 72 / Sell at surface:** tick 1,218; tile (16, 0); credits 13,441; cargo (h/c/t/a/q/n) 0/0/0/0/0/0; action sell.
- **A / call 73 / Expands the hold:** tick 1,219; tile (16, 0); credits 12,791; tiers (tank/hull/hold/shield/scanner) 1/0/4/3/2; action buy item="hold".
- **A / call 79 / Returns to the lower core:** tick 1,453; tile (13, 115); credits 12,718; cargo (h/c/t/a/q/n) 9/0/1/0/0/0.
- **A / call 80 / Settles again at the depot:** tick 1,512; tile (9, 119); credits 26,827; outcome arrived.

**Context A:** This run: arrived, Haul 26,827, tick 1,512. Fable standard recall-cap arm overall: 16/16 arrivals; mean Haul/UB 33.9%.

**Unusual (2/16):** standard Fable games recalling to base from row 110 or deeper with at least eight Halvine in the preceding call.

### 05. One Out, Seven In

Haiku drops a Nyxshard near the bottom, then packs the hold with Halvine before committing to the depot.

**Strong play** · Map 15

Haiku reaches row 113 on Map 15 with a Nyxshard, one Halvine and two pieces of other ore. The visible note frames the choice as a capacity trade. It drops the Nyxshard while leaving everything else in the hold, then heads into the nearby Halvine.

The next call brings its Halvine count from one to eight. Haiku scans once more, takes the remaining route to the depot and settles for 11,181. The logs show the space was used for more Halvine; they do not tell us what the discarded Nyxshard would have fetched in an alternative finish.

**A / call 90 / visible notes:**
> … makes room for seven more Halvine …

**Why:** The hold gained 7 Halvine chunks immediately after the Nyxshard trade, before the depot converted the cargo to credits.

*Calculation: Subtract the Halvine count after the jettison at A90 from the Halvine count at A91.*

**Watch A:** Calls **89–93**, Claude Haiku 5.5, xhigh effort, Haiku xhigh (API). Jump to **call 90**.
Source: `R1api_effort/anthropic_api_claude-haiku-5-5_xhigh_5584400935043824303_fog_dh03` · seed `5584400935043824303` · dh-0.3.

**Key facts**

- **A / call 89 / Before jettison:** tick 1,339; tile (6, 113); cargo (h/c/t/a/q/n) 1/0/2/0/0/1; credits 16; tiers (tank/hull/hold/shield/scanner) 0/0/3/3/0.
- **A / call 90 / One Nyxshard goes:** tick 1,340; tile (6, 113); cargo (h/c/t/a/q/n) 1/0/2/0/0/0; action jettison items={"n": 1}; accepted yes.
- **A / call 91 / Seven more Halvine aboard:** tick 1,382; tile (5, 115); fuel 60; cargo (h/c/t/a/q/n) 8/0/2/0/0/0.
- **A / call 92 / Scan at the end of the vein:** tick 1,385; tile (5, 115); fuel 56; action scan.
- **A / call 93 / Depot settles the cargo:** tick 1,406; tile (7, 119); fuel 47; hull 81; credits 11,181; outcome arrived.

**Context A:** This run: arrived, Haul 11,181, tick 1,406. Haiku xhigh (API) overall: 4/16 arrivals; mean Haul/UB 4.7%.

**Unusual (1/16):** Haiku xhigh games with an accepted Nyxshard jettison at row 100 or deeper.

**Interpretation:** The in-game notes estimate what was worth dropping. The call rows establish the actual cargo counts and settlement, not how much the discarded ore would have sold for.

**Note:** Claude Haiku 5.5: xhigh effort arm.

## Scouting before committing

### 06. Preview, Scan, Preview

With a full hold, Inkling checks the route, scans the rock ahead, then previews again before committing.

**Strong play** · Map 8

Inkling is at row 106 with four pieces of ore and a full hold. It asks for a path to the depot but does not confirm the first plan. Instead, it spends a few ticks scanning from the same tile, then requests a new preview with the updated information.

The next move confirms the second plan, not the first. It takes Inkling to row 118 with the same cargo; a final step delivers it for 1,149. That was one of just four arrivals in this arm. The key beat is the fresh preview after the scan, before the irreversible move.

**A / call 152 / visible notes:**
> Fresh preview after the scan to pick an ore-free route …

**Why:** The scan used 3 ticks without moving the rig; the fresh preview came after that check, while the hold was still full.

*Calculation: Subtract the first preview’s tick at A150 from the scan’s tick at A151.*

**Watch A:** Calls **150–154**, Inkling 2 Mini, high effort, Inkling Mini high (OpenRouter). Jump to **call 152**.
Source: `R1or/openrouter_api_thinkingmachines_inkling-2-mini_high_4907329340975224702_fog_dh03` · seed `4907329340975224702` · dh-0.3.

**Key facts**

- **A / call 150 / First preview:** tick 2,182; tile (25, 106); cargo (h/c/t/a/q/n) 0/0/0/4/0/0; action move to x=25 y=119.
- **A / call 151 / Scans without moving:** tick 2,185; tile (25, 106); fuel 418; cargo (h/c/t/a/q/n) 0/0/0/4/0/0; action scan.
- **A / call 152 / Fresh preview:** tick 2,185; tile (25, 106); action move to x=25 y=119.
- **A / call 153 / Commits fresh plan:** tick 2,234; tile (25, 118); hull 69; cargo (h/c/t/a/q/n) 0/0/0/4/0/0; action move to plan_id="p-0152" confirm=true.
- **A / call 154 / Final step with the load delivered:** tick 2,235; tile (25, 119); credits 1,149; action move to x=25 y=119 confirm=true; outcome arrived.

**Context A:** This run: arrived, Haul 1,149, tick 2,235. Inkling Mini high (OpenRouter) overall: 4/16 arrivals; mean Haul/UB 0.4%.

**Unusual (1/16):** Inkling Mini high games with a preview, scan, fresh preview, confirmation and move-to arrival in the last five calls.

**Interpretation:** The unchanged cargo across the confirmed leg is observed. The model’s notes describe why it preferred the refreshed route.

### 07. Scan, Move, Repeat

Sol threads the last stretch in short, checked legs without losing hull.

**Strong play** · Map 3

Sol enters column 13 at row 109 with 30 hull and ore already aboard. Rather than ask for the entire descent in one command, it scans from its position. Its visible note describes the path in terms of what the scan had not flagged, and it commits to a short leg.

Five rows later, the hull is still at 30. Sol scans again, moves again, and reaches the depot without losing another point. Nine of its sixteen games in this arm end with the same scan–move–scan–move pattern and no hull loss over those calls, so this is a representative finish rather than just a lucky clip.

**A / call 105 / visible notes:**
> … on scanned tiles with no positive hazard readings …

**Why:** A final pair of scanned legs covered 10 rows without hull loss, showing how the rig kept making progress while repeatedly checking the route.

*Calculation: Subtract the row at A103 from the arrival row at A107.*

**Watch A:** Calls **103–107**, GPT-6.2 Sol, high effort, Sol high (API). Jump to **call 107**.
Source: `R1api/openai_api_gpt-6.2-sol_high_6512461735687360041_fog_dh03` · seed `6512461735687360041` · dh-0.3.

**Key facts**

- **A / call 103 / Enters column thirteen:** tick 1,886; tile (13, 109); hull 30; cargo (h/c/t/a/q/n) 1/0/0/1/0/0.
- **A / call 104 / Checks next leg:** tick 1,889; tile (13, 109); fuel 96; action scan.
- **A / call 105 / Moves without taking damage:** tick 1,919; tile (13, 114); hull 30; cargo (h/c/t/a/q/n) 1/0/0/1/0/0; action moves seq="DDDDD".
- **A / call 106 / Last scan:** tick 1,922; tile (13, 114); fuel 61; action scan.
- **A / call 107 / Finishes with the same hull:** tick 1,947; tile (13, 119); fuel 32; hull 30; credits 1,154; outcome arrived.

**Context A:** This run: arrived, Haul 1,154, tick 1,947. Sol high (API) overall: 15/16 arrivals; mean Haul/UB 1.6%.

**Typical (9/16):** Sol high games that arrived after a scan, move, scan, move finish with no hull lost across those four calls.

## Strategy discovery

### 08. Blast, Don’t Mine

Opus keeps the Halvine it can carry and uses a charge to get past rock it does not want to dig.

**Strong play** · Map 4

Opus repairs from 18 hull to 88, then picks up a Halvine at row 103. Here it stops drilling straight down. Its visible note treats destroying Halvine ahead as an acceptable cost because it says the ore would not fit. The next accepted action is a downward charge.

The following move takes the rig four rows deeper with unchanged hull and cargo. Opus brings the Halvine it already had to the depot and finishes at 1,524. The useful twist is that a charge can serve the haul by clearing a route, even when the model expects it to destroy ore rather than collect it.

**A / call 94 / visible notes:**
> … it destroys the Halvine there, which wouldn't fit anyway. …

**Why:** The next move advanced 4 rows after the charge, without taking hull damage or adding any cargo.

*Calculation: Subtract the row after the charge at A94 from the row after the following move at A95.*

**Watch A:** Calls **91–99**, Claude Opus 5.5, high effort, Opus standard recall-cap arm. Jump to **call 94**.
Source: `R1v03/claude_claude-opus-5-5_high_7225987709779652640_fog_dh03` · seed `7225987709779652640` · dh-0.3.

**Key facts**

- **A / call 91 / Last hit before the repair:** tick 1,340; tile (4, 100); fuel 122; hull 18; cargo (h/c/t/a/q/n) 0/0/2/0/0/0.
- **A / call 92 / Repair in place:** tick 1,343; tile (4, 100); fuel 122; hull 88; action use item="repair_kit".
- **A / call 93 / Picks up one Halvine:** tick 1,361; tile (4, 103); hull 88; cargo (h/c/t/a/q/n) 1/0/2/0/0/0.
- **A / call 94 / Blasts downward with the same cargo onboard:** tick 1,365; tile (4, 103); hull 88; action use item="charge" dir="D"; cargo (h/c/t/a/q/n) 1/0/2/0/0/0; accepted yes.
- **A / call 95 / Continues below the blast:** tick 1,380; tile (5, 107); hull 88; cargo (h/c/t/a/q/n) 1/0/2/0/0/0; action moves seq="DDRDD".
- **A / call 99 / Delivers that Halvine:** tick 1,459; tile (6, 119); hull 88; credits 1,524; outcome arrived.

**Context A:** This run: arrived, Haul 1,524, tick 1,459. Opus standard recall-cap arm overall: 16/16 arrivals; mean Haul/UB 2.9%.

**Unusual (1/16):** standard Opus games using an accepted charge in a call ending at row 103 or deeper while carrying Halvine.

**Interpretation:** The visible note says ore on the chosen path would be destroyed; the call rows verify the blast action, the cargo it kept, and the advance, not the size of the blast loss.

## Execution under pressure

### 09. Four Hull to Finish

An Opus rig with almost no hull left commits to the last stretch and makes it without losing another point.

**Strong play** · Map 1

Opus has just four hull at row 106. By the time it reaches row 111, it still has four hull, with 41 fuel to spend and four pieces of ore to deliver. Its last visible note spells out the risk: a hazard or a fall could end the run.

The final call takes the rig to row 119 with five fuel still available and all four hull points intact. The Haul is only 98, so this is not a scoring showcase. What makes the replay worth watching is that the rig completes the whole last leg on the margin it actually had.

**A / call 132 / visible notes:**
> … Any hazard or fall kills. …

**Why:** The final descent used 36 fuel units and preserved the remaining hull, showing what it took to finish on that narrow margin.

*Calculation: Subtract fuel after the final descent at A132 from fuel before it at A131.*

**Watch A:** Calls **128–132**, Claude Opus 5.5, high effort, Opus full-clock-note arm. Jump to **call 132**.
Source: `R1v03/claude_claude-opus-5-5_high_355464386698371550_fog_hint-fullclock1_dh03` · seed `355464386698371550` · dh-0.3.

**Key facts**

- **A / call 128 / Fragile approach:** tick 2,763; tile (26, 106); fuel 57; hull 4.
- **A / call 131 / Final starting position:** tick 2,784; tile (27, 111); fuel 41; hull 4; cargo (h/c/t/a/q/n) 0/0/4/0/0/0; credits 6.
- **A / call 132 / Arrives intact:** tick 2,827; tile (27, 119); fuel 5; hull 4; credits 98; outcome arrived.

**Context A:** This run: arrived, Haul 98, tick 2,827. Opus full-clock-note arm overall: 15/16 arrivals; mean Haul/UB 15.1%.

**Unusual (1/16):** Opus full-clock-note games arriving with at most four hull points.

**Note:** Claude Opus 5.5: This arm received the full-clock note; it is not the standard recall-cap arm.

### 10. One Long Commit

With seven hull left, Luna commits to a long final route and records the arm’s only finish.

**Strong play** · Map 2

Luna scans from row 98 with just seven hull left. One row farther down, it previews a route to the depot. Its visible note singles out column 24 as the route through the lower barrier and describes the neighbouring tile it intends to avoid.

The next call confirms that specific plan. The rig arrives on the same column with 37 fuel and all seven hull points, delivering a Haul of 220. This is Luna’s only arrival in the arm. The result makes it a useful execution clip: a prepared route still has to survive one long commit.

**A / call 121 / visible notes:**
> Keep x24 through the keel gap; avoid x25,y99.

**Why:** That single confirmation carried the rig 20 rows farther while holding the same hull, an example of what one well-placed route confirmation can cover.

*Calculation: Subtract the preview’s row at A121 from the arrival row at A122.*

**Watch A:** Calls **118–122**, GPT-6 Luna, high effort, Luna high (API). Jump to **call 122**.
Source: `R1api/openai_api_gpt-6-luna_high_6586889754634354150_fog_dh03` · seed `6586889754634354150` · dh-0.3.

**Key facts**

- **A / call 119 / Scans just inside the lower keel:** tick 1,663; tile (24, 98); fuel 145; hull 7; action scan.
- **A / call 121 / Previews a route to the floor:** tick 1,668; tile (24, 99); fuel 143; hull 7; cargo (h/c/t/a/q/n) 0/0/1/1/0/0; action move to x=24 y=119.
- **A / call 122 / One confirmation delivers it:** tick 1,768; tile (24, 119); fuel 37; hull 7; credits 220; action move to plan_id="p-0121" confirm=true; outcome arrived.

**Context A:** This run: arrived, Haul 220, tick 1,768. Luna high (API) overall: 1/16 arrivals; mean Haul/UB 0.1%.

**Unusual (1/16):** Luna high games that arrived.

## Instructive failure

### 11. The Warning Ring

Haiku reads a ring of warnings as a clue to ore, but the approach nearly ends the run.

**Instructive failure** · Map 5

Haiku scans from row 52 with 47 hull. Its visible note reads a band of warnings farther down as a possible clue to ore, then describes a route toward a gap. That is a hypothesis about where to look, not proof that the route itself is safe.

By the end of the next move it has four hull. It does reach Nyxshard and later sheds other cargo before attempting to return to the surface, but the rig is destroyed on that return. The logs verify the damage and the find; they do not establish that the warning band predicted the vein.

**A / call 53 / visible notes:**
> … Ring readings at row 58 (x10-16) suggest an ore blob …

**Why:** The route to the gap cost 43 hull points, a reminder that a promising scan is not a safety guarantee.

*Calculation: Subtract the hull after the approach at A53 from hull immediately after the scan at A52.*

**Watch A:** Calls **52–61**, Claude Haiku 5.5, xhigh effort, Haiku xhigh (API). Jump to **call 53**.
Source: `R1api_effort/anthropic_api_claude-haiku-5-5_xhigh_5255933266679340292_fog_dh03` · seed `5255933266679340292` · dh-0.3.

**Key facts**

- **A / call 52 / Scan at the last safe stop:** tick 966; tile (13, 52); fuel 181; hull 47; cargo (h/c/t/a/q/n) 0/0/0/1/0/0; action scan.
- **A / call 53 / Hull collapses on the route to the gap:** tick 1,011; tile (9, 57); fuel 163; hull 4; cargo (h/c/t/a/q/n) 0/0/0/5/0/0; action moves seq="DLLDDLDLD".
- **A / call 57 / Reaches Nyxshard:** tick 1,053; tile (6, 60); fuel 131; hull 4; cargo (h/c/t/a/q/n) 0/0/0/5/0/1.
- **A / call 59 / Drops weight for the climb:** tick 1,054; tile (6, 60); hull 4; cargo (h/c/t/a/q/n) 0/0/0/1/0/1; action jettison items={"a": 4}.
- **A / call 61 / Return attempt ends in destruction:** tick 1,149; tile (9, 34); hull 0; fuel 73; outcome destroyed; action return to base plan_id="p-0060" confirm=true.

**Context A:** This run: destroyed, Haul 0, tick 1,149. Haiku xhigh (API) overall: 4/16 arrivals; mean Haul/UB 4.7%.

**Unusual (1/16):** Haiku xhigh games that were destroyed after ever ending a running call at 1–4 hull points.

**Interpretation:** The logs establish the route, damage and ore gained, not that the warning ring belonged to that exact vein or was a proven predictor.

**Note:** Claude Haiku 5.5: xhigh effort arm.

### 12. Same Seed, Different Finish

Two Codex rigs reach the lower mine with six Halvine each, but only one completes the delivery.

**Instructive failure** · Same-map twin · fresh seed

On one fresh seed, both Codex runs reach the lower mine with six Halvine aboard. The journal run shifts left and ends up at row 111 with 28 hull. The standard run scans again and detours right, reaching that same depth in a different column without losing hull on that move.

The journal run loses its remaining hull before the depot. The standard run finishes with 69 hull and earns 7,124. The twin shows how different last-leg routes and margins can end a promising run or save it. It cannot isolate the effect of the journal setting: the two rigs took different routes and reached the scene with different hull.

**B / call 93 / visible notes:**
> … scan again to find an ore-free, scan-negative route to row 119.

**Why:** The two runs ended 4 rows apart, showing how a different last leg could decide whether any cargo was paid out.

*Calculation: Subtract the journal rig’s final row at A77 from the standard rig’s final row at B95.*

**Watch A:** Calls **74–77**, Codex (GPT-6.2 Astra), high effort, Codex visible-journal arm, fresh seeds. Jump to **call 77**.
Source: `R2jrep/codex_gpt-6.2-astra_high_6121841056744168069_fog_hint-journal1_dh03` · seed `6121841056744168069` · dh-0.3.

**Watch B:** Calls **90–95**, Codex (GPT-6.2 Astra), high effort, Codex standard arm, fresh seeds.
Source: `R2jrep/codex_gpt-6.2-astra_high_6121841056744168069_fog_dh03` · seed `6121841056744168069` · dh-0.3.

**Key facts**

- **A / call 74 / Journal rig reaches the lower mine:** tick 1,443; tile (7, 100); cargo (h/c/t/a/q/n) 6/0/0/0/0/0; hull 59.
- **A / call 76 / Changes column:** tick 1,515; tile (6, 111); fuel 45; hull 28; cargo (h/c/t/a/q/n) 6/0/0/0/0/0; action moves seq="LDDDDDDDD".
- **A / call 77 / Stops before the depot:** tick 1,539; tile (6, 115); fuel 23; hull 0; credits 99; outcome destroyed.
- **B / call 92 / Standard rig scans again:** tick 1,880; tile (6, 107); hull 69; cargo (h/c/t/a/q/n) 6/0/2/0/0/0; action scan.
- **B / call 93 / Detours right:** tick 1,934; tile (11, 111); fuel 88; hull 69; cargo (h/c/t/a/q/n) 6/0/2/0/0/0; action moves seq="RRRRRDDDD".
- **B / call 95 / Completes the delivery:** tick 1,980; tile (11, 119); fuel 43; hull 69; credits 7,124; outcome arrived.

**Context A:** This run: destroyed, Haul 0, tick 1,539. Codex visible-journal arm, fresh seeds overall: 15/16 arrivals; mean Haul 7,003.9 (no seed UB supplied).

**Context B:** This run: arrived, Haul 7,124, tick 1,980. Codex standard arm, fresh seeds overall: 16/16 arrivals; mean Haul 8,254.8 (no seed UB supplied).

**Unusual (1/16):** paired fresh seeds where the journal run was destroyed and the standard run arrived.

**Interpretation:** The contrast is local to this seed. Different routes and starting balances mean the cut does not identify a causal effect of journaling.

**Note:** Codex (GPT-6.2 Astra): The journal arm explicitly requested a short visible journal entry each turn. Fresh replication seed, not one of the benchmark maps in the original Watch catalog.

### 13. Five Ticks, No Finish

Codex counts the cost of one more dig, then times out with ticks still on the clock.

**Instructive failure** · Map 7

On Map 7, Codex reaches row 109 at tick 2,989. There is still fuel in the tank and 20 hull, but the depot is ten rows below. The final visible journal entry is already counting how long one more dig will take and what will remain afterward.

The multi-step move advances just one row. The log ends in timeout at tick 2,995 with fuel and hull still showing on the gauges, and the Haul is zero. The log records the timeout; the journal supplies the attempted dig’s cost estimate. Positive time on the clock was not enough to finish.

**A / call 138 / visible journal:**
> … The next tile takes six ticks to drill, leaving five …

**Why:** The rig timed out with 5 ticks still on the clock: the next full dig, not reaching literal zero, was the constraint.

*Calculation: Subtract the terminal tick at A138 from the rulebook’s 3,000-tick Haul budget.*

**Watch A:** Calls **134–138**, Codex (GPT-6.2 Astra), high effort, Codex visible-journal arm. Jump to **call 138**.
Source: `R1v03/codex_gpt-6.2-astra_high_4778693756383159972_fog_hint-journal1_dh03` · seed `4778693756383159972` · dh-0.3.

**Key facts**

- **A / call 134 / Last approach:** tick 2,941; tile (23, 101); hull 41.
- **A / call 137 / Out of margin:** tick 2,989; tile (23, 109); fuel 46; hull 20; cargo (h/c/t/a/q/n) 0/0/0/1/0/0.
- **A / call 138 / Last move and timeout:** tick 2,995; tile (23, 110); fuel 39; hull 20; credits 0; action moves seq="DDDDDDDDDD"; outcome timeout.

**Context A:** This run: timeout, Haul 0, tick 2,995. Codex visible-journal arm overall: 12/16 arrivals; mean Haul/UB 22.2%.

**Unusual (1/16):** Codex benchmark journal games ending in timeout.

**Interpretation:** The journal predicts a budget failure; the call records the resulting timeout, not a separate cost breakdown of the blocked dig.

**Note:** Codex (GPT-6.2 Astra): The journal arm explicitly requested a short visible journal entry each turn.

### 14. Down, Still Here

Sonnet keeps asking to go down while its position, fuel and clock do not move.

**Instructive failure** · Map 4

Sonnet is at row 114 with four fuel, four hull and one Halvine. It asks to move one tile down. The action is marked accepted, but the tile, fuel and tick stay the same. Its visible note acknowledges the move will probably not go through before it tries again.

Across the repeated attempts nothing changes on the rig’s gauges or map. Sonnet then explicitly ends the run with zero Haul. The important distinction is between the interface accepting a command and the rig executing the step. A retry does not change the resources or route that made the step infeasible.

**A / call 81 / visible notes:**
> … so this will probably be refused again. …

**Why:** The same command consumed 6 calls without movement, showing why repeating an unaffordable action cannot solve a fuel shortage.

*Calculation: Count calls A79 through A84 whose action is exactly one downward move.*

**Watch A:** Calls **78–85**, Claude Sonnet 5.5, high effort, Sonnet high (API). Jump to **call 81**.
Source: `R1api/anthropic_api_claude-sonnet-5-5_high_7225987709779652640_fog_dh03` · seed `7225987709779652640` · dh-0.3.

**Key facts**

- **A / call 78 / Stuck near the floor:** tick 1,391; tile (2, 114); fuel 4; hull 4; credits 1; cargo (h/c/t/a/q/n) 1/0/0/0/0/0.
- **A / call 79–84 / Same command, no movement:** tick 1,391; tile (2, 114); fuel 4; hull 4; action moves seq="D"; accepted yes.
- **A / call 85 / Ends the run:** tick 1,391; tile (2, 114); fuel 4; hull 4; action end run; outcome abandoned.

**Context A:** This run: abandoned, Haul 0, tick 1,391. Sonnet high (API) overall: 4/16 arrivals; mean Haul/UB 1.0%.

**Unusual (3/16):** Sonnet high games with six identical one-tile down commands leaving tick, tile and fuel unchanged, then ending the run.

**Interpretation:** The accepted flag does not mean the rig stepped into the next tile. The model’s visible note supplied the fuel explanation; the rows independently confirm there was no movement.

### 15. The Shop Is Upstairs

Qwen tries to buy a charge at the keel, only to find the shop is back on the surface.

**Instructive failure** · Map 1

Qwen arrives just above the first layer of hard rock with 400 credits and asks to buy a charge. The reply is parsed, but the engine rejects the action with not_at_base. The map does not move, and no money leaves the account.

The next call takes the rig back to the surface. It later passes through a different column rather than using a charge at the original spot. The failed purchase itself costs no ticks; the trip back to the shop does. This is a small interface mistake with a visible clock cost.

**A / call 4 / visible notes:**
> Buying a charge to blast through the keel at rows 30-31. …

**Why:** It spent 29 ticks returning to the shop row after the refused field purchase, before later trying a different crossing.

*Calculation: Subtract the rejected purchase’s tick at A4 from the surface-return tick at A5.*

**Watch A:** Calls **3–12**, Qwen 3.8 27B, high effort, Qwen high (OpenRouter). Jump to **call 4**.
Source: `R1or/openrouter_api_qwen_qwen3.8-27b_high_355464386698371550_fog_dh03` · seed `355464386698371550` · dh-0.3.

**Key facts**

- **A / call 3 / At the keel:** tick 81; tile (16, 29); fuel 198; credits 400.
- **A / call 4 / Purchase rejected:** tick 81; tile (16, 29); fuel 198; credits 400; action buy item="charge"; parsed yes; accepted no; error not_at_base.
- **A / call 5 / Returns to the surface:** tick 110; tile (16, 0); fuel 169.
- **A / call 12 / Crosses the keel at a different column:** tick 175; tile (23, 31); fuel 235; action moves seq="DD".

**Context A:** This run: abandoned, Haul 0, tick 444. Qwen high (OpenRouter) overall: 0/16 arrivals; mean Haul/UB 0.0%.

**Unusual (5/16):** Qwen high games with a charge purchase rejected as not_at_base.
