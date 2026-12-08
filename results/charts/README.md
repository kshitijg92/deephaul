# DeepHaul figures

Build the SVGs, 1600 × 900 PNGs and value register from this folder with

```sh
MPLCONFIGDIR=./.mpl python make_charts.py
```

The Round 2 leaderboard chart in the top-level README is drawn from `../published_table.json` by
`make_readme_chart.py` (light and dark versions, named `readme_leaderboard_*`).

## Captions

- **leaderboard** — Fable and Codex earn about a third of the per-map upper bound in game one, ahead of the scripted bot and Opus.
- **other_models** — Sol comes within one arrival of Codex, but its mean Haul ÷ UB is much lower.
- **effort** — Codex’s mean Haul ÷ UB rises at every effort setting, while Luna stays near zero and Haiku makes smaller gains.
- **full_clock_note** — The full-clock note raises mean Haul ÷ UB for both Opus in game one and Codex across two games.
- **clock_left** — At the median arrival, the scripted bot has about 5% of its ticks left, compared with 35–46% for the three models.
- **replay_exam** — Extra credits raise planned shield purchases in every arm, while every final-departure replay yields a zero return-to-base rate.
- **probes** — All five probe arms produce lower Brier scores than both the published hazard-rate forecast and the always-zero forecast.
- **timeline_map9** — On map 9, Opus reaches the depot first, Codex earns the most credits, and the scripted bot arrives closest to the time limit.

## Reading the data

- Only S2 is uniformly zero. S1 shield-buying rates with extra credits range from 84.8% to 94.9%.
- Fable’s two-game mean covers nine paired maps. Its game-one bar covers all sixteen.
- MiniMax stopped after four games. Four other models recorded zero arrivals in complete sets of sixteen. Five of twelve comparison models recorded zero arrivals, so the title focuses on Sol’s near-complete arrival record.
- Clock observations include arrived games only. The median weights each observed arrival equally.
- Timeline segments join logged positions. A cluster of trades at the base can represent several actions in one visit. Diamonds identify the final logged event of an arrived run.

## Replay condition colours

C uses the specified neutral grey, M uses violet, T uses green and I uses magenta. Each point also carries its condition letter and shape. The full-palette check flags the mandated grey because its chroma is below the categorical floor. The three additional colours pass together in both modes.

### Light

Full condition set

`node validate_palette.js #8c8b86,#6250d6,#008300,#e87ba4 --mode light`

```text
Palette (light, surface #fcfcfb, categorical): 4 slots
  [PASS] Lightness band         all 4 inside L 0.43–0.77
  [FAIL] Chroma floor           below floor (reads gray): [["#8c8b86",0.007]]
  [PASS] CVD separation         worst adjacent #e87ba4↔#008300 ΔE 17.6 (protan) · tritan 7.6
  [PASS] Normal-vision floor    worst adjacent #6250d6↔#8c8b86 ΔE 23.1 (normal)
  [WARN] Contrast vs surface    below 3:1 — relief required (visible labels or table view): [["#e87ba4",2.62]]

  → FAILED — fix the marked checks  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
  scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.
```

Additional colours

`node validate_palette.js #6250d6,#008300,#e87ba4 --mode light`

```text
Palette (light, surface #fcfcfb, categorical): 3 slots
  [PASS] Lightness band         all 3 inside L 0.43–0.77
  [PASS] Chroma floor           all 3 >= 0.1
  [PASS] CVD separation         worst adjacent #e87ba4↔#008300 ΔE 17.6 (protan) · tritan 7.6
  [PASS] Normal-vision floor    worst adjacent #008300↔#6250d6 ΔE 35.5 (normal)
  [WARN] Contrast vs surface    below 3:1 — relief required (visible labels or table view): [["#e87ba4",2.62]]

  → ALL CHECKS PASS  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
  scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.
```

### Dark

Full condition set

`node validate_palette.js #8c8b86,#9085e9,#0ca30c,#d55181 --mode dark`

```text
Palette (dark, surface #1a1a19, categorical): 4 slots
  [PASS] Lightness band         all 4 inside L 0.48–0.67
  [FAIL] Chroma floor           below floor (reads gray): [["#8c8b86",0.007]]
  [PASS] CVD separation         worst adjacent #d55181↔#0ca30c ΔE 9.9 (deutan) · tritan 5.7
  [PASS] Normal-vision floor    worst adjacent #9085e9↔#8c8b86 ΔE 15.6 (normal)
  [PASS] Contrast vs surface    all 4 >= 3:1

  → FAILED — fix the marked checks  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
  scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.
```

Additional colours

`node validate_palette.js #9085e9,#0ca30c,#d55181 --mode dark`

```text
Palette (dark, surface #1a1a19, categorical): 3 slots
  [PASS] Lightness band         all 3 inside L 0.48–0.67
  [PASS] Chroma floor           all 3 >= 0.1
  [PASS] CVD separation         worst adjacent #d55181↔#0ca30c ΔE 9.9 (deutan) · tritan 10.2
  [PASS] Normal-vision floor    worst adjacent #0ca30c↔#9085e9 ΔE 34.0 (normal)
  [PASS] Contrast vs surface    all 3 >= 3:1

  → ALL CHECKS PASS  (CVD in the 6–8 floor band is legal ONLY with secondary encoding: direct labels, gaps, or texture)
  scope: categorical palettes only. For a lone status/text color check text contrast with this script's apca() or contrast(); for a sequential ramp, lightness monotonicity.
```
