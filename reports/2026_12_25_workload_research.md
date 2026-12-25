# Workload and low-usage research, December 25, 2026

Research and shadow only. Official record stays 14-14. No champion spec, threshold, gate, frozen pick or prior grade changed.

## Verified state
- main at b7e4de0, CI green, artifacts 17858153140, 17858535716, 17857733018, 15131142715 and 17857975459 unexpired.
- Fresh nflverse pull matches the December 25 audit on all 14 tables; 225 completed 2026 games.
- 154 earlier Thanksgiving, MNF and TNF prop rows rechecked against nflverse: 0 mismatches. (MNF and TNF files cite
  pages.dev box-score mirrors, not ESPN itself; use nflverse as the grading source from now on.)

## Grading closed (grading/2026_12_25_followup/)
- Thanksgiving game shadow: raw 1-5, -4.36u; all directions 1-7-1, -6.36u. Hypothetical, one unit, archived prices.
- John Franklin-Myers, Week 13 sack PASS: void. Roster status INA, no snaps. No card affected.

## 1. v0.6 workload shadow did not confirm (reports/2026_12_25_v06_postfreeze_evaluation.json)
Rebuilt from its recipe with matching row and group counts, then scored on the 61 games after its cutoff.
Conditional minus pooled Brier: QB passing -0.0009 (95% -0.0076 to +0.0061, n 123); RB rushing +0.0033
(-0.0009 to +0.0078, n 257). Keep as history; no case for promotion.

## 2. Champion problem: overconfident Overs
Development folds (2024, 2025, 2026 weeks 1-11), v0.3 recipe, proxy lines, Overs rated 57%+:
receiving claims 69.7%, hits 55.6% (914 of 1,645); RB rushing claims 68.9%, hits 58.4% (433 of 742).
Two causes:
- One error distribution is shared by all players, so a 10-yard and an 80-yard projection get the same spread.
- Players who took snaps but recorded nothing have no stat row, so those zeros never reach training,
  calibration or rolling averages: 14.6% of games for WRs at 1.5-3 prior targets, 7.7% at 3-5.

## 3. v0.7 participation shadow (pre-registered: reports/2026_12_25_v07_preregistration.md)
Same point algorithm and features, plus zero games, errors from the 400 most similar projections, and a pregame
low-usage probability. Brier, lower is better:

| Market | Dev v0.3 | Dev v0.7 | Holdout v0.3 | Holdout v0.7 | Holdout difference (95%) | Status |
|---|---:|---:|---:|---:|---|---|
| Receiving yards | .2283 | .2181 | .2361 | .2193 | -.0168 (-.0247 to -.0085) | prospective shadow |
| RB rushing yards | .2302 | .2227 | .2257 | .2196 | -.0061 (-.0178 to +.0063) | prospective shadow, weaker evidence |
| QB passing yards | .2150 | .2118 | .2227 | .2272 | +.0045 (-.0084 to +.0180) | failed holdout, research only |

Holdout is weeks 12-16, scored once after the choice was committed (n 627, 267, 125).

Limits: proxy lines come from prior-3 averages, not sportsbook lines. On 111 archived Week 12-13 receiving and RB rows at the
recorded lines, v0.7 scored .2588 against .2812 for archived v0.3, but a 50% guess scores .2500, so neither
showed an edge there. 128 of the 130 archived rows checked carry the default -113/-113, so no real price test is possible yet.
v0.7 also somewhat under-rates Overs for the lowest receiving projections (32% predicted, 39% actual).

## 4. Data defects found, not fixed in the champion
- Rams rows have empty pregame schedule and injury inputs (`LA` merged against `LAR`) in all seasons. Affects QB passing
  yards and TDs. Fixing it moved Rams passing projections 7.2 yards on average; Rams MAE 70.9 to 69.0 (n 51, not conclusive).
- Temperature and wind are filled only after games, so live rows always get the training median. Effect about 1 yard.
- Boards must use `LA`, not `LAR`, for champion runs, or opponent-allowed features go missing.

## Using v0.7
`models/shadow_v07/` (scikit-learn 1.9.1, checksums in manifest.json), trained through 225 games.
Rebuild: `python scripts/build_participation_frames.py <cache>` then `python scripts/train_v07_shadow.py --cache <cache> --season 2026 --week 16 --through --out <dir>`.
`python scripts/predict_v07_shadow.py <board.csv> --out <new file>`; refuses games that have kicked off and existing output files.
Frozen trainer matched all 894 holdout probabilities and the pregame path matched 66 archived rows, both with zero gap.
Log it beside v0.3 and v0.5 on the same rows. It does not touch Top 10, Raw, Official or consensus.

## Next
1. Log v0.7 with real captured FanDuel prices on every slate; review after about 200 matched rows across 4+ slates.
2. Pre-register the Rams fix as a champion data-correction candidate.
3. QB passing: starter-change and early-exit risk, since this approach failed there.


## Correction (added later on December 25)
FanDuel really does post -113/-113 pregame: the screenshots for BUF @ DEN show it on 21 of 24 yardage rows. The archived
-113/-113 prices described in this report as "default" or "not a price test" may therefore be genuine offered prices. They remain
unverified for Weeks 12-13, but the comparisons with the market should be read as probable real-price tests, not dismissed.
Counts and scores are unchanged.
