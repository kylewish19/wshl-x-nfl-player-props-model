# v0.7 participation-zero shadow: pre-registration (written before any candidate was scored)

Status: research only. No champion spec, threshold (.57 / .04), gate, frozen pick or record changes.

## Defect being tested
nflverse player_stats has no row for a player who took offensive snaps but recorded nothing.
Those zero-yard games are therefore absent from (a) training targets, (b) calibration residuals and
(c) the rolling averages used as features. Miss rate among players with 3+ prior games:
WR 14.6% at 1.5-3 prior targets, 7.7% at 3-5, 1.3% at 5+; RB rushing 6.0% at 2-5 prior carries, 1.9% at 5-12.

## Models (rec_yds and rb_rush_yds; algorithm, feature set, seed and eligibility as in champion_specs.yaml)
- B0: champion recipe. Stat rows only; pooled expanding-year residuals.
- C1: B0 plus participation zeros (offense_snaps > 0, no stat row) in history, training and calibration.
- C2: C1 with residuals taken from the K=400 calibration rows nearest in predicted yards, not all rows.
- C3: C2 with neighbours reweighted by a pregame low-usage probability (usage < half of prior-3 mean).
QB passing yards: B0, C2, C3 only (missing zeros are not a QB issue).

## Scoring population
Every player-game with offense_snaps > 0 or a stat row, 3+ prior stat games, and prior-3 usage of at least
1.5 targets (rec), 2 carries (RB), 10 attempts (QB). Zero games are scored as 0 yards for every model.
Same proxy line for all models: floor(prior-3 yards from stat rows) + .5.

## Folds
Development: 2024, 2025, 2026 weeks 1-11. Each trains and calibrates on earlier seasons only
(calibration = up to three prior seasons, each predicted by a fit on seasons before it).
2026 weeks 1-11 uses seasons through 2025.
Holdout: 2026 weeks 12-16, scored once, after the development decision, for the chosen candidate and B0.

## Decision rule
Choose the candidate with the lowest pooled development Brier. It becomes a prospective shadow only if it
(1) beats B0 on Brier in all three development folds, (2) has a game-clustered 95% interval below zero in
pooled development, and (3) is not worse than B0 in the holdout. Otherwise it stays research.
Promotion to official is out of scope whatever the result: that needs real FanDuel lines logged pregame.
Secondary, reported but not used to choose: log loss, CRPS, calibration by bucket, Over/Under hit rates.
2024, 2025 and weeks 4-11 have been examined before in this project, and weeks 12-13 slates were graded.

## Development decision (recorded before the holdout was run)
C3 has the lowest pooled development Brier in all three markets, beats B0 in every fold and has a 95% interval
below zero in each (QB passing only just: upper bound -0.0001). C3 goes to the week 12-16 holdout.
Holdout point fits use rows through 2026 week 11; calibration residuals come from 2023-2025.
