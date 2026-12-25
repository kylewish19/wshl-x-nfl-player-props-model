# Add-on v0.2 (receptions, TE receiving yards): pre-registration, written before scoring

Separate shadow card. The six champion markets, their specs, records and gates do not change. The earlier
add-on results (10-8 raw in Week 2 NYG-LAR, 7-5 BET rows in Week 3 ATL-GB) stay as recorded.

## Models (elastic net, baseline features, seed 42)
- B0: earlier style. Stat rows only, one pooled error distribution.
- N1: v0.7 recipe. Zero games included, errors of the 400 nearest projections, pregame low-usage reweighting.
- N2 (receptions only): N1, but uses the nearest players' actual catch counts instead of point + error.
- N3 (receptions only): zero games included, Poisson GLM mean with negative binomial spread fitted on calibration rows.

## Population and lines
Offensive snaps > 0 or a stat row, 3+ prior stat games, prior-3 targets >= 1.5. Receptions: WR, RB, FB, TE. TE yards: TE.
Proxy line floor(prior-3 average) + .5, same for every model. Zero games score 0.

## Folds and rule
Development 2024, 2025, 2026 weeks 1-11; holdout 2026 weeks 12-16, run once after the choice is committed.
Lowest pooled development Brier is chosen. It becomes a prospective shadow only if it beats B0 in all three folds,
its game-clustered 95% interval is below zero in development, and it is not worse than B0 in the holdout.

## Then: archived FanDuel boards (diagnostic, no picks created)
Score the chosen models at the lines recorded in Weeks 2, 3, 12 and 13, separating rows with varied prices from
default -113/-113 rows. BET rule for this check: probability >= .57 and edge over de-vigged price >= .04.
No official use follows from any result here.

## Development decision (recorded before the holdout was run)
N1 for both markets. Receptions N1 .2092 (N2 .2093, B0 .2170, N3 .2201); TE yards N1 .2085 (B0 .2282). Both beat B0 in
all three folds with intervals below zero. Known weakness going in: TE Overs at 57%+ still claim 65.9% and hit 58.4%.
