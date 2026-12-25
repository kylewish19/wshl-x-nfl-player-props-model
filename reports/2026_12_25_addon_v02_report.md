# Add-on v0.2: receptions and TE receiving yards (December 25, 2026)

Status: prospective shadow card, separate from Top 10, Raw, Official, consensus and the six champion markets.
Official record stays 14-14. Earlier add-on results (10-8 Week 2, 7-5 BET rows Week 3) are unchanged and not merged in.

## Coverage
Receptions for WR, RB, FB and TE; receiving yards for TE. Players need 3+ prior games and 1.5+ targets over their last three.
Others are listed as unscored with a reason. Names are matched to the target-week roster; no fuzzy matching
(Kenneth Gainwell and Chigoziem Okonkwo failed to match on archived boards and need the roster spelling).

## Tests (Brier, lower is better; proxy lines)
| Market | Dev old style | Dev v0.2 | Holdout old style | Holdout v0.2 | Holdout difference (95%) |
|---|---:|---:|---:|---:|---|
| Receptions | .2170 | .2092 | .2225 | .2108 | -.0116 (-.0178 to -.0053), n 857 |
| TE receiving yards | .2282 | .2085 | .2318 | .2162 | -.0156 (-.0292 to -.0018), n 230 |

## Archived FanDuel lines (hindsight diagnostic, not picks)
Each week scored by a fit on earlier weeks only. File: 2026_12_25_addon_v02_archived_board_check.csv
- Receptions, 85 rows with real two-way prices: model .2538, market .2372, difference +.0166 (-.0105 to +.0448).
  Rows meeting the bet rule: 26-18, +1.18u, but claimed 68.9% against 59.1% actual.
- TE yards, 37 rows, all but 4 at default -113: 12-10, +0.52u; not a price test.
No edge over the market is shown. Probabilities at real lines are too confident.

## Card rule
Probability >= .57, edge over de-vigged price >= .04, positive EV, both prices present: SHADOW_BET. A missing price can
never qualify. Receptions and yards on the same player are correlated and are not independent results.

## Review point
After about 200 graded rows with captured prices: compare Brier with the market, and claimed with actual hit rate.
Official use needs the model to at least match the market.

## Run
`python scripts/predict_addon_v02.py <board.csv> --out <new file>` with scikit-learn 1.9.1. Columns: season, week, team, opponent,
player_display_name, prop (receptions or te_rec_yds), line, sportsbook, observed_at_utc, over_odds, under_odds. Refuses started games.


## Correction (added later on December 25)
FanDuel really does post -113/-113 pregame: the screenshots for BUF @ DEN show it on 21 of 24 yardage rows. The archived
-113/-113 prices described in this report as "default" or "not a price test" may therefore be genuine offered prices. They remain
unverified for Weeks 12-13, but the comparisons with the market should be read as probable real-price tests, not dismissed.
Counts and scores are unchanged.
