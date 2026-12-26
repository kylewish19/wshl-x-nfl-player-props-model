# Christmas postgame review (Week 16, BUF 24 DEN 20, SEA 20 LAR 13)

Grades: grading/2026_w16_christmas/. Lock hashes and pregame timestamps verified. GB@CHI had no pregame board, so no picks.
**Official record: 14-14 becomes 18-16.** Christmas 4-2, +1.54u at one unit and recorded prices.

| Card | BUF@DEN | LAR@SEA | Total | Units |
|---|---|---|---|---:|
| Official | 4-0 | 0-2 | 4-2 | +1.54 |
| Top 10 | 5-5 | 2-8 | 7-13 | -6.75 |
| Raw bet | 9-7 | 2-10 | 11-17 | -7.21 |
| Strict consensus | 6-4 | 2-7 | 8-11 | -3.86 |
| v0.7 on its 26 rows (v0.3 on the same: 12-14) | | | 6-20 | -14.69 |
| Add-on shadow bets | 4-5 | 5-4 | 9-9 | -3.03 |
| Game shadow bets | 1-0 | 1-1 | 2-1 | +0.49 |
| No sweat legs / parlays | | | 12-0 / 3-0 | no prices recorded |

- Context rules blocked 20 raw picks that went 5-15 (-10.52u). The recent-form check alone: 2 losers and 1 winner (Allen U41.5) removed.
- Agreement with v0.5 blocked two winners (Allen O236.5 passing, Harvey O33.5 receiving).
- Half sacks: Que Robinson and Justin Strnad had 0.5 each, counted as wins under the model convention. Both were passes.
- Brier: v0.3 .3123 and v0.7 .2866 on 26 shared rows (a coin flip is .2500); add-on .2523 against .2257 for the prices on 36 rows.

## Main finding: v0.3 adds nothing to FanDuel's price so far (reports/2026_12_26_live_line_calibration.json)
All six archived live drafts since Thanksgiving, 222 non-sack rows: raw bets 67-81, -21.72u, claimed 68.4%, hit 45.3%.
Brier .2869 against .2498 for the prices. Best weight on the model against the price is -0.18 (95% -0.51 to 0.18), so zero:
the data say to trust the price only. Higher claimed confidence did not separate winners: 57-72% rows went 45-61, 72%+ rows 22-20.
Prices for Weeks 12-13 are unverified; -113/-113 is common on real boards. Rows within a slate are correlated.

## Matchup test (pre-registered, reports/2026_12_26_matchup_results.json)
- RB rushing, defense term (M1): Brier .22274 to .22174, better in all three folds, 95% -.0019 to -.0001. Passes the rule, but tiny:
  it moves lead-back projections against Seattle by about 2-3 yards. It would not have flipped Corum Over 73.5.
- Receiving and TE yards: no reliable gain. Star term (M2): fails, worse in 2026 weeks 1-11.
- Seattle finished 15 of 15 lead backs under 73.5 (Corum 56). Across 2024-2026 the v0.7 recipe was already calibrated
  against top-5 run defenses (36.8% predicted Over, 36.2% actual). Matchup is not the main problem; confidence is.

## Data
228 of 228 completed games; 456 team-weeks in all four core sources, no missing or extra rows, no score mismatches, no revised
earlier stat rows. Audit: grading/2026_12_26_data_audit/.

## Next, in order
1. Pre-register a price-anchored probability: start from the de-vigged FanDuel price and let each model move it only as far as
   graded live rows justify. Judge it on new slates only.
2. Freeze the RB defense term as v0.7.1 beside v0.7.
3. Refit all models on fixed specs once Week 16 is complete. Not needed before Sunday: no Sunday team has played since the last fit.
4. Keep logging no sweat legs with real FanDuel prices; without prices the 12-0 says nothing about profit.
