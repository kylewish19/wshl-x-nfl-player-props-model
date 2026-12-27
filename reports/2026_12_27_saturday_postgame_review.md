# Week 16 Saturday review: CIN 41, IND 23 and WAS 17, MIN 10

Grades: `grading/2026_w16_saturday/`. Stats: nflverse, with 28 players checked against a separate box score feed. Locked files were hash-checked and not changed.

| Card (kept separate) | Record | Units |
|---|---|---|
| Official Value (9 locked picks and 1 pregame supplement) | 6-4 | +1.31 |
| Top 10 (probability only) | 9-11 | -3.87 |
| Raw bets | 11-14 | -4.68 |
| Strict consensus | 6-12 | -6.69 |
| v0.5 | 14-17-1 | -3.76 |
| v0.7 | 7-12-1 | -5.81 |
| Add-on shadow bets | 3-4-1 void | -1.31 |
| Game shadow bets | 0-2 | -2.00 |
| No-sweat numbers (none offered at FanDuel) | 5-3 | no prices |

Official record: 18-16 before, 24-20 now. Chase Brown rows are void (inactive). Stefon Diggs over 40.5 was on a confirmed-active hold that nobody cleared before kickoff, so it is not an official pick. It is graded only as a raw bet, a loss.

## Findings
1. Over the four Week 16 slates with picks, official picks went 10-6 (+2.85, Burrow's supplement included). Raw bets the prewritten rules kept off the card went 9-25 (-17.39), and three more that failed the model agreement rule went 3-0. Sixteen picks is still a small sample.
2. Higher claims did worse. Champion picks at 70% or more hit 5 of 20 across these slates; picks at 55% to 60% hit 13 of 20.
3. The price stays ahead of the models. Ledger is now 418 rows; the refit weights are still 0 for every group.
4. Lower alternate lines: 150 numbers at or below the main line, said 69%, hit 64%. At 80% or more: 37 numbers, said 85%, hit 76%. All nine misses at that level came from four players: Chase, Higgins, Taylor and Diggs.
5. The no-sweat numbers went 5-3 after 12-0 on Christmas. All three misses were Burrow and Higgins, in one game with a late scratch at running back and an 18-point win: Burrow threw 23 passes. Legs from one passing game are one bet, not three.
6. Soft matchup, last ten and lower number (owner's method, tracked, not a card): 6-0. The tough-matchup numbers went 8-4. Too few to conclude anything.

## Process fixes
- The main run used injury reports and game lines from the December 25 snapshot. Sunday teams had no game statuses in it. `overlay_pregame_inputs.py` now refreshes injuries, rosters and game lines for the target week only; every other row is checked to be unchanged. Models and specs did not change.
- `grade_live_slate.py` now grades supplements, no-sweat legs and alternate lines for any slate. Christmas grades were reproduced byte for byte.
- `append_live_ledger.py` adds graded slates to the price ledger without touching old rows.
