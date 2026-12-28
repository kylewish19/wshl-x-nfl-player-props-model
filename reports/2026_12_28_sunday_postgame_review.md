# Week 16 Sunday review: nine games

Grades: `grading/2026_w16_sunday/`. Stats: nflverse, all nine finals and 31 players checked against a separate box score feed. Locked files were hash-checked and not changed.

| Card (kept separate) | Record | Units |
|---|---|---|
| Official Value (51 locked picks and 3 pregame supplements) | 28-26 | -1.94 |
| Top 10 (probability only) | 49-41 | +1.90 |
| Raw bets | 58-52 | -1.26 |
| Strict consensus | 44-37 | +2.01 |
| v0.5 | 65-69 | -11.40 |
| v0.7 | 56-53 | -3.44 |
| Add-on shadow bets | 34-29 | -2.42 |
| Game shadow bets | 6-9 | -4.74 |
| No-sweat numbers | 19-1 | mostly not offered |
| Parlays, multiplied prices (lower numbers 4-0, main line or higher 0-3) | 4-3 | see parlay_grades.csv |

Official record: 24-20 before, 52-46 now.

## Findings
1. Official unders went 21-11, official overs 7-15. Sunday was an under day: 41.4% of 285 graded lines went over. Before Sunday it was 47.8% of 418. Betting every under in the ledger returns +1.7% a line, 95% range -6.9% to +10.7%, so this is not an edge.
2. Receiver yards were the problem: official 7-14 (7-15 with the supplement). Running back rushing yards went 11-4.
3. NE at NYJ and JAX at DAL went 3-11 on the locked cards. New England was shut out on 14 passes, so three Patriots receiver overs lost together. Picks from one passing game are close to one bet.
4. When v0.7 took the other side of an official pick, the pick went 1-5 Sunday and 3-5 in Week 16. When it agreed: 17-13 and 24-18. Small, noticed after the fact.
5. Confidence still does not mean much. Official picks at 70% or more went 7-8. Raw picks from 70% to 75% are 4-23 in Week 16, but raw picks above 75% are 23-13. That is noise or a miscalibrated middle, not a rule.
6. The prewritten rules did not help Sunday: blocked raw bets went 32-26. Week 16 total for blocked bets is 41-51.
7. Lower alternate lines at or below the main line: 676 numbers, said 71.6%, hit 68.0%. At 80% or more: 176 numbers, said 85.6%, hit 79.0%. With Saturday, 213 numbers at 80% or more said 85.5% and hit 78.4%. Buying all of them lost 11.8% a leg.
8. A soft matchup did not help Sunday. Alternates against top 10 soft defenses hit 60.9%, middle 78.9%, tough 56.2%. Owner's method, one number per player: 6-3, -2.12.
9. The price still beats every model. Ledger is 703 rows. The refit moved two weights from 0 to 0.02 and 0.03, with no gain in the forward test, so the frozen anchor stays in use.
10. Chris Rodriguez Jr. had 1 carry and Ryan Flournoy had 2 targets. Rodriguez had 4 carries the week before in a three-way split. The under 5 carries check uses the last three games and did not catch him.

## Pre-registered before any new game
Tracking only, starting with the next slate. No card, model or threshold changes.
- A: official picks split by whether v0.7 takes the same side. Review after 60 graded picks with a v0.7 view.
- B: alternate chances lowered by 0.18 on the logit scale (fit on Saturday and Sunday, 806 numbers), compared with the current chances by Brier score. Review after 400 numbers from new games.
- C: rushing overs where the back had under 5 carries in his latest game while sharing with two or more backs. Record only.
