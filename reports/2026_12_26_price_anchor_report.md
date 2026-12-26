# Price-anchored shadow v0.1: first fit (December 26, 2026)

Every main-market prop we have scored at a recorded FanDuel line: 362 rows, 8 slates (grading/live_line_ledger/ledger.csv).
Brier, lower is better:

| Group | Rows | FanDuel price | Our model | Weight earned | Raw weight, 95% range |
|---|---:|---:|---:|---:|---|
| QB props (v0.3) | 67 | .2485 | .2911 | 0 | -1.46 to 0.33 |
| Receiving and RB rushing yards (v0.7) | 137 | .2504 | .2640 | 0 | -0.92 to 0.68 |
| Receptions and TE yards (add-on) | 158 | .2373 | .2542 | 0 | -0.69 to 0.68 |

No group has earned any weight, so the anchored card equals FanDuel's fair price and has no bets. The fitter recovers known
weights in simulation. A model worth half weight would be stuck at zero 9-15% of the time at these sample sizes, one worth a
quarter 23-39%, so small real edges are still possible but unproven. Weeks 2-13 prices are unverified and 233 rows were scored later.

Card, lock and grade scripts now carry the anchored shadow. Christmas re-grade reproduced every saved file. No official rule changed.
Refit weights only after a graded slate: add rows to the ledger, then `python scripts/price_anchor.py fit ...`.
