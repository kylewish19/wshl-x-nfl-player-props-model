# Price-based chances for lower numbers (no sweat legs): pre-registration (December 26, 2026)

Question: is P(reaches a lower number) more accurate when the projection is moved so the chance of going over the main line
equals FanDuel's de-vigged price, keeping the model's own error shape (400 nearest projections, low-usage weighting)?
- MODEL: chance used on Christmas.
- PRICE: same shape, projection solved so P(over main line) = fair price.
- BLEND: average of the two on the logit scale.

Rows: ledger rows for receiving yards, RB rushing yards, TE yards and receptions, each scored by a fit on earlier weeks only.
Lower numbers: 25%, 40%, 55% and 70% of the main line, rounded down to 5 yards (minimum 5) or whole catches (minimum 1);
duplicates and numbers at or above the main line dropped.
Rule: PRICE or BLEND becomes the leg chance if it has lower Brier and lower log loss than MODEL overall, lower Brier in both
yards and receptions, and legs it rates 85%+ hit within 5 points of their stated chance. Lowest Brier wins if both pass.
Otherwise MODEL stays. Interval: 95%, resampling player-games. Locked Christmas legs and grades do not change.
These boards have been graded before, so this is a check on known games; the real test is tonight's legs onward.
