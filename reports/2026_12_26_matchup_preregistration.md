# Matchup adjustment test: pre-registration (December 26, 2026, before scoring)

Prompted by Corum at Seattle: the frozen models see only recent yards allowed and barely move for an elite defense.
Research only. No champion, shadow, threshold or record changes.

Base: C3 (v0.7 recipe). Second stage fitted only on each fold's out-of-fold calibration rows (usage minimums applied),
least squares without intercept, then residuals and neighbours are recomputed on the adjusted projection.
- M1 (defense): point + b1*point*(opponent yards per game ratio - 1) + b2*point*(opponent yards per attempt ratio - 1).
  Ratios: season to date before the game, to the player's position group, shrunk with 4 league-average games, over league average.
- M2 (defense + star term): M1 + b3*(player's season-to-date average - point).

Markets: rb_rush_yds, rec_yds (WR/RB/FB), te_rec_yds. Same population, lines and folds as v0.7: 2024, 2025, 2026 weeks 1-11.
Rule: a candidate replaces C3 as the shadow only if Brier beats C3 in all three folds and the game-clustered 95% interval is
below zero. Weeks 12-16 were already used once for C3, so they are reported as a check, not a clean holdout.
Also reported: calibration against the five toughest and five softest defenses, and for the top tenth of projections.
