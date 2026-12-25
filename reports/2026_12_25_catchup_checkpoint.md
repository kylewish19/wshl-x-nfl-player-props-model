# WSHL_X NFL Player Props — Dec 25, 2026 catch-up checkpoint

## Scope and immutable history
- Previous verified pregame data: Dec 6, 2026 16:08 UTC, 180 completed games; archived Sunday early drafts at commit ac8703272879207600b5284a4599a9d3f95a7b82.
- New cutoff: Dec 25 05:00 UTC (midnight Eastern), 225 final games, 45 newly imported: week 13 +13, week 14 +15, week 15 +16, week 16 +1.
- 2021–2026 data loader retained. Core coverage: 450 team-weeks in player, team, snap, PBP sources; no missing or extra team-weeks/game IDs; all PBP score checks passed. All 14 upstream source tables downloaded. 2026 raw snapshot artifact 17857975459, expires 2027-03-25; catchup run 51809116805 and reports artifact 17857182649.
- No missed slate was turned into a hindsight pick; no official locked picks added or changed. Draft results are diagnostic only. Recorded odds include unverified/default prices; units hypothetical one unit per row. For sacks, historical model convention positive fractional sacks count; actual sportsbook settlement was not established.

## Dec 6 final diagnostic accounting
Original grades and supplements are preserved separately in grading/2026_12_25_catchup/. Use the supplemental row where available, not a double count.
| Card | W | L | Unresolved | Approx units |
|---|---:|---:|---:|---:|
| v0.3 all | 56 | 62 | 1 | +7.15 |
| v0.3 raw | 27 | 29 | 0 | -5.42 |
| Top 10 | 5 | 5 | 0 | -0.58 |
| Strict consensus | 19 | 22 | 0 | -5.19 |
| Raw nonconsensus | 8 | 7 | 0 | -0.23 |
| Matched v0.3 | 37 | 30 | 0 | +2.86 |
| Matched v0.5 | 30 | 37 | 0 | -10.39 |
| Game shadow raw | 9 | 5 | 0 | +3.28 |
| Game shadow all directions (not a card) | 12 | 9 | 0 | +1.41 |

Raw v0.3 revised by prop: QB passing TD 2-1 +0.34u; QB passing yards 2-4 -2.23u; QB rushing 3-3 -0.29u; RB rushing 7-5 +1.19u; receiving yards 13-16 -4.44u; no sack picks qualified.
Raw game shadow: ML 4-2 +1.77u; spread 2-1 +0.79u; total 3-2 +0.73u.
Prior 12 unresolved diagnostic results all resolved using original draft, GSIS identity, player stats/snaps/PBP. Week 13 early John Franklin-Myers sack PASS remains unresolved (participation not confirmed); no inference of loss or official record impact. Supplemental workflow run 51809531774.
Note: initial CSV summaries precede supplementary adjudication; the revised accounting above supersedes those aggregates without mutating original rows.

## Learning and next steps
- Matched common market comparisons favor v0.3 on this slate, not enough to promote or discard a model.
- Workload audit confirmed pronounced actual-versus-prior-three usage changes: Sanders attempts 21 vs 11.33; Jeudy targets 2 vs 5.33; White 0 carries vs 5; Bijan Robinson 11 targets vs 4.67; Pollard 37 carries vs 16.67; Daniels 4 attempts vs 32.67. Lawrence passing 38 attempts vs 37.67 but 149 yards vs prior 303.67, suggesting efficiency rather than volume in that miss. These are diagnostic not claims that future usage could have been known.
- Prioritize leakage-safe workload distributions, starter/role changes, low-opportunity probability, efficiency tail, reliability/calibration by market, and comparison of raw vs consensus. No threshold or specification change based only on this one slate.
- Existing v0.3 champion, v0.5 shadow and game markets shadow remain unchanged. Prior Dec 6 artifacts 15997135643, 15997271578, 15996702475 are available until March 6, 2027.
- First Dec 25 refit run 51809531774 observed original game model scikit-learn 1.9.1 vs runner 1.10.0 incompatibility. Retrying with exact 1.9.1 in run 51809764106; use pinned refit artifacts only after successful job verification. No change to estimator specs. Before new live inference pin compatible dependency and check actual FanDuel lines; no invented odds or prospective credit.

## Verified final refit results
All three scikit-learn 1.9.1 jobs succeeded in workflow 51809764106. Use these artifacts for subsequent manual projections, not the failed unpinned job:
- v0.3 champion: 17858153140 (six frozen specifications verified; latest season 2026, week 16 for each; QB markets 3,401 training rows each, RB rushing 8,601, receiving 21,531, sacks 30,441).
- v0.5 challenger: 17858535716 (three frozen volume/efficiency specifications, original historical residual counts preserved; week 16).
- game markets shadow: 17857733018 (five frozen estimators, 1,584 score training games, 1,578 non-tie win training games; 15 remaining week 16 games; 99.67% future lag coverage and serialized inference passed for all five).
- Artifacts expire March 25, 2027. CI test job 51809764190 passed. Raw snapshot and prior records preserved. No promotion, no new picks, no changes to frozen algorithm selection or official records.
