# Price-based leg chances: result (December 26, 2026)

681 lower numbers on 285 graded props, each scored from earlier weeks only (reports/2026_12_26_ladder_results.json).

| | Model (Christmas method) | FanDuel main line + our error shape | Average of both |
|---|---:|---:|---:|
| Brier | .1514 | **.1442** | .1457 |
| Log loss | .4804 | **.4579** | .4627 |
| Yards, Brier | .1665 | **.1586** | .1603 |
| Receptions, Brier | .1100 | **.1048** | .1056 |
| Rated 85%+: stated / hit | 91.4 / 89.7 | 91.8 / 90.7 | 91.5 / 91.0 |

The price-based chance passes every pre-registered rule and is used for no sweat legs from today. Limits:
- The 95% interval on the Brier gain is -.0165 to +.0021, so it is likely better, not proven.
- RB rushing alone was not better (.1710 against .1694).
- Legs rated 95%+ hit 93.7% (79 legs), so treat anything above 95% as about 94%.
- QB passing legs still use v0.3 and were not part of this test.
It captures stars better: Smith-Njigba's projection moves from 83 to 108 yards with the price.

Tools: scripts/build_pick_chart.py uses it for steady numbers; scripts/price_alt_lines.py checks FanDuel's alternate prices.
Chart builds now read only weeks before the slate and blank postgame weather. Dry-run legs from Christmas are not records.
