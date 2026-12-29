"""Refresh pregame-only inputs on top of the audited snapshot: injury reports, rosters and game lines of the target week.
Results, player stats, play-by-play and the models are not touched, and games that had started by the cutoff keep their rows.
Args: RAW_DIR LIVE_DIR PROPS_BOARD [GAME_BOARD]. The game board's FanDuel spread and total replace the feed's for its games."""
import json, sys
from pathlib import Path
import pandas as pd

R, V, B = Path(sys.argv[1]), Path(sys.argv[2]), pd.read_csv(sys.argv[3]); se, wk = int(B.season.iloc[0]), int(B.week.iloc[0]); assert B.season.nunique() == B.week.nunique() == 1
cut = pd.Timestamp(json.loads(Path(Path("config/live_manifest.txt").read_text().strip()).read_text())["training_cutoff"]); rd = lambda d, n: pd.read_parquet(d / f"{n}.parquet"); c = lambda t: {"LAR": "LA"}.get(t, t)
for n in ("injuries", "weekly_rosters"):
    a, b = rd(R, n), rd(V, n); k = lambda x: x.season.eq(se) & x.week.eq(wk); assert list(a.columns) == list(b.columns) and k(b).sum() >= .9 * k(a).sum(), n
    x = pd.concat([a[~k(a)], b[k(b)]], ignore_index=True).astype(a.dtypes.to_dict()); assert (~k(x)).sum() == (~k(a)).sum(); x.to_parquet(R / f"{n}.parquet", index=False); print(n, "week rows", int(k(a).sum()), "->", int(k(b).sum()), "game statuses", int(a[k(a)].report_status.notna().sum()) if n == "injuries" else "", "->" if n == "injuries" else "", int(b[k(b)].report_status.notna().sum()) if n == "injuries" else "")
s, v = rd(R, "schedules"), rd(V, "schedules").set_index("game_id"); kick = pd.to_datetime(s.gameday + " " + s.gametime, errors="coerce").dt.tz_localize("America/New_York").dt.tz_convert("UTC"); g = s.index[s.season.eq(se) & s.week.eq(wk) & kick.ge(cut)]
cols = [q for q in ("spread_line", "total_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name") if q in s]
for i in g:
    assert pd.isna(s.home_score[i])
    for q in cols: s.loc[i, q] = v.loc[s.game_id[i], q]
if len(sys.argv) > 4 and sys.argv[4]:
    for q in pd.read_csv(sys.argv[4]).itertuples():
        i = s.index[s.season.eq(se) & s.week.eq(wk) & s.home_team.eq(c(q.home_team)) & s.away_team.eq(c(q.away_team))]; assert len(i) == 1 and i[0] in g; print(q.away_team, "at", q.home_team, "spread", s.spread_line[i[0]], "->", -q.home_spread, "total", s.total_line[i[0]], "->", q.total_line); s.loc[i[0], ["spread_line", "total_line"]] = [-float(q.home_spread), float(q.total_line)]
s.to_parquet(R / "schedules.parquet", index=False)
