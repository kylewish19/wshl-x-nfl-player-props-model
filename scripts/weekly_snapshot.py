"""Audit the fresh stats against every finished 2026 game, then save the 2026 rows as a fixed snapshot. Args: CUTOFF_UTC COMPLETED_GAMES OUTDIR.
Stops if any finished game is missing or a play-by-play score does not match the final."""
import json, sys
from pathlib import Path
import pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.enrichment import _clean_team as ct

cut, want, out = pd.Timestamp(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=False); d = load_raw()
s = d["schedules"]; r = s[s.season.eq(2026) & s.game_type.eq("REG")].copy(); r["k"] = pd.to_datetime(r.gameday + " " + r.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
f = r[r.k < cut]; assert len(f) == want and f.home_score.notna().all() and f.away_score.notna().all(), (len(f), want); assert r[r.k >= cut].home_score.isna().all(), "a later game already has a score"
keys = {(int(w), ct(t)) for w, h, a in zip(f.week, f.home_team, f.away_team) for t in (h, a)}
for n in ("player_stats", "team_stats", "snap_counts"):
    x = d[n]; x = x[x.season.eq(2026)]; got = {(int(w), ct(t)) for w, t in zip(x.week, x.team)}; assert got == keys, (n, sorted(keys ^ got)[:6])
p = d["pbp"]; p = p[p.season.eq(2026)]; assert set(p.game_id.astype(str)) == set(f.game_id.astype(str)); q = p.groupby("game_id")[["total_home_score", "total_away_score"]].max(); j = f.set_index("game_id")[["home_score", "away_score"]].join(q); assert (j.home_score.eq(j.total_home_score) & j.away_score.eq(j.total_away_score)).all()
T = {}
for g in sorted(Path("data/raw").glob("*.parquet")):
    x = pd.read_parquet(g)
    if "season" not in x: continue
    y = x[x.season.eq(2026)]
    if len(y): T[g.stem] = dict(rows=len(x), rows_2026=len(y), columns=x.shape[1]); y.to_parquet(out / g.name, index=False)
a = dict(cutoff_utc=cut.isoformat(), completed_games=len(f), latest_week=int(f.week.max()), team_weeks=len(keys), pbp_scores_match=True, source_tables=T, core_pass=True)
(out / "data_audit.json").write_text(json.dumps(a, indent=1)); print("BEGIN_audit"); print(json.dumps(a)); print("END_audit")
