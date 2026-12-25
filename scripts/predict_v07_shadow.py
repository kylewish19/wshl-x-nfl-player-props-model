"""Pregame v0.7 shadow probabilities for a FanDuel prop board. Output is a comparison file, never a card."""
import argparse
from pathlib import Path
import joblib, pandas as pd, sklearn
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.shadow_v07 import score_board

ap = argparse.ArgumentParser(); ap.add_argument("board"); ap.add_argument("--models", default="models/shadow_v07"); ap.add_argument("--out", required=True)
a = ap.parse_args(); assert sklearn.__version__ == "1.9.1" and not Path(a.out).exists()
b = pd.read_csv(a.board); d = load_raw(); now = pd.Timestamp.now(tz="UTC")
s = d["schedules"]; s = s[s.game_type == "REG"].copy(); s["k"] = pd.to_datetime(s.gameday + " " + s.gametime).dt.tz_localize("America/New_York")
for t in ("home_team", "away_team"): s[t] = s[t].replace({"LA": "LAR"})
g = pd.concat([s[["season", "week", c, "k"]].rename(columns={c: "t"}) for c in ("home_team", "away_team")])
k = b.assign(t=b.team.replace({"LA": "LAR"})).merge(g, on=["season", "week", "t"], how="left", validate="many_to_one").k
assert k.notna().all() and (k > now).all(), "every row must be for a game that has not kicked off"
o = score_board(b, {p: joblib.load(Path(a.models) / f"{p}.joblib") for p in ("rec_yds", "rb_rush_yds")}, d)
o["v07_version"] = "0.7.0-participation-shadow"; o["v07_scored_at_utc"] = now.isoformat(); o.to_csv(a.out, index=False); print(o.v07_note.replace("", "scored").value_counts())
