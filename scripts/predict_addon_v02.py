"""Pregame add-on shadow card: receptions and te_rec_yds only. Separate from Top 10, Raw, Official and consensus.

Rule: probability >= .57, edge over de-vigged price >= .04 and positive EV at the offered price -> SHADOW_BET.
Rows without both real prices get a probability but never a SHADOW_BET.
"""
import argparse
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.shadow_v07 import score_board

PROPS = ("receptions", "te_rec_yds")


def price_rows(o, floor=.57, min_edge=.04):
    o = o.copy(); p = o.probability_over; over = p >= .5; num = lambda c: pd.to_numeric(o[c], errors="coerce").where(lambda q: q.abs() >= 100)
    q_o, q_u = num("over_odds"), num("under_odds"); imp = lambda q: np.where(q > 0, 100 / (q + 100), -q / (100 - q)); io, iu = pd.Series(imp(q_o), o.index), pd.Series(imp(q_u), o.index)
    o["pick"] = np.where(p.isna(), "", np.where(over, "OVER", "UNDER")); o["model_probability"] = np.where(over, p, 1 - p); o.loc[p.isna(), "model_probability"] = np.nan
    o["selected_odds"] = np.where(over, q_o, q_u); fair = np.where(over, io, iu) / (io + iu); o["fair_probability"] = fair; o["edge"] = o.model_probability - fair
    dec = np.where(o.selected_odds > 0, 1 + o.selected_odds / 100, 1 + 100 / o.selected_odds.abs()); o["expected_units"] = o.model_probability * dec - 1
    bet = o.model_probability.ge(floor) & o.edge.ge(min_edge) & o.expected_units.gt(0)
    o["status"] = np.select([p.isna(), q_o.isna() | q_u.isna(), bet], ["UNSCORED", "NO_PRICE", "SHADOW_BET"], "PASS"); return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("board"); ap.add_argument("--models", default="models/addon_v02"); ap.add_argument("--out", required=True); a = ap.parse_args()
    assert sklearn.__version__ == "1.9.1" and not Path(a.out).exists(); b = pd.read_csv(a.board); b = b[b.prop.isin(PROPS)].reset_index(drop=True); assert len(b), "no receptions or te_rec_yds rows"
    assert b.sportsbook.eq("FanDuel").all(), "FanDuel lines only"; assert (b.line % 1 == .5).all(), "half-point lines only"
    assert not b.duplicated(["season", "week", "team", "player_display_name", "prop", "line"]).any(), "duplicate rows"
    d = load_raw(); now = pd.Timestamp.now(tz="UTC"); s = d["schedules"]; s = s[s.game_type == "REG"].copy(); s["k"] = pd.to_datetime(s.gameday + " " + s.gametime).dt.tz_localize("America/New_York")
    for t in ("home_team", "away_team"): s[t] = s[t].replace({"LA": "LAR"})
    g = pd.concat([s[["season", "week", x, y, "k"]].set_axis(["season", "week", "t", "opp", "k"], axis=1) for x, y in (("home_team", "away_team"), ("away_team", "home_team"))])
    z = b.assign(t=b.team.replace({"LA": "LAR"})).merge(g, on=["season", "week", "t"], how="left", validate="many_to_one")
    assert z.k.notna().all() and (z.k > now).all(), "every row must be for a game that has not kicked off"
    assert z.opp.eq(z.opponent.replace({"LA": "LAR"})).all(), "opponent does not match the schedule"
    o = score_board(b, {p: joblib.load(Path(a.models) / f"{p}.joblib") for p in PROPS}, d).rename(columns={"v07_point": "model_point", "v07_low_usage_probability": "low_usage_probability", "v07_probability_over": "probability_over", "v07_note": "note"})
    te = o.prop.eq("te_rec_yds") & o.player_id.notna(); ps = d["player_stats"].sort_values(["season", "week"]).drop_duplicates("player_id", keep="last").set_index("player_id").position
    assert o[te].player_id.map(ps).dropna().eq("TE").all(), "te_rec_yds row for a non-TE"
    o = price_rows(o); o["model_version"] = "0.2.0-addon-shadow"; o["scored_at_utc"] = now.isoformat(); o["kickoff_utc"] = z.k.dt.tz_convert("UTC").astype(str); o = o.sort_values("model_probability", ascending=False)
    o.to_csv(a.out, index=False); print(o[["player_display_name", "team", "prop", "line", "model_point", "pick", "model_probability", "selected_odds", "fair_probability", "edge", "expected_units", "status", "note"]].round(3).to_string(index=False))


if __name__ == "__main__": main()
