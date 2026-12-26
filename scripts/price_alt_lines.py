"""Which alternate-line legs beat the fair price? Args: slate alt_board.csv chart.pkl out.csv
alt_board.csv: team, player_display_name (board spelling), prop, n (the "n+" number), over_odds (FanDuel), observed_at_utc.
Tracking list only. Needs the player's main line on the locked board."""
import pickle, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.ladder import PRICED, ladder_chance
from wshlx_nfl_props.shadow_v07 import score_board

slate, f, pk, out = sys.argv[1:5]; assert not Path(out).exists(); x = pickle.load(open(pk, "rb"))[0]; x = x[x.slate.eq(slate) & x.prop.isin(PRICED)]; assert not x.duplicated(["board_name", "prop"]).any()
a = pd.read_csv(f); a = a[a.over_odds.abs() >= 100]; m = a.merge(x[["board_name", "prop", "season", "week", "opponent", "line", "over_odds", "under_odds", "last10", "def_rank", "kickoff_utc"]].rename(columns={"over_odds": "main_over", "under_odds": "main_under", "line": "main_line"}), left_on=["player_display_name", "prop"], right_on=["board_name", "prop"], how="left", validate="many_to_one")
mods = {p: joblib.load(f"models/{'addon_v02' if p in ('receptions', 'te_rec_yds') else 'shadow_v07'}/{p}.joblib") for p in PRICED}; ok = m.main_line.notna(); b = m[ok].drop_duplicates(["player_display_name", "prop"]).assign(line=lambda z: z.main_line); hz = score_board(b[["season", "week", "team", "opponent", "player_display_name", "prop", "line"]], mods, load_raw()).set_index(["player_display_name", "prop"]).v07_low_usage_probability
m["chance"] = [ladder_chance(mods[r.prop], hz.get((r.player_display_name, r.prop), np.nan), r.main_line, r.main_over, r.main_under, [r.n])[0] if o else np.nan for r, o in zip(m.itertuples(), ok)]
m["hits"] = [sum(v >= r.n for v in r.last10) if isinstance(r.last10, list) else np.nan for r in m.itertuples()]; m["games"] = [len(r.last10) if isinstance(r.last10, list) else np.nan for r in m.itertuples()]
dec = np.where(m.over_odds > 0, 1 + m.over_odds / 100, 1 + 100 / m.over_odds.abs()); m["needs"] = 1 / dec; m["edge"] = m.chance - m.needs; m["expected_units"] = m.chance * dec - 1; c = m.chance; m["fair_price"] = np.where(c >= .5, -100 * c / (1 - c), 100 * (1 - c) / c)
m["verdict"] = np.select([c.isna(), m.expected_units.ge(.02), m.expected_units.gt(0)], ["No main line", "Better than fair", "About fair"], "Pass"); m = m.drop(columns=["board_name"]).sort_values("expected_units", ascending=False); m.to_csv(out, index=False); print(m[["player_display_name", "prop", "n", "over_odds", "hits", "games", "chance", "needs", "fair_price", "expected_units", "verdict"]].round(3).to_string(index=False))
