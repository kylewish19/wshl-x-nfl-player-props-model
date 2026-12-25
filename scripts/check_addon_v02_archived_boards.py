"""Diagnostic: add-on v0.2 at archived FanDuel lines, each week scored by a fit on strictly earlier weeks.
Hindsight check. Creates no picks and does not enter any card or ledger."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.shadow_v07 import score_board, snap_history, train_shadow

cache, out = Path(sys.argv[1]), Path(sys.argv[2]); add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]
cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); cfg["models"] = {**cfg["models"], **add}
A, B = (pd.read_parquet(cache / f"{x}.parquet") for x in "AB"); d = load_raw(); sn = snap_history(d["snap_counts"], d["weekly_rosters"])
L = Path("inputs/live"); fr = []
for f, wk, opp in [("2026_w2_nyg_lar_addon_props", 2, {"NYG": "LAR", "LAR": "NYG"}), ("2026_w3_atl_gb_addon_props", 3, {"ATL": "GB", "GB": "ATL"}), ("2026_w12_thanksgiving_props_board", 12, None),
                   ("2026_w12_mnf_props_board", 12, None), ("2026_w13_tnf_props_board", 13, None), ("2026_w13_sunday_early_props_board", 13, None)]:
    x = pd.read_csv(L / f"{f}.csv").assign(season=2026, week=wk, source=f); x = x[x.prop.isin(add)]
    if opp: x["opponent"] = x.team.map(opp)
    fr.append(x)
b = pd.concat(fr, ignore_index=True); parts = []
for wk, x in b.groupby("week"):
    parts.append(score_board(x, {p: train_shadow(p, cfg, add[p], A, B, sn, d["injuries"], (2026, wk)) for p in add}, d))
o = pd.concat(parts, ignore_index=True)
ps = d["player_stats"]; ps = ps[(ps.season == 2026) & (ps.season_type == "REG")].set_index(["week", "player_id"]); B2 = B[(B.season == 2026) & (B.participation_zero == 1)].set_index(["week", "player_id"])
col = {"receptions": "receptions", "te_rec_yds": "receiving_yards"}
o["actual"] = [float(ps.loc[k, col[p]]) if k in ps.index else 0.0 if k in B2.index else np.nan for k, p in zip(zip(o.week, o.player_id), o.prop)]
im = lambda q: np.where(q > 0, 100 / (q + 100), -q / (100 - q)); io, iu = im(o.over_odds), im(o.under_odds); o["market_probability_over"] = io / (io + iu)
o["default_price"] = o.over_odds.eq(-113) & o.under_odds.eq(-113)
o[["source", "season", "week", "team", "opponent", "player_id", "player_display_name", "prop", "line", "over_odds", "under_odds", "default_price", "v07_point", "v07_low_usage_probability",
   "v07_probability_over", "market_probability_over", "v07_note", "actual"]].rename(columns=lambda c: c.replace("v07_", "addon_v02_")).to_csv(out, index=False)
print(pd.crosstab([o.source, o.prop], o.v07_note.replace("", "scored")).to_string()); s = o[o.v07_probability_over.notna()]; print("no participation (void):", s[s.actual.isna()].player_display_name.tolist()); s = s[s.actual.notna()].copy()
s["y"] = (s.actual > s.line).astype(int)
def show(x, l):
    p, m = x.v07_probability_over, x.market_probability_over; over = p >= .5; side = np.where(over, p, 1 - p); fair = np.where(over, m, 1 - m); odds = np.where(over, x.over_odds, x.under_odds)
    win = np.where(over, x.y, 1 - x.y); pay = np.where(odds > 0, odds / 100, 100 / np.abs(odds)); k = (side >= .57) & (side - fair >= .04); u = np.where(win == 1, pay, -1.)
    diff = (p - x.y) ** 2 - (m - x.y) ** 2; g = pd.DataFrame({"d": diff, "g": x.week.astype(str) + x.player_id}).groupby("g").d.agg(["sum", "count"]).to_numpy(); i = np.random.default_rng(42).integers(0, len(g), (4000, len(g))); ci = np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [.025, .975])
    print(f"{l}: n {len(x)}  Brier model {((p-x.y)**2).mean():.4f} market {((m-x.y)**2).mean():.4f} diff CI [{ci[0]:.4f},{ci[1]:.4f}]  mean P over {p.mean():.3f} mkt {m.mean():.3f} actual {x.y.mean():.3f}")
    print(f"    all sides {win.sum()}-{(1-win).sum()} {u.sum():+.2f}u | BET-rule {win[k].sum()}-{(1-win[k]).sum()} {u[k].sum():+.2f}u claimed {side[k].mean() if k.any() else 0:.3f} overs {int((over&k).sum())}")
r = s[~s.default_price]; show(r[r.prop.eq("receptions")], "receptions, real prices")
for src, x in r[r.prop.eq("receptions")].groupby("source"): show(x, "  " + src)
show(s[s.prop.eq("te_rec_yds")], "TE yards (mostly default -113)"); print("TE rows with real prices", int((~s.default_price & s.prop.eq("te_rec_yds")).sum()))
