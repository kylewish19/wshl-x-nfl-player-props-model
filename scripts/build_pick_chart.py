"""Chart data for reviewed slates: last 10 games, defense rank vs position, steady numbers and no-sweat legs.
Reads locked drafts; never changes them. Args: cache_dir qb_model_root out.pkl slate [slate ...]"""
import os, pickle, sys, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.features import normalize_player_stats
from wshlx_nfl_props.predict import build_prop_rows
from wshlx_nfl_props.models import load_model
from wshlx_nfl_props.ladder import ladder_chance
from wshlx_nfl_props.shadow_v07 import score_board

warnings.filterwarnings("ignore"); C, QB, OUT, SL = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
STAT = dict(qb_pass_yds="passing_yards", qb_pass_tds="passing_tds", qb_rush_yds="rushing_yards", rb_rush_yds="rushing_yards", rec_yds="receiving_yards", te_rec_yds="receiving_yards", receptions="receptions")
STEP = {"rec_yds": (5, 10), "te_rec_yds": (5, 10), "rb_rush_yds": (5, 10), "qb_pass_yds": (25, 125), "receptions": (1, 2), "qb_pass_tds": (1, 1)}  # qb_rush_yds failed the leg test
GRP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}; DEFSTAT = {**STAT}
d = load_raw(); B = pd.read_parquet(C / "B.parquet"); cur = B[(B.season == 2026) & B.position.isin(GRP)].copy(); cur["receptions"] = cur.receptions.fillna(0); cur["grp"] = cur.position.map(GRP)
sc = d["schedules"].copy(); d["schedules"] = sc
for s in SL:  # pregame lines come from the captured board; set CHART_SNAPSHOT_LINES=1 (with the snapshot's data) when the locked run used older lines
    g = pd.read_csv(f"inputs/live/{s}_game_board.csv").iloc[0]; k = sc.season.eq(g.season) & sc.week.eq(g.week) & sc.home_team.eq(g.home_team) & sc.game_type.eq("REG"); assert k.sum() == 1
    if not os.environ.get("CHART_SNAPSHOT_LINES"): sc.loc[k, "spread_line"], sc.loc[k, "total_line"] = -float(g.home_spread), float(g.total_line)
    sc.loc[k, ["temp", "wind"]] = np.nan  # filled in only after a game, so never available pregame
rows = []
for s in SL:
    D = Path("predictions/locked"); p = pd.read_csv(D / f"{s}_context_review.csv"); m = pd.read_csv(Path("predictions/drafts") / s / "predictions.csv"); a = pd.read_csv(D / f"{s}_addon_shadow_card.csv"); v = pd.read_csv(D / f"{s}_v07_shadow.csv"); off = pd.read_csv(D / f"{s}_official_card.csv")
    m = m.merge(v[["player_id", "prop", "v07_probability_over"]], on=["player_id", "prop"], how="left").merge(p[["player_display_name", "prop", "line", "context_ok", "context_reason"]], on=["player_display_name", "prop", "line"], how="left")
    m["official"] = [(n, q, l) in set(zip(off.player_display_name, off.prop, off.line)) for n, q, l in zip(m.player_display_name, m.prop, m.line)]
    a = a[a.probability_over.notna()].assign(board_name=lambda q: q.player_display_name, v07_probability_over=np.nan, official=False, context_ok=np.nan, context_reason="")
    c = ["season", "week", "team", "opponent", "player_id", "board_name", "prop", "line", "over_odds", "under_odds", "yes_odds", "away_team", "home_team", "kickoff_utc", "model_point", "pick", "model_probability", "status", "v07_probability_over", "official", "context_ok", "context_reason"]
    # players the main run refused (such as a shared name) still get last-10 data and alternate pricing from the v0.7 shadow
    w = v[v.v07_probability_over.notna()]; w = w[[(i, q) not in set(zip(m.player_id, m.prop)) for i, q in zip(w.player_id, w.prop)]]
    w = w.assign(board_name=w.player_display_name, kickoff_utc=m.kickoff_utc.iloc[0], model_point=w.v07_point, pick=np.where(w.v07_probability_over >= .5, "OVER", "UNDER"), model_probability=np.maximum(w.v07_probability_over, 1 - w.v07_probability_over), status="", official=False, context_ok=np.nan, context_reason="v0.7 only")
    rows.append(pd.concat([m[c], a[c], w.reindex(columns=c)], ignore_index=True).assign(slate=s))
x = pd.concat(rows, ignore_index=True); cur = cur[cur.week < x.week.min()]
allp = cur.groupby(["opponent_team", "grp"])[sorted(set(STAT.values()))].sum(); gp = cur.groupby("opponent_team").week.nunique(); per = allp.div(gp, axis=0, level=0); rank = per.groupby(level=1).rank(ascending=False, method="min").astype(int); avg = per.groupby(level=1).mean()
raw = lambda t: "LA" if t == "LAR" else t
L = {}
for i, r in x.iterrows():
    if r.prop == "sack_yes":
        q = d["player_stats"]; q = q[(q.season == 2026) & (q.season_type == "REG") & (q.player_id == r.player_id) & (q.week < r.week)].sort_values("week"); L[i] = q.def_sacks.tolist()[-10:]; continue
    q = cur[cur.player_id == r.player_id].sort_values("week"); L[i] = [float(z) for z in q[STAT[r.prop]].tail(10)]; g = q.grp.iloc[-1]
    x.loc[i, ["grp", "def_rank", "def_vs_avg"]] = [g, int(rank.loc[(raw(r.opponent), g), STAT[r.prop]]), per.loc[(raw(r.opponent), g), STAT[r.prop]] / avg.loc[g, STAT[r.prop]] - 1]
x["last10"] = pd.Series(L); x["n_games"] = x.last10.map(len)
# steady numbers: what he reached in 10, 9 and 8 of his last 10, and the model's chance of each
S = []
for i, r in x[x.prop.isin(STEP) & x.n_games.eq(10)].iterrows():
    step, lo = STEP[r.prop]; z = sorted(r.last10)
    for w, k in ((10, 0), (9, 1), (8, 2)): n = np.floor(z[k] / step) * step; S.append(dict(i=i, w=w, n=n)) if n >= lo else None
S = pd.DataFrame(S); S = S.join(x[["season", "week", "team", "opponent", "player_id", "board_name", "prop", "slate", "away_team", "home_team"]], on="i"); S["line"] = S.n - .5; S["chance"] = np.nan
mods = {"rec_yds": "models/shadow_v07", "rb_rush_yds": "models/shadow_v07", "receptions": "models/addon_v02", "te_rec_yds": "models/addon_v02"}; mods = {k: joblib.load(Path(v) / f"{k}.joblib") for k, v in mods.items()}
y = S[S.prop.isin(mods)].rename(columns={"board_name": "player_display_name"}).drop(columns="chance"); y["key"] = y.index; o = score_board(y.drop_duplicates(["player_id", "prop", "line"]), mods, d)[["player_id", "prop", "line", "v07_probability_over", "v07_low_usage_probability"]]
S = S.reset_index().merge(o, on=["player_id", "prop", "line"], how="left").set_index("index"); S["chance_model"] = S.v07_probability_over
# From December 26, 2026 the leg chance is centred on FanDuel's main line and price (tested better than the model's own centre).
S["chance"] = [ladder_chance(mods[r.prop], r.v07_low_usage_probability, x.line[r.i], x.over_odds[r.i], x.under_odds[r.i], [r.n])[0] if r.prop in mods else np.nan for r in S.itertuples()]
# Only weeks before the slate: once a game is played, its own stats must never reach its features.
wk = int(x.week.iloc[0]); assert x.week.nunique() == 1; early = lambda f: f[f.season * 100 + f.week < 202600 + wk]; hist, hpbp = early(d["player_stats"]), early(d["pbp"])
# QB passing from the v0.3 recipe. First prove this local copy reproduces the locked GitHub numbers.
h = normalize_player_stats(hist); nm = h.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last").set_index("player_id").player_display_name
q = x[x.prop.isin(["qb_pass_yds", "qb_pass_tds"])].copy(); f = q.assign(player_display_name=q.player_id.map(nm), team=q.team.map(raw), opponent=q.opponent.map(raw)); Z = build_prop_rows(hist, f, d["schedules"], pbp=hpbp, auxiliary={"injuries": d["injuries"]}); Z.index = q.index
def prob(prop, row, line):
    m = load_model(prop, root=QB); r = row.copy()
    for c in m.categorical_features: r[c] = r[c].astype(object).where(r[c].notna(), "__MISSING__").astype(str)
    return float(m.predict_point(r)[0]), float(m.probability_over(r, float(line))[0])
for i, r in q.iterrows():
    pt, p = prob(r.prop, Z.loc[[i]], r.line); p = p if r.pick == "OVER" else 1 - p; print("parity", r.board_name, r.prop, round(pt, 4), round(r.model_point, 4), round(p, 5), round(r.model_probability, 5)); assert abs(pt - r.model_point) < 1e-3 and abs(p - r.model_probability) < 1e-3
for j, r in S[S.prop.isin(["qb_pass_yds", "qb_pass_tds"])].iterrows(): S.loc[j, "chance"] = prob(r.prop, Z.loc[[r.i]], r.line)[1]
pickle.dump((x, S, rank, per, avg), open(OUT, "wb")); T = S[S.w == 10].sort_values("chance", ascending=False); T["last10"] = T.i.map(x.last10); T["def_rank"] = T.i.map(x.def_rank); print(T[["board_name", "team", "prop", "n", "chance", "def_rank", "last10"]].to_string(index=False)); print(S[(S.w < 10)].sort_values("chance", ascending=False)[["board_name", "prop", "w", "n", "chance"]].head(25).to_string(index=False)); print("under 10 games:", sorted(set(x[x.n_games < 10].board_name)))
