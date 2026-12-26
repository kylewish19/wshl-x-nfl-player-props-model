"""Pre-registered: reports/2026_12_26_matchup_preregistration.md. Research only. Args: cache_dir out.json"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from wshlx_nfl_props.features import model_feature_columns
from wshlx_nfl_props.models import _make_pipeline
from wshlx_nfl_props.participation import neighbour_tail
from wshlx_nfl_props.shadow_v07 import KEY, USAGE, hazard_features, snap_history

warnings.filterwarnings("ignore"); C = Path(sys.argv[1]); cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]; cfg["models"] = {**cfg["models"], **add}
A0, B0 = (pd.read_parquet(C / f"{x}.parquet") for x in "AB"); sn = snap_history(pd.read_parquet("data/raw/snap_counts.parquet"), pd.read_parquet("data/raw/weekly_rosters.parquet")); inj = pd.read_parquet("data/raw/injuries.parquet"); IDX = pd.MultiIndex.from_frame
GR = {"RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}; ATT = {"rushing_yards": "rushing_attempts", "receiving_yards": "targets"}
def ratios(t):
    """Season-to-date allowed per game and per attempt before each game, shrunk with 4 average games, over league average so far."""
    g = B0[B0.position.isin(GR)].assign(g=lambda z: z.position.map(GR)).groupby(["season", "week", "opponent_team", "g"])[[t, ATT[t]]].sum().reset_index(); g.columns = ["season", "week", "opponent_team", "g", "y", "a"]; out = []
    for (s, k), z in g.groupby(["season", "g"]):
        for w in range(1, 23):
            p = z[z.week < w]
            if p.empty: continue
            ly, la = p.y.mean(), p.a.mean(); d = p.groupby("opponent_team").agg(y=("y", "sum"), a=("a", "sum"), n=("week", "nunique")); d["rg"] = (d.y + 4 * ly) / (d.n + 4) / ly; d["ra"] = (d.y + 4 * ly) / (d.a + 4 * la) / (ly / la); d["rk"] = (d.y / d.n).rank(); d["nt"] = len(d); out.append(d[["rg", "ra", "rk", "nt"]].reset_index().assign(season=s, week=w, g=k))
    return pd.concat(out, ignore_index=True)
def boot(d, a, b, n=4000):
    y = d.y > d.line; z = (d[a] - y) ** 2 - (d[b] - y) ** 2; T, O = (d[c].replace({"LA": "LAR"}) for c in ("team", "opponent_team")); g = pd.DataFrame({"d": z, "g": d.season.astype(str) + "_" + d.week.astype(str) + np.where(T < O, T + O, O + T)}).groupby("g").d.agg(["sum", "count"]).to_numpy(); i = np.random.default_rng(42).integers(0, len(g), (n, len(g))); s = g[i, 0].sum(1) / g[i, 1].sum(1); return [round(float(v), 5) for v in (z.mean(), *np.quantile(s, [.025, .975]))]
rep = {}
for prop in ("rb_rush_yds", "rec_yds", "te_rec_yds"):
    s = cfg["models"][prop]; t = s["target"]; vol, lo = USAGE[prop]; R = ratios(t); rows = []
    A, B = (f[f.position.isin(s["positions"]) & (f.history_games >= 3)].drop_duplicates(KEY).copy() for f in (A0, B0)); num, cat = model_feature_columns(B, "baseline"); num = [c for c in num if c != "participation_zero"]; cols = num + cat
    sea = B0[B0.position.isin(s["positions"])].sort_values(KEY); sea["sa"] = sea.groupby(["player_id", "season"])[t].transform(lambda v: v.shift(1).expanding().mean()); sa = sea.drop_duplicates(KEY).set_index(KEY).sa
    for f in (A, B):
        f["o"] = f.season * 100 + f.week; m = f[["season", "week", "opponent_team"]].assign(g=f.position.map(GR)).merge(R, on=["season", "week", "opponent_team", "g"], how="left"); f["rg"], f["ra"], f["rk"], f["nt"] = (m[c].to_numpy() for c in ("rg", "ra", "rk", "nt")); f[["rg", "ra"]] = f[["rg", "ra"]].fillna(1); f["sa"] = sa.reindex(IDX(f[KEY])).to_numpy()
        for c in cat: f[c] = f[c].astype(object).where(f[c].notna(), "__MISSING__").astype(str)
    fit = lambda d: _make_pipeline("regression", "elastic_net", num, cat, 42).fit(d[cols], d[t])
    for yr, wk in ((2024, range(1, 19)), (2025, range(1, 19)), (2026, range(1, 12)), (2026, range(12, 17))):
        cut = yr * 100 + (12 if wk[0] == 12 else 1); te = A[(A.season == yr) & A.week.isin(wk) & (A[vol + "_r3"] >= lo)]; k = IDX(te[KEY]); X = B.set_index(KEY, drop=False).loc[k]; years = [q for q in range(yr - 3, yr) if q >= 2022]
        cal = pd.concat([B[B.season == q].assign(pt=lambda c, q=q: fit(B[B.season < q]).predict(c[cols])) for q in years]); q = A.set_index(KEY); ck = IDX(cal[KEY]); low = pd.Series((A[vol] < .5 * A[vol + "_r3"]).to_numpy(), index=IDX(A[KEY])).reindex(ck).fillna(False).to_numpy(bool); el = (q[vol + "_r3"].reindex(ck) >= lo).to_numpy()
        e = A[(A.o < cut) & (A[vol + "_r3"] >= lo)]; clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=1., random_state=42).fit(hazard_features(e, vol, sn, inj), e[vol].to_numpy() < .5 * e[vol + "_r3"].to_numpy()); hz = clf.predict_proba(hazard_features(te, vol, sn, inj))[:, 1]; p0 = fit(B[B.o < cut]).predict(X[cols])
        def terms(f, pt, star): z = [pt * (f.rg.to_numpy() - 1), pt * (f.ra.to_numpy() - 1)]; return np.column_stack(z + ([np.nan_to_num(f.sa.to_numpy() - pt)] if star else []))
        line = np.maximum(.5, np.floor(te[t + "_r3"]) + .5).to_numpy(); o = te[KEY + ["team", "opponent_team", "player_display_name", "rk", "nt", "rg", "ra"]].copy(); o["y"], o["line"], o["pt_C3"], o["fold"] = te[t].to_numpy(), line, p0, f"{yr}_w{wk[0]}-{wk[-1]}"; o["p_C3"] = neighbour_tail(p0, line, cal.pt.to_numpy(), (cal[t] - cal.pt).to_numpy(), 400, low, hz)
        for name, star in (("M1", False), ("M2", True)):
            Z = terms(cal, cal.pt.to_numpy(), star); b = np.linalg.lstsq(Z[el], (cal[t] - cal.pt).to_numpy()[el], rcond=None)[0]; cp = cal.pt.to_numpy() + Z @ b; pt = p0 + terms(X, p0, star) @ b; o["pt_" + name] = pt; o["p_" + name] = neighbour_tail(pt, line, cp, cal[t].to_numpy() - cp, 400, low, hz); rep.setdefault(prop, {}).setdefault("coefficients", {})[f"{o.fold.iloc[0]}_{name}"] = [round(float(v), 3) for v in b]
        rows.append(o)
    d = pd.concat(rows, ignore_index=True); d.to_parquet(C / f"matchup_{prop}.parquet"); d["hit"] = d.y > d.line; dev = d[~d.fold.str.contains("w12")]; M = ("C3", "M1", "M2"); br = lambda x: {m: round(float(((x["p_" + m] - x.hit) ** 2).mean()), 5) for m in M}
    r = rep[prop]; r["dev"] = br(dev); r["folds"] = {k: br(x) for k, x in d.groupby("fold")}; r["mae"] = {m: round(float((dev["pt_" + m] - dev.y).abs().mean()), 3) for m in M}; r["vs_C3"] = {m: boot(dev, "p_" + m, "p_C3") for m in M[1:]}
    cs = lambda x: dict(n=len(x), actual=round(float(x.hit.mean()), 3), **{m: round(float(x["p_" + m].mean()), 3) for m in M}); r["toughest5"] = cs(dev[dev.rk <= 5]); r["softest5"] = cs(dev[dev.rk > dev.nt - 5]); r["top_tenth"] = cs(dev[dev.pt_C3 >= dev.pt_C3.quantile(.9)]); r["top_tenth_points"] = {**{m: round(float(dev.loc[dev.pt_C3 >= dev.pt_C3.quantile(.9), "pt_" + m].mean()), 1) for m in M}, "actual": round(float(dev.loc[dev.pt_C3 >= dev.pt_C3.quantile(.9), "y"].mean()), 1)}
    print("\n==", prop, len(dev)); [print(k, v) for k, v in r.items()]
Path(sys.argv[2]).write_text(json.dumps(rep, indent=1))
