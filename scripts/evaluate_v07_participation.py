"""Pre-registered v0.7 evaluation. See reports/2026_12_25_v07_preregistration.md. Research only."""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from wshlx_nfl_props.features import model_feature_columns
from wshlx_nfl_props.models import _make_pipeline
from wshlx_nfl_props.participation import neighbour_tail
from wshlx_nfl_props.workload_shadow import tail

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True); ap.add_argument("--stage", choices=["dev", "holdout"], required=True)
ap.add_argument("--candidate"); ap.add_argument("--out", required=True); ap.add_argument("--rows")
ap.add_argument("--board", help="archived pregame prop CSVs, comma separated; diagnostic at real lines, holdout stage only")
ap.add_argument("--board-out")
a = ap.parse_args(); C = Path(a.cache)
cfg = yaml.safe_load(Path("config/model_config.yaml").read_text())
specs = yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"]
SEED = cfg["random_state"]; K = 400
KEY = ["season", "week", "player_id"]
PROPS = {"rec_yds": ("targets", 1.5), "rb_rush_yds": ("rushing_attempts", 2), "qb_pass_yds": ("passing_attempts", 10)}


def snap_lags():
    s = pd.read_parquet("data/raw/snap_counts.parquet"); r = pd.read_parquet("data/raw/weekly_rosters.parquet")
    ids = r.dropna(subset=["pfr_id", "gsis_id"])[["pfr_id", "gsis_id"]].drop_duplicates()
    ids = ids[~ids.pfr_id.duplicated(keep=False)].set_index("pfr_id").gsis_id
    s = s[s.game_type == "REG"].copy(); s["player_id"] = s.pfr_player_id.map(ids)
    s = s[s.player_id.notna()].drop_duplicates(KEY).sort_values(KEY); g = s.groupby("player_id").offense_pct
    s["snap_l1"] = g.shift(1); s["snap_r3"] = g.transform(lambda q: q.shift(1).rolling(3, min_periods=1).mean())
    return s[KEY + ["snap_l1", "snap_r3"]]


SN = snap_lags()
inj = pd.read_parquet("data/raw/injuries.parquet")
inj = inj.sort_values([c for c in ["season", "week", "date_modified"] if c in inj]).drop_duplicates(["season", "week", "gsis_id"], keep="last")
inj = pd.DataFrame({"season": inj.season, "week": inj.week, "player_id": inj.gsis_id,
                    "questionable": inj.report_status.astype(str).str.contains("Quest").astype(float),
                    "limited": inj.practice_status.astype(str).str.contains("Limited").astype(float),
                    "dnp": inj.practice_status.astype(str).str.contains("Did Not").astype(float)})


def load(prop):
    s, spec = cfg["models"][prop], specs[prop]; vol, minimum = PROPS[prop]; t = s["target"]; fr = {}
    for name, file in (("A", "A.parquet"), ("B", "B.parquet")) if prop != "qb_pass_yds" else (("A", "frame_full.parquet"),):
        f = pd.read_parquet(C / file); f = f[f.position.isin(s["positions"]) & (f.history_games >= cfg["min_history_games"])].copy()
        if "participation_zero" not in f: f["participation_zero"] = 0
        num, cat = model_feature_columns(f, feature_set=spec["feature_set"]); num = [c for c in num if c != "participation_zero"]
        for c in cat: f[c] = f[c].astype(object).where(f[c].notna(), "__MISSING__").astype(str)
        fr[name] = (f.drop_duplicates(KEY).set_index(KEY, drop=False), num + cat, num, cat)
    base = fr["A"][0]
    pop = pd.DataFrame({"r3vol": base[vol + "_r3"], "lag": base[vol + "_lag1"], "y": base[t], "vol": base[vol], "r3y": base[t + "_r3"],
                        "zero": base.participation_zero, "hist": base.history_games, "team": base.team, "opp": base.opponent_team})
    pop["line"] = np.maximum(.5, np.floor(pop.r3y) + .5); pop["low"] = pop.vol < .5 * pop.r3vol
    pop["eligible"] = pop.r3vol >= minimum
    h = pop.reset_index().merge(SN, on=KEY, how="left").merge(inj, on=KEY, how="left").set_index(KEY)
    h[["questionable", "limited", "dnp"]] = h[["questionable", "limited", "dnp"]].fillna(0)
    pop["unst"] = (pop.lag - pop.r3vol).abs() / np.maximum(pop.r3vol, 1); pop["ratio"] = pop.lag / np.maximum(pop.r3vol, .5)
    H = pd.concat([pop[["r3vol", "lag", "unst", "ratio", "hist"]], h[["snap_l1", "snap_r3", "questionable", "limited", "dnp"]]], axis=1)
    H["snap_drop"] = H.snap_l1 - H.snap_r3
    return spec, t, fr, pop, H


def fit(spec, num, cat, d, t):
    return _make_pipeline("regression", spec["algorithm"], num, cat, SEED).fit(d[num + cat], d[t])


def run(prop, year, weeks, models):
    spec, t, fr, pop, H = DATA[prop]; res = {}; season = pop.index.get_level_values(0); wk = pop.index.get_level_values(1)
    te = pop[(season == year) & wk.isin(weeks) & pop.eligible]; first = min(weeks)
    cal_years = [y for y in (year - 3, year - 2, year - 1) if y >= 2022]
    for name in ("A", "B"):
        need = {"A": {"B0"} | ({"C2", "C3"} if "B" not in fr else set()), "B": {"C1", "C2", "C3"}}[name] & set(models)
        if name not in fr or not need: continue
        f, cols, num, cat = fr[name]; tr = f if name == "B" else f[f.participation_zero == 0]
        past = lambda y, w=1: tr[(tr.season < y) | ((tr.season == y) & (tr.week < w))]
        cal = pd.concat([tr[tr.season == y].assign(pt=fit(spec, num, cat, past(y), t).predict(tr[tr.season == y][cols])) for y in cal_years])
        X = f.reindex(te.index); ok = X.history_games.notna().to_numpy()
        assert ok.all(), (prop, year, name, (~ok).sum())
        point = fit(spec, num, cat, past(year, first if a.stage == "holdout" else 1), t).predict(X[cols])
        r = cal[t].to_numpy() - cal.pt.to_numpy(); line = te.line.to_numpy()
        grid = np.arange(0.5, 160 if prop != "qb_pass_yds" else 450, 5 if prop != "qb_pass_yds" else 15)
        if name == "A" and "B0" in models: res["B0"] = (point, lambda q, r=r, p=point: tail(r, q - p))
        if name == "B" and "C1" in models: res["C1"] = (point, lambda q, r=r, p=point: tail(r, q - p))
        cp = cal.pt.to_numpy()
        if "C2" in need: res["C2"] = (point, lambda q, r=r, p=point, cp=cp: neighbour_tail(p, q, cp, r, K))
        if "C3" in need:
            e = pop.eligible & ((season < year) | ((season == year) & (wk < (first if a.stage == "holdout" else 1))))
            clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=1., random_state=SEED)
            clf.fit(H[e], pop.low[e]); hz = clf.predict_proba(H.loc[te.index])[:, 1]; low = pop.low.reindex(cal.index).fillna(False).to_numpy()
            te = te.assign(hazard=hz)
            res["C3"] = (point, lambda q, r=r, p=point, cp=cp, low=low, hz=hz: neighbour_tail(p, q, cp, r, K, low, hz))
    out = te.reset_index()
    y = te.y.to_numpy()
    for m, (pt, fn) in res.items():
        out["pt_" + m] = pt; out["p_" + m] = fn(te.line.to_numpy())
        out["crps_" + m] = np.mean([(fn(np.full(len(y), g)) - (y > g)) ** 2 for g in grid], axis=0) * (grid[1] - grid[0]) * len(grid)
    if a.board and a.stage == "holdout":
        b = BOARD[BOARD.prop == prop].copy(); pos = {k: i for i, k in enumerate(te.index)}
        b["pos"] = [pos.get(k, -1) for k in zip(b.season, b.week, b.player_id)]
        b["n"] = b[b.pos >= 0].groupby("pos").cumcount()
        for m, (pt, fn) in res.items():
            b["new_" + m] = np.nan
            for n in range(int(b.n.max()) + 1 if b.n.notna().any() else 0):
                z = b[b.n == n]; v = te.line.to_numpy().astype(float).copy(); v[z.pos] = z.line; b.loc[z.index, "new_" + m] = fn(v)[z.pos]
            b["pt_" + m] = [pt[i] if i >= 0 else np.nan for i in b.pos]
        b["actual"] = [y[i] if i >= 0 else np.nan for i in b.pos]; BOARD_ROWS.append(b)
    out["prop"] = prop; out["fold"] = f"{year}" + ("" if min(weeks) == 1 and max(weeks) > 16 else f"_w{min(weeks)}-{max(weeks)}")
    return out


def metrics(d, m):
    y = (d.y > d.line).astype(int).to_numpy(); p = d["p_" + m].to_numpy(); q = np.clip(p, 1e-4, 1 - 1e-4)
    o, u = p >= .57, p <= .43; hi = np.maximum(p, 1 - p) >= .70; hit = np.where(p >= .5, y, 1 - y)
    b = np.clip((p * 10).astype(int), 0, 9)
    ece = sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())
    return dict(brier=np.mean((p - y) ** 2), log_loss=-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)), crps=d["crps_" + m].mean(), mae=np.abs(d["pt_" + m] - d.y).mean(),
                ece=ece, mean_p=p.mean(), over_rate=y.mean(), over57=[int(y[o].sum()), int(o.sum()), float(p[o].mean()) if o.any() else None],
                under57=[int((1 - y)[u].sum()), int(u.sum()), float((1 - p)[u].mean()) if u.any() else None], hit70=[int(hit[hi].sum()), int(hi.sum())])


def boot(d, m, ref="B0", n=4000):
    y = (d.y > d.line).astype(int); diff = (d["p_" + m] - y) ** 2 - (d["p_" + ref] - y) ** 2
    lo = np.where(d.team < d.opp, d.team, d.opp); hi = np.where(d.team < d.opp, d.opp, d.team)
    g = pd.DataFrame({"d": diff, "g": d.season.astype(str) + "_" + d.week.astype(str) + "_" + lo + hi}).groupby("g").d.agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(g), (n, len(g))); s = g[i, 0].sum(1) / g[i, 1].sum(1)
    return [float(diff.mean()), float(np.quantile(s, .025)), float(np.quantile(s, .975))]


BOARD_ROWS = []
if a.board:
    from wshlx_nfl_props.enrichment import _clean_team, _name_key
    BOARD = pd.concat([pd.read_csv(q).assign(source=Path(q).stem) for q in a.board.split(",")], ignore_index=True)
    ro = pd.read_parquet("data/raw/weekly_rosters.parquet"); ro = ro[ro.season == 2026]
    ids = ro.assign(k=ro.full_name.map(_name_key), t=ro.team.map(_clean_team)).drop_duplicates(["week", "t", "k", "gsis_id"]).groupby(["week", "t", "k"]).gsis_id.agg(lambda q: q.iloc[0] if len(q) == 1 else None)
    BOARD["player_id"] = [ids.get((w, _clean_team(t), _name_key(n))) for w, t, n in zip(BOARD.week, BOARD.team, BOARD.player_display_name)]
DATA = {}; rep = {"stage": a.stage, "K": K, "props": {}}; rows = []
for prop in PROPS:
    DATA[prop] = load(prop); pop = DATA[prop][3]
    for c in ("team", "opp"): pop[c] = pop[c].replace({"LA": "LAR"})
    models = ["B0", "C2", "C3"] if prop == "qb_pass_yds" else ["B0", "C1", "C2", "C3"]
    if a.stage == "holdout": models = ["B0", json.loads(a.candidate)[prop]]
    folds = [(2024, range(1, 19)), (2025, range(1, 19)), (2026, range(1, 12))] if a.stage == "dev" else [(2026, range(12, 17))]
    d = pd.concat([run(prop, y, list(w), models) for y, w in folds], ignore_index=True); rows.append(d)
    rep["props"][prop] = dict(n=len(d), zero_rows=int(d.zero.sum()),
        pooled={m: metrics(d, m) for m in models}, folds={k: {"n": len(x), **{m: metrics(x, m)["brier"] for m in models}} for k, x in d.groupby("fold")},
        brier_vs_B0={m: boot(d, m) for m in models if m != "B0"})
    del DATA[prop]
if a.board: pd.concat(BOARD_ROWS, ignore_index=True).drop(columns=["pos", "n"]).to_csv(a.board_out, index=False)
if a.rows: pd.concat(rows, ignore_index=True).to_parquet(a.rows)
Path(a.out).write_text(json.dumps(rep, indent=2, default=float))
for prop, r in rep["props"].items():
    print("\n==", prop, "n", r["n"], "zero rows", r["zero_rows"]); print(pd.DataFrame(r["pooled"]).T.to_string(float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(r["folds"]).T.round(5).to_string()); print({k: [round(z, 5) for z in v] for k, v in r["brier_vs_B0"].items()})
