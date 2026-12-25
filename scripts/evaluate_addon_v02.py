"""Pre-registered add-on v0.2 evaluation. See reports/2026_12_25_addon_v02_preregistration.md. Research only."""
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingClassifier
from wshlx_nfl_props.features import model_feature_columns
from wshlx_nfl_props.models import _make_pipeline
from wshlx_nfl_props.participation import neighbour_tail
from wshlx_nfl_props.shadow_v07 import KEY, USAGE, hazard_features, snap_history
from wshlx_nfl_props.workload_shadow import tail

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--stage", choices=["dev", "holdout"], required=True)
ap.add_argument("--candidate"); ap.add_argument("--out", required=True); ap.add_argument("--rows", required=True); a = ap.parse_args()
cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]
SEED = cfg["random_state"]; IDX = pd.MultiIndex.from_frame
A0, B0 = (pd.read_parquet(Path(a.cache) / f"{x}.parquet") for x in "AB")
for f in (A0, B0): f["receptions"] = f.receptions.fillna(0.0)
sn = snap_history(pd.read_parquet("data/raw/snap_counts.parquet"), pd.read_parquet("data/raw/weekly_rosters.parquet")); inj = pd.read_parquet("data/raw/injuries.parquet")


def nb(mu, size, q): return nbinom.sf(np.floor(q), size, size / (size + mu))


def run(prop, year, weeks, models):
    s = add[prop]; t = s["target"]; vol, minimum = USAGE[prop]; hold = a.stage == "holdout"; cut = year * 100 + (min(weeks) if hold else 1)
    A, B = (f[f.position.isin(s["positions"]) & (f.history_games >= cfg["min_history_games"])].drop_duplicates(KEY).copy() for f in (A0, B0))
    num, cat = model_feature_columns(B, "baseline"); num = [c for c in num if c != "participation_zero"]; cols = num + cat
    for f in (A, B):
        f["o"] = f.season * 100 + f.week
        for c in cat: f[c] = f[c].astype(object).where(f[c].notna(), "__MISSING__").astype(str)
    te = A[(A.season == year) & A.week.isin(weeks) & (A[vol + "_r3"] >= minimum)].copy()
    te["line"] = np.maximum(.5, np.floor(te[t + "_r3"]) + .5); line = te.line.to_numpy(); y = te[t].to_numpy(); years = [q for q in range(year - 3, year) if q >= 2022]
    fit = lambda d, alg="elastic_net", kind="regression": _make_pipeline(kind, alg, num, cat, SEED).fit(d[cols], d[t])
    out = te[KEY + ["player_display_name", "position", "team", "opponent_team", "line"]].copy(); out["r3vol"] = te[vol + "_r3"]
    out["y"], out["zero"], out["prop"], out["fold"] = y, te.participation_zero, prop, f"{year}_w{min(weeks)}-{max(weeks)}"; fns = {}
    tr = A[A.participation_zero == 0]
    if "B0" in models:
        r = np.concatenate([(c[t] - fit(tr[tr.season < q]).predict(c[cols])).to_numpy() for q in years for c in [tr[tr.season == q]]])
        p0 = fit(tr[tr.o < cut]).predict(te[cols]); fns["B0"] = (p0, lambda q: tail(r, q - p0))
    X = B.set_index(KEY, drop=False).loc[IDX(te[KEY])]
    if {"N1", "N2"} & set(models):
        cal = pd.concat([B[B.season == q].assign(pt=lambda c, q=q: fit(B[B.season < q]).predict(c[cols])) for q in years])
        low = pd.Series((A[vol] < .5 * A[vol + "_r3"]).to_numpy(), index=IDX(A[KEY])).reindex(IDX(cal[KEY])).fillna(False).to_numpy(bool)
        e = A[(A.o < cut) & (A[vol + "_r3"] >= minimum)]
        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=1., random_state=SEED)
        clf.fit(hazard_features(e, vol, sn, inj), e[vol].to_numpy() < .5 * e[vol + "_r3"].to_numpy()); hz = clf.predict_proba(hazard_features(te, vol, sn, inj))[:, 1]
        p1 = fit(B[B.o < cut]).predict(X[cols]); cp, cr = cal.pt.to_numpy(), (cal[t] - cal.pt).to_numpy(); out["hazard"] = hz
        fns["N1"] = (p1, lambda q: neighbour_tail(p1, q, cp, cr, 400, low, hz)); fns["N2"] = (p1, lambda q: neighbour_tail(p1, q, cp, cr, 400, low, hz, outcomes=True))
    if "N3" in models:
        g = [(c[t].to_numpy(), np.clip(fit(B[B.season < q], "poisson_glm", "count").predict(c[cols]), .05, None)) for q in years for c in [B[B.season == q]]]
        yy, mm = (np.concatenate(v) for v in zip(*g)); size = np.exp(minimize_scalar(lambda z: -nbinom.logpmf(yy, np.exp(z), np.exp(z) / (np.exp(z) + mm)).sum(), bounds=(-1, 6), method="bounded").x)
        p3 = np.clip(fit(B[B.o < cut], "poisson_glm", "count").predict(X[cols]), .05, None); fns["N3"] = (p3, lambda q: nb(p3, size, q))
    grid = np.arange(.5, 13) if prop == "receptions" else np.arange(.5, 130, 5)
    for m in models:
        pt, fn = fns[m]; out["pt_" + m], out["p_" + m] = pt, fn(line)
        out["crps_" + m] = np.sum([(fn(np.full(len(y), v)) - (y > v)) ** 2 for v in grid], axis=0) * (grid[1] - grid[0])
    return out


def metrics(d, m):
    y = (d.y > d.line).astype(int).to_numpy(); p = d["p_" + m].to_numpy(); q = np.clip(p, 1e-4, 1 - 1e-4); o, u = p >= .57, p <= .43; b = np.clip((p * 10).astype(int), 0, 9)
    return dict(brier=np.mean((p - y) ** 2), log_loss=-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)), crps=d["crps_" + m].mean(), mae=np.abs(d["pt_" + m] - d.y).mean(),
                ece=sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any()), mean_p=p.mean(), over_rate=y.mean(),
                over57=[int(y[o].sum()), int(o.sum()), round(float(p[o].mean()), 3) if o.any() else None], under57=[int((1 - y)[u].sum()), int(u.sum()), round(float((1 - p)[u].mean()), 3) if u.any() else None])


def boot(d, m, n=4000):
    y = d.y > d.line; diff = (d["p_" + m] - y) ** 2 - (d.p_B0 - y) ** 2; T, O = (d[c].replace({"LA": "LAR"}) for c in ("team", "opponent_team"))
    g = pd.DataFrame({"d": diff, "g": d.season.astype(str) + "_" + d.week.astype(str) + "_" + np.where(T < O, T + O, O + T)}).groupby("g").d.agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(g), (n, len(g))); s = g[i, 0].sum(1) / g[i, 1].sum(1); return [float(diff.mean()), *map(float, np.quantile(s, [.025, .975]))]


rep = {"stage": a.stage, "props": {}}; rows = []
for prop in add:
    models = ["B0", "N1", "N2", "N3"] if prop == "receptions" else ["B0", "N1"]
    if a.stage == "holdout": models = ["B0", json.loads(a.candidate)[prop]]
    folds = [(2024, range(1, 19)), (2025, range(1, 19)), (2026, range(1, 12))] if a.stage == "dev" else [(2026, range(12, 17))]
    d = pd.concat([run(prop, y, list(w), models) for y, w in folds], ignore_index=True); rows.append(d)
    rep["props"][prop] = dict(n=len(d), zero_rows=int(d.zero.sum()), pooled={m: metrics(d, m) for m in models},
        folds={k: {"n": len(x), **{m: float(((x["p_" + m] - (x.y > x.line)) ** 2).mean()) for m in models}} for k, x in d.groupby("fold")}, brier_vs_B0={m: boot(d, m) for m in models[1:]},
        by_position={k: {"n": len(x), **{m: float(((x["p_" + m] - (x.y > x.line)) ** 2).mean()) for m in models}} for k, x in d.groupby("position")})
pd.concat(rows, ignore_index=True).to_parquet(a.rows); Path(a.out).write_text(json.dumps(rep, indent=2, default=float))
for prop, r in rep["props"].items():
    print("\n==", prop, "n", r["n"], "zeros", r["zero_rows"]); print(pd.DataFrame(r["pooled"]).T.to_string(float_format=lambda v: f"{v:.4f}")); print(pd.DataFrame(r["folds"]).T.round(5).to_string())
    print(pd.DataFrame(r["by_position"]).T.round(4).to_string()); print({k: [round(z, 5) for z in v] for k, v in r["brier_vs_B0"].items()})
