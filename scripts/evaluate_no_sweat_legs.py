"""Do 'hit it in 10 of his last 10' numbers repeat in the NFL, and is the model's chance honest on them?
Same-season last 10 games played (zero games included), weeks 11+, 2024-2026. Each season is scored by fits on earlier seasons."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from scipy.stats import poisson
from wshlx_nfl_props.features import model_feature_columns
from wshlx_nfl_props.models import _make_pipeline, _predict
from wshlx_nfl_props.shadow_v07 import KEY, hazard_features, snap_history, train_shadow
from wshlx_nfl_props.workload_shadow import tail

warnings.filterwarnings("ignore"); C = Path(sys.argv[1]); cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]
specs = {**yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"], **add}; cfg["models"] = {**cfg["models"], **add}
A, B, F = (pd.read_parquet(C / f"{x}.parquet") for x in ("A", "B", "frame_full")); sn = snap_history(pd.read_parquet("data/raw/snap_counts.parquet"), pd.read_parquet("data/raw/weekly_rosters.parquet")); inj = pd.read_parquet("data/raw/injuries.parquet")
STEP = {"rec_yds": (5, 10), "te_rec_yds": (5, 10), "rb_rush_yds": (5, 10), "qb_rush_yds": (5, 10), "qb_pass_yds": (25, 125), "receptions": (1, 2), "qb_pass_tds": (1, 1)}
rows = []
for prop, (step, lo) in STEP.items():
    s = cfg["models"][prop]; t = s["target"]; pos = s["positions"]; g = B[B.position.isin(pos)].sort_values(KEY)
    L = np.stack([g.groupby(["player_id", "season"])[t].shift(k).to_numpy(float) for k in range(1, 11)], 1); ok = ~np.isnan(L).any(1); S = np.sort(L[ok], 1); z = g.loc[ok, KEY + ["player_display_name"]].copy(); z["y"] = g.loc[ok, t].to_numpy()
    for k, i in ((10, 0), (9, 1), (8, 2)): z[f"n{k}"] = np.floor(S[:, i] / step) * step
    z = z[z.season.between(2024, 2026)]
    for yr in (2024, 2025, 2026):
        q = z[z.season == yr]; k = pd.MultiIndex.from_frame(q[KEY]); cal = tuple(c for c in (yr - 3, yr - 2, yr - 1) if c >= 2022)
        if prop in ("rec_yds", "te_rec_yds", "rb_rush_yds", "receptions"):
            m = train_shadow(prop, cfg, specs[prop], A, B, sn, inj, (yr, 1), cal); fa, fb = (f.drop_duplicates(KEY).set_index(KEY, drop=False).reindex(k) for f in (A, B)); e = ((fa[m.volume + "_r3"] >= m.minimum) & (fa.history_games >= 3)).to_numpy(); q = q[e]; fa, fb = fa[e].reset_index(drop=True), fb[e].reset_index(drop=True); h = hazard_features(fa, m.volume, sn, inj); f = lambda n: m.predict(fb, h, n - .5)[2]
        else:
            x = F[F.position.isin(pos) & (F.history_games >= 3)].drop_duplicates(KEY).copy(); num, cat = model_feature_columns(x, specs[prop]["feature_set"]); cols = num + cat; kind = s["kind"]
            for c in cat: x[c] = x[c].astype(object).where(x[c].notna(), "__MISSING__").astype(str)
            fit = lambda d: _make_pipeline(kind, specs[prop]["algorithm"], num, cat, 42).fit(d[cols], d[t]); r = np.concatenate([(x[x.season == c][t] - _predict(fit(x[x.season < c]), kind, x[x.season == c][cols])).to_numpy() for c in cal])
            fb = x.set_index(KEY, drop=False).reindex(k); e = (fb.passing_attempts_r3 >= 10).fillna(False).to_numpy(); q = q[e]; pt = _predict(fit(x[x.season < yr]), kind, fb[e][cols])
            f = (lambda n: poisson.sf(np.asarray(n) - 1, np.clip(pt, .01, None))) if kind == "count" else (lambda n: tail(r, np.asarray(n) - .5 - pt))
        for w in (10, 9, 8):
            n = q[f"n{w}"].to_numpy(float); rows.append(q[KEY + ["player_display_name", "y"]].assign(prop=prop, w=w, n=n, p=f(n), hit=(q.y.to_numpy() >= n), use=n >= lo))
d = pd.concat(rows, ignore_index=True); d = d[d.use]; d.to_parquet(C / "no_sweat_history.parquet"); out = {}
print("repeat rate by window\n", d.groupby(["prop", "w"]).agg(legs=("hit", "size"), hit=("hit", "mean"), model=("p", "mean")).unstack().round(3).to_string())
t = d[d.w == 10]; b = pd.cut(t.p, [0, .7, .8, .85, .9, .95, 1.01], right=False); print("\n10 of 10 by model chance\n", t.groupby(b, observed=True).agg(legs=("hit", "size"), model=("p", "mean"), hit=("hit", "mean")).round(3).to_string())
t9 = t[t.p >= .9]; print("\n90%+ and 10 of 10, by market\n", t9.groupby("prop").agg(legs=("hit", "size"), model=("p", "mean"), hit=("hit", "mean")).round(3).to_string()); print("\nby season\n", t9.groupby("season").agg(legs=("hit", "size"), model=("p", "mean"), hit=("hit", "mean")).round(3).to_string())
a = d[d.w.isin([9, 10]) & (d.p >= .9)]; print("\n9 of 10 only but model 90%+:", a[a.w == 9].hit.agg(["size", "mean"]).round(3).tolist())
Path(sys.argv[2]).write_text(json.dumps({"by_window": json.loads(d.groupby(["prop", "w"]).agg(legs=("hit", "size"), hit=("hit", "mean"), model=("p", "mean")).reset_index().to_json(orient="records")), "ten_of_ten_by_chance": json.loads(t.assign(b=b.astype(str)).groupby("b").agg(legs=("hit", "size"), model=("p", "mean"), hit=("hit", "mean")).reset_index().to_json(orient="records"))}, indent=1))
