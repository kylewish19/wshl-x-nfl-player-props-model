"""Refit the frozen v0.5 and game-market pipelines on the restored snapshot. Same features, settings and stored calibration. Args: REQUEST_JSON v05|games"""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, yaml
from sklearn.base import clone
from wshlx_nfl_props.data import load_raw

q, d = json.loads(Path(sys.argv[1]).read_text()), load_raw(); tag = q["tag"]; Path("reports").mkdir(exist_ok=True)
fill = lambda s: s.astype(object).where(s.notna(), "__MISSING__").astype(str)
if sys.argv[2] == "v05":
    from wshlx_nfl_props.features import build_feature_frame
    from wshlx_nfl_props.models import load_model
    cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); F = build_feature_frame(d["player_stats"], d["schedules"], d.get("pbp"), tuple(cfg["rolling_windows"]), auxiliary=d)
    root = Path("models/challenger_v05"); rep = dict(version="0.5.0-shadow", status="fixed_spec_refit", source_artifact_id=q["v05_artifact"], cutoff=q["cutoff"], calibration="original out-of-fold residuals kept", props={})
    for prop in ("qb_pass_yds", "rb_rush_yds", "rec_yds"):
        m = load_model(prop, root=root); assert m.validation_metrics["latest_season"] == 2026 and len(m.residuals) >= 20 and np.isfinite(m.residuals).all(); spec = cfg["models"][prop]
        f = F[F.position.isin(spec["positions"]) & (F.history_games >= cfg["min_history_games"])].copy(); y, v = (pd.to_numeric(f[c], errors="coerce") for c in (m.yardage_target, m.volume_target)); k = y.notna() & v.notna(); f, y, v = f[k].copy(), y[k], v[k]; pos = v > 0
        cols = m.numeric_features + m.categorical_features; assert set(cols) <= set(f.columns), prop; X = f[cols].copy()
        for c in m.categorical_features: X[c] = fill(X[c])
        m.volume_pipeline = clone(m.volume_pipeline).fit(X, v); m.efficiency_pipeline = clone(m.efficiency_pipeline).fit(X.loc[pos], (y[pos] / v[pos]).clip(*m.efficiency_clip))
        wk = int(f.loc[f.season.eq(2026), "week"].max()); assert int(f.season.max()) == 2026 and wk == q["latest_week"], wk
        m.validation_metrics.update(live_refit_rows=len(f), latest_season=2026, latest_week=wk, source_artifact_id=q["v05_artifact"], refit_cutoff_utc=q["cutoff"]); joblib.dump(m, root / f"{prop}.joblib")
        (root / f"{prop}.json").write_text(json.dumps(dict(prop=prop, estimator=m.estimator_name, feature_set=m.feature_set, numeric_features=m.numeric_features, categorical_features=m.categorical_features, validation_metrics=m.validation_metrics, volume_target=m.volume_target, yardage_target=m.yardage_target), indent=2))
        rep["props"][prop] = dict(algorithm=m.estimator_name, feature_set=m.feature_set, training_rows=len(f), efficiency_rows=int(pos.sum()), latest_week=wk, residual_count=len(m.residuals))
else:
    from wshlx_nfl_props.game_features import build_game_frame
    from wshlx_nfl_props.game_models import load_game_model, save_game_model
    F = build_game_frame(d["schedules"], d["team_stats"], d["pbp"], windows=(3, 5, 8)); F = F[F.season.between(2021, 2026)].copy(); assert not F.duplicated(["season", "week", "home_team", "away_team"]).any() and F.loc[F.season.eq(2026), "target_total"].notna().sum() == q["completed_games"]
    fut = F[F.season.eq(2026) & F.week.eq(q["next_week"]) & F.target_total.isna()].copy(); assert len(fut); root = "models/game_markets_w13_tnf_shadow"; rep = dict(status="shadow_only", version="0.1.0-frozen-refit", cutoff=q["cutoff"], source_artifact=q["game_artifact"], completed_games=q["completed_games"], future_rows=len(fut), models={})
    for mk in ("home_points", "away_points", "margin", "total", "home_win"):
        m = load_game_model(mk, root); cols = m.numeric_features + m.categorical_features; assert set(cols) <= set(F.columns); f = F[F["target_" + mk].notna()].copy(); z = fut.copy()
        if m.kind == "binary": f = f[f.target_tie == 0].copy()
        else: assert len(m.residuals) >= 20 and np.isfinite(m.residuals).all()
        for c in m.categorical_features: f[c], z[c] = fill(f[c]), fill(z[c])
        lag = [c for c in m.numeric_features if c.endswith("_lag1")]; cov = float(z[lag].notna().mean().mean()); assert lag and cov > .8, cov
        m.pipeline = clone(m.pipeline).fit(f[cols], f["target_" + mk]); m.validation_metrics = {**m.validation_metrics, "live_refit_rows": len(f), "refit_cutoff": q["cutoff"]}; save_game_model(m, root); assert np.isfinite(load_game_model(mk, root).predict(z[cols])).all()
        rep["models"][mk] = dict(algorithm=m.estimator_name, training_rows=len(f), future_lag_coverage=cov)
Path(f"reports/{tag}_{sys.argv[2]}_refit.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=1))
