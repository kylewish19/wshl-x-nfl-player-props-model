"""Score the v0.6 workload shadow, exactly as frozen on 2026-11-26, on games completed after its cutoff.

The shadow is re-fitted from its committed recipe on rows available at that cutoff (binary artifact
15131142715 is not needed) and must reproduce the committed row and group counts before scoring.
Paired comparison: identical point model, pooled vs workload-conditioned residual distribution.
Proxy half-yard lines from the prior 3-game average, as in the original research. Not betting results.
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from wshlx_nfl_props.features import model_feature_columns
from wshlx_nfl_props.models import _make_pipeline
from wshlx_nfl_props.workload_shadow import WorkloadShadow, workload_keys, tail

warnings.filterwarnings("ignore")
a = argparse.ArgumentParser(); a.add_argument("frame"); a.add_argument("--out", required=True); a = a.parse_args()
cfg = yaml.safe_load(Path("config/model_config.yaml").read_text())
specs = yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"]
frozen = json.loads(Path("reports/2026_w12_workload_shadow_refit.json").read_text())["props"]
f = pd.read_parquet(a.frame)
# v0.6 cutoff 2026-11-26T14:27Z: all of weeks 1-11 plus GB@LA from week 12.
pre = (f.season < 2026) | (f.week <= 11) | ((f.week == 12) & f.team.isin(["GB", "LA", "LAR"]))
rng = np.random.default_rng(42)


def score(y, p):
    q = np.clip(p, 1e-4, 1 - 1e-4)
    side = np.maximum(p, 1 - p); hit = np.where(p >= .5, y, 1 - y)
    s = side >= .57; h = side >= .70
    return dict(brier=float(np.mean((p - y) ** 2)), log_loss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
                hit_57=[int(hit[s].sum()), int(s.sum())], hit_70=[int(hit[h].sum()), int(h.sum())],
                mean_p_over=float(p.mean()), over_rate=float(y.mean()))


def boot(d, groups, n=4000):
    """95% interval of the mean paired Brier difference, resampling whole games."""
    g = pd.DataFrame({"d": d, "g": groups}).groupby("g").d.agg(["sum", "count"]).to_numpy()
    i = rng.integers(0, len(g), (n, len(g)))
    m = g[i, 0].sum(1) / g[i, 1].sum(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


rep = {"status": "shadow_only", "evaluation": "games after 2026-11-26T14:27Z through week 16 Thursday", "props": {}}
for prop, vol, bands, stab, minimum in [("qb_pass_yds", "passing_attempts", [20, 30, 40], True, 10),
                                        ("rb_rush_yds", "rushing_attempts", [5, 12, 18], False, 2)]:
    s, spec = cfg["models"][prop], specs[prop]; target = s["target"]
    base = f[f.position.isin(s["positions"]) & (f.history_games >= cfg["min_history_games"])].copy()
    num, cat = model_feature_columns(base, feature_set=spec["feature_set"]); cols = num + cat
    for c in cat:
        base[c] = base[c].astype(object).where(base[c].notna(), "__MISSING__").astype(str)
    x = base.dropna(subset=[target, vol + "_r3", vol + "_lag1", target + "_r3"])
    x = x[x[vol + "_r3"] >= minimum]
    xpre = x[pre.loc[x.index]]; te = x[~pre.loc[x.index]].copy()
    fit = lambda d: _make_pipeline("regression", spec["algorithm"], num, cat, cfg["random_state"]).fit(d[cols], d[target])
    cal = xpre[xpre.season == 2025]; p1 = fit(xpre[xpre.season < 2025])
    resid = cal[target].to_numpy() - p1.predict(cal[cols])
    groups = {}
    for k, r in zip(workload_keys(cal, vol, bands, stab), resid):
        if k is not None: groups.setdefault(k, []).append(float(r))
    got = {"live_refit_rows": len(xpre), "calibration_rows": len(cal), "group_counts": {str(k): len(v) for k, v in groups.items()}}
    want = {k: frozen[prop][k] for k in got}
    assert got == want, (prop, got, want)
    m = WorkloadShadow(prop=prop, kind="regression", estimator_name=spec["algorithm"], feature_set=spec["feature_set"],
                       pipeline=fit(xpre), numeric_features=num, categorical_features=cat, validation_metrics={},
                       residuals=resid.tolist(), volume=vol, bands=bands, stability=stab, groups=groups)
    line = np.maximum(.5, np.floor(te[target + "_r3"]) + .5).to_numpy()
    y = (te[target].to_numpy() > line).astype(int)
    pool, cond = m.pooled_probability_over(te, line), m.probability_over(te, line)
    # v0.3 champion at the same cutoff: full-population fit, 2023-2025 expanding residuals.
    bpre = base[pre.loc[base.index] & base[target].notna()]
    rs = []
    for yr in (2023, 2024, 2025):
        tr, ca = bpre[bpre.season < yr], bpre[bpre.season == yr]
        rs.append(ca[target].to_numpy() - fit(tr).predict(ca[cols]))
    pt = fit(bpre).predict(te[cols]); v3 = tail(np.concatenate(rs), line - pt)
    gid = te.season.astype(str) + "_" + te.week.astype(str) + "_" + np.minimum(te.team, te.opponent_team)
    db, dv = (cond - y) ** 2 - (pool - y) ** 2, (cond - y) ** 2 - (v3 - y) ** 2
    rep["props"][prop] = dict(reproduced_frozen_counts=True, n=len(te), games=int(gid.nunique()),
        by_week={str(k): int(v) for k, v in te.week.value_counts().sort_index().items()},
        pooled=score(y, pool), workload=score(y, cond), v03_same_cutoff=score(y, v3),
        workload_minus_pooled_brier=float(db.mean()), ci95=boot(db, gid.to_numpy()),
        workload_minus_v03_brier=float(dv.mean()), ci95_v03=boot(dv, gid.to_numpy()))
Path(a.out).write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=1))
