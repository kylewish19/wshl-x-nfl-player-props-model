"""Freeze the add-on v0.2 shadow (receptions, TE yards) after reproducing the archived holdout probabilities."""
import argparse, hashlib, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn, yaml
from wshlx_nfl_props.shadow_v07 import KEY, hazard_features, snap_history, train_shadow

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--season", type=int, required=True); ap.add_argument("--through-week", type=int, required=True)
ap.add_argument("--check"); ap.add_argument("--out", required=True); a = ap.parse_args(); assert sklearn.__version__ == "1.9.1"
add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]; cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); cfg["models"] = {**cfg["models"], **add}
A, B = (pd.read_parquet(Path(a.cache) / f"{x}.parquet") for x in "AB"); sn = snap_history(pd.read_parquet("data/raw/snap_counts.parquet"), pd.read_parquet("data/raw/weekly_rosters.parquet")); inj = pd.read_parquet("data/raw/injuries.parquet")
if a.check:
    h = pd.read_parquet(a.check)
    for p in add:
        m = train_shadow(p, cfg, add[p], A, B, sn, inj, (2026, 12)); x = h[h.prop == p]; k = pd.MultiIndex.from_frame(x[KEY])
        fa, fb = (f.drop_duplicates(KEY).set_index(KEY, drop=False).loc[k].reset_index(drop=True) for f in (A, B))
        gap = float(np.abs(m.predict(fb, hazard_features(fa, m.volume, sn, inj), x.line)[2] - x.p_N1.to_numpy()).max()); print("holdout parity", p, len(x), "max gap", gap); assert gap < 1e-9
Path(a.out).mkdir(parents=True, exist_ok=True); rep = {}
for p in add:
    m = train_shadow(p, cfg, add[p], A, B, sn, inj, (a.season, a.through_week + 1)); m.metadata["version"] = "0.2.0-addon-shadow"; f = Path(a.out) / f"{p}.joblib"; joblib.dump(m, f, compress=3)
    rep[p] = {**m.metadata, "file": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
g = pd.read_parquet("data/raw/schedules.parquet"); done = int(((g.season == a.season) & (g.game_type == "REG") & g.home_score.notna()).sum())
Path(a.out, "manifest.json").write_text(json.dumps({"scikit_learn": sklearn.__version__, "completed_games_in_season": done, "props": rep}, indent=2)); print({p: (r["point_rows"], r["participation_zero_rows"], r["bytes"]) for p, r in rep.items()}, "games", done)
