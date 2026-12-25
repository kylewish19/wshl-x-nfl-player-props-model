"""Freeze the v0.7 shadow. --check reproduces the archived holdout probabilities before anything is written."""
import argparse, hashlib, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn, yaml
from wshlx_nfl_props.shadow_v07 import KEY, hazard_features, snap_history, train_shadow

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--season", type=int, required=True)
ap.add_argument("--week", type=int, required=True, help="first week NOT fully available; rows before week+1 of completed games are used via --through")
ap.add_argument("--through", action="store_true", help="include completed games of --week"); ap.add_argument("--check"); ap.add_argument("--out", required=True)
a = ap.parse_args(); C = Path(a.cache); assert sklearn.__version__ == "1.9.1"
cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); specs = yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"]
A, B = pd.read_parquet(C / "A.parquet"), pd.read_parquet(C / "B.parquet")
sn = snap_history(pd.read_parquet("data/raw/snap_counts.parquet"), pd.read_parquet("data/raw/weekly_rosters.parquet")); inj = pd.read_parquet("data/raw/injuries.parquet")
if a.check:
    h = pd.read_parquet(a.check)
    for prop in ("rec_yds", "rb_rush_yds"):
        m = train_shadow(prop, cfg, specs[prop], A, B, sn, inj, (2026, 12)); x = h[h.prop == prop]; k = pd.MultiIndex.from_frame(x[KEY])
        fa, fb = (f.drop_duplicates(KEY).set_index(KEY, drop=False).loc[k].reset_index(drop=True) for f in (A, B))
        _, _, p = m.predict(fb, hazard_features(fa, m.volume, sn, inj), x.line); gap = float(np.abs(p - x.p_C3.to_numpy()).max())
        print("holdout parity", prop, len(x), "max gap", gap); assert gap < 1e-9
Path(a.out).mkdir(parents=True, exist_ok=True); rep = {}
for prop in ("rec_yds", "rb_rush_yds"):
    m = train_shadow(prop, cfg, specs[prop], A, B, sn, inj, (a.season, a.week + int(a.through))); f = Path(a.out) / f"{prop}.joblib"; joblib.dump(m, f, compress=3)
    rep[prop] = {**m.metadata, "latest_row": [int(v) for v in A[(A.season == a.season) & (A.week <= a.week)][["season", "week"]].max()], "file": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
Path(a.out, "manifest.json").write_text(json.dumps({"scikit_learn": sklearn.__version__, "completed_2026_games": 225, "props": rep}, indent=2)); print(json.dumps(rep, indent=1))
