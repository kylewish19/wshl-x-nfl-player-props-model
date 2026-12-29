"""Pregame v0.3 / v0.5 draft for any FanDuel board, from the pinned manifest. Draft only: locks nothing.

Player names are resolved to the target-week roster and then to the stat-feed spelling. Rows that cannot be
scored are written to excluded.csv with a reason; one bad row never drops the slate.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, sklearn, yaml
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.enrichment import _clean_team, _name_key
from wshlx_nfl_props.features import normalize_player_stats
from wshlx_nfl_props.models import load_model
from wshlx_nfl_props.predict import predict_lines
from wshlx_nfl_props.reporting import KEY

ADDON = {"receptions", "te_rec_yds"}; SHARED = ["qb_pass_yds", "rb_rush_yds", "rec_yds"]
# Reviewed book-to-roster spellings only. (team, book name) -> roster name.
ALIAS = {("DEN", "Quandarrius Robinson"): "Que Robinson", ("IND", "JT Tuimoloau"): "Jaylahn Tuimoloau", ("MIA", "Josh Uche"): "Joshua Uche"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("board"); ap.add_argument("--manifest", default=Path("config/live_manifest.txt").read_text().strip()); ap.add_argument("--outdir", required=True); a = ap.parse_args()
    man = json.loads(Path(a.manifest).read_text()); assert man["status"] == "ready_for_reviewed_drafts" and sklearn.__version__ == man["scikit_learn"]
    cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); specs = yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"]; d = load_raw(); now = pd.Timestamp.now(tz="UTC"); cutoff = pd.Timestamp(man["training_cutoff"])
    s = d["schedules"]; reg = s[(s.season == 2026) & (s.game_type == "REG")].copy(); reg["k"] = pd.to_datetime(reg.gameday + " " + reg.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    for c in ("home_team", "away_team"): reg[c] = reg[c].map(_clean_team)
    done = reg[reg.k < cutoff]; assert len(done) == man["completed_games"] and done.home_score.notna().all(), "history does not match the manifest"
    assert set(d["pbp"].loc[d["pbp"].season == 2026, "game_id"].dropna().astype(str)) == set(done.game_id.astype(str)), "games after the cutoff are present"
    x = pd.read_csv(a.board); assert len(x) and x.sportsbook.eq("FanDuel").all() and not x.duplicated(KEY).any() and x.week.nunique() == 1 and x.season.eq(2026).all()
    week = int(x.week.iloc[0]); assert (x.line % 1 == .5).all() and x.loc[x.prop.eq("sack_yes"), "line"].eq(.5).all()
    ob = pd.to_datetime(x.observed_at_utc, utc=True); assert ((ob >= cutoff) & (ob <= now)).all(), "bad observation time"
    for c in ("over_odds", "under_odds", "yes_odds"): x[c] = pd.to_numeric(x[c], errors="coerce"); assert (x[c].isna() | x[c].abs().ge(100)).all()
    h = normalize_player_stats(d["player_stats"]); h["t"] = h.team.map(_clean_team); ro = d["weekly_rosters"]; ro = ro[(ro.season == 2026) & (ro.week == week)].copy(); ro["t"], ro["k"] = ro.team.map(_clean_team), ro.full_name.map(_name_key)
    ok, bad = [], []
    for r in x.to_dict("records"):
        t, o = _clean_team(r["team"]), _clean_team(r["opponent"]); g = reg[(reg.week == week) & (((reg.home_team == t) & (reg.away_team == o)) | ((reg.away_team == t) & (reg.home_team == o)))]; why = None
        name = ALIAS.get((t, r["player_display_name"]), r["player_display_name"]); q = ro[(ro.t == t) & (ro.k == _name_key(name))]; hist = h[h.player_id == q.gsis_id.iloc[0]] if q.gsis_id.nunique() == 1 else h.iloc[:0]
        if len(g) != 1 or g.k.iloc[0] <= max(now, pd.Timestamp(r["observed_at_utc"])): why = "game not verified pregame"
        elif r["prop"] in ADDON: why = "add-on market, scored separately"
        elif r["prop"] not in cfg["models"]: why = "unsupported market"
        elif q.gsis_id.nunique() != 1: why = "not on target-week roster or ambiguous"
        elif q.status.iloc[0] != "ACT": why = f"roster status {q.status.iloc[0]}"
        elif len(hist) < cfg["min_history_games"]: why = "insufficient history"
        elif ((hist.season == 2026) & (hist.week >= week)).any(): why = "target-week history present"
        else:
            last = hist.sort_values(["season", "week"]).iloc[-1]
            if last.t != t or last.position not in cfg["models"][r["prop"]]["positions"]: why = "latest team or position mismatch"
            elif h[h.player_display_name.str.lower() == last.player_display_name.lower()].player_id.nunique() != 1: why = "name shared by two players in history"
        if why: bad.append({**r, "reason": why}); continue
        # The feature frame keys opponents and teams by the raw feed code, which is LA for the Rams.
        raw = lambda z: "LA" if z == "LAR" else z
        ok.append({**r, "board_name": r["player_display_name"], "player_display_name": last.player_display_name, "player_id": last.player_id, "team": raw(t), "opponent": raw(o), "kickoff_utc": g.k.iloc[0].isoformat()})
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=False); pd.DataFrame(bad, columns=list(x.columns) + ["reason"]).to_csv(out / "excluded.csv", index=False); assert ok, "nothing to score"; x = pd.DataFrame(ok)
    lw = int(done.week.max())
    for p, sp in specs.items():
        m = load_model(p, root=man["official"]["model_root"]); assert (m.estimator_name, m.feature_set) == (sp["algorithm"], sp["feature_set"]) and m.validation_metrics["latest_week"] == lw
    pr = lambda q, root: predict_lines(q, h.drop(columns="t"), d["schedules"], d["pbp"], model_root=root, probability_floor=cfg["official_probability_floor"], min_prob_edge=cfg["minimum_probability_edge"], auxiliary=d)
    y = pr(x, man["official"]["model_root"]); sh = x[x.prop.isin(SHARED)]; ren = {"pick": "v05_pick", "model_probability": "v05_probability", "model_point": "v05_point"}
    if len(sh): y = y.merge(pr(sh, man["shadow"]["model_root"])[KEY + list(ren)].rename(columns=ren), on=KEY, how="left", validate="one_to_one")
    else: y[list(ren.values())] = np.nan
    y["v05_required"] = y.prop.isin(SHARED); y["v05_agreement"] = ~y.v05_required | y.pick.eq(y.v05_pick)
    assert len(y) == len(x) and y.model_probability.between(0, 1).all() and np.isfinite(y.model_point).all() and not y[y.v05_required].v05_point.isna().any()
    y.to_csv(out / "predictions.csv", index=False)
    (out / "provenance.json").write_text(json.dumps({"status": "draft_only", "created_at_utc": now.isoformat(), "board": a.board, "board_sha256": hashlib.sha256(Path(a.board).read_bytes()).hexdigest(), "scored": len(y), "excluded": len(bad), "manifest": man}, indent=2))
    print(f"scored {len(y)}, excluded {len(bad)}")


if __name__ == "__main__": main()
