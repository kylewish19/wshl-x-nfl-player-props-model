"""v0.7 participation shadow (rec_yds, rb_rush_yds). Shadow only: never feeds an official card or gate."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from .enrichment import _clean_team, _name_key
from .features import model_feature_columns
from .models import _make_pipeline
from .participation import neighbour_tail, participation_zeros
from .predict import build_prop_rows

KEY = ["season", "week", "player_id"]
BOARD_NAMES = {("BAL", "Matt Hibner"): "Matthew Hibner", ("WAS", "Chigoziem Okonkwo"): "Chig Okonkwo"}  # FanDuel spelling -> roster spelling
USAGE = {"rec_yds": ("targets", 1.5), "rb_rush_yds": ("rushing_attempts", 2),
         "receptions": ("targets", 1.5), "te_rec_yds": ("targets", 1.5)}  # last two: add-on v0.2 card only
HAZARD = ["r3vol", "lag", "unst", "ratio", "hist", "snap_l1", "snap_r3", "questionable", "limited", "dnp", "snap_drop"]


def snap_history(snaps, rosters):
    ids = rosters.dropna(subset=["pfr_id", "gsis_id"])[["pfr_id", "gsis_id"]].drop_duplicates()
    ids = ids[~ids.pfr_id.duplicated(keep=False)].set_index("pfr_id").gsis_id
    s = snaps[snaps.game_type == "REG"].copy(); s["player_id"] = s.pfr_player_id.map(ids)
    return s[s.player_id.notna()].drop_duplicates(KEY).sort_values(KEY)[KEY + ["offense_pct"]]


def hazard_features(base, vol, snaps, injuries):
    """Pregame-only inputs of the low-usage model. `base` holds stat-row history features, one row per KEY."""
    b = base[KEY].reset_index(drop=True)
    b["r3vol"], b["lag"], b["hist"] = (base[c].to_numpy(float) for c in (vol + "_r3", vol + "_lag1", "history_games"))
    b["unst"] = (b.lag - b.r3vol).abs() / np.maximum(b.r3vol, 1); b["ratio"] = b.lag / np.maximum(b.r3vol, .5)
    s = pd.concat([snaps, b[KEY].merge(snaps[KEY], how="left", indicator=True).query("_merge=='left_only'")[KEY]], ignore_index=True).sort_values(KEY)
    g = s.groupby("player_id").offense_pct
    s["snap_l1"] = g.shift(1); s["snap_r3"] = g.transform(lambda q: q.shift(1).rolling(3, min_periods=1).mean())
    i = injuries.sort_values([c for c in ["season", "week", "date_modified"] if c in injuries]).drop_duplicates(["season", "week", "gsis_id"], keep="last")
    i = pd.DataFrame({"season": i.season, "week": i.week, "player_id": i.gsis_id,
                      "questionable": i.report_status.astype(str).str.contains("Quest").astype(float),
                      "limited": i.practice_status.astype(str).str.contains("Limited").astype(float),
                      "dnp": i.practice_status.astype(str).str.contains("Did Not").astype(float)})
    b = b.merge(s[KEY + ["snap_l1", "snap_r3"]], on=KEY, how="left").merge(i, on=KEY, how="left")
    b[["questionable", "limited", "dnp"]] = b[["questionable", "limited", "dnp"]].fillna(0); b["snap_drop"] = b.snap_l1 - b.snap_r3
    return b[HAZARD]


@dataclass
class ParticipationShadow:
    prop: str
    target: str
    volume: str
    minimum: float
    numeric: list
    categorical: list
    pipeline: object
    hazard_model: object
    cal_point: np.ndarray
    cal_resid: np.ndarray
    cal_low: np.ndarray
    metadata: dict
    k: int = 400

    def predict(self, rows_b, hazard_rows, line):
        """Return projected yards, low-usage probability and P(over)."""
        x = rows_b.copy()
        for c in self.categorical: x[c] = x[c].astype(object).where(x[c].notna(), "__MISSING__").astype(str)
        point = self.pipeline.predict(x[self.numeric + self.categorical]); hz = self.hazard_model.predict_proba(hazard_rows[HAZARD])[:, 1]
        return point, hz, neighbour_tail(point, np.asarray(line, float), self.cal_point, self.cal_resid, self.k, self.cal_low, hz)


def train_shadow(prop, cfg, spec, A, B, snaps, injuries, cutoff, cal_years=(2023, 2024, 2025)):
    """cutoff = (season, week): only rows strictly before it are used anywhere."""
    s = cfg["models"][prop]; vol, minimum = USAGE[prop]; t = s["target"]; seed = cfg["random_state"]
    pick = lambda f: f[f.position.isin(s["positions"]) & (f.history_games >= cfg["min_history_games"])
                       & (f.season * 100 + f.week < cutoff[0] * 100 + cutoff[1])].drop_duplicates(KEY).copy()
    a, b = pick(A), pick(B)
    num, cat = model_feature_columns(b, feature_set=spec["feature_set"]); num = [c for c in num if c != "participation_zero"]
    for c in cat: b[c] = b[c].astype(object).where(b[c].notna(), "__MISSING__").astype(str)
    fit = lambda d: _make_pipeline("regression", spec["algorithm"], num, cat, seed).fit(d[num + cat], d[t])
    low = pd.Series((a[vol] < .5 * a[vol + "_r3"]).to_numpy(), index=pd.MultiIndex.from_frame(a[KEY]))
    cal = pd.concat([b[b.season == y].assign(pt=fit(b[b.season < y]).predict(b[b.season == y][num + cat])) for y in cal_years])
    e = a[a[vol + "_r3"] >= minimum]
    clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=1., random_state=seed)
    clf.fit(hazard_features(e, vol, snaps, injuries), e[vol].to_numpy() < .5 * e[vol + "_r3"].to_numpy())
    meta = dict(version="0.7.0-participation-shadow", status="shadow_only", cutoff_exclusive=list(cutoff), point_rows=len(b),
                participation_zero_rows=int(b.participation_zero.sum()), calibration_rows=len(cal), hazard_rows=len(e),
                algorithm=spec["algorithm"], feature_set=spec["feature_set"], calibration_years=list(cal_years))
    return ParticipationShadow(prop, t, vol, minimum, num, cat, fit(b), clf, cal.pt.to_numpy(), (cal[t] - cal.pt).to_numpy(),
                               low.reindex(pd.MultiIndex.from_frame(cal[KEY])).fillna(False).to_numpy(bool), meta)


def score_board(board, models, d):
    """Pregame scoring of a prop board. History is cut strictly before the board's week. No status or pick label."""
    wk = board[["season", "week"]].drop_duplicates(); assert len(wk) == 1, "one target week per call"
    season, week = map(int, wk.iloc[0]); before = lambda f: f[f.season * 100 + f.week < season * 100 + week]
    ps = before(d["player_stats"]); z = participation_zeros(ps, before(d["snap_counts"]), d["weekly_rosters"])
    b = board[board.prop.isin(models)].copy().reset_index(drop=True)
    for c in ("team", "opponent"): b[c] = b[c].map(_clean_team).replace({"LAR": "LA"})
    # Match on the target-week roster, not on name history alone.
    ro = d["weekly_rosters"]; ro = ro[(ro.season == season) & (ro.week == week)].copy()
    ro["k"] = ro.full_name.map(_name_key) + "|" + ro.team.map(_clean_team).replace({"LAR": "LA"})
    ids = ro.drop_duplicates(["k", "gsis_id"]).groupby("k").gsis_id.agg(lambda q: q.iloc[0] if len(q) == 1 else None)
    b["player_id"] = [ids.get(f"{_name_key(BOARD_NAMES.get((t, n), n))}|{t}") for n, t in zip(b.player_display_name, b.team)]
    act = ro.drop_duplicates("gsis_id").set_index("gsis_id").status; last = ps.groupby("player_id").season.max()
    names = ps.sort_values(["season", "week"]).drop_duplicates("player_id", keep="last").set_index("player_id").player_display_name
    b["player_display_name_board"] = b.player_display_name; b["player_display_name"] = b.player_id.map(names)
    b["v07_note"] = np.where(b.player_id.isna(), "not on target-week roster or ambiguous", np.where(b.player_display_name.isna(), "no stat history", ""))
    # Practice-squad, injured or long-absent players have no usable current role.
    b.loc[b.v07_note.eq("") & b.player_id.map(act).ne("ACT"), "v07_note"] = "not on the active roster"
    b.loc[b.v07_note.eq("") & b.player_id.map(last).ne(season), "v07_note"] = "no games this season"
    ok = b[b.v07_note.eq("")].copy(); b[["v07_point", "v07_low_usage_probability", "v07_probability_over"]] = np.nan
    if len(ok):
        fa, fb = (build_prop_rows(h, ok, d["schedules"], pbp=before(d["pbp"])) for h in (ps, pd.concat([ps, z], ignore_index=True)))
        for f in (fa, fb):
            assert (f.player_id.to_numpy() == ok.player_id.to_numpy()).all(), "identity mismatch"
            assert ((f.season == season) & (f.week == week)).all()
        sn = before(snap_history(d["snap_counts"], d["weekly_rosters"]))
        for prop, m in models.items():
            j = ok.prop.eq(prop).to_numpy(); A1, B1, o = fa[j].reset_index(drop=True), fb[j].reset_index(drop=True), ok[j]
            el = ((A1[m.volume + "_r3"] >= m.minimum) & (A1.history_games >= 3)).to_numpy()
            b.loc[o.index[~el], "v07_note"] = "below tested usage or history minimum"
            if el.any():
                u = A1[el].drop_duplicates(KEY); h = hazard_features(u, m.volume, sn, d["injuries"]); h.index = pd.MultiIndex.from_frame(u[KEY])
                h = h.loc[pd.MultiIndex.from_frame(A1[el][KEY])].reset_index(drop=True)
                pt, hz, p = m.predict(B1[el], h, o.line[el]); b.loc[o.index[el], ["v07_point", "v07_low_usage_probability", "v07_probability_over"]] = np.c_[pt, hz, p]
    b["player_display_name"] = b.player_display_name_board
    return b.drop(columns="player_display_name_board")
