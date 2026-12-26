"""Pre-registered: reports/2026_12_26_ladder_preregistration.md. Args: cache_dir ledger.csv out.json"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.enrichment import _clean_team, _name_key
from wshlx_nfl_props.participation import neighbour_tail, participation_zeros, price_matched_point
from wshlx_nfl_props.shadow_v07 import score_board, snap_history, train_shadow

warnings.filterwarnings("ignore"); C = Path(sys.argv[1]); L = pd.read_csv(sys.argv[2]); add = yaml.safe_load(Path("config/addon_v02.yaml").read_text())["models"]; cfg = yaml.safe_load(Path("config/model_config.yaml").read_text()); sp = {**yaml.safe_load(Path("config/champion_specs.yaml").read_text())["champions"], **add}; cfg["models"] = {**cfg["models"], **add}
P = ["rec_yds", "rb_rush_yds", "te_rec_yds", "receptions"]; L = L[L.prop.isin(P)].copy(); A, B = (pd.read_parquet(C / f"{x}.parquet") for x in "AB"); d = load_raw(); sn = snap_history(d["snap_counts"], d["weekly_rosters"]); rows = []
s = d["schedules"]; s = s[(s.season == 2026) & (s.game_type == "REG")]; opp = {(w, _clean_team(a)): b for w, h, v in zip(s.week, s.home_team, s.away_team) for a, b in ((h, v), (v, h))}; L["season"] = 2026; L["opponent"] = [_clean_team(opp[(w, _clean_team(t))]) for w, t in zip(L.week, L.team)]
ps = d["player_stats"]; ps = ps[(ps.season == 2026) & (ps.season_type == "REG")].set_index(["week", "player_id"]); z = participation_zeros(d["player_stats"], d["snap_counts"], d["weekly_rosters"]); z = set(zip(z[z.season == 2026].week, z[z.season == 2026].player_id)); ST = dict(rec_yds="receiving_yards", te_rec_yds="receiving_yards", rb_rush_yds="rushing_yards", receptions="receptions")
for wk, x in L.groupby("week"):
    M = {p: train_shadow(p, cfg, sp[p], A, B, sn, d["injuries"], (2026, wk)) for p in x.prop.unique()}; o = score_board(x, M, d); o = o[o.v07_point.notna()]
    for r in o.itertuples():
        m = M[r.prop]; act = float(ps.loc[(wk, r.player_id), ST[r.prop]]) if (wk, r.player_id) in ps.index else 0.0 if (wk, r.player_id) in z else np.nan
        if np.isnan(act): continue
        assert (act > r.line) == bool(r.y), (r.player_display_name, r.prop, act, r.line, r.y)
        cnt = r.prop == "receptions"; ns = sorted({max(1, int(f * r.line)) if cnt else max(5, int(f * r.line // 5 * 5)) for f in (.25, .4, .55, .7)}); ns = [n for n in ns if n < r.line]
        q = price_matched_point(r.v07_point, r.line, r.fair_over, m.cal_point, m.cal_resid, m.k, m.cal_low, r.v07_low_usage_probability)
        if not ns or np.isnan(q): rows.append(dict(player=r.player_display_name, prop=r.prop, skipped=True)); continue
        f = lambda pt: neighbour_tail(np.full(len(ns), pt), np.array(ns) - .5, m.cal_point, m.cal_resid, m.k, m.cal_low, np.full(len(ns), r.v07_low_usage_probability))
        for n, a, b in zip(ns, f(r.v07_point), f(q)): rows.append(dict(slate=r.slate, week=wk, player=r.player_display_name, prop=r.prop, main=r.line, point=r.v07_point, price_point=q, n=n, actual=act, hit=act >= n, MODEL=a, PRICE=b, skipped=False))
R = pd.DataFrame(rows); print("rows skipped", int(R.skipped.sum()), "of", len(L)); R = R[~R.skipped].copy(); lg = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99))); R["BLEND"] = 1 / (1 + np.exp(-(lg(R.MODEL) + lg(R.PRICE)) / 2)); R["hit"] = R.hit.astype(int); R["fam"] = np.where(R.prop.eq("receptions"), "receptions", "yards"); V = ["MODEL", "PRICE", "BLEND"]
br = lambda x: {v: round(float(((x[v] - x.hit) ** 2).mean()), 5) for v in V}; ll = lambda x: {v: round(float(-(x.hit * np.log(np.clip(x[v], .01, .99)) + (1 - x.hit) * np.log(1 - np.clip(x[v], .01, .99))).mean()), 5) for v in V}
g = (R.slate + R.player); u = g.unique(); ix = {k: np.where(g == k)[0] for k in u}; rng = np.random.default_rng(42); H = R.hit.to_numpy()
def ci(v): dd = (R[v].to_numpy() - H) ** 2 - (R.MODEL.to_numpy() - H) ** 2; return [round(float(q), 5) for q in np.quantile([dd[np.concatenate([ix[k] for k in rng.choice(u, len(u))])].mean() for _ in range(2000)], [.025, .975])]
hi = {v: {f"{a:.2f}+": dict(legs=int((R[v] >= a).sum()), stated=round(float(R.loc[R[v] >= a, v].mean()), 3), hit=round(float(R.loc[R[v] >= a, "hit"].mean()), 3)) for a in (.85, .9)} for v in V}
out = dict(numbers=len(R), props=int(R.groupby(["slate", "player", "prop"]).ngroups), hit_rate=round(float(H.mean()), 3), mean_chance={v: round(float(R[v].mean()), 3) for v in V}, brier=br(R), log_loss=ll(R), by_family={k: br(x) for k, x in R.groupby("fam")}, by_prop={k: dict(n=len(x), **br(x)) for k, x in R.groupby("prop")}, christmas={**br(R[R.week == 16]), "n": int((R.week == 16).sum())}, versus_model={v: ci(v) for v in V[1:]}, high=hi)
R.to_csv(C / "ladder_rows.csv", index=False); Path(sys.argv[3]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
