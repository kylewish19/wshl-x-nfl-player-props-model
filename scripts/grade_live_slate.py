"""Grade locked live slates from nflverse. Verifies lock hashes and pregame timestamps first; writes a new folder only.
Args: outdir slate [slate ...]"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(sys.argv[1]); SL = sys.argv[2:]; L = Path("predictions/locked"); R = Path("data/raw")
STAT = dict(qb_pass_yds="passing_yards", qb_pass_tds="passing_tds", qb_rush_yds="rushing_yards", rb_rush_yds="rushing_yards", rec_yds="receiving_yards", te_rec_yds="receiving_yards", receptions="receptions", sack_yes="def_sacks")
ps = pd.read_parquet(R / "player_stats.parquet"); ps = ps[(ps.season == 2026) & (ps.season_type == "REG")].set_index(["week", "player_id"]); sn = pd.read_parquet(R / "snap_counts.parquet"); sn = sn[sn.season == 2026]
ro = pd.read_parquet(R / "weekly_rosters.parquet"); ro = ro[ro.season == 2026]; ids = ro.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id; sn["pid"] = sn.pfr_player_id.map(ids); played = sn.set_index(["week", "pid"])[["offense_snaps", "defense_snaps"]].max(axis=1)
sc = pd.read_parquet(R / "schedules.parquet"); sc = sc[sc.season == 2026]


def actual(w, pid, prop):
    if (w, pid) in ps.index: return float(ps.loc[(w, pid), STAT[prop]]), "stat row"
    if (w, pid) in played.index and np.max(played.loc[(w, pid)]) > 0: return 0.0, "snaps, no stat row"
    return np.nan, "did not play"


def units(g, o): return 0.0 if g in ("PUSH", "VOID") else -1.0 if g == "LOSS" else np.nan if pd.isna(o) else o / 100 if o > 0 else 100 / abs(o)
def grade(a, line, side): return "VOID" if np.isnan(a) else "PUSH" if a == line else "WIN" if (a > line) == (side != "UNDER") else "LOSS"
def tally(x, card, slate, g="grade", u="units", p=None):
    c = x[g].value_counts(); w, l = int(c.get("WIN", 0)), int(c.get("LOSS", 0)); r = dict(slate=slate, card=card, wins=w, losses=l, push_void=int(len(x) - w - l), units=round(float(x[u].sum()), 3), hit=round(w / max(w + l, 1), 3))
    if p: r["claimed"] = round(float(x.loc[x[g].isin(["WIN", "LOSS"]), p].mean()), 3)
    return r


OUT.mkdir(parents=True, exist_ok=False); P, G, T, N = [], [], [], []
for s in SL:
    k = json.loads((L / f"{s}_lock.json").read_text()); assert pd.Timestamp(k["locked_at_utc"]) < pd.Timestamp(k["kickoff_utc"])
    for f, h in k["sha256"].items(): assert hashlib.sha256((L / f).read_bytes()).hexdigest() == h, f"{f} changed since lock"
    m = pd.read_csv(Path("predictions/drafts") / s / "predictions.csv"); key = ["player_display_name", "prop", "line"]; has = lambda n: set(map(tuple, pd.read_csv(L / f"{s}_{n}.csv")[key].to_numpy()))
    for n in ("official_card", "top10_accuracy", "raw_bets", "strict_consensus"): z = has(n); m[n] = [t in z for t in map(tuple, m[key].to_numpy())]; assert m[n].sum() == len(z)
    m = m.merge(pd.read_csv(L / f"{s}_v07_shadow.csv")[["player_id", "prop", "v07_probability_over", "v07_point", "v07_low_usage_probability"]], on=["player_id", "prop"], how="left").merge(pd.read_csv(L / f"{s}_context_review.csv")[key + ["context_ok", "context_reason"]], on=key, how="left"); m["card_type"] = "champion"
    a = pd.read_csv(L / f"{s}_addon_shadow_card.csv"); a = a[a.probability_over.notna()].assign(card_type="addon", board_name=lambda q: q.player_display_name); x = pd.concat([m, a], ignore_index=True).assign(slate=s)
    x[["actual", "evidence"]] = [actual(w, i, p) for w, i, p in zip(x.week, x.player_id, x.prop)]; x["odds"] = np.where(x.pick.eq("YES"), x.yes_odds, np.where(x.pick.eq("OVER"), x.over_odds, x.under_odds)); x["grade"] = [grade(*t) for t in zip(x.actual, x.line, x.pick)]; x["units"] = [units(*t) for t in zip(x.grade, x.odds)]
    x["v05_grade"] = [grade(b, c, d) if isinstance(d, str) else None for b, c, d in zip(x.actual, x.line, x.v05_pick)]; x["v05_units"] = [units(b, u if c == "UNDER" else o) if isinstance(b, str) else np.nan for b, c, o, u in zip(x.v05_grade, x.v05_pick, x.over_odds, x.under_odds)]
    x["v07_pick"] = np.where(x.v07_probability_over.isna(), None, np.where(x.v07_probability_over >= .5, "OVER", "UNDER")); x["v07_grade"] = [grade(b, c, d) if isinstance(d, str) else None for b, c, d in zip(x.actual, x.line, x.v07_pick)]; x["v07_units"] = [units(b, u if c == "UNDER" else o) if isinstance(b, str) else np.nan for b, c, o, u in zip(x.v07_grade, x.v07_pick, x.over_odds, x.under_odds)]; x["fractional_sack"] = x.prop.eq("sack_yes") & x.actual.mod(1).gt(0); P.append(x)
    if (L / f"{s}_price_anchor_shadow.csv").exists():
        z = pd.read_csv(L / f"{s}_price_anchor_shadow.csv").assign(slate=s); z["actual"] = [actual(w, i, p)[0] for w, i, p in zip(z.week, z.player_id, z.prop)]; z["grade"] = [grade(*t) for t in zip(z.actual, z.line, z.pick)]; z["units"] = [units(*t) for t in zip(z.grade, z.selected_odds)]; N.append(z)
    g = pd.read_csv(L / f"{s}_game_shadow.csv").iloc[0]; c = lambda t: {"LAR": "LA"}.get(t, t); r = sc[(sc.week == g.week) & (sc.home_team == c(g.home_team))]; assert len(r) == 1; r = r.iloc[0]; mg, tot = r.home_score - r.away_score, r.home_score + r.away_score
    for mk in ("spread", "ml", "total"):
        pk = str(g[mk + "_pick"]); t = pk.split()[0]; home = c(t) == c(g.home_team)
        if mk == "total": d, o = (tot - g.total_line) * (1 if t == "OVER" else -1), g.over_odds if t == "OVER" else g.under_odds
        elif mk == "spread": d, o = (mg + g.home_spread) * (1 if home else -1), g.home_spread_odds if home else g.away_spread_odds
        else: d, o = mg * (1 if home else -1), g.home_ml if home else g.away_ml
        q = "WIN" if d > 0 else "LOSS" if d < 0 else "PUSH"; G.append(dict(slate=s, market=mk, pick=pk, status=g[mk + "_status"], probability=g[mk + "_probability"], odds=o, away_score=r.away_score, home_score=r.home_score, model_away=g.model_away_points, model_home=g.model_home_points, grade=q, units=units(q, o)))
P, G = pd.concat(P, ignore_index=True), pd.DataFrame(G)
if N:
    N = pd.concat(N, ignore_index=True); N.to_csv(OUT / "price_anchor_grades.csv", index=False); v = N[N.grade.isin(["WIN", "LOSS"])]; y = (v.actual > v.line).astype(int)
    T += [tally(N[N.status.eq("ANCHOR_BET")], "Price anchor bets", s) for s in ["BOTH"]] if N.status.eq("ANCHOR_BET").any() else []; (OUT / "price_anchor_brier.json").write_text(json.dumps({"rows": len(v), "price": float(((v.fair_over - y) ** 2).mean()), "model": float(((v.model_over - y) ** 2).mean()), "anchored": float(((v.anchored_over - y) ** 2).mean())}))
for s in [*SL, "BOTH"]:
    x = P if s == "BOTH" else P[P.slate == s]; g = G if s == "BOTH" else G[G.slate == s]; m, a = x[x.card_type.eq("champion")], x[x.card_type.eq("addon")]; v5, v7 = m[m.v05_grade.notna()], m[m.v07_grade.notna()]
    T += [tally(m[m[c].eq(True)], n, s, p="model_probability") for c, n in (("official_card", "Official"), ("top10_accuracy", "Top 10"), ("raw_bets", "Raw bet"), ("strict_consensus", "Strict consensus"))] + [tally(m, "v0.3 all props", s, p="model_probability"), tally(v5, "v0.3 on v0.5 rows", s), tally(v5, "v0.5", s, "v05_grade", "v05_units"), tally(v7, "v0.3 on v0.7 rows", s), tally(v7, "v0.7", s, "v07_grade", "v07_units"), tally(a[a.status.eq("SHADOW_BET")], "Add-on shadow bets", s, p="model_probability"), tally(a, "Add-on all", s, p="model_probability"), tally(g[g.status.eq("BET")], "Game shadow bets", s), tally(g, "Game shadow all", s)]
P.to_csv(OUT / "player_grades.csv", index=False); G.to_csv(OUT / "game_shadow_grades.csv", index=False); pd.DataFrame(T).to_csv(OUT / "summary.csv", index=False)
# files written beside a main lock: pregame supplements, no-sweat legs and alternate lines of each slate
def checked(n):
    k = json.loads((L / f"{n}_lock.json").read_text()); assert pd.Timestamp(k["locked_at_utc"]) < pd.Timestamp(k["kickoff_utc"]); assert all(hashlib.sha256((L / f).read_bytes()).hexdigest() == h for f, h in k["sha256"].items()); return k
def fill(x):
    x["actual"] = [actual(w, i, p)[0] for w, i, p in zip(x.week, x.player_id, x.prop)]; x["grade"] = [grade(*t) for t in zip(x.actual, x.line, x.pick)]; x["units"] = [units(g, o if d == "OVER" else u) for g, d, o, u in zip(x.grade, x.pick, x.over_odds, x.under_odds)]; return x
S1, LG, AL = [], [], []
for s in SL:
    for f in sorted(L.glob(f"{s}_*_lock.json")):
        n = f.name[:-10]; checked(n); m = n[len(s) + 1:]
        if m == "no_sweat":
            l = pd.read_csv(L / f"{s}_no_sweat_legs.csv").assign(slate=s); l["actual"] = [actual(w, i, q)[0] for w, i, q in zip(l.week, l.player_id, l.prop)]; LG.append(l)
            z = L / f"{s}_alt_line_check.csv"
            if z.exists(): AL.append(pd.read_csv(z).assign(slate=s))
        else:
            o = pd.read_csv(L / f"{n}_official_card.csv"); z = L / f"{n}_predictions.csv"; x = pd.read_csv(z) if z.exists() else o; x = fill(x).assign(slate=s, supplement=m); x["official_card"] = x.player_display_name.isin(set(o.player_display_name)); r = L / f"{n}_raw_bets.csv"; x["raw_bets"] = x.player_display_name.isin(set(pd.read_csv(r).player_display_name)) if r.exists() else False; S1.append(x)
            z = L / f"{n}_alt_line_check.csv"
            if z.exists(): AL.append(pd.read_csv(z).assign(slate=s))
if S1: pd.concat(S1, ignore_index=True).to_csv(OUT / "supplement_grades.csv", index=False)
hit = lambda v, n: np.where(np.isnan(v), "VOID", np.where(v >= n, "WIN", "LOSS"))
if LG: l = pd.concat(LG, ignore_index=True); l["grade"] = hit(l.actual.to_numpy(float), l.n); l.to_csv(OUT / "no_sweat_leg_grades.csv", index=False)
if AL:
    l = pd.concat(AL, ignore_index=True); q = pd.concat([P[["slate", "player_display_name", "prop", "actual"]], *[x[["slate", "player_display_name", "prop", "actual"]] for x in S1]], ignore_index=True).drop_duplicates(["slate", "player_display_name", "prop"]); l = l.merge(q, on=["slate", "player_display_name", "prop"], how="left")
    v = pd.concat([pd.read_csv(L / f"{s}_v07_shadow.csv").assign(slate=s) for s in SL]).set_index(["slate", "player_display_name", "prop"])[["week", "player_id"]]  # rows the main run refused
    for i in l.index[l.actual.isna()]:
        z = (l.slate[i], l.player_display_name[i], l.prop[i])
        if z in v.index: l.loc[i, "actual"] = actual(int(v.loc[z, "week"]), v.loc[z, "player_id"], z[2])[0]
    l["grade"] = hit(l.actual.to_numpy(float), l.n); l["units"] = [units(g, o) for g, o in zip(l.grade, l.over_odds)]; l.to_csv(OUT / "alternate_line_grades.csv", index=False)
f = L / "2026_w16_christmas_no_sweat_legs.csv"
if f.exists() and any(s in ("2026_w16_buf_den", "2026_w16_lar_sea") for s in SL):
    k = json.loads((L / "2026_w16_christmas_no_sweat_lock.json").read_text()); assert all(hashlib.sha256((L / n).read_bytes()).hexdigest() == h for n, h in k["sha256"].items()); l = pd.read_csv(f); l["actual"] = [actual(w, i, p)[0] for w, i, p in zip(l.week, l.player_id, l.prop)]; l["grade"] = np.where(l.actual >= l.n, "WIN", "LOSS"); l.to_csv(OUT / "no_sweat_leg_grades.csv", index=False)
    pr = pd.read_csv(L / "2026_w16_christmas_no_sweat_parlays.csv"); nm = {v: k for k, v in {**STAT}.items()}; lookup = P.drop_duplicates(["board_name", "prop"]).set_index(["board_name", "prop"]).actual; tr = {"receiving yards": ("rec_yds", "te_rec_yds"), "receptions": ("receptions",), "rushing yards": ("rb_rush_yds",), "passing yards": ("qb_pass_yds",)}; res = []
    for q in pr.itertuples(index=False):
        for z in q[1:5]:
            if isinstance(z, str): n = next(t for t in tr if z.endswith(t)); h = z[:-len(n)].strip().rsplit(" ", 1); v = next(lookup[(h[0], w)] for w in tr[n] if (h[0], w) in lookup.index); res.append(dict(parlay=q[0], leg=z, need=int(h[1][:-1]), actual=v, hit=v >= int(h[1][:-1])))
    pd.DataFrame(res).to_csv(OUT / "no_sweat_parlay_grades.csv", index=False)
