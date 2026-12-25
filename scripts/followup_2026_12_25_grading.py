"""Append-only: grade the archived Thanksgiving game shadow, settle the last open sack PASS,
and recompute diagnostic card totals from row-level files. Never edits earlier grades."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path("grading/2026_12_25_followup")
OUT.mkdir(parents=True, exist_ok=False)
G = Path("grading"); C = G / "2026_12_25_catchup"; D = Path("predictions/drafts")
sched = pd.read_parquet("data/raw/schedules.parquet")


def units(grade, odds):
    if grade == "LOSS": return -1.0
    if grade in ("PUSH", "VOID"): return 0.0
    if grade == "WIN": return odds / 100 if odds > 0 else 100 / abs(odds)
    return np.nan


# 1. Thanksgiving game shadow, original archived directions and prices only.
g = pd.read_csv(D / "2026_w12_thanksgiving_pregame_game_shadow.csv")
rows = []
for r in g.itertuples():
    m = sched[(sched.season == r.season) & (sched.week == r.week) & (sched.game_type == "REG")
              & (sched.home_team == r.home_team) & (sched.away_team == r.away_team)]
    assert len(m) == 1 and m.home_score.notna().all() and m.away_score.notna().all()
    m = m.iloc[0]
    kickoff = pd.Timestamp(f"{m.gameday} {m.gametime}", tz="America/New_York").tz_convert("UTC")
    margin, total = m.home_score - m.away_score, m.home_score + m.away_score
    for market in ("spread", "ml", "total"):
        pick, status = getattr(r, market + "_pick"), getattr(r, market + "_status")
        side = str(pick).split()[0]
        if market == "total":
            sign = 1 if side == "OVER" else -1
            delta, odds = sign * (total - r.total_line), r.over_odds if sign == 1 else r.under_odds
        else:
            assert side in (r.home_team, r.away_team)
            home = side == r.home_team
            if market == "spread":
                delta = (margin + r.home_spread) * (1 if home else -1)
                odds = r.home_spread_odds if home else r.away_spread_odds
            else:
                delta, odds = margin * (1 if home else -1), r.home_ml if home else r.away_ml
        grade = "WIN" if delta > 0 else "LOSS" if delta < 0 else "PUSH"
        rows.append(dict(season=r.season, week=r.week, away_team=r.away_team, home_team=r.home_team,
                         away_score=m.away_score, home_score=m.home_score, market=market, pick=pick,
                         status=status, probability=getattr(r, market + "_probability"), odds=odds, grade=grade,
                         hypothetical_units=units(grade, odds), observed_at_utc=r.observed_at_utc,
                         observed_before_kickoff=bool(pd.Timestamp(r.observed_at_utc) < kickoff)))
tg = pd.DataFrame(rows)
assert len(tg) == 9
tg.to_csv(OUT / "thanksgiving_game_shadow_results.csv", index=False)

# 2. Last unresolved sack PASS: official weekly roster status decides participation.
ros = pd.read_parquet("data/raw/weekly_rosters.parquet")
sn = pd.read_parquet("data/raw/snap_counts.parquet")
q = ros[(ros.season == 2026) & (ros.week == 13) & (ros.team == "TEN") & (ros.full_name == "John Franklin-Myers")]
z = sn[(sn.season == 2026) & (sn.week == 13) & (sn.team == "TEN") & (sn.player == "John Franklin-Myers")]
assert len(q) == 1 and q.iloc[0].status == "INA" and z.empty
pd.DataFrame([dict(source="sunday_early_player_diagnostic.csv", season=2026, week=13, team="TEN",
                   player_display_name="John Franklin-Myers", prop="sack_yes", line=.5, pick="YES", status="PASS",
                   original_grade="UNRESOLVED", grade="VOID", units=0.0, gsis_id=q.iloc[0].gsis_id,
                   evidence="nflverse weekly roster status INA (inactive) for week 13; no snap-count row")]
             ).to_csv(OUT / "franklin_myers_resolution.csv", index=False)

# 3. Recompute every diagnostic card from rows + supplements.
sup = pd.read_csv(C / "unresolved_identity_pbp_supplement.csv")
fu = pd.read_csv(C / "prior_unresolved_followup.csv")
KEY = ["team", "player_display_name", "prop", "line"]


def tally(x, label, slate, col="grade", ucol="units"):
    c = x[col].value_counts()
    return dict(slate=slate, card=label, rows=len(x), wins=int(c.get("WIN", 0)), losses=int(c.get("LOSS", 0)),
                pushes=int(c.get("PUSH", 0)), voids=int(c.get("VOID", 0)), unresolved=int(c.get("UNRESOLVED", 0)),
                hypothetical_units=round(float(x[ucol].fillna(0).sum()), 4) if ucol in x else None)


out = []
p = pd.read_csv(C / "sunday_early_player_diagnostic.csv")
for s in sup[sup.source.eq("sunday_early_player_diagnostic.csv") & sup.grade.ne("UNRESOLVED")].itertuples():
    k = p.team.eq(s.team) & p.player_display_name.eq(s.player_display_name) & p.prop.eq(s.prop) & p.line.eq(s.line)
    assert k.sum() == 1 and p.loc[k, "grade"].eq("UNRESOLVED").all()
    p.loc[k, ["grade", "actual", "units", "v05_units"]] = [s.grade, s.actual, s.units, s.v05_units]
    if pd.notna(p.loc[k, "v05_pick"]).all(): p.loc[k, "v05_grade"] = s.v05_grade
k = p.player_display_name.eq("John Franklin-Myers") & p.grade.eq("UNRESOLVED")
assert k.sum() == 1
p.loc[k, ["grade", "units"]] = ["VOID", 0.0]
sl = "2026 W13 Sunday early"
m = p[p.v05_pick.notna()]
out += [tally(p, "v0.3 all", sl), tally(p[p.raw], "v0.3 raw BET", sl), tally(p[p.top10], "Top 10 unreviewed", sl),
        tally(p[p.strict_consensus], "strict consensus", sl), tally(p[p.raw & ~p.strict_consensus], "raw outside consensus", sl),
        tally(m, "matched v0.3", sl), tally(m, "matched v0.5", sl, "v05_grade", "v05_units")]
gm = pd.read_csv(C / "sunday_early_game_diagnostic.csv")
out += [tally(gm, "game shadow all", sl), tally(gm[gm.status.eq("BET")], "game shadow raw", sl)]
t2 = tg.rename(columns={"hypothetical_units": "units"})
sl = "2026 W12 Thanksgiving"
out += [tally(t2, "game shadow all", sl), tally(t2[t2.status.eq("BET")], "game shadow raw", sl)]
for f, slate in [("2026_w12_thanksgiving_automated_diagnostic.csv", "2026 W12 Thanksgiving"),
                 ("2026_w12_mnf_boxscore_diagnostic.csv", "2026 W12 MNF"),
                 ("2026_w13_tnf_boxscore_diagnostic.csv", "2026 W13 TNF")]:
    x = pd.read_csv(G / f)
    if "units" not in x:  # Thanksgiving file stored no units: price from the archived pregame draft.
        dr = pd.read_csv(D / "2026_w12_thanksgiving_pregame_props.csv")
        x = x.merge(dr[KEY + ["pick", "over_odds", "under_odds", "yes_odds"]], on=KEY + ["pick"], how="left", validate="one_to_one")
        od = np.where(x.pick.eq("YES"), x.yes_odds, np.where(x.pick.eq("OVER"), x.over_odds, x.under_odds))
        assert np.isfinite(od.astype(float)).all()
        x["units"] = [units(g_, o_) for g_, o_ in zip(x.grade, od)]
    f2 = fu[fu.original_file.eq(f)][KEY + ["grade", "units"]]
    s2 = sup[sup.source.eq("prior_unresolved_followup.csv")][KEY + ["grade", "units"]]
    for s in pd.concat([f2[f2.grade.isin(["WIN", "LOSS", "PUSH"])], s2]).itertuples():
        k = x.team.eq(s.team) & x.player_display_name.eq(s.player_display_name) & x.prop.eq(s.prop) & x.line.eq(s.line) & x.grade.eq("UNRESOLVED")
        if k.sum() == 1: x.loc[k, ["grade", "units"]] = [s.grade, s.units]
    out += [tally(x, "v0.3 all", slate), tally(x[x.status.eq("BET")], "v0.3 raw BET", slate)]
t = pd.DataFrame(out)
t.to_csv(OUT / "diagnostic_ledger_recomputed.csv", index=False)
(OUT / "notes.json").write_text(json.dumps({
    "status": "diagnostic_only; official record unchanged at 14-14",
    "thanksgiving_note": "Integer spread BUF -3 was archived as PASS and pushed; no pregame direction was altered.",
    "franklin_myers_note": "Unpriced-edge PASS row, inactive, void. No effect on raw, Top 10, consensus or official records.",
    "units_note": "One-unit hypothetical at archived draft prices; not verified as offered."}, indent=2))
print(tg.drop(columns=["season", "week"]).to_string()); print(t.to_string())
