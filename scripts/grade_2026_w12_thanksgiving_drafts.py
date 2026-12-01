"""Grade original Thanksgiving pregame outputs; not official locks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.features import normalize_player_stats, TARGET_ALIASES
from wshlx_nfl_props.enrichment import _clean_team
from wshlx_nfl_props.grade import TARGETS
from wshlx_nfl_props.game_grade import grade_game_markets
d=load_raw()
raw=d["player_stats"]
for target in TARGETS.values():
    assert any(c in raw for c in TARGET_ALIASES[target]), target
h=normalize_player_stats(raw)
h["team"]=h.team.map(_clean_team)
p=pd.read_csv("predictions/drafts/2026_w12_thanksgiving_pregame_props.csv")
assert len(p)==92 and p.status.eq("BET").sum()==39
ctx=pd.read_csv("predictions/drafts/2026_w12_thanksgiving_reviewed_candidates.csv")
assert len(ctx)==6
key=["season","week","team","player_display_name","prop","line"]
assert not p.duplicated(key).any()
ctx_keys=set(map(tuple,ctx[key].to_numpy()))
def grade(row, side):
    if pd.isna(row.actual): return "UNRESOLVED"
    if row.prop=="sack_yes": return "WIN" if row.actual>0 else "LOSS"
    if row.actual==row.line: return "PUSH"
    return "WIN" if ((row.actual>row.line)==(side=="OVER")) else "LOSS"
actual=[];reasons=[]
for r in p.itertuples():
    q=h[(h.season==r.season)&(h.week==r.week)&(h.team==r.team)&(h.player_display_name.str.lower()==r.player_display_name.lower())]
    if len(q)!=1:
        actual.append(np.nan);reasons.append("missing or ambiguous team/name/week stat row; participation review required")
    else:
        a=q.iloc[0][TARGETS[r.prop]]
        actual.append(float(a) if pd.notna(a) else np.nan);reasons.append("matched team/name/week stat row; participation not independently verified")
p["actual"]=actual;p["actual_note"]=reasons
p["grade"]=[grade(r,r.pick) for r in p.itertuples()]
p["v05_grade"]=[grade(r,r.v05_pick) if pd.notna(r.v05_pick) else "N/A" for r in p.itertuples()]
p["selected_odds"]=np.where(p.pick.eq("YES"),p.yes_odds,np.where(p.pick.eq("OVER"),p.over_odds,p.under_odds))
p["units"]=np.where(p.grade.eq("LOSS"),-1,np.where(p.grade.eq("WIN"),np.where(p.selected_odds>0,p.selected_odds/100,100/p.selected_odds.abs()),np.where(p.grade.eq("PUSH"),0,np.nan)))
p["reviewed_candidate"]=[tuple(r) in ctx_keys for r in p[key].to_numpy()]
p["top10_unreviewed"]=p.index.isin(p.sort_values(["model_probability"]+key,ascending=[False]+[True]*len(key)).head(10).index)
out=Path("grading/2026_w12_thanksgiving");out.mkdir(parents=True,exist_ok=False)
p.to_csv(out/"prop_diagnostic_results.csv",index=False)
rows=[]
def summarize(label,x,col="grade",units=True):
    counts=x[col].value_counts()
    w=int(counts.get("WIN",0));l=int(counts.get("LOSS",0));push=int(counts.get("PUSH",0));u=int(counts.get("UNRESOLVED",0))
    rows.append({"card":label,"rows":len(x),"wins":w,"losses":l,"pushes":push,"unresolved":u,"hit_rate":w/(w+l) if w+l else None,"hypothetical_units":float(x.units.sum()) if units else None,"status":"diagnostic_not_official"})
summarize("all_v03",p)
summarize("top10_unreviewed",p[p.top10_unreviewed])
summarize("raw_v03",p[p.status.eq("BET")])
summarize("reviewed_candidates",p[p.reviewed_candidate])
matched=p[p.v05_pick.notna()]
summarize("matched_v03",matched)
summarize("matched_v05",matched,"v05_grade",False)
for prop,x in p.groupby("prop"):
    summarize("all_"+prop,x)
    summarize("raw_"+prop,x[x.status.eq("BET")])
for game,x in p.groupby("home_team"):
    summarize("raw_"+game,x[x.status.eq("BET")])
pd.DataFrame(rows).to_csv(out/"prop_summary.csv",index=False)
games=pd.read_csv("predictions/drafts/2026_w12_thanksgiving_pregame_game_shadow.csv")
s=d["schedules"]
g,gs=grade_game_markets(games,s)
allg,alls=grade_game_markets(games.assign(spread_status="BET",ml_status="BET",total_status="BET"),s)
assert g[["home_score","away_score"]].notna().all().all()
g.to_csv(out/"game_raw_results.csv",index=False);gs.to_csv(out/"game_raw_summary.csv",index=False)
allg.to_csv(out/"game_all_results.csv",index=False);alls.to_csv(out/"game_all_summary.csv",index=False)
print("PROP_SUMMARY_START");print(pd.DataFrame(rows).to_csv(index=False));print("PROP_SUMMARY_END")
print("PROP_GRADES_START");print(p[["player_display_name","team","prop","line","pick","actual","grade","status","v05_grade","reviewed_candidate","top10_unreviewed"]].to_csv(index=False));print("PROP_GRADES_END")
print("GAME_RAW_SUMMARY_START");print(gs.to_csv(index=False));print("GAME_RAW_SUMMARY_END")
print("GAME_ALL_SUMMARY_START");print(alls.to_csv(index=False));print("GAME_ALL_SUMMARY_END")
