"""Supplemental identity/PBP grades and workload miss audit using archived 2026 data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.enrichment import _name_key,_clean_team,NAME_ALIASES,TEAM_ALIASES
from wshlx_nfl_props.features import first_present,TARGET_ALIASES,USAGE_ALIASES
from wshlx_nfl_props.grade import TARGETS
d=load_raw("data/snapshot_2026")
out=Path("grading/2026_12_25_catchup")
stats=d["player_stats"].copy()
stats["key"]=stats[first_present(stats,["player_display_name","player_name","name"])].map(_name_key)
stats["tm"]=stats[first_present(stats,["recent_team","team","club"])].map(_clean_team)
roster=d["weekly_rosters"].copy()
roster["key"]=roster[first_present(roster,["full_name","player_name","player_display_name","name"])].map(_name_key)
roster["tm"]=roster[first_present(roster,TEAM_ALIASES)].map(_clean_team)
pid=first_present(roster,["gsis_id","player_id","player_gsis_id"])
sid=first_present(stats,["player_id","gsis_id","player_gsis_id"])
assert pid and sid
pbp=d["pbp"]; sched=d["schedules"]
def resolved(r):
    if not r.participation_confirmed: return np.nan,"participation not confirmed"
    tm=_clean_team(r.team); wk=int(r.week); key=_name_key(r.player_display_name)
    rr=roster[(roster.week==wk)&(roster.tm==tm)&(roster.key==key)]
    ids=rr[pid].dropna().astype(str).unique()
    if len(ids)!=1: return np.nan,"roster GSIS ID missing or ambiguous"
    player=ids[0]
    q=stats[(stats.week==wk)&(stats.tm==tm)&(stats[sid].astype(str)==player)]
    target=first_present(stats,TARGET_ALIASES[TARGETS[r.prop]])
    if len(q)==1 and target and pd.notna(q.iloc[0][target]): return float(q.iloc[0][target]),"exact roster GSIS ID matched to player stats"
    game=sched[(sched.week==wk)&(sched.home_team.map(_clean_team).eq(tm)|sched.away_team.map(_clean_team).eq(tm))&sched.home_score.notna()&sched.away_score.notna()]
    if len(game)!=1: return np.nan,"game identity unresolved"
    g=pbp[pbp.game_id.eq(game.iloc[0].game_id)].copy()
    if g.empty: return np.nan,"no PBP"
    if r.prop=="sack_yes":
        fields=["sack_player_id","half_sack_1_player_id","half_sack_2_player_id"]
        if not set(fields+["sack","defteam"]).issubset(g.columns): return np.nan,"PBP sack IDs unavailable"
        z=g[g.sack.eq(1)&g.defteam.map(_clean_team).eq(tm)]
        credits=z[fields[0]].notna().astype(float)+.5*z[fields[1]].notna()+.5*z[fields[2]].notna()
        if not credits.eq(1).all(): return np.nan,"PBP sack attribution incomplete"
        value=float(z[fields[0]].astype(str).eq(player).sum()+.5*z[fields[1]].astype(str).eq(player).sum()+.5*z[fields[2]].astype(str).eq(player).sum())
        return value,"independent PBP sack attribution by GSIS ID; confirmed snaps, all team sacks credited"
    if r.prop=="rec_yds":
        cols=["receiver_player_id","receiving_yards","complete_pass","posteam"]
        if not set(cols).issubset(g.columns): return np.nan,"PBP receiving credits unavailable"
        z=g[g.complete_pass.eq(1)&g.posteam.map(_clean_team).eq(tm)]
        if z.receiver_player_id.isna().any() or z.receiving_yards.isna().any(): return np.nan,"missing completion attribution"
        # Do not infer missing yardage on plays involving laterals.
        if "lateral_reception" in z and z.lateral_reception.fillna(0).ne(0).any(): return np.nan,"lateral receiving play needs manual review"
        value=float(z.loc[z.receiver_player_id.astype(str).eq(player),"receiving_yards"].sum())
        return value,"independent completed-pass receiving yards by GSIS ID; confirmed snaps and complete attribution"
    return np.nan,"market not supported in PBP fallback"
def outcome(a,r,side):
    if pd.isna(a): return "UNRESOLVED"
    if r.prop=="sack_yes": return "WIN" if a>0 else "LOSS"
    if a==r.line: return "PUSH"
    return "WIN" if (a>r.line)==(side=="OVER") else "LOSS"
def u(grade,odds):
    if pd.isna(odds): return np.nan
    return -1. if grade=="LOSS" else 0. if grade=="PUSH" else (odds/100 if odds>0 else 100/abs(odds)) if grade=="WIN" else np.nan
results=[]
for file in ["sunday_early_player_diagnostic.csv","prior_unresolved_followup.csv"]:
    p=pd.read_csv(out/file)
    for r in p[p.grade.eq("UNRESOLVED")].itertuples():
        a,note=resolved(r)
        grade=outcome(a,r,r.pick)
        vg=outcome(a,r,r.v05_pick) if pd.notna(r.v05_pick) else "N/A"
        results.append({"source":file,"week":r.week,"team":r.team,"player_display_name":r.player_display_name,"prop":r.prop,"line":r.line,"pick":r.pick,"status":r.status,"actual":a,"grade":grade,"v05_grade":vg,"units":u(grade,r.selected_odds),"v05_units":u(vg,r.v05_selected_odds),"evidence":note})
x=pd.DataFrame(results)
x.to_csv(out/"unresolved_identity_pbp_supplement.csv",index=False)
print("SUPPLEMENT_START");print(x.to_csv(index=False));print("SUPPLEMENT_END")
# Workload context from actual and preceding three games, for raw misses only.
p=pd.read_csv(out/"sunday_early_player_diagnostic.csv")
rows=[]
for r in p[p.raw&p.grade.eq("LOSS")].itertuples():
    q=stats[(stats.week==r.week)&(stats.tm==_clean_team(r.team))&(stats.key==_name_key(r.player_display_name))]
    if len(q)!=1: continue
    q=q.iloc[0]; h=stats[stats[sid].eq(q[sid])&stats.week.lt(r.week)].sort_values("week").tail(3)
    usage="passing_attempts" if r.prop.startswith("qb_pass") else "rushing_attempts" if r.prop in ["qb_rush_yds","rb_rush_yds"] else "targets" if r.prop=="rec_yds" else None
    c=first_present(stats,USAGE_ALIASES[usage]) if usage else None
    target=first_present(stats,TARGET_ALIASES[TARGETS[r.prop]])
    rows.append({"player":r.player_display_name,"team":r.team,"market":r.prop,"pick":r.pick,"probability":r.model_probability,"line":r.line,"projection":r.model_point,"actual":r.actual,"offense_snaps":r.offense_snaps,"usage_metric":usage,"usage_actual":q[c] if c else None,"usage_prior3_mean":h[c].mean() if c and len(h) else None,"stat_prior3_mean":h[target].mean() if target and len(h) else None,"prior_games":len(h)})
z=pd.DataFrame(rows).sort_values("probability",ascending=False)
z.to_csv(out/"raw_miss_workload_diagnostic.csv",index=False)
print("WORKLOAD_START");print(z.to_csv(index=False)); print("WORKLOAD_END")
