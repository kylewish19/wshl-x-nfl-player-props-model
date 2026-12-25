"""Append-only Dec 25 catch-up: grade frozen drafts and audit final game coverage."""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from wshlx_nfl_props.data import load_raw
from wshlx_nfl_props.features import TARGET_ALIASES, first_present
from wshlx_nfl_props.enrichment import _clean_team, _name_key, NAME_ALIASES, TEAM_ALIASES
from wshlx_nfl_props.grade import TARGETS

OUT=Path("grading/2026_12_25_catchup")
OUT.mkdir(parents=True, exist_ok=False)
CUTOFF=pd.Timestamp("2026-12-25T05:00:00Z")
PREVIOUS=pd.Timestamp("2026-12-06T16:08:00Z")
d=load_raw()
required=["player_stats","team_stats","snap_counts","pbp","schedules","injuries","weekly_rosters"]
assert all(k in d and not d[k].empty for k in required)
s=d["schedules"]
reg=s[(s.season==2026)&(s.game_type=="REG")].copy()
reg["kickoff"]=pd.to_datetime(reg.gameday.astype(str)+" "+reg.gametime.astype(str),errors="coerce").dt.tz_localize("America/New_York").dt.tz_convert("UTC")
assert reg.kickoff.notna().all()
expected=reg[reg.kickoff<CUTOFF].copy()
final=expected[expected.home_score.notna()&expected.away_score.notna()].copy()
assert not final.game_id.duplicated().any()
assert len(final[final.kickoff<PREVIOUS])==180, "Previous 180-game baseline changed"
keys={(int(r.week),_clean_team(t)) for r in final.itertuples() for t in (r.home_team,r.away_team)}
ids=set(final.game_id.astype(str))
coverage={}
for name, cols in {"player_stats":["recent_team","team","club"],"team_stats":["team","recent_team","club"],"snap_counts":["team","recent_team","club"],"pbp":["posteam"]}.items():
    x=d[name]; col=next(c for c in cols if c in x)
    x=x[x.season==2026]
    observed={(int(w),_clean_team(t)) for w,t in zip(x.week,x[col]) if pd.notna(w) and pd.notna(t)}
    coverage[name]={"rows_2026":len(x),"expected_team_weeks":len(keys),"missing":sorted(keys-observed),"extra":sorted(observed-keys)}
p=d["pbp"]; p=p[p.season==2026]
observed_ids=set(p.game_id.dropna().astype(str))
score_check={}
for r in final.itertuples():
    q=p[p.game_id.eq(r.game_id)]
    # nflverse cumulative scores must match the final schedule result.
    if {"total_home_score","total_away_score"}.issubset(q.columns) and not q.empty:
        h=pd.to_numeric(q.total_home_score,errors="coerce").max()
        a=pd.to_numeric(q.total_away_score,errors="coerce").max()
        if h!=r.home_score or a!=r.away_score: score_check[r.game_id]=[float(h),float(a),float(r.home_score),float(r.away_score)]
    else: score_check[r.game_id]="missing PBP scores"
later=reg[(reg.kickoff>=CUTOFF)&(reg.home_score.notna()|reg.away_score.notna())]
core_pass=(len(expected)==len(final) and not any(v["missing"] or v["extra"] for v in coverage.values()) and observed_ids==ids and not score_check and later.empty)
new=final[final.kickoff>=PREVIOUS].copy()
new[["game_id","week","gameday","away_team","home_team","away_score","home_score"]].to_csv(OUT/"new_completed_games.csv",index=False)
audit={"cutoff_utc":str(CUTOFF),"previous_completed_games":180,"expected_completed_games":len(expected),"completed_games":len(final),"new_games":len(new),"new_games_by_week":{str(k):int(v) for k,v in new.groupby("week").size().items()},"all_games_by_week":{str(k):int(v) for k,v in final.groupby("week").size().items()},"coverage":coverage,"missing_game_ids":sorted(ids-observed_ids),"extra_game_ids":sorted(observed_ids-ids),"missing_schedule_finals":expected.loc[~expected.game_id.isin(ids),"game_id"].tolist(),"pbp_score_mismatches":score_check,"later_scored_games":later.game_id.tolist(),"source_tables":{k:{"rows":len(x),"rows_2026":int(x.season.eq(2026).sum()) if "season" in x else None,"columns":len(x.columns)} for k,x in d.items()},"core_pass":bool(core_pass),"source":"nflverse via existing nflreadpy loader; snapshot not a pregame historical odds source"}
(OUT/"data_audit.json").write_text(json.dumps(audit,indent=2))
print("AUDIT_START"); print(json.dumps(audit)); print("AUDIT_END")
# Grade only games with a finalized schedule and matching play-by-play scores.
good=final[~final.game_id.isin(score_check)]
good_keys={(int(r.week),_clean_team(t)) for r in good.itertuples() for t in (r.home_team,r.away_team)}
raw=d["player_stats"].copy()
raw=raw[raw.season.eq(2026)].copy()
if "season_type" in raw: raw=raw[raw.season_type.astype(str).str.upper().isin(["REG","REGULAR"])]
raw["__team"]=raw[first_present(raw,["recent_team","team","club"])].map(_clean_team)
raw["__name"]=raw[first_present(raw,["player_display_name","player_name","name"])].map(_name_key)
snap=d["snap_counts"].copy()
snap=snap[snap.season.eq(2026)].copy()
snap["__team"]=snap[first_present(snap,TEAM_ALIASES)].map(_clean_team)
snap["__name"]=snap[first_present(snap,NAME_ALIASES)].map(_name_key)
def outcome(actual,line,prop,side):
    if pd.isna(actual): return "UNRESOLVED"
    if prop=="sack_yes": return "WIN" if actual>0 else "LOSS" # frozen diagnostic convention, not sportsbook settlement
    if side not in ("OVER","UNDER"): return "N/A"
    if actual==line: return "PUSH"
    return "WIN" if (actual>line)==(side=="OVER") else "LOSS"
def units(result,odds):
    if pd.isna(odds) or abs(odds)<100: return np.nan
    if result=="LOSS": return -1.
    if result=="PUSH": return 0.
    if result=="WIN": return odds/100 if odds>0 else 100/abs(odds)
    return np.nan
def actual_for(r):
    week=int(r.week); team=_clean_team(r.team); name=_name_key(r.player_display_name)
    if (week,team) not in good_keys: return np.nan,"game not final or PBP mismatch",np.nan,np.nan
    q=raw[(raw.week==week)&(raw.__team==team)&(raw.__name==name)]
    z=snap[(snap.week==week)&(snap.__team==team)&(snap.__name==name)]
    os=float(z.offense_snaps.iloc[0]) if len(z)==1 and "offense_snaps" in z else np.nan
    ds=float(z.defense_snaps.iloc[0]) if len(z)==1 and "defense_snaps" in z else np.nan
    if len(q)!=1: return np.nan,"missing or ambiguous player stat row; not assumed zero",os,ds
    col=first_present(q,TARGET_ALIASES[TARGETS[r.prop]])
    if col is None or pd.isna(q.iloc[0][col]): return np.nan,"missing target stat; not assumed zero",os,ds
    return float(q.iloc[0][col]),"stat row matched; snaps independently checked where available",os,ds
def grade_props(p):
    p=p.copy()
    assert not p.duplicated(["season","week","team","player_display_name","prop","line"]).any()
    a=[actual_for(r) for r in p.itertuples()]
    p[["actual","actual_note","offense_snaps","defense_snaps"]]=pd.DataFrame(a,index=p.index,columns=["actual","actual_note","offense_snaps","defense_snaps"])
    p["participation_confirmed"]=(p.offense_snaps.fillna(0)+p.defense_snaps.fillna(0))>0
    p["grade"]=[outcome(r.actual,r.line,r.prop,r.pick) for r in p.itertuples()]
    p["v05_grade"]=[outcome(r.actual,r.line,r.prop,r.v05_pick) if pd.notna(r.v05_pick) else "N/A" for r in p.itertuples()]
    p["selected_odds"]=np.where(p.pick.eq("YES"),p.yes_odds,np.where(p.pick.eq("OVER"),p.over_odds,p.under_odds))
    p["v05_selected_odds"]=np.where(p.v05_pick.eq("OVER"),p.over_odds,p.under_odds)
    p["units"]=[units(r.grade,r.selected_odds) for r in p.itertuples()]
    p["v05_units"]=[units(r.v05_grade,r.v05_selected_odds) for r in p.itertuples()]
    p["sack_fractional_flag"]=p.prop.eq("sack_yes")&p.actual.gt(0)&p.actual.lt(1)
    p["absolute_error"]=abs(p.actual-p.model_point)
    return p
def summarize(label,x,col="grade",ucol="units"):
    c=x[col].value_counts()
    w,l,p,u=[int(c.get(k,0)) for k in ["WIN","LOSS","PUSH","UNRESOLVED"]]
    decided=x[x[col].isin(["WIN","LOSS","PUSH"])]
    return {"card":label,"rows":len(x),"wins":w,"losses":l,"pushes":p,"unresolved":u,"hit_rate":w/(w+l) if w+l else None,"hypothetical_units_recorded_prices":float(decided[ucol].sum()) if len(decided) and decided[ucol].notna().all() else None}
root=Path("predictions/drafts")
prefix="2026_w13_sunday_early"
p=grade_props(pd.read_csv(root/f"{prefix}_pregame_props.csv"))
assert len(p)==119 and p.status.eq("BET").sum()==56
key=["season","week","team","player_display_name","prop","line"]
for label,suffix,n in [("top10","top10_unreviewed",10),("strict_consensus","two_model_consensus",41),("raw","raw_bets",56)]:
    z=pd.read_csv(root/f"{prefix}_{suffix}.csv")
    assert len(z)==n
    k=set(map(tuple,z[key].to_numpy()))
    p[label]=[tuple(v) in k for v in p[key].to_numpy()]
    assert int(p[label].sum())==n
p.to_csv(OUT/"sunday_early_player_diagnostic.csv",index=False)
rows=[summarize("all_v03",p),summarize("raw_v03",p[p.raw]),summarize("top10_unreviewed",p[p.top10]),summarize("strict_consensus",p[p.strict_consensus]),summarize("raw_without_consensus",p[p.raw&~p.strict_consensus])]
matched=p[p.v05_pick.notna()]
rows.extend([summarize("matched_v03",matched),summarize("matched_v05",matched,"v05_grade","v05_units")])
for prop,x in p.groupby("prop"):
    rows.extend([summarize("all_"+prop,x),summarize("raw_"+prop,x[x.raw])])
for side,x in p.groupby("pick"): rows.append(summarize("raw_side_"+side,x[x.raw]))
for lo,hi in [(0.5,.57),(.57,.65),(.65,.75),(.75,1.01)]:
    rows.append(summarize(f"v03_confidence_{lo}_{hi}",p[p.model_probability.ge(lo)&p.model_probability.lt(hi)]))
pd.DataFrame(rows).to_csv(OUT/"sunday_early_player_summary.csv",index=False)
# Long-format game-market reports, both all model directions and genuine raw signals.
g=pd.read_csv(root/f"{prefix}_pregame_game_shadow.csv")
game_rows=[]
for r in g.itertuples():
    m=good[(good.week==r.week)&(good.home_team.map(_clean_team)==_clean_team(r.home_team))&(good.away_team.map(_clean_team)==_clean_team(r.away_team))]
    for market in ["spread","ml","total"]:
        pick=getattr(r,market+"_pick"); status=getattr(r,market+"_status")
        result="UNRESOLVED"; actual=np.nan; odds=np.nan
        if len(m)==1:
            h=float(m.iloc[0].home_score); a=float(m.iloc[0].away_score)
            if market=="spread":
                side=str(pick).split()[0]; actual=h-a; odds=r.home_spread_odds if side==r.home_team else r.away_spread_odds
                assert side in [r.home_team,r.away_team]
                delta=(actual+r.home_spread)*(1 if side==r.home_team else -1)
            elif market=="ml":
                assert pick in [r.home_team,r.away_team]; actual=h-a; odds=r.home_ml if pick==r.home_team else r.away_ml
                delta=actual*(1 if pick==r.home_team else -1)
            else:
                actual=h+a; over=str(pick).startswith("OVER"); odds=r.over_odds if over else r.under_odds
                delta=(actual-r.total_line)*(1 if over else -1)
            result="WIN" if delta>0 else "LOSS" if delta<0 else "PUSH"
        game_rows.append({"week":r.week,"away_team":r.away_team,"home_team":r.home_team,"market":market,"pick":pick,"status":status,"probability":getattr(r,market+"_probability"),"actual_margin_or_total":actual,"grade":result,"selected_odds":odds,"units":units(result,odds)})
games=pd.DataFrame(game_rows)
assert len(games)==21
games.to_csv(OUT/"sunday_early_game_diagnostic.csv",index=False)
gs=[summarize("all_games",games),summarize("raw_games",games[games.status.eq("BET")])]
for market,x in games.groupby("market"): gs.extend([summarize("all_"+market,x),summarize("raw_"+market,x[x.status.eq("BET")])])
pd.DataFrame(gs).to_csv(OUT/"sunday_early_game_summary.csv",index=False)
# Revisit historical unresolved rows against exact original draft; append only, never alter original records.
follow=[]
for original, prior_prefix, week in [
    ("2026_w12_thanksgiving_automated_diagnostic.csv","2026_w12_thanksgiving",12),
    ("2026_w12_mnf_boxscore_diagnostic.csv","2026_w12_mnf",12),
    ("2026_w13_tnf_boxscore_diagnostic.csv","2026_w13_tnf",13)]:
    old=pd.read_csv(Path("grading")/original)
    old=old[old.grade.eq("UNRESOLVED")]
    draft=pd.read_csv(root/f"{prior_prefix}_pregame_props.csv")
    for o in old.itertuples():
        q=draft[(draft.team.map(_clean_team)==_clean_team(o.team))&(draft.player_display_name.map(_name_key)==_name_key(o.player_display_name))&(draft.prop==o.prop)&(draft.line==o.line)&(draft.pick==o.pick)]
        if len(q)!=1:
            follow.append({"original_file":original,"week":week,"team":o.team,"player_display_name":o.player_display_name,"prop":o.prop,"line":o.line,"pick":o.pick,"grade":"UNRESOLVED","actual_note":"Frozen draft identity not uniquely matched"})
            continue
        r=grade_props(q).iloc[0].to_dict()
        r["original_file"]=original; r["original_grade"]="UNRESOLVED"
        follow.append(r)
pd.DataFrame(follow).to_csv(OUT/"prior_unresolved_followup.csv",index=False)
# Also audit earlier grade CSVs for unresolved entries; no automatic settlement of unknown schemas.
inventory=[]
for f in sorted(Path("grading").glob("*.csv")):
    x=pd.read_csv(f)
    if "grade" in x:
        n=int(x.grade.astype(str).str.upper().isin(["UNRESOLVED","PENDING"]).sum())
        if n: inventory.append({"file":str(f),"unresolved_or_pending":n})
(OUT/"prior_grade_inventory.json").write_text(json.dumps(inventory,indent=2))
miss=p[p.raw&p.grade.eq("LOSS")].sort_values("model_probability",ascending=False)
report={"status":"diagnostic_only_no_official_record_change","official_picks_added":0,"recorded_prices_warning":"Hypothetical one-unit results at archived draft prices, including default -113 rows not independently verified against screenshots; not actual profit or confirmed FanDuel settlement.","sack_rule_warning":"Historical model convention is any positive sack; fractional sacks and absent participation are flagged; do not infer inactive player losses.","raw_prop_losses":miss[["player_display_name","team","prop","line","pick","model_probability","model_point","actual","participation_confirmed"]].to_dict("records"),"unverified_participation_rows":int((~p.participation_confirmed).sum()),"fractional_sack_rows":int(p.sack_fractional_flag.sum()),"prior_unresolved_inventory":inventory,"prior_followup_count":len(follow),"prior_followup_resolved":sum(r.get("grade") in ["WIN","LOSS","PUSH"] for r in follow),"recommendations":"Inspect volume and efficiency error on high-confidence misses, compare raw vs consensus and top10 and market-specific calibration; no retrospective parameter tuning or promotion on one slate."}
(OUT/"diagnostic_notes.json").write_text(json.dumps(report,indent=2))
for label,obj in [("PROPS",pd.DataFrame(rows)),("GAMES",pd.DataFrame(gs)),("FOLLOWUP",pd.DataFrame(follow)[["original_file","player_display_name","prop","actual","grade","status"]] if follow else pd.DataFrame()),("LOSSES",miss[["player_display_name","prop","line","pick","model_probability","model_point","actual"]])]:
    print(label+"_START");print(obj.to_csv(index=False));print(label+"_END")
print("CORE_PASS",core_pass)
