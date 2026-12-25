"""Build research frames from data/raw: frame_full (champion), A (champion history + zero games to score), B (zeros in history)."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
from wshlx_nfl_props.features import build_feature_frame
from wshlx_nfl_props.participation import participation_zeros
OUT=Path(sys.argv[1]); OUT.mkdir(parents=True,exist_ok=True)
R="data/raw/"; ps=pd.read_parquet(R+"player_stats.parquet"); sc=pd.read_parquet(R+"schedules.parquet")
pb=pd.read_parquet(R+"pbp.parquet",columns=["season","week","season_type","posteam","defteam","pass_attempt","rush_attempt","sack","qb_hit"])
z=participation_zeros(ps,pd.read_parquet(R+"snap_counts.parquet"),pd.read_parquet(R+"weekly_rosters.parquet"))
print("zeros",len(z),z.groupby("position").size().to_dict())
off=ps.position.isin(["QB","RB","FB","WR","TE"]); 
ids=z.player_id.unique(); last=ps[ps.season_type=="REG"].sort_values(["season","week"]).drop_duplicates("player_id",keep="last")
term=last[last.player_id.isin(ids)][["player_id","player_display_name","position","team"]].assign(season=2099,week=1,opponent_team="UNK",season_type="REG")
def fin(f):
    f=f.copy()
    for c in f.columns:
        if f[c].dtype==object: f[c]=f[c].where(f[c].isna(),f[c].astype(str))
    return f
B=fin(build_feature_frame(pd.concat([ps,z],ignore_index=True),sc,pb,(3,5,8))); B["participation_zero"]=B.participation_zero.fillna(0)
A=fin(build_feature_frame(pd.concat([ps,term],ignore_index=True),sc,pb,(3,5,8)))
# Serving-time features for zero games under the champion's history: identical to the player's next stat row.
A["o"]=A.season*100+A.week; z=z.assign(o=z.season*100+z.week)
lag=[c for c in A.columns if (c.endswith("_lag1") or c.endswith("_ewm") or c.split("_r")[-1].isdigit() or c=="history_games") and not c.startswith("opp_allowed") and "ctx_" not in c]
nx=pd.merge_asof(z.sort_values("o"),A.sort_values("o")[["player_id","o"]+lag],on="o",by="player_id",direction="forward",allow_exact_matches=False)
print("zero rows without history",nx.history_games.isna().sum())
ctx=[c for c in B.columns if c.startswith("opp_allowed")]
nx=nx.merge(B[B.participation_zero==1][["season","week","player_id","position_group_model"]+ctx],on=["season","week","player_id"],how="left",validate="one_to_one")
for c in ["passing_yards","rushing_yards","receiving_yards","targets","rushing_attempts","passing_attempts"]: nx[c]=0.0
A["participation_zero"]=0; A=pd.concat([A[A.season<2099],nx[nx.history_games.notna()]],ignore_index=True).drop(columns="o")
A.to_parquet(OUT/"A.parquet"); B.to_parquet(OUT/"B.parquet"); print(A.shape,B.shape)
# identity check against the champion frame
d={p.stem:pd.read_parquet(p) for p in Path(R).glob("*.parquet")}
F=fin(build_feature_frame(d["player_stats"],d["schedules"],d["pbp"],(3,5,8),auxiliary=d)); F.to_parquet(OUT/"frame_full.parquet"); k=["season","week","player_id"]
from wshlx_nfl_props.features import model_feature_columns
num,_=model_feature_columns(F[F.position.isin(["WR","RB","FB"])],"baseline"); num=[c for c in num if c not in k]
m=F[F.position.isin(["WR","RB","FB"])][k+num].merge(A[A.participation_zero==0][k+[c for c in num if c in A]],on=k,suffixes=("","_a"))
bad=[c for c in num if c not in k and (c not in A or not np.allclose(m[c].astype(float),m[c+"_a"].astype(float),equal_nan=True))]
print("rows compared",len(m),"baseline features",len(num),"differing",bad)
assert not bad, "baseline features differ from the champion frame"
