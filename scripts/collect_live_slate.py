"""Read a finished live-slate job log, verify it against the committed board, apply the pre-written context rules
and the recent-form check, and write the drafts used for the cards."""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("slate"); a = ap.parse_args(); D = Path("predictions/drafts") / a.slate; D.mkdir(parents=True, exist_ok=True)
t = [re.sub(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?", "", l) for l in Path(a.log).read_text(encoding="utf-8-sig").split("\n")]
for n in ("predictions", "excluded", "game_shadow", "provenance"):
    (D / (n + (".json" if n == "provenance" else ".csv"))).write_text("\n".join(t[t.index("BEGIN_" + n) + 1:t.index("END_" + n)]).strip() + "\n")
p = pd.read_csv(D / "predictions.csv"); pr = json.loads((D / "provenance.json").read_text()); b = pd.read_csv(pr["board"])
assert len(p) == pr["scored"] and len(p) + pr["excluded"] == len(b) and hashlib.sha256(Path(pr["board"]).read_bytes()).hexdigest() == pr["board_sha256"]
m = p.merge(b, left_on=["board_name", "prop", "line"], right_on=["player_display_name", "prop", "line"], suffixes=("", "_b")); O = ["over_odds", "under_odds", "yes_odds"]
assert len(m) == len(p) and np.allclose(m[O].fillna(0), m[[c + "_b" for c in O]].fillna(0)), "prices differ from the board"
r = json.loads(Path(f"inputs/live/context/{a.slate}_rules.json").read_text()); col = dict(qb_pass_yds="passing_yards", qb_pass_tds="passing_tds", qb_rush_yds="rushing_yards", rb_rush_yds="rushing_yards", rec_yds="receiving_yards", sack_yes="def_sacks")
ps = pd.read_parquet("data/raw/player_stats.parquet"); ps = ps[(ps.season == 2026) & (ps.season_type == "REG") & (ps.week < p.week.iloc[0])].sort_values("week"); c = []
for x in p.itertuples():
    q = r["not_valid_until_confirmed_active"]; v = x.board_name not in q; k = v; why = q.get(x.board_name, "role and availability checked; no written rule fails it")
    for z in r["fail_both_sides"]:
        if z["player"] == x.board_name and x.prop in z["props"]: k, why = False, z["reason"]
    for z in r["fail_one_side"]:
        if z["player"] == x.board_name and x.prop == z["prop"] and x.pick == z["side"]: k, why = False, z["reason"]
    l = ps[ps.player_id == x.player_id][col[x.prop]].tail(5).tolist(); w = sum((s > x.line) == (x.pick != "UNDER") for s in l)
    if k and x.status == "BET" and w <= 1: k, why = False, f"recent-form conflict: this side cleared the line in {w} of last {len(l)}"
    c.append(dict(season=x.season, week=x.week, team=x.team, player_display_name=x.player_display_name, prop=x.prop, line=x.line, validity_ok=v, context_ok=k, context_reason=why, last5=" ".join(str(round(s, 1)) for s in l), side_hits_last5=w))
pd.DataFrame(c).to_csv(D / "context_review_final.csv", index=False)
s = p[p.v05_required & p.status.eq("BET") & p.v05_agreement & p.v05_probability.ge(.57)]; s.to_csv(D / "strict_consensus.csv", index=False); print("scored", len(p), "excluded", pr["excluded"], "raw", int(p.status.eq("BET").sum()), "strict consensus", len(s))
