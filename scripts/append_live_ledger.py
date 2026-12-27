"""Append graded live lines to the price ledger. Existing rows are never changed. Args: LEDGER GRADING_DIR SLATE=TAG [SLATE=TAG ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from price_anchor import GROUP, fair_over

F, G, T = Path(sys.argv[1]), Path(sys.argv[2]), dict(z.split("=") for z in sys.argv[3:]); L = pd.read_csv(F); C = list(L.columns); before = F.read_bytes()
g = pd.read_csv(G / "player_grades.csv"); f = G / "supplement_grades.csv"
g["model_over"] = np.where(g.prop.str.startswith("qb_"), np.where(g.pick == "OVER", g.model_probability, 1 - g.model_probability), np.where(g.card_type == "addon", g.probability_over, g.v07_probability_over))
if f.exists():
    x = pd.read_csv(f); x = x[~x.set_index(["slate", "player_display_name", "prop"]).index.isin(g.set_index(["slate", "player_display_name", "prop"]).index)]
    v = pd.concat([pd.read_csv(q).assign(slate=s) for s in T for q in Path("predictions/locked").glob(f"{s}_*_v07_shadow.csv")] or [pd.DataFrame(columns=["slate", "player_id", "prop", "v07_probability_over"])]).drop_duplicates(["slate", "player_id", "prop"]).set_index(["slate", "player_id", "prop"]).v07_probability_over
    x["model_over"] = [v.get(k, np.nan) for k in zip(x.slate, x.player_id, x.prop)]; g = pd.concat([g, x], ignore_index=True)
g = g[g.slate.isin(T) & g.actual.notna() & g.prop.ne("sack_yes") & g.model_over.notna() & g.over_odds.notna() & g.under_odds.notna()].copy(); g["y"] = (g.actual > g.line).astype(int); g["slate"] = g.slate.map(T); g["hindsight"] = False; g["source"] = "live lock"; g["group"] = g.prop.map(GROUP); g["fair_over"] = fair_over(g.over_odds, g.under_odds)
assert not set(g.slate) & set(L.slate), "slate already in the ledger"; assert not g.duplicated(["slate", "team", "player_display_name", "prop", "line"]).any()
F.write_bytes(before.rstrip(b"\n") + b"\n" + g.sort_values(["slate", "group"])[C].to_csv(index=False, header=False).encode()); assert F.read_bytes().startswith(before.rstrip(b"\n")); print(len(L), "->", len(pd.read_csv(F)), g.groupby(["slate", "group"]).size().to_dict())
