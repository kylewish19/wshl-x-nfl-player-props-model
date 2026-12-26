"""Price-anchored shadow v0.1. Rules: reports/2026_12_26_price_anchor_preregistration.md
  fit   LEDGER OUT_JSON            fit weights and report slate-by-slate forward checks
  apply SLATE WEIGHTS_JSON OUT     score a drafted slate (predictions.csv, v07_shadow.csv, addon_v02.csv)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

GROUP = dict(qb_pass_yds="qb_v03", qb_pass_tds="qb_v03", qb_rush_yds="qb_v03", rec_yds="yards_v07", rb_rush_yds="yards_v07", receptions="addon_v02", te_rec_yds="addon_v02"); SD, EDGE = .25, .02
logit = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99))); sig = lambda z: 1 / (1 + np.exp(-z)); imp = lambda o: np.where(o > 0, 100 / (o + 100), -o / (100 - o))
def fair_over(over, under): a, b = imp(np.asarray(over, float)), imp(np.asarray(under, float)); return a / (a + b)
def anchor(price, model, w): return sig(logit(price) + w * (logit(model) - logit(price)))
def fit_weight(price, model, y, k):
    g = np.linspace(0, 1, 401)
    if not len(y): return 0.0
    p = np.clip(sig(logit(np.asarray(price))[:, None] + (logit(np.asarray(model)) - logit(np.asarray(price)))[:, None] * g), 1e-6, 1 - 1e-6); y, k = np.asarray(y)[:, None], np.asarray(k)[:, None]
    return float(g[np.argmin(-(k * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum(0) + g ** 2 / (2 * SD ** 2))])
def card(d, w):
    d = d.copy(); d["group"] = d.prop.map(GROUP); d["fair_over"] = fair_over(d.over_odds, d.under_odds); d["weight"] = d.group.map(w); d["anchored_over"] = anchor(d.fair_over, d.model_over, d.weight); dec = lambda o: np.where(o > 0, 1 + o / 100, 1 + 100 / np.abs(o))
    eo, eu = d.anchored_over * dec(d.over_odds) - 1, (1 - d.anchored_over) * dec(d.under_odds) - 1; over = eo >= eu; d["pick"] = np.where(over, "OVER", "UNDER"); d["anchored_probability"] = np.where(over, d.anchored_over, 1 - d.anchored_over); d["selected_odds"] = np.where(over, d.over_odds, d.under_odds); d["expected_units"] = np.maximum(eo, eu); d["status"] = np.where(d.expected_units.ge(EDGE), "ANCHOR_BET", "PASS"); return d
def main():
    if sys.argv[1] == "fit":
        L = pd.read_csv(sys.argv[2]); L = L[L.y.notna() & L.model_over.notna()]; L["k"] = np.where(L.hindsight, .5, 1.); out = {"version": "0.1.0", "prior_sd": SD, "weights": {}, "groups": {}}
        for g, x in L.groupby("group"):
            f = lambda z: fit_weight(z.fair_over, z.model_over, z.y, z.k); out["weights"][g] = f(x); b = lambda c: round(float(((c - x.y) ** 2).mean()), 4); fw = []
            for s in sorted(x.slate.unique()): tr, te = x[x.slate < s], x[x.slate == s]; fw.append(te.assign(q=anchor(te.fair_over, te.model_over, f(tr) if len(tr) else 0.)))
            fw = pd.concat(fw); no = lambda z: float(np.linspace(-1, 1.5, 251)[np.argmin([-(z.k * (z.y * np.log(q) + (1 - z.y) * np.log(1 - q))).sum() for q in (np.clip(sig(logit(z.fair_over) + v * (logit(z.model_over) - logit(z.fair_over))), 1e-6, 1 - 1e-6) for v in np.linspace(-1, 1.5, 251))])])
            out["groups"][g] = dict(rows=len(x), live_rows=int((~x.hindsight).sum()), slates=int(x.slate.nunique()), brier_price=b(x.fair_over), brier_model=b(x.model_over), brier_anchored_forward=round(float(((fw.q - fw.y) ** 2).mean()), 4), weight_without_prior=round(no(x), 2), over_rate=round(float(x.y.mean()), 3), price_over=round(float(x.fair_over.mean()), 3))
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    else:
        D = Path("predictions/drafts") / sys.argv[2]; w = json.loads(Path(sys.argv[3]).read_text())["weights"]; m, v, a = (pd.read_csv(D / f) for f in ("predictions.csv", "v07_shadow.csv", "addon_v02.csv")); c = ["season", "week", "team", "opponent", "player_id", "player_display_name", "prop", "line", "over_odds", "under_odds", "model_over"]
        m["model_over"] = np.where(m.pick.eq("OVER"), m.model_probability, 1 - m.model_probability); d = pd.concat([m[m.prop.str.startswith("qb_")][c], v.rename(columns={"v07_probability_over": "model_over"})[c], a.rename(columns={"probability_over": "model_over"})[c]], ignore_index=True)
        d = d[d.model_over.notna() & d.over_odds.notna() & d.under_odds.notna()]; o = card(d, w).sort_values("expected_units", ascending=False); assert not Path(sys.argv[4]).exists(); o.to_csv(sys.argv[4], index=False); print(o[["player_display_name", "prop", "pick", "line", "selected_odds", "fair_over", "model_over", "weight", "anchored_probability", "expected_units", "status"]].round(3).head(12).to_string(index=False)); print(o.status.value_counts().to_dict())
if __name__ == "__main__": main()
