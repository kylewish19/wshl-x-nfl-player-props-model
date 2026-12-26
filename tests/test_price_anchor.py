import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from price_anchor import anchor, card, fair_over, fit_weight, logit, sig


def _sim(true_w, n, seed=0):
    r = np.random.default_rng(seed); price = r.uniform(.4, .6, n); model = sig(logit(price) + r.normal(0, .8, n))
    return price, model, (r.random(n) < anchor(price, model, true_w)).astype(int), np.ones(n)


def test_recovers_known_weights():
    assert abs(fit_weight(*_sim(.6, 20000)) - .6) < .06
    assert fit_weight(*_sim(0, 20000)) < .05
    assert fit_weight(*_sim(-.4, 20000)) == 0  # a model that points the wrong way gets nothing


def test_zero_weight_returns_price_and_never_bets():
    d = pd.DataFrame({"prop": ["receptions"] * 3, "over_odds": [-113, 150, -200], "under_odds": [-113, -180, 160], "model_over": [.95, .02, .99]})
    o = card(d, {"addon_v02": 0.0}); assert np.allclose(o.anchored_over, fair_over(d.over_odds, d.under_odds)) and o.status.eq("PASS").all()
    b = card(d, {"addon_v02": 1.0}); assert b.status.eq("ANCHOR_BET").all() and b.pick.tolist() == ["OVER", "UNDER", "OVER"]
    assert np.isclose(b.expected_units[0], .95 * (1 + 100 / 113) - 1)
