import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("addon", Path(__file__).parents[1] / "scripts/predict_addon_v02.py")
addon = importlib.util.module_from_spec(spec); spec.loader.exec_module(addon)


def test_prices_edges_and_status():
    o = addon.price_rows(pd.DataFrame({"probability_over": [.70, .30, .60, .80, np.nan, .62], "over_odds": [100, 150, -200, np.nan, 100, -170], "under_odds": [-120, -180, 170, -110, -120, 140]}))
    assert o.pick.tolist() == ["OVER", "UNDER", "OVER", "OVER", "", "OVER"]
    assert o.status.tolist() == ["SHADOW_BET", "SHADOW_BET", "PASS", "NO_PRICE", "UNSCORED", "PASS"]
    fair = .5 / (.5 + 120 / 220)
    assert np.isclose(o.fair_probability[0], fair) and np.isclose(o.edge[0], .7 - fair) and np.isclose(o.expected_units[0], .4)
    assert np.isclose(o.expected_units[1], .7 * (1 + 100 / 180) - 1)
