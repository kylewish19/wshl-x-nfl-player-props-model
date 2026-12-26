"""Chance of reaching a lower (or higher) number, anchored on FanDuel's main line. Leg tracking only; see
reports/2026_12_26_ladder_preregistration.md. The frozen model supplies the error shape, the price supplies the centre."""
from __future__ import annotations
import numpy as np
from .participation import neighbour_tail, price_matched_point

PRICED = ("rec_yds", "rb_rush_yds", "te_rec_yds", "receptions")


def fair_over(over, under):
    i = lambda o: 100 / (o + 100) if o > 0 else -o / (100 - o)
    return i(over) / (i(over) + i(under))


def ladder_chance(model, low_usage, main_line, over_odds, under_odds, numbers):
    """P(result >= n) for each n. NaN when the main price cannot be matched."""
    n = np.asarray(numbers, float)
    if not np.isfinite([low_usage, main_line, over_odds, under_odds]).all(): return np.full(len(n), np.nan)
    q = price_matched_point(None, main_line, fair_over(over_odds, under_odds), model.cal_point, model.cal_resid, model.k, model.cal_low, low_usage)
    if np.isnan(q): return np.full(len(n), np.nan)
    return neighbour_tail(np.full(len(n), q), n - .5, model.cal_point, model.cal_resid, model.k, model.cal_low, np.full(len(n), low_usage))
