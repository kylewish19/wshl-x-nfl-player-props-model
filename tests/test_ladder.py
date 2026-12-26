from types import SimpleNamespace
import numpy as np
from wshlx_nfl_props.ladder import fair_over, ladder_chance

r = np.random.default_rng(0); cp = r.uniform(0, 100, 6000); low = r.random(6000) < .2
M = SimpleNamespace(cal_point=cp, cal_resid=np.where(low, -.8 * cp, r.normal(5, 22, 6000)), k=400, cal_low=low)


def test_matches_the_main_price_and_falls_with_the_number():
    p = ladder_chance(M, .2, 50.5, -130, 100, [10, 25, 40, 51, 70])
    assert abs(p[3] - fair_over(-130, 100)) < .02 and (np.diff(p) <= 0).all() and ((p >= 0) & (p <= 1)).all()


def test_better_over_price_raises_every_number_and_missing_price_gives_nothing():
    assert (ladder_chance(M, .2, 50.5, -200, 160, [10, 40]) >= ladder_chance(M, .2, 50.5, 160, -200, [10, 40])).all()
    assert np.isnan(ladder_chance(M, .2, 50.5, np.nan, -110, [10])).all()
