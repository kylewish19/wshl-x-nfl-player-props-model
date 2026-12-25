import numpy as np
import pandas as pd
from wshlx_nfl_props.features import build_feature_frame
from wshlx_nfl_props.participation import neighbour_tail, participation_zeros


def _data():
    ps = pd.DataFrame([dict(season=2025, week=w, season_type="REG", player_id="00-1", player_display_name="A B",
                            position="WR", team="LA", opponent_team="SF", targets=5, receiving_yards=40.0 + w)
                       for w in (1, 2, 3, 5, 6)])
    sn = pd.DataFrame([dict(season=2025, week=w, game_type="REG", pfr_player_id="ab", player="A B", position="WR",
                            team="LA", opponent="SF", offense_snaps=s) for w, s in [(1, 30), (2, 30), (3, 30), (4, 12), (5, 30), (6, 30), (7, 0)]])
    ro = pd.DataFrame([dict(pfr_id="ab", gsis_id="00-1")])
    return ps, sn, ro


def test_only_played_games_without_a_stat_row_become_zeros():
    z = participation_zeros(*_data())
    assert z[["season", "week", "player_id"]].values.tolist() == [[2025, 4, "00-1"]]  # week 7 had no snaps


def test_ambiguous_ids_are_never_guessed():
    ps, sn, ro = _data()
    assert participation_zeros(ps, sn, pd.concat([ro, ro.assign(gsis_id="00-2")])).empty


def test_zero_game_changes_only_later_features():
    ps, sn, ro = _data()
    f = build_feature_frame(pd.concat([ps, participation_zeros(ps, sn, ro)], ignore_index=True)).set_index("week")
    g = build_feature_frame(ps).set_index("week")
    for w in (1, 2, 3):
        assert np.allclose(f.loc[w, ["receiving_yards_r3", "history_games"]].astype(float), g.loc[w, ["receiving_yards_r3", "history_games"]].astype(float), equal_nan=True)
    assert f.loc[4, "receiving_yards_r3"] == 42.0  # weeks 1-3 only, not its own zero
    assert f.loc[5, "receiving_yards_r3"] == (42 + 43 + 0) / 3


def test_neighbour_tail_is_monotone_bounded_and_responds_to_hazard():
    r = np.random.default_rng(0); cp = r.uniform(0, 100, 2000); low = r.random(2000) < .2
    cr = np.where(low, -.8 * cp, r.normal(5, 20, 2000)); pt = np.full(5, 50.0)
    p = neighbour_tail(pt, np.array([10, 30, 50, 70, 90.0]), cp, cr, 400, low, np.full(5, .2))
    assert ((p >= 0) & (p <= 1)).all() and (np.diff(p) <= 0).all()
    hi = neighbour_tail(pt[:1], np.array([30.0]), cp, cr, 400, low, np.array([.6]))
    assert hi[0] < p[1]
