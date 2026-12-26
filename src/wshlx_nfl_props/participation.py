"""Research only: recover offensive player-games that left no row in player_stats.

nflverse player_stats omits a player who took snaps but recorded no countable event. Those games are
real zero-yard outcomes. Nothing here is used by the frozen champion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OFFENSE = ("QB", "RB", "FB", "WR", "TE")


def participation_zeros(player_stats: pd.DataFrame, snap_counts: pd.DataFrame,
                        weekly_rosters: pd.DataFrame) -> pd.DataFrame:
    """One zero-stat row per regular-season game with offensive snaps and no player_stats row."""
    ids = weekly_rosters.dropna(subset=["pfr_id", "gsis_id"])[["pfr_id", "gsis_id"]].drop_duplicates()
    ids = ids[~ids.pfr_id.duplicated(keep=False)]  # ambiguous ids are dropped, never guessed
    s = snap_counts[(snap_counts.game_type == "REG") & (snap_counts.offense_snaps > 0)
                    & snap_counts.position.isin(OFFENSE)].copy()
    s["player_id"] = s.pfr_player_id.map(ids.set_index("pfr_id").gsis_id)
    s = s[s.player_id.notna()].drop_duplicates(["season", "week", "player_id"])
    have = pd.MultiIndex.from_frame(player_stats[["season", "week", "player_id"]])
    z = s[~pd.MultiIndex.from_frame(s[["season", "week", "player_id"]]).isin(have)]
    reg = player_stats[player_stats.season_type == "REG"].sort_values(["season", "week"])
    last = reg.drop_duplicates("player_id", keep="last").set_index("player_id")
    out = pd.DataFrame({
        "season": z.season.astype(int), "week": z.week.astype(int), "player_id": z.player_id,
        "player_display_name": z.player_id.map(last.player_display_name).fillna(z.player),
        "position": z.player_id.map(last.position).fillna(z.position),
        "team": z.team, "opponent_team": z.opponent, "season_type": "REG", "participation_zero": 1,
        "offense_snaps": z.offense_snaps,
    })
    return out.reset_index(drop=True)


def neighbour_tail(point, line, cal_point, cal_resid, k=400, low=None, hazard=None, min_low=20,
                   outcomes=False):
    """P(actual > line) from residuals of the k calibration rows with the nearest predicted value.

    With `low` (observed calibration flag) and `hazard` (pregame probability for the scored rows), the
    neighbours are reweighted so their low-usage share equals the hazard. `outcomes` compares the neighbours'
    own results with the line (for counts) instead of shifting their residuals onto this projection.
    """
    order = np.argsort(cal_point, kind="stable")
    cp, cr = np.asarray(cal_point)[order], np.asarray(cal_resid)[order]
    lo = None if low is None else np.asarray(low, dtype=bool)[order]
    k = min(k, len(cp)); out = np.empty(len(point))
    for i, (p, t) in enumerate(zip(point, line)):
        j = int(np.searchsorted(cp, p)); a, b = max(0, j - k), min(len(cp), j + k)
        near = a + np.argsort(np.abs(cp[a:b] - p), kind="stable")[:k]
        w = np.ones(k)
        if lo is not None:
            m = lo[near]; n = int(m.sum())
            if min_low <= n <= k - min_low:
                w = np.where(m, hazard[i] / n, (1 - hazard[i]) / (k - n))
        out[i] = np.average((cp[near] if outcomes else p) + cr[near] > t + (1e-9 if outcomes else 0), weights=w)
    return out


def price_matched_point(point, main_line, fair_over, cal_point, cal_resid, k=400, low=None, hazard=None):
    """Projection at which P(over main_line) equals the fair price, keeping the neighbour error shape."""
    grid = np.linspace(0, max(float(np.max(cal_point)), float(main_line) * 1.6), 241)
    hz = None if hazard is None else np.full(len(grid), hazard)
    p = np.maximum.accumulate(neighbour_tail(grid, np.full(len(grid), float(main_line)), cal_point, cal_resid, k, low, hz))
    if not p[0] < fair_over < p[-1]: return np.nan
    i = int(np.searchsorted(p, fair_over)); a, b = p[i - 1], p[i]
    return float(grid[i - 1] + (grid[i] - grid[i - 1]) * (fair_over - a) / max(b - a, 1e-9))
