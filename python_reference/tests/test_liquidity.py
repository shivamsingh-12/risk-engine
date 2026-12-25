"""Phase 42: liquidity-adjusted VaR and ES (qre.risk.liquidity) and the story card's figures (qre.web.liquidity_app)."""
import json
import math

import numpy as np
import pytest
from scipy.special import ndtri

from qre.risk import liquidity as lq


def test_square_root_impact_and_the_daily_cap():
    assert abs(lq.impact_cost(1e6, 1e8, 0.02, 1.0, 0.0002) - 2200.0) < 1e-9
    assert abs(lq.impact_cost(-1e6, 1e8, 0.02, 1.0, 0.0) - 2000.0) < 1e-9
    assert abs(lq.impact_cost(3e7, 1e7, 0.02, 1.0, 0.0) - 0.02 * 3e7) < 1e-6          # at most one day's volume a day
    assert abs(lq.impact_cost(4e6, 1e8, 0.02, 1.0, 0.0) / lq.impact_cost(1e6, 1e8, 0.02, 1.0, 0.0) - 8.0) < 1e-12


def test_one_position_by_hand():
    r = lq.liquidity_risk([3e7], [1e7], [[0.0004]], 0.99, 1.0, 0.0, participations=(0.5,))
    z = float(ndtri(0.99))
    assert abs(r.var - z * 0.02 * 3e7) < 1e-3
    row = r.table[0]
    assert row["days"] == 6
    ss = sum((x * 1e6) ** 2 * 0.0004 for x in (30, 25, 20, 15, 10, 5))
    assert abs(row["var"] - z * math.sqrt(ss)) < 1e-3 and abs(row["cost"] - 0.02 * math.sqrt(0.5) * 3e7) < 1e-3
    assert r.immediate_cost == r.table[-1]["cost"] and r.table[-1]["participation"] == 1.0


def test_the_ratio_grows_like_the_square_root_of_size_and_the_threshold_is_exact():
    v, adv = np.array([6e4, 4e4]), np.array([5e9, 2e8])
    cov = np.array([[0.0002, 0.00008], [0.00008, 0.0004]])
    small = lq.liquidity_risk(v, adv, cov, half_spread=0.0)
    big = lq.liquidity_risk(100 * v, adv, cov, half_spread=0.0)
    assert abs((big.immediate_cost / big.var) / (small.immediate_cost / small.var) - 10.0) < 1e-9
    s = lq.size_where_cost_reaches(v, adv, cov, 0.10)
    at = lq.liquidity_risk(s * v, adv, cov, half_spread=0.0)
    assert abs(at.immediate_cost / at.var - 0.10) < 1e-9
    assert big.les_best <= big.les_immediate and all(row["les"] >= big.les_best - 1e-9 for row in big.table)


def test_adv_is_the_median_dollar_volume():
    c = np.array([10.0, 11, 12, np.nan, 14])
    v = np.array([100.0, 200, 0, 50, 400])
    assert lq.adv_from_history(c, v, 20) == float(np.median([1000, 2200, 5600]))


def test_the_card_figures(tmp_path):
    from qre.web import liquidity_app as la
    path = tmp_path / "liq.json"
    path.write_text(json.dumps({"asof": "2026-12-24", "adv_usd": {"AAA": 2e9, "BBB": 5e7}}))
    rng = np.random.default_rng(42)
    R = rng.normal(0, 0.012, (300, 2))
    out = la.for_portfolio(["AAA", "BBB"], [0.7, 0.3], 1e5, R, path=str(path))
    assert out["asof"] == "2026-12-24" and out["immediate_cost"] < 0.05 * out["var"]
    assert abs(out["holdings"][1]["stake_of_day"] - 3e4 / 5e7) < 1e-15
    big = la.for_portfolio(["AAA", "BBB"], [0.7, 0.3], out["value_where_10pct"], R, path=str(path))
    assert abs((big["immediate_cost"] - 0.0002 * out["value_where_10pct"]) / big["var"] - 0.10) < 1e-6
    assert la.for_portfolio(["AAA", "CCC"], [0.5, 0.5], 1e5, R, path=str(path)) is None


def test_bad_input():
    with pytest.raises(ValueError):
        lq.liquidity_risk([1.0], [0.0], [[1e-4]])
    with pytest.raises(ValueError):
        lq.liquidity_risk([1.0, 2.0], [1.0], [[1e-4]])
