"""Phase 35: how holdings move together on calm and turbulent days, and in their worst days (qre.risk.dependence)."""
import os

import numpy as np
import pytest

from qre.risk import dependence


def test_independent_holdings_show_chance_level_tails():
    rng = np.random.default_rng(35)
    d = dependence.analyze(rng.normal(0, .01, (4000, 2)), [0.5, 0.5], ["A", "B"])
    assert abs(d.avg["corr_all"]) < 0.05 and d.avg["lambda_05"] == pytest.approx(0.05, abs=0.03)
    assert abs(d.avg["corr_stress"]) < 0.15            # 800 turbulent days: sampling noise about 0.035


def test_common_shocks_on_rough_days_show_up():
    rng = np.random.default_rng(7)
    T = 3000
    rough = (np.arange(T) // 100) % 5 == 0
    common = np.where(rough, 0.02 * rng.standard_normal(T), 0.0)
    R = common[:, None] + 0.008 * rng.standard_normal((T, 3))
    d = dependence.analyze(R, np.ones(3) / 3, ["A", "B", "C"])
    assert d.avg["corr_stress"] > d.avg["corr_calm"] + 0.3 and d.avg["lambda_05"] > 0.2


def test_tau_matches_scipy_and_the_engine_report(tmp_path):
    from scipy.stats import kendalltau
    from qre.web import data, runner
    rng = np.random.default_rng(1)
    x = np.round(rng.normal(size=300), 1)
    y = np.round(x + rng.normal(size=300), 1)
    d = dependence.analyze(np.column_stack([x, y]) / 100, [0.5, 0.5], ["A", "B"])
    assert d.pairs[0]["tau"] == pytest.approx(kendalltau(x, y).statistic, abs=1e-15)
    dates, tickers, prices = data.long_history_fetcher(["SPY", "TLT", "XLF"], "2022-01-01", "2026-12-31")
    dates, prices, _ = data.prepare(dates, tickers, prices, min_rows=380)
    out = runner.run_risk(dates, tickers, prices, [0.5, 0.3, 0.2], confidence=(0.99,), models=["historical"],
                          qre_run=os.environ.get("QRE_RUN") or "/nonexistent")
    dep = out["dependence"]
    assert len(dep["pairs"]) == 3 and dep["stress_days"] > 100 and dep["calm_days"] > 300
    assert -1 <= dep["avg"]["corr_all"] <= 1 and 0 <= dep["avg"]["lambda_05"] <= 1
