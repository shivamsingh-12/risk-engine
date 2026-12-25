"""Phase 27: qre_native (the C++ engine through pybind11) against the pure-Python reference package qre.

    pip install ./python_bindings ./python_reference && pytest -q python_bindings/tests
"""
import os
import threading
import time

import numpy as np
import pytest

import qre_native as qn
from qre.pricing import black_scholes as bs
from qre.risk import backtest as bt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def prices(n=600, k=4, seed=27):
    rng = np.random.default_rng(seed)
    r = rng.standard_t(5, size=(n, k)) * 0.01 + 0.0003
    return 100 * np.cumprod(1 + r, axis=0)


P = prices()
W = np.array([0.4, 0.3, 0.2, 0.1])
EXACT = ("historical", "parametric", "ewma", "fhs")          # closed form or sorting: same to rounding
FITTED = ("garch", "fhs_garch", "garch_t", "garch_evt")      # optimizers: same to their tolerance


def test_version_and_methods():
    assert qn.__version__ and set(qn.METHODS) == set(EXACT + FITTED + ("monte_carlo",))


@pytest.mark.parametrize("method", EXACT)
@pytest.mark.parametrize("c", [0.95, 0.99])
def test_var_es_matches_the_reference(method, c):
    v, e = qn.var_es(P, W, method=method, confidence=c)
    rv, re_ = bt.forecast_var_es(P, W, len(P), 250, c, method)
    assert abs(v - rv) < 1e-12 and abs(e - re_) < 1e-12


@pytest.mark.parametrize("method", FITTED)
def test_fitted_methods_agree_to_the_optimizers_tolerance(method):
    v, e = qn.var_es(P, W, method=method, confidence=0.99)
    rv, re_ = bt.forecast_var_es(P, W, len(P), 250, 0.99, method)
    assert abs(v / rv - 1) < 2e-3 and abs(e / re_ - 1) < 2e-3


def test_monte_carlo_is_close_to_the_normal_answer():
    v, e = qn.var_es(P, W, method="monte_carlo", confidence=0.99, n_paths=200_000)
    pv, pe = qn.var_es(P, W, method="parametric", confidence=0.99)
    assert abs(v / pv - 1) < 0.02 and abs(e / pe - 1) < 0.02


def test_rolling_backtest_matches_the_reference():
    got = qn.rolling_backtest(P, W, method="historical", confidence=0.99)
    ref = bt.rolling_backtest(P, W, 250, 0.99, "historical")
    s = bt.summarize(ref, 0.99)
    assert np.array_equal(got["rows"], ref.rows)
    assert np.allclose(got["var"], ref.var, atol=1e-12) and np.allclose(got["loss"], ref.loss, atol=1e-15)
    assert got["n_breaches"] == s.n_breaches and got["traffic_light"] == s.traffic_light
    assert abs(got["kupiec_p"] - s.kupiec_p) < 1e-10 and abs(got["cc_p"] - s.cc_p) < 1e-10


def test_black_scholes_broadcasts_and_matches_the_reference():
    k = np.array([90.0, 100.0, 110.0])
    out = qn.black_scholes(100.0, k, 0.04, 0.2, 0.5, call=True)
    for i, kk in enumerate(k):
        assert abs(out["price"][i] - bs.price(100, kk, 0.04, 0.2, 0.5, "call")) < 1e-12
        assert abs(out["delta"][i] - bs.delta(100, kk, 0.04, 0.2, 0.5, "call")) < 1e-12
        assert abs(out["vega"][i] - bs.vega(100, kk, 0.04, 0.2, 0.5)) < 1e-10
    put = qn.black_scholes(100.0, 100.0, 0.04, 0.2, 0.5, call=False)
    assert abs(float(put["price"]) - bs.price(100, 100, 0.04, 0.2, 0.5, "put")) < 1e-12
    assert np.isnan(qn.black_scholes(-1.0, 100.0, 0.04, 0.2, 0.5)["price"])


@pytest.mark.parametrize("bad, msg", [
    (dict(prices=P[:, :3]), "columns"),
    (dict(window=1), "window"),
    (dict(prices=P[:100]), "rows"),
    (dict(method="nope"), "unknown method"),
    (dict(confidence=1.2), "confidence"),
])
def test_bad_input_raises_value_error(bad, msg):
    kw = dict(prices=P, weights=W, method="historical", confidence=0.99, window=250)
    kw.update(bad)
    with pytest.raises(ValueError, match=msg):
        qn.var_es(kw["prices"], kw["weights"], method=kw["method"], confidence=kw["confidence"], window=kw["window"])


def test_nonpositive_prices_are_refused():
    q = P.copy()
    q[10, 1] = -1
    with pytest.raises(ValueError, match="positive"):
        qn.var_es(q, W)


def test_the_gil_is_released_while_the_engine_computes():
    """Two threads running GARCH backtests take well under twice as long as one on a machine with two cores."""
    if (os.cpu_count() or 1) < 2:
        pytest.skip("needs two cores")
    small = prices(420)

    def job():
        qn.rolling_backtest(small, W, method="garch", confidence=0.99)

    def timed(threads):
        best = float("inf")
        for _ in range(3):                      # best of three, so a busy moment on a shared machine does not decide
            ts = [threading.Thread(target=job) for _ in range(threads)]
            t0 = time.perf_counter()
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            best = min(best, time.perf_counter() - t0)
        return best
    one, two = timed(1), timed(2)
    assert two < 1.7 * one, f"one {one:.2f} s, two in parallel {two:.2f} s"


def test_real_prices():
    path = os.path.join(ROOT, "data", "market_data", "adjusted_close.csv")
    if not os.path.exists(path):
        pytest.skip("bundled prices not present")
    data = np.genfromtxt(path, delimiter=",", skip_header=1)[:, 1:]
    w = np.full(data.shape[1], 1 / data.shape[1])
    v, e = qn.var_es(data, w, method="historical", confidence=0.99)
    rv, re_ = bt.forecast_var_es(data, w, len(data), 250, 0.99, "historical")
    assert abs(v - rv) < 1e-12 and 0 < v < e < 0.2


def test_option_tail_greeks_match_the_reference():
    from qre.risk import options as op
    from qre.risk import tail_greeks as tg
    rng = np.random.default_rng(40)
    spots = np.array([100.0, 50.0])
    R = rng.standard_t(4, (250, 2)) * 0.012
    vr = np.exp(rng.normal(0, 0.05, 250))
    rows = [(0, "stock", 100, 0, 0, 0), (0, "put", -300, 95, 30 / 365, 0.25), (1, "call", 200, 52, 60 / 365, 0.3)]
    book = [op.Position(u, k, q, s, t, v) for u, k, q, s, t, v in rows]
    ref = tg.tail_greeks(book, spots, 0.02, R, 0.99, vr)
    got = qn.option_tail_greeks(rows, spots, R, 0.99, rate=0.02, vol_rel=vr)
    assert abs(got["es"] - ref.es) < 1e-9 and got["tail_days"] == ref.tail_days
    for k in ("es_spot", "var_spot", "es_vol", "es_qty", "var_qty"):
        assert np.allclose(got[k], getattr(ref, k), rtol=1e-10, atol=1e-9), k
    assert abs(got["es_rate"] - ref.es_rate) < 1e-8


def test_liquidity_risk_matches_the_reference():
    from qre.risk import liquidity as lq
    v, adv = np.array([3e8, -1e8, 5e7]), np.array([2e9, 1e8, 3e8])
    rng = np.random.default_rng(42)
    A = rng.normal(0, 0.01, (3, 3))
    cov = A @ A.T + np.diag([1e-4, 2e-4, 3e-4])
    ref = lq.liquidity_risk(v, adv, cov, 0.99)
    got = qn.liquidity_risk(v, adv, cov, 0.99)
    for k in ("var", "es", "immediate_cost", "les_immediate", "les_best", "cost_best"):
        assert abs(got[k] - getattr(ref, k)) < 1e-6 * max(1.0, abs(getattr(ref, k))), k
    assert got["best_days"] == ref.best_days and len(got["table"]) == len(ref.table)
    assert np.allclose(got["cost_by_position"], ref.cost_by_position, rtol=1e-12)
