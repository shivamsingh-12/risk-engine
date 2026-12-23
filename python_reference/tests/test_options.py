"""Phase 25: options in a portfolio (qre.risk.options). The fixture is rebuilt in cpp/tests/test_options.cpp."""
import math

import numpy as np
import pytest

from qre.pricing import black_scholes as bs
from qre.risk import options as op
from qre.risk.var_es import var_es_from_losses

RATE = 0.03
SPOTS = np.array([100.0, 50.0])
COV = np.array([[1.0e-4, 3.0e-5], [3.0e-5, 2.25e-4]])
BOOK = [op.Position(0, "call", -100, 105, 30 / 365, 0.20), op.Position(0, "put", 100, 95, 30 / 365, 0.25),
        op.Position(1, "stock", 200), op.Position(1, "put", 200, 50, 0.5, 0.30)]


def fixture_returns(n=300):
    """Deterministic daily log returns and implied-vol factors, the same formula as the C++ test."""
    t = np.arange(n)[:, None]
    j = np.arange(2)[None, :]
    r = 0.012 * np.sin(1.3 * t + j) + 0.006 * np.cos(0.7 * t * (j + 1)) - 0.0004
    r[37] = [-0.07, -0.05]                                   # one crash day
    v = np.exp(0.04 * np.sin(0.9 * np.arange(n)))
    v[37] = 1.6                                              # implied vol jumps with it
    return r, v


def fixture_draws(n=200):
    i = np.arange(n)[:, None]
    j = np.arange(2)[None, :]
    return 1.7 * np.sin(2.1 * i + 1.3 * j) + 0.4 * np.cos(0.37 * i * (j + 2))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_array_prices_match_phase5_and_pay_off_at_expiry(kind):
    for s in (60.0, 95.0, 100.0, 140.0):
        for vol, t in ((0.1, 0.02), (0.3, 0.5), (0.8, 2.0)):
            assert op.bs_price(s, 100.0, RATE, vol, t, kind) == pytest.approx(bs.price(s, 100.0, RATE, vol, t, kind), rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(op.bs_price([90.0, 110.0], 100.0, RATE, 0.2, [0.0, -0.1], kind),
                               [10.0, 0.0] if kind == "put" else [0.0, 10.0])


def test_book_greeks_match_finite_differences():
    g = op.book_greeks(BOOK, SPOTS, RATE)
    for j in range(2):
        e = np.eye(2)[j] * 1e-5 * SPOTS[j]
        up, dn = op.book_value(BOOK, SPOTS + e, RATE), op.book_value(BOOK, SPOTS - e, RATE)
        assert g["delta"][j] == pytest.approx((up - dn) / (2 * e[j]), rel=1e-7)
        e = e * 100
        up, dn = op.book_value(BOOK, SPOTS + e, RATE), op.book_value(BOOK, SPOTS - e, RATE)
        assert g["gamma"][j] == pytest.approx((up - 2 * g["value"] + dn) / e[j] ** 2, rel=1e-4)
    bump = [op.Position(p.underlying, p.kind, p.quantity, p.strike, p.expiry, p.vol + 1e-4) if p.kind != "stock" else p for p in BOOK]
    assert g["vega_total"] == pytest.approx((op.book_value(bump, SPOTS, RATE) - g["value"]) / 1e-4 / 100, rel=1e-3)
    dt = 1e-5
    assert g["theta_day"] == pytest.approx((op.book_value(BOOK, SPOTS, RATE, 1.0, dt) - g["value"]) / dt / op.TRADING_DAYS, rel=1e-3)
    np.testing.assert_allclose(g["dollar_delta"], g["delta"] * SPOTS)
    np.testing.assert_allclose(g["dollar_gamma"], g["gamma"] * SPOTS ** 2)


def test_put_call_parity_book_is_a_forward():
    book = [op.Position(0, "call", 1, 100, 0.25, 0.3), op.Position(0, "put", -1, 100, 0.25, 0.3)]
    g = op.book_greeks(book, SPOTS, RATE)
    assert g["delta"][0] == pytest.approx(1.0) and abs(g["gamma"][0]) < 1e-12 and abs(g["vega_total"]) < 1e-12
    assert g["value"] == pytest.approx(100 - 100 * math.exp(-RATE * 0.25))


def test_taylor_error_is_third_order():
    g = op.book_greeks(BOOK, SPOTS, RATE)
    errs = []
    for x in (0.02, 0.01, 0.005):
        R = np.log1p(np.array([[x, -x], [-x, x]]))
        full = op.pnl_full(BOOK, SPOTS, RATE, R, None, 0)          # no time passes: only the move
        errs.append(np.abs(full - op.pnl_delta_gamma(g, R, 0)).max())
    assert errs[0] / errs[1] > 6 and errs[1] / errs[2] > 6         # halving the move cuts the error ~8x
    one = np.log1p([[0.01, 0.0]])                                  # gamma removes most of the error at the same move
    full = op.pnl_full(BOOK, SPOTS, RATE, one, None, 0)
    assert abs(full - op.pnl_delta_gamma(g, one, 0, gamma=False)) > 3 * abs(full - op.pnl_delta_gamma(g, one, 0))


def test_quadratic_cumulants_match_closed_forms_and_simulation():
    # one asset, no delta: P = 0.5 G x^2, x ~ N(0, s2): mean G s2/2, variance G^2 s2^2 / 2, 3rd cumulant G^3 s2^3
    k = op.quadratic_cumulants([0.0], [2.0], [[0.01]])
    assert k == pytest.approx([0.01, 2e-4, 8e-6, 4.8e-7])
    d, G = np.array([300.0, -120.0]), np.array([-5000.0, 2000.0])
    k = op.quadratic_cumulants(d, G, COV, constant=-1.5)
    x = np.random.default_rng(3).multivariate_normal([0, 0], COV, 2_000_000)
    p = -1.5 + x @ d + 0.5 * (x * x) @ G
    c = p - p.mean()
    assert k[0] == pytest.approx(p.mean(), abs=4 * p.std() / math.sqrt(len(p)))
    assert k[1] == pytest.approx(c.var(), rel=5e-3)
    assert k[2] == pytest.approx((c ** 3).mean(), rel=5e-2)
    assert k[3] == pytest.approx((c ** 4).mean() - 3 * c.var() ** 2, rel=0.1)


def test_cornish_fisher_is_exact_for_a_normal_and_flags_bad_tails():
    var, es, ok = op.cornish_fisher_var_es([1.0, 4.0, 0.0, 0.0], 0.99)
    z = 2.3263478740408408
    assert ok and var == pytest.approx(2 * z - 1, rel=1e-12)
    assert es == pytest.approx(2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / 0.01 - 1, rel=1e-4)
    assert not op.cornish_fisher_var_es([0.0, 1.0, 3.0, 1.0], 0.99)[2]      # skew 3: the expansion folds over


def test_a_stock_only_book_reduces_to_ordinary_var():
    r, _ = fixture_returns()
    book = [op.Position(0, "stock", 30), op.Position(1, "stock", -50)]
    out = op.option_var_es(book, SPOTS, RATE, 0.99, COV, r, None, n_mc=0)
    pnl = (np.expm1(r) * SPOTS * [30, -50]).sum(axis=1)
    assert out["hist_full"]["var"] == pytest.approx(var_es_from_losses(-pnl, 0.99)[0], rel=1e-12)
    assert out["hist_delta_gamma"] == pytest.approx(out["hist_full"], rel=1e-12)
    d = np.array([30 * 100.0, -50 * 50.0])
    assert out["delta_normal"]["var"] == pytest.approx(2.3263478740408408 * math.sqrt(d @ COV @ d), rel=1e-12)
    assert out["delta_gamma_cf"]["var"] == pytest.approx(out["delta_normal"]["var"], rel=1e-12)


def test_methods_on_the_fixture_and_the_vol_factor():
    r, v = fixture_returns()
    out = op.option_var_es(BOOK, SPOTS, RATE, 0.99, COV, r, v, draws=fixture_draws())
    ones = op.option_var_es(BOOK, SPOTS, RATE, 0.99, COV, r, np.ones(len(v)), n_mc=0)
    assert ones["hist_full_vol"] == pytest.approx(ones["hist_full"], rel=1e-12)
    assert set(out) == {"greeks", "delta_normal", "delta_gamma_cf", "hist_delta_gamma", "hist_full", "hist_full_vol", "mc_full"}
    for k, x in out.items():
        if k != "greeks":
            assert x["es"] >= x["var"] - 1e-9, k
    # h-day scenarios are overlapping sums of daily returns (products of vol factors)
    flat = op.option_var_es([op.Position(0, "stock", 30)], SPOTS, RATE, 0.99, COV, np.full((30, 2), -0.01), None, horizon_days=5, n_mc=0)
    assert flat["hist_full"]["var"] == pytest.approx(-30 * 100 * math.expm1(-0.05), rel=1e-12)


def test_short_straddle_shows_what_delta_misses():
    book = [op.Position(0, "call", -100, 100, 10 / 365, 0.2), op.Position(0, "put", -100, 100, 10 / 365, 0.2)]
    cov = np.array([[1e-4, 0.0], [0.0, 1e-4]])
    out = op.option_var_es(book, SPOTS, 0.0, 0.99, cov, n_mc=50_000)
    assert abs(out["greeks"]["delta"][0]) < 10                     # nearly delta-neutral...
    assert out["delta_normal"]["var"] < 0.2 * out["mc_full"]["var"]  # ...so delta-normal sees almost no risk


def test_payoff_grid_and_validation():
    straddle = [op.Position(0, "call", 1, 100, 0.25, 0.2), op.Position(0, "put", 1, 100, 0.25, 0.2)]
    grid = op.payoff_grid(straddle, SPOTS, RATE, [-0.2, 0.0, 0.2], vol_shifts=(0.0, 0.1))
    assert grid.shape == (2, 3) and grid[0, 1] == pytest.approx(0.0, abs=1e-12)
    assert grid[0, 0] > 0 and grid[0, 2] > 0 and (grid[1] > grid[0]).all()
    for bad in ([op.Position(2, "stock", 1)], [op.Position(0, "swap", 1)], [op.Position(0, "call", 1, 100, 0.0, 0.2)], []):
        with pytest.raises(ValueError):
            op.book_greeks(bad, SPOTS, RATE)
    with pytest.raises(ValueError):
        op.option_var_es(BOOK, SPOTS, RATE, 0.99, np.eye(3))
