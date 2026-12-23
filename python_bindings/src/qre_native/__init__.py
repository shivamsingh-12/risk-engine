"""qre_native: the qre C++ risk engine from Python (Phase 27).

The same code as the C++ engine and the qre_serve service, called in-process: no subprocess, no HTTP. Results match
the pure-Python reference package (qre) to rounding, and the GARCH methods to the optimizers' tolerance.

    import numpy as np, qre_native as qn
    var, es = qn.var_es(prices, weights, method="fhs", confidence=0.99)
    bt = qn.rolling_backtest(prices, weights, method="historical")
    qn.black_scholes(100, 105, 0.04, 0.2, 0.5, call=True)["delta"]

Prices: a (days x assets) array of positive prices, oldest first. Weights: one per asset, as fractions of portfolio
value (negative: short), used as given. Losses (VaR, ES, loss) are positive fractions of portfolio value.
"""
import numpy as np

from . import _core

__version__ = _core.__version__
__all__ = ["METHODS", "var_es", "rolling_backtest", "black_scholes", "__version__"]

METHODS = ("historical", "parametric", "monte_carlo", "ewma", "fhs", "garch", "fhs_garch", "garch_t", "garch_evt")


def _portfolio(prices, weights):
    p = np.ascontiguousarray(prices, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64).ravel()
    if p.ndim == 1:
        p = p.reshape(-1, 1)
    if p.ndim != 2:
        raise ValueError("prices must be a (days x assets) array")
    return p, w


def var_es(prices, weights, method="historical", confidence=0.99, window=250, lam=0.94, n_paths=20_000, seed=42):
    """Next-day VaR and ES, forecast from the last `window` days of returns. Returns (var, es)."""
    p, w = _portfolio(prices, weights)
    return _core.var_es(p, w, method, float(confidence), int(window), float(lam), int(n_paths), int(seed))


def rolling_backtest(prices, weights, method="historical", confidence=0.99, window=250, lam=0.94, n_paths=20_000, seed=42):
    """Forecast every day from the `window` days before it and compare with that day's loss.

    Returns a dict: rows, var, es, loss (arrays, one per tested day) and the summary: n_obs, n_breaches, breach_rate,
    kupiec_lr/p, christoffersen_lr/p, cc_lr/p (conditional coverage), traffic_light (last 250 days) and z2.
    """
    p, w = _portfolio(prices, weights)
    return _core.rolling_backtest(p, w, method, float(confidence), int(window), float(lam), int(n_paths), int(seed))


def black_scholes(spot, strike, rate, vol, time, call=True):
    """European option price and Greeks (no dividends). Arguments broadcast like NumPy; out-of-range inputs give NaN.

    vega is per 1.00 of volatility, theta per year, rho per 1.00 of rate.
    """
    args = (spot, strike, rate, vol, time, call)
    return {"price": _core.bs_price(*args), "delta": _core.bs_delta(*args), "gamma": _core.bs_gamma(*args),
            "vega": _core.bs_vega(*args), "theta": _core.bs_theta(*args), "rho": _core.bs_rho(*args)}
