"""Phase 42: liquidity in the app. How much selling the portfolio would cost, from each holding's daily dollar volume.

data/liquidity.json holds the median daily dollar volume of the last 20 trading days for each stored ticker, refreshed
each evening with the prices (tools/update_prices.py); `build_from_history` makes it from the stored close and volume
files. The model is qre.risk.liquidity (square-root impact, Y = 1, half-spread 2 basis points).
"""
import json
import math
import os

import numpy as np

from qre.risk import liquidity as lq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PATH = os.path.join(ROOT, "data", "liquidity.json")
WINDOW = 20
_cache = {"mtime": None, "data": None}


def load(path=PATH):
    """{ticker: daily dollar volume}, and the date it is as of; ({}, None) when there is no file."""
    try:
        m = os.path.getmtime(path)
    except OSError:
        return {}, None
    if _cache["mtime"] != (path, m):
        with open(path) as fh:
            j = json.load(fh)
        _cache.update(mtime=(path, m), data=({k: float(v) for k, v in j["adv_usd"].items() if v and math.isfinite(v)}, j.get("asof")))
    return _cache["data"]


def build_from_history(dates, tickers, close, volume, window=WINDOW):
    """{asof, window, adv_usd: {ticker: median of close x volume over the last `window` days with both}}."""
    close, volume = np.asarray(close, float), np.asarray(volume, float)
    adv = {}
    for j, t in enumerate(tickers):
        if t.startswith("^"):
            continue
        a = lq.adv_from_history(close[:, j], volume[:, j], window)
        if math.isfinite(a) and a > 0:
            adv[t] = round(a, 0)
    return {"asof": dates[-1], "window": window, "note": "median daily dollar volume (close x shares) of the last "
            f"{window} trading days", "adv_usd": adv}


def for_portfolio(tickers, weights, value, returns, confidence=0.99, path=PATH):
    """The liquidity figures for the story card, or None when a holding has no volume on file.
    returns: daily simple returns of the holdings (recent rows), for the covariance."""
    adv_all, asof = load(path)
    if not adv_all or any(t not in adv_all for t in tickers):
        return None
    R = np.asarray(returns, float)[-250:]
    cov = np.atleast_2d(np.cov(R, rowvar=False, ddof=1))
    v = np.asarray(weights, float) * float(value)
    adv = np.array([adv_all[t] for t in tickers])
    r = lq.liquidity_risk(v, adv, cov, confidence)
    size = lq.size_where_cost_reaches(v, adv, cov, 0.10, confidence)
    return {"asof": asof, "confidence": confidence, "var": r.var, "es": r.es, "immediate_cost": r.immediate_cost,
            "lvar": r.lvar_immediate, "les": r.les_immediate, "best_days": r.best_days, "best_participation": r.best_participation,
            "les_best": r.les_best, "value_where_10pct": float(size * value) if math.isfinite(size) else None,
            "holdings": [{"ticker": t, "value": float(x), "adv": float(a), "stake_of_day": float(abs(x) / a),
                          "cost": float(c)} for t, x, a, c in zip(tickers, v, adv, r.cost_by_position)]}
