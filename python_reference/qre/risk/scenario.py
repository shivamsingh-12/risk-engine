"""Phase 31 reference: the scenario kernel behind the browser's sliders.

Historical-simulation risk of a portfolio from a T x N matrix of daily asset returns, in one pass:
    VaR, ES                     risk.var_es.var_es_from_losses on the losses L_t = -w'r_t, scaled by sqrt(horizon)
    each holding's share of ES  risk.component.historical_components (mean of -w_i r_t,i over the tail days)
    volatility                  sample standard deviation of the daily portfolio returns x sqrt(252)
    worst day                   the largest one-day loss and its row
    window loss                 buy and hold over rows [start, end]: -(sum_i w_i (prod_t (1 + r_t,i) - 1))

Matches cpp/include/qre/kernel/scenario.hpp, which is also compiled to WebAssembly for the browser.
"""
from dataclasses import dataclass

import numpy as np

from qre.risk.component import historical_components
from qre.risk.var_es import var_es_from_losses


@dataclass
class ScenarioRisk:
    var: float
    es: float
    vol_annual: float
    worst: float
    worst_day: int
    tail_days: int
    contrib: np.ndarray             # each holding's share of the ES; sums to es


def scenario_risk(returns, weights, confidence, horizon_days=1):
    r = np.asarray(returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")
    if r.ndim != 2 or r.shape[1] != w.size:
        raise ValueError("returns must be T x N with one column per weight")
    loss = -(r * w).sum(axis=1)
    var, es = var_es_from_losses(loss, confidence)
    scale = float(np.sqrt(horizon_days))
    contrib = historical_components(r, w, confidence).component_es if r.shape[0] >= 20 else \
        (-(r * w))[loss >= var].mean(axis=0)
    return ScenarioRisk(var=var * scale, es=es * scale, vol_annual=float(loss.std(ddof=1) * np.sqrt(252.0)),
                        worst=float(loss.max()), worst_day=int(np.argmax(loss)), tail_days=int((loss >= var).sum()),
                        contrib=contrib * scale)


def window_loss(returns, weights, start, end):
    r = np.asarray(returns, dtype=float)
    if not (0 <= start <= end < r.shape[0]):
        raise ValueError("the window must lie inside the returns")
    growth = np.prod(1.0 + r[start:end + 1], axis=0)
    return float(-np.dot(np.asarray(weights, dtype=float), growth - 1.0))
