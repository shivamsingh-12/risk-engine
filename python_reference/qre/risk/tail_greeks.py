"""Phase 40 reference: sensitivities of an option book's VaR and ES to every input, by AAD.

A book's full-revaluation VaR and ES (qre.risk.options, method hist_full / hist_full_vol) are functions of every
spot, every position's implied volatility and quantity, and the rate. Their gradient says what moves the bad days:
    es_spot[j]   d ES / d S_j        dollars of ES per dollar of underlying j's price
    es_vol[k]    d ES / d sigma_k    per 1.00 of position k's implied volatility (divide by 100 for one point)
    es_qty[k]    d ES / d q_k        per share or option; q_k * es_qty[k] is position k's part of the ES
    es_rate      d ES / d r
(and the same for VaR). ES and VaR are positively homogeneous of degree 1 in the quantities, so by Euler's theorem
the parts q_k * es_qty[k] add up to the ES exactly: an allocation of the bad days to positions.

The estimator. With n scenario losses L_i(theta), VaR is the linearly interpolated quantile of the sorted losses
(position h = (n - 1) c, as numpy) and ES is the mean of the losses at or above it (qre.risk.var_es). Wherever no
two losses tie, the sorted order and the tail set do not change under a small move of theta, so
    d VaR = (1 - f) dL_(lo) + f dL_(lo+1)          f = h - floor(h)
    d ES  = mean of dL_i over the tail set
are exact derivatives of the estimator as computed. Only those scenarios need a gradient: the tail, about
(1 - c) n of them, plus the two order statistics. Each is recorded on the AAD tape (qre.autodiff.aad) above the
shared inputs and swept back once; bumping needs two full revaluations of all n scenarios per input instead.
"""
from dataclasses import dataclass
import math

import numpy as np

from qre.autodiff import aad
from qre.risk import options as op


@dataclass
class TailGreeks:
    var: float
    es: float
    tail_days: int
    var_spot: np.ndarray
    es_spot: np.ndarray
    var_vol: np.ndarray
    es_vol: np.ndarray
    var_qty: np.ndarray
    es_qty: np.ndarray
    var_rate: float
    es_rate: float


def bs_value_ad(spot, strike, rate, vol, time, kind):
    """Black-Scholes value on the tape (spot, rate, vol are aad.Var; strike and time numbers). At or past expiry,
    the payoff (its kink has derivative 0 or 1, like the pathwise estimator)."""
    if kind == "stock":
        return spot
    if time <= 0:
        return aad.max0(spot - strike) if kind == "call" else aad.max0(strike - spot)
    sq = vol * math.sqrt(time)
    d1 = (aad.log(spot / strike) + (rate + 0.5 * vol * vol) * time) / sq
    d2 = d1 - sq
    disc = strike * aad.exp(-rate * time)
    if kind == "call":
        return spot * aad.ncdf(d1) - disc * aad.ncdf(d2)
    return disc * aad.ncdf(-d2) - spot * aad.ncdf(-d1)


def book_value_ad(book, S, vols, q, rate, dt=0.0, ret=None, scale=None):
    """Book value on the tape. S: Vars per underlying; vols, q: Vars per position; ret: per-underlying log returns
    (numbers) applied to S; scale: per-underlying implied-vol factors (numbers)."""
    total = None
    for k, p in enumerate(book):
        s = S[p.underlying] if ret is None else S[p.underlying] * math.exp(ret[p.underlying])
        if p.kind == "stock":
            v = q[k] * s
        else:
            f = 1.0 if scale is None else scale[p.underlying]
            v = q[k] * bs_value_ad(s, p.strike, rate, vols[k] * f, p.expiry - dt, p.kind)
        total = v if total is None else total + v
    return total


def _scale_rows(vol_rel, n, m):
    if vol_rel is None:
        return None
    v = np.asarray(vol_rel, float)
    return np.repeat(v.reshape(-1, 1), m, axis=1) if v.ndim == 1 else v


def tail_greeks(book, spots, rate, returns, confidence, vol_rel=None, horizon_days=1):
    """VaR, ES and their gradients for full revaluation under the scenarios `returns` (n x m log returns over the
    horizon) and, optionally, implied-vol factors `vol_rel` ((n,) or (n, m))."""
    spots = np.asarray(spots, float)
    R = np.atleast_2d(np.asarray(returns, float))
    n, m = R.shape
    op.validate(book, m)
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    if n < 2:
        raise ValueError("need at least two scenarios")
    scale = _scale_rows(vol_rel, n, m)
    dt = horizon_days / op.TRADING_DAYS
    losses = -op.pnl_full(book, spots, rate, R, vol_rel, horizon_days)
    order = np.argsort(losses, kind="stable")
    h = (n - 1) * confidence
    lo = int(math.floor(h))
    f = h - lo
    srt = losses[order]
    var = float(srt[lo] + f * (srt[min(lo + 1, n - 1)] - srt[lo]))
    tail = np.nonzero(losses >= var)[0]
    es = float(losses[tail].mean())
    w_es = {int(i): 1.0 / tail.size for i in tail}
    w_var = {int(order[lo]): 1.0 - f}
    if f > 0:
        w_var[int(order[min(lo + 1, n - 1)])] = w_var.get(int(order[min(lo + 1, n - 1)]), 0.0) + f

    out = {}
    for name, weights in (("es", w_es), ("var", w_var)):
        tape = aad.Tape()
        S = [tape.variable(x) for x in spots]
        vols = [tape.variable(p.vol if p.kind != "stock" else 0.0) for p in book]
        q = [tape.variable(p.quantity) for p in book]
        r = tape.variable(rate)
        base = book_value_ad(book, S, vols, q, r)
        # L_i = base - V_i; the output is sum_i w_i L_i, so its gradient is the weighted sum of the scenario gradients
        total = None
        for i, wi in weights.items():
            v = book_value_ad(book, S, vols, q, r, dt, R[i], None if scale is None else scale[i])
            term = (base - v) * wi
            total = term if total is None else total + term
        g = tape.gradient(total, S + vols + q + [r])
        out[name] = (np.array(g[:m]), np.array(g[m:m + len(book)]), np.array(g[m + len(book):m + 2 * len(book)]), g[-1])
    stock = np.array([p.kind == "stock" for p in book])
    es_vol = np.where(stock, 0.0, out["es"][1])
    var_vol = np.where(stock, 0.0, out["var"][1])
    return TailGreeks(var=var, es=es, tail_days=int(tail.size), var_spot=out["var"][0], es_spot=out["es"][0],
                      var_vol=var_vol, es_vol=es_vol, var_qty=out["var"][2], es_qty=out["es"][2],
                      var_rate=float(out["var"][3]), es_rate=float(out["es"][3]))


def bumped(book, spots, rate, returns, confidence, vol_rel=None, horizon_days=1, rel=1e-5):
    """The same gradients by central differences (two full revaluations per input), for checking and timing."""
    def risk(bk, sp, rt):
        losses = -op.pnl_full(bk, sp, rt, returns, vol_rel, horizon_days)
        from qre.risk.var_es import var_es_from_losses
        return np.array(var_es_from_losses(losses, confidence))
    spots = np.asarray(spots, float)
    m, P = spots.size, len(book)
    g_spot = np.zeros((m, 2))
    for j in range(m):
        d = rel * spots[j]
        up, dn = spots.copy(), spots.copy()
        up[j] += d
        dn[j] -= d
        g_spot[j] = (risk(book, up, rate) - risk(book, dn, rate)) / (2 * d)
    g_vol, g_qty = np.zeros((P, 2)), np.zeros((P, 2))
    for k, p in enumerate(book):
        if p.kind != "stock":
            d = rel * p.vol
            bu = list(book); bu[k] = op.Position(p.underlying, p.kind, p.quantity, p.strike, p.expiry, p.vol + d)
            bd = list(book); bd[k] = op.Position(p.underlying, p.kind, p.quantity, p.strike, p.expiry, p.vol - d)
            g_vol[k] = (risk(bu, spots, rate) - risk(bd, spots, rate)) / (2 * d)
        d = rel * max(abs(p.quantity), 1.0)
        bu = list(book); bu[k] = op.Position(p.underlying, p.kind, p.quantity + d, p.strike, p.expiry, p.vol)
        bd = list(book); bd[k] = op.Position(p.underlying, p.kind, p.quantity - d, p.strike, p.expiry, p.vol)
        g_qty[k] = (risk(bu, spots, rate) - risk(bd, spots, rate)) / (2 * d)
    d = 1e-6
    g_rate = (risk(book, spots, rate + d) - risk(book, spots, rate - d)) / (2 * d)
    return {"var_spot": g_spot[:, 0], "es_spot": g_spot[:, 1], "var_vol": g_vol[:, 0], "es_vol": g_vol[:, 1],
            "var_qty": g_qty[:, 0], "es_qty": g_qty[:, 1], "var_rate": g_rate[0], "es_rate": g_rate[1]}
