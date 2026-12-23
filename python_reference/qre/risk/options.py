"""Phase 25 reference: options in a portfolio. Greeks for a whole book, and VaR/ES by six methods.

A book is a list of positions on one or more underlyings: shares, or European calls and puts priced by Black-Scholes
(Phase 5) with no dividends. Units: `quantity` is the number of shares, or of options on one share each (one listed
contract is 100); `expiry` and `vol` are in years and annualized; one trading day is 1/252 of a year.

A scenario moves each underlying by a log return, scales every implied volatility by a factor (1 = unchanged; the
experiment uses the VIX's relative change), and lets `horizon_days` pass. Methods, from fastest to most complete:

    delta_normal     P&L = theta*dt + sum_j delta$_j * x_j, x ~ N(0, cov*h): a normal distribution, closed form
    delta_gamma_cf   adds 0.5 * gamma$_j * x_j^2; moments of that quadratic form are exact, and the quantile comes
                     from the Cornish-Fisher expansion (skewness and kurtosis); ES integrates that quantile
    hist_delta_gamma the same quadratic approximation applied to the last N days' actual returns
    hist_full        every option repriced under each of the last N days' returns, implied volatility unchanged
    hist_full_vol    the same, with implied volatility also moved by that day's relative change in `vol_rel`
    mc_full          repriced under n_mc draws of x ~ N(0, cov*h), implied volatility unchanged

Dollar Greeks are per unit return: delta$_j = sum of quantity*delta*S_j over positions on j, and gamma$_j = sum of
quantity*gamma*S_j^2, so that a 1% move gives delta$ * 0.01 + 0.5 * gamma$ * 0.0001 of P&L.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr, ndtri

from qre.risk.var_es import var_es_from_losses

TRADING_DAYS = 252
KINDS = ("call", "put", "stock")


@dataclass(frozen=True)
class Position:
    underlying: int                 # column of the underlying in the spot and return arrays
    kind: str                       # "call", "put" or "stock"
    quantity: float                 # shares, or options on one share each; negative = short
    strike: float = 0.0
    expiry: float = 0.0             # years from today
    vol: float = 0.0                # implied volatility, annualized


def validate(book, n_underlyings):
    if not book:
        raise ValueError("the book is empty")
    for p in book:
        if p.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {p.kind!r}")
        if not 0 <= p.underlying < n_underlyings:
            raise ValueError(f"underlying {p.underlying} is not one of the {n_underlyings} given")
        if not math.isfinite(p.quantity):
            raise ValueError("quantity must be finite")
        if p.kind != "stock" and not (p.strike > 0 and p.expiry > 0 and p.vol > 0):
            raise ValueError("an option needs a positive strike, expiry and volatility")


# ---------------------------------------------------------------- Black-Scholes on arrays
def bs_price(spot, strike, rate, vol, time, kind):
    """Black-Scholes price for arrays of spot and vol. At or past expiry (time <= 0) the payoff."""
    spot, vol, time = np.asarray(spot, float), np.asarray(vol, float), np.asarray(time, float)
    payoff = np.maximum(spot - strike, 0.0) if kind == "call" else np.maximum(strike - spot, 0.0)
    live = time > 0
    t = np.where(live, time, 1.0)
    sq = vol * np.sqrt(t)
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / sq
    d2 = d1 - sq
    disc = strike * np.exp(-rate * t)
    value = spot * ndtr(d1) - disc * ndtr(d2) if kind == "call" else disc * ndtr(-d2) - spot * ndtr(-d1)
    return np.where(live, value, payoff)


def bs_greeks(spot, strike, rate, vol, time, kind):
    """delta, gamma, vega (per 1.00 of vol), theta (per year, dV/dt) for one option."""
    if time <= 0:
        raise ValueError("Greeks need time to expiry")
    sq = vol * math.sqrt(time)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * time) / sq
    d2 = d1 - sq
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    disc = strike * math.exp(-rate * time)
    gamma = pdf / (spot * sq)
    vega = spot * pdf * math.sqrt(time)
    if kind == "call":
        delta = float(ndtr(d1))
        theta = -spot * pdf * vol / (2 * math.sqrt(time)) - rate * disc * float(ndtr(d2))
    else:
        delta = float(ndtr(d1)) - 1.0
        theta = -spot * pdf * vol / (2 * math.sqrt(time)) + rate * disc * float(ndtr(-d2))
    return delta, gamma, vega, theta


# ---------------------------------------------------------------- the book
def book_value(book, spots, rate, vol_scale=1.0, dt=0.0):
    """Value of the book. spots: (m,), or (n, m) for n scenarios; vol_scale multiplies every implied volatility: a
    scalar, (n,) one factor per scenario, or (n, m) per scenario and underlying; dt: years that pass."""
    spots = np.asarray(spots, float)
    scale = np.asarray(vol_scale, float)
    total = 0.0
    for p in book:
        s = spots[..., p.underlying]
        if p.kind == "stock":
            total = total + p.quantity * s
            continue
        f = scale[:, p.underlying] if scale.ndim == 2 else scale   # per underlying, or one factor per scenario
        total = total + p.quantity * bs_price(s, p.strike, rate, p.vol * f, p.expiry - dt, p.kind)
    return total


def book_greeks(book, spots, rate):
    """Sums over the book. Per underlying j: delta (shares-equivalent), dollar delta, gamma, dollar gamma, vega
    (dollars per 1 point = 0.01 of implied vol); plus total vega and theta (dollars per trading day)."""
    spots = np.asarray(spots, float)
    m = spots.shape[0]
    validate(book, m)
    delta, gamma, vega = np.zeros(m), np.zeros(m), np.zeros(m)
    theta = 0.0
    for p in book:
        if p.kind == "stock":
            delta[p.underlying] += p.quantity
            continue
        d, g, v, th = bs_greeks(spots[p.underlying], p.strike, rate, p.vol, p.expiry, p.kind)
        delta[p.underlying] += p.quantity * d
        gamma[p.underlying] += p.quantity * g
        vega[p.underlying] += p.quantity * v / 100.0
        theta += p.quantity * th / TRADING_DAYS
    return {"value": float(book_value(book, spots, rate)), "delta": delta, "dollar_delta": delta * spots,
            "gamma": gamma, "dollar_gamma": gamma * spots ** 2, "vega": vega, "vega_total": float(vega.sum()),
            "theta_day": float(theta)}


# ---------------------------------------------------------------- P&L under scenarios
def pnl_full(book, spots, rate, returns, vol_rel=None, horizon_days=1):
    """Full revaluation. returns: (n, m) log returns over the horizon; vol_rel: None, (n,) or (n, m) factors."""
    spots = np.asarray(spots, float)
    returns = np.atleast_2d(np.asarray(returns, float))
    shocked = spots * np.exp(returns)
    scale = 1.0 if vol_rel is None else np.asarray(vol_rel, float)
    dt = horizon_days / TRADING_DAYS
    return book_value(book, shocked, rate, scale, dt) - book_value(book, spots, rate)


def pnl_delta_gamma(greeks, returns, horizon_days=1, gamma=True, vol_rel=None):
    """Taylor approximation in simple returns x = e^r - 1: theta*h + delta$.x + 0.5 gamma$.x^2 (+ vega * dvol)."""
    x = np.expm1(np.atleast_2d(np.asarray(returns, float)))
    out = greeks["theta_day"] * horizon_days + x @ greeks["dollar_delta"]
    if gamma:
        out = out + 0.5 * (x * x) @ greeks["dollar_gamma"]
    return out


def quadratic_cumulants(dollar_delta, dollar_gamma, cov, constant=0.0):
    """First four cumulants of P = c + d'x + 0.5 x'Gx with x ~ N(0, cov) and G diagonal (single-name options):
    k1 = c + tr(GS)/2;  k_r = (r-1)!/2 tr((GS)^r) + r!/2 d'S(GS)^(r-2)d  for r >= 2."""
    d = np.asarray(dollar_delta, float)
    S = np.atleast_2d(np.asarray(cov, float))
    A = np.diag(np.asarray(dollar_gamma, float)) @ S
    k = [constant + 0.5 * np.trace(A)]
    Ar = np.eye(len(d))                                    # (GS)^(r-2)
    for r in (2, 3, 4):
        k.append(math.factorial(r - 1) / 2 * np.trace(np.linalg.matrix_power(A, r)) + math.factorial(r) / 2 * d @ S @ Ar @ d)
        Ar = Ar @ A
    return k


def cornish_fisher_var_es(cumulants, confidence, n_grid=400):
    """VaR and ES of a loss -P from P's cumulants. The quantile is Cornish-Fisher's fourth-order expansion; ES
    averages it over the tail. Returns (var, es, valid): valid is False where the expansion stops being monotone in
    the tail, which happens for strongly skewed books, and the numbers then mean little."""
    k1, k2, k3, k4 = cumulants
    if k2 <= 0:
        return -k1, -k1, True
    sd = math.sqrt(k2)
    s, ek = k3 / sd ** 3, k4 / k2 ** 2
    alpha = 1.0 - confidence

    def q(z):
        return z + (z * z - 1) * s / 6 + (z ** 3 - 3 * z) * ek / 24 - (2 * z ** 3 - 5 * z) * s * s / 36

    u = (np.arange(n_grid) + 0.5) / n_grid * alpha
    z = ndtri(u)
    tail = q(z)
    var = -(k1 + sd * q(ndtri(alpha)))
    es = -(k1 + sd * tail.mean())
    valid = bool(np.all(np.diff(tail) > 0))               # the tail quantiles must increase with u
    return float(var), float(es), valid


def option_var_es(book, spots, rate, confidence, cov, hist_returns=None, hist_vol_rel=None, horizon_days=1,
                  n_mc=10_000, seed=7, draws=None):
    """VaR and ES (as positive dollar losses) by each method that the inputs allow. cov: daily covariance of log
    returns; hist_returns: (N, m) daily log returns, most recent last; hist_vol_rel: (N,) or (N, m) daily relative
    changes of implied volatility (e.g. VIX_t / VIX_{t-1}); draws: (n, m) standard normals to use for Monte Carlo
    instead of n_mc fresh ones (the C++ tests pass the same draws). Returns {method: {"var", "es"}} plus "greeks"."""
    spots = np.asarray(spots, float)
    m = spots.shape[0]
    cov = np.atleast_2d(np.asarray(cov, float))
    if cov.shape != (m, m):
        raise ValueError(f"cov must be {m} x {m}")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    if horizon_days < 1:
        raise ValueError("horizon must be at least one day")
    g = book_greeks(book, spots, rate)
    h = horizon_days
    out = {"greeks": g}
    th = g["theta_day"] * h
    sd = math.sqrt(max(g["dollar_delta"] @ cov @ g["dollar_delta"] * h, 0.0))
    z = float(ndtri(confidence))
    out["delta_normal"] = {"var": float(z * sd - th), "es": float(sd * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / (1 - confidence) - th)}
    v, e, ok = cornish_fisher_var_es(quadratic_cumulants(g["dollar_delta"], g["dollar_gamma"], cov * h, th), confidence)
    out["delta_gamma_cf"] = {"var": v, "es": e, "valid": ok}
    if hist_returns is not None:
        R = np.atleast_2d(np.asarray(hist_returns, float))
        if h > 1:                                           # overlapping h-day sums of the daily returns
            R = np.array([R[i:i + h].sum(axis=0) for i in range(len(R) - h + 1)])
        dg = pnl_delta_gamma(g, R, h)
        out["hist_delta_gamma"] = dict(zip(("var", "es"), var_es_from_losses(-dg, confidence)))
        full = pnl_full(book, spots, rate, R, None, h)
        out["hist_full"] = dict(zip(("var", "es"), var_es_from_losses(-full, confidence)))
        if hist_vol_rel is not None:
            V = np.asarray(hist_vol_rel, float)
            if h > 1:
                V = np.array([np.prod(V[i:i + h], axis=0) for i in range(len(V) - h + 1)])
            fv = pnl_full(book, spots, rate, R, V[:, None] * np.ones((1, m)) if V.ndim == 1 else V, h)
            out["hist_full_vol"] = dict(zip(("var", "es"), var_es_from_losses(-fv, confidence)))
    if n_mc or draws is not None:
        Z = np.random.default_rng(seed).standard_normal((n_mc, m)) if draws is None else np.atleast_2d(np.asarray(draws, float))
        L = np.linalg.cholesky(cov * h + 1e-18 * np.eye(m))
        X = Z @ L.T
        mc = pnl_full(book, spots, rate, X, None, h)
        out["mc_full"] = dict(zip(("var", "es"), var_es_from_losses(-mc, confidence)))
    for k, v in out.items():
        if k != "greeks":
            out[k] = {kk: (float(vv) if kk != "valid" else vv) for kk, vv in v.items()}
    return out


def payoff_grid(book, spots, rate, moves, vol_shifts=(0.0,), horizon_days=0):
    """P&L of the book if every underlying moves by the same simple return (each of `moves`) and implied volatility
    shifts by each of `vol_shifts` (absolute, e.g. 0.05 = 5 points). Returns (len(vol_shifts), len(moves))."""
    spots = np.asarray(spots, float)
    moves = np.asarray(moves, float)
    shocked = spots[None, :] * (1.0 + moves[:, None])
    base = book_value(book, spots, rate)
    rows = []
    for dv in vol_shifts:
        shifted = [Position(p.underlying, p.kind, p.quantity, p.strike, p.expiry, max(p.vol + dv, 1e-4))
                   if p.kind != "stock" else p for p in book]
        rows.append(book_value(shifted, shocked, rate, 1.0, horizon_days / TRADING_DAYS) - base)
    return np.array(rows)
