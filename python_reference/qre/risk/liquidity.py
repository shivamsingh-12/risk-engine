"""Phase 42 reference: liquidity-adjusted risk. What a bad day costs if the portfolio also has to be sold.

Market risk (VaR, ES) values positions at the last price, as if they could be sold there in any size. Selling moves
the price against the seller, more the bigger the order is against what normally trades. Two ingredients:

Impact. The square-root law (Torre 1997; Almgren et al. 2005; Toth et al. 2011): selling Q dollars of a stock whose
daily dollar volume is ADV and daily volatility sigma costs, as a fraction of Q,
    impact(Q) = Y sigma sqrt(Q / ADV),     Y of order 1 across markets and decades of data
plus half the bid-ask spread. Sold at a participation rate p (a fraction of each day's volume) over several days,
each day's slice costs Y sigma sqrt(p), so the total impact is Y sigma sqrt(p) V, whatever the number of days.
Risk while selling. A position sold over n days stays exposed to the market while it waits: with x_k the dollars
still held during day k (x_1 = V, falling by p ADV a day), the liquidation P&L is normal with variance
sum_k x_k' Sigma x_k (Sigma the daily covariance), so its VaR is z sqrt(sum_k x_k' Sigma x_k) and its ES is
pdf(z)/(1 - c) times the same standard deviation.
Liquidity-adjusted VaR (and ES) = that market risk + the impact and spread cost (a cost, so certain, not a quantile).
Selling faster costs more impact; selling slower carries more risk. The participation rate that minimizes the total
is the optimal liquidation (the same trade-off as Almgren-Chriss, Phase 18, here with square-root impact).

The cost grows like V^1.5 and market risk like V, so their ratio grows like sqrt(V): for any portfolio there is one
size at which liquidity adds a given share of the bad day, `size_where_cost_reaches`.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtri

PARTICIPATION = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00)


@dataclass
class LiquidityRisk:
    var: float                 # market VaR, one day, all held
    es: float
    immediate_cost: float      # impact + spread of selling as fast as the market allows (one day's volume a day)
    lvar_immediate: float      # its risk while selling (one day if everything fits in a day's volume) + cost
    les_immediate: float
    best_participation: float  # the participation rate that minimizes liquidity-adjusted ES
    best_days: int
    lvar_best: float
    les_best: float
    cost_best: float
    days: np.ndarray           # per position, at the best participation
    cost_by_position: np.ndarray   # immediate cost per position
    table: list                # per participation rate: days, cost, var, es, lvar, les


def impact_cost(value, adv, sigma, y=1.0, half_spread=0.0002, participation=None):
    """Dollar cost of selling `value` dollars (arrays allowed) at a fraction `participation` of daily volume, over as
    many days as it takes. None: as fast as the market allows, no more than one day's volume a day (participation 1)."""
    value, adv, sigma = np.abs(np.asarray(value, float)), np.asarray(adv, float), np.asarray(sigma, float)
    p = 1.0 if participation is None else participation
    frac = np.sqrt(np.minimum(p, value / adv))
    return y * sigma * frac * value + half_spread * value


def liquidation_schedule(value, adv, participation):
    """Dollars still held at the start of each day (rows) for each position (columns), selling p * ADV a day."""
    value, adv = np.abs(np.asarray(value, float)), np.asarray(adv, float)
    per_day = participation * adv
    days = np.maximum(1, np.ceil(value / per_day - 1e-12)).astype(int)
    n = int(days.max())
    x = np.zeros((n, value.size))
    for k in range(n):
        x[k] = np.maximum(value - k * per_day, 0.0)
    return x, days


def liquidity_risk(values, adv, cov, confidence=0.99, y=1.0, half_spread=0.0002, participations=PARTICIPATION, signs=None):
    """values: dollars per position (negative = short, bought back the same way); adv: daily dollar volume;
    cov: daily covariance of returns (n x n). Returns LiquidityRisk."""
    v = np.asarray(values, float)
    adv = np.asarray(adv, float)
    cov = np.atleast_2d(np.asarray(cov, float))
    n = v.size
    if adv.shape != (n,) or cov.shape != (n, n):
        raise ValueError("one daily dollar volume and one covariance row per position")
    if not np.all(adv > 0) or not np.all(np.isfinite(v)):
        raise ValueError("daily volumes must be positive and values finite")
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be between 0.5 and 1")
    sigma = np.sqrt(np.diag(cov))
    z = float(ndtri(confidence))
    pdf_ratio = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / (1 - confidence)
    sd1 = math.sqrt(max(float(v @ cov @ v), 0.0))
    var, es = z * sd1, pdf_ratio * sd1
    cost_now = impact_cost(v, adv, sigma, y, half_spread)
    rows = []
    sgn = np.sign(v)
    grid = list(participations) + ([1.0] if 1.0 not in participations else [])
    for p in grid:
        x, days = liquidation_schedule(v, adv, p)
        xs = x * sgn
        sd = math.sqrt(max(float(np.einsum("ki,ij,kj->", xs, cov, xs)), 0.0))
        cost = float(impact_cost(v, adv, sigma, y, half_spread, p).sum())
        rows.append({"participation": p, "days": int(days.max()), "cost": cost, "var": z * sd, "es": pdf_ratio * sd,
                     "lvar": z * sd + cost, "les": pdf_ratio * sd + cost, "days_by_position": days})
    best = min(rows, key=lambda r: r["les"])
    now = [r for r in rows if r["participation"] == 1.0][0]
    return LiquidityRisk(var=var, es=es, immediate_cost=now["cost"], lvar_immediate=now["lvar"],
                         les_immediate=now["les"], best_participation=best["participation"], best_days=best["days"],
                         lvar_best=best["lvar"], les_best=best["les"], cost_best=best["cost"], days=best["days_by_position"],
                         cost_by_position=cost_now, table=[{k: r[k] for k in r if k != "days_by_position"} for r in rows])


def size_where_cost_reaches(values, adv, cov, share=0.10, confidence=0.99, y=1.0):
    """Scale s such that selling s * values today costs `share` of the one-day VaR (impact only; the spread is a
    fixed fraction and is left out). cost(s) = s^1.5 c0 and VaR(s) = s v0, so s = (share v0 / c0)^2."""
    v = np.asarray(values, float)
    cov = np.atleast_2d(np.asarray(cov, float))
    v0 = float(ndtri(confidence)) * math.sqrt(max(float(v @ cov @ v), 0.0))
    c0 = float(impact_cost(v, adv, np.sqrt(np.diag(cov)), y, 0.0).sum())
    if c0 <= 0 or v0 <= 0:
        return math.inf
    return (share * v0 / c0) ** 2


def adv_from_history(close, volume, window=20):
    """Median daily dollar volume over the last `window` days with both a price and a volume (arrays by day)."""
    c, vol = np.asarray(close, float), np.asarray(volume, float)
    ok = np.isfinite(c) & np.isfinite(vol) & (vol > 0) & (c > 0)
    dv = (c * vol)[ok]
    if dv.size == 0:
        return float("nan")
    return float(np.median(dv[-window:]))
