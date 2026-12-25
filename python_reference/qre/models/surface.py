"""Phase 41 reference: an implied-volatility surface from an option chain, by SVI.

From quotes to a surface, one expiry at a time:
  1. Forward and discount. Put-call parity, C - P = D (F - K), holds at every strike for European options, so a
     straight line through (K, C_mid - P_mid) at strikes near the money gives D (minus the slope) and F (the intercept
     over D). Dividends and the funding rate are inside F and D; nothing else needs to be known.
  2. Implied volatility. The out-of-the-money side (puts below F, calls above), which is the liquid one: the Black
     (1976) volatility at which D * Black(F, K, sigma, T) equals the mid quote, and the same for the bid and the ask.
  3. Raw SVI (Gatheral 2004) for the total implied variance w = sigma^2 T as a function of log-moneyness k = ln(K/F):
         w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + s^2) )
     Fitted the quasi-explicit way (Zeliade 2009): for fixed (m, s), w is linear in (a, b rho, b), so those three come
     from a weighted least-squares solve, and a Nelder-Mead search over (m, log s) is all that is left. Weights make
     the fit hold each quote to its bid-ask spread in volatility.
No arbitrage. A surface must not let a static combination of options make money for nothing:
  butterfly: the implied density must be non-negative, Gatheral's g(k) >= 0 with
         g = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2
  calendar:  total variance must not fall with maturity at any k.
The fit penalizes both (the calendar one against the expiry fitted before it), and `check` counts what is left.
Between expiries, total variance is interpolated linearly in T at fixed k; before the first expiry it scales with T.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import ndtr

K_GRID = np.linspace(-1.0, 0.6, 81)            # log-moneyness grid for the arbitrage checks


# ---------------------------------------------------------------- Black (1976) on the forward
def black(F, K, sigma, T, call):
    sq = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sq * sq) / sq
    d2 = d1 - sq
    return F * ndtr(d1) - K * ndtr(d2) if call else K * ndtr(-d2) - F * ndtr(-d1)


def black_vol(undiscounted, F, K, T, call, lo=1e-4, hi=5.0):
    """Implied volatility of an undiscounted Black price, or None outside the no-arbitrage bounds."""
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)
    upper = F if call else K
    if not (intrinsic + 1e-12 < undiscounted < upper):
        return None
    f = lambda v: black(F, K, v, T, call) - undiscounted
    if f(lo) > 0 or f(hi) < 0:
        return None
    return brentq(f, lo, hi, xtol=1e-12)


# ---------------------------------------------------------------- forward and quotes per expiry
def forward_discount(strikes, call_mid, put_mid, spot):
    """(F, D) from put-call parity on the strikes within 10% of the spot that have both quotes."""
    K = np.asarray(strikes, float)
    y = np.asarray(call_mid, float) - np.asarray(put_mid, float)
    near = np.abs(K / spot - 1) <= 0.10
    if near.sum() < 3:
        near = np.argsort(np.abs(K - spot))[:min(5, K.size)]
    slope, intercept = np.polyfit(K[near], y[near], 1)
    D = -slope
    if not 0.5 < D <= 1.05:
        raise ValueError(f"put-call parity gives a discount factor of {D:.3f}")
    return intercept / D, D


YIELD_TENORS = (1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)


def treasury_curve(path, asof):
    """Continuously compounded rates by maturity from the Treasury par yields of the last day on or before `asof`
    (par yields stand in for zero rates: the difference is a few basis points at the maturities of listed options)."""
    import csv as _csv
    last = None
    with open(path) as fh:
        for r in _csv.DictReader(fh):
            if r["observation_date"] > asof:
                break
            vals = [r.get(c, "") for c in ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30")]
            if all(v not in ("", ".") for v in vals):
                last = (r["observation_date"], [math.log(1 + float(v) / 100) for v in vals])
    if last is None:
        raise ValueError(f"no Treasury yields on or before {asof}")
    return last


def discount_from_curve(curve, T):
    _, rates = curve
    return math.exp(-float(np.interp(T, YIELD_TENORS, rates)) * T)


def forward_given_discount(strikes, call_mid, put_mid, spot, D):
    """F from put-call parity with a known discount factor: the median of K + (C - P) / D near the money."""
    K = np.asarray(strikes, float)
    f = K + (np.asarray(call_mid, float) - np.asarray(put_mid, float)) / D
    near = np.abs(K / spot - 1) <= 0.05
    if near.sum() < 3:
        near = np.argsort(np.abs(K - spot))[:min(5, K.size)]
    return float(np.median(f[near]))


@dataclass
class Slice:
    """One expiry: forward, discount, and the out-of-the-money quotes as total variance."""
    expiry: str
    T: float
    F: float
    D: float
    k: np.ndarray          # log-moneyness ln(K / F)
    strike: np.ndarray
    iv: np.ndarray         # mid implied vol
    iv_bid: np.ndarray
    iv_ask: np.ndarray
    call: np.ndarray       # whether the quote is a call (k >= 0) or a put


def slices_from_chain(rows, spot, asof, min_days=7, max_spread=0.5, max_abs_k=1.0, curve=None):
    """rows: dicts with expiry, type, strike, bid, ask. curve: treasury_curve(...) for the discount factors (else
    they come from the parity regression too). Returns the usable slices, shortest first."""
    import datetime as dt
    t0 = dt.date.fromisoformat(asof)
    by_exp = {}
    for r in rows:
        by_exp.setdefault(r["expiry"], []).append(r)
    out = []
    for exp in sorted(by_exp):
        days = (dt.date.fromisoformat(exp) - t0).days
        if days < min_days:
            continue
        T = days / 365.0
        calls, puts = {}, {}
        for r in by_exp[exp]:
            bid, ask = float(r["bid"]), float(r["ask"])
            if not (bid > 0 and ask > bid and (ask - bid) / (0.5 * (ask + bid)) <= max_spread):
                continue
            (calls if r["type"] == "call" else puts)[float(r["strike"])] = (bid, ask)
        both = sorted(set(calls) & set(puts))
        if len(both) < 3:
            continue
        cm, pm = [sum(calls[k]) / 2 for k in both], [sum(puts[k]) / 2 for k in both]
        try:
            if curve is not None:
                D = discount_from_curve(curve, T)
                F = forward_given_discount(both, cm, pm, spot, D)
            else:
                F, D = forward_discount(both, cm, pm, spot)
        except (ValueError, np.linalg.LinAlgError):
            continue
        ks, K, iv, lo_, hi_, cl = [], [], [], [], [], []
        for strike in sorted(set(calls) | set(puts)):
            call = strike >= F
            q = (calls if call else puts).get(strike)
            if q is None:
                continue
            kk = math.log(strike / F)
            if abs(kk) > max_abs_k:
                continue
            m = black_vol(0.5 * (q[0] + q[1]) / D, F, strike, T, call)
            b = black_vol(q[0] / D, F, strike, T, call)
            a = black_vol(q[1] / D, F, strike, T, call)
            if m is None or a is None:
                continue
            ks.append(kk); K.append(strike); iv.append(m); lo_.append(b if b is not None else 0.0); hi_.append(a); cl.append(call)
        if len(ks) >= 6:
            out.append(Slice(exp, T, F, D, np.array(ks), np.array(K), np.array(iv), np.array(lo_), np.array(hi_), np.array(cl)))
    return out


# ---------------------------------------------------------------- SVI
@dataclass(frozen=True)
class SVI:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def w(self, k):
        y = np.asarray(k, float) - self.m
        return self.a + self.b * (self.rho * y + np.sqrt(y * y + self.s * self.s))

    def dw(self, k):
        y = np.asarray(k, float) - self.m
        return self.b * (self.rho + y / np.sqrt(y * y + self.s * self.s))

    def d2w(self, k):
        y = np.asarray(k, float) - self.m
        return self.b * self.s * self.s / (y * y + self.s * self.s) ** 1.5

    def g(self, k):
        """Gatheral's density condition: the implied density is non-negative where g >= 0."""
        k = np.asarray(k, float)
        w, w1, w2 = self.w(k), self.dw(k), self.d2w(k)
        return (1 - k * w1 / (2 * w)) ** 2 - w1 * w1 / 4 * (1 / w + 0.25) + w2 / 2


def _inner(m, s, k, w, wt):
    """Weighted least squares for (a, d, c) in w = a + d y + c z, y = k - m, z = sqrt(y^2 + s^2); then b = c, rho = d / c."""
    y = k - m
    z = np.sqrt(y * y + s * s)
    X = np.column_stack([np.ones_like(k), y, z])
    sw = np.sqrt(wt)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], w * sw, rcond=None)
    a, d, c = coef
    return a, d, c


def _penalty(p, grid, prev_w=None, arbitrage=True):
    pen = 0.0
    if p.b < 0:
        pen += -p.b
    if abs(p.rho) >= 1:
        pen += abs(p.rho) - 0.999
    min_w = p.a + p.b * p.s * math.sqrt(max(1 - p.rho * p.rho, 0.0))
    if min_w < 0:
        pen += -min_w
    if not arbitrage:
        return pen
    pen += float(np.clip(-p.g(grid), 0, None).mean())
    if prev_w is not None:
        pen += float(np.clip(prev_w - p.w(grid), 0, None).mean()) / max(float(np.mean(prev_w)), 1e-12)
    return pen


def fit_svi(k, w, weights=None, prev=None, starts=None, arbitrage=True):
    """Fit raw SVI to total variances w at log-moneyness k. prev: the SVI of the previous (shorter) expiry, to keep
    total variance from falling with maturity over the quoted range. Returns (SVI, weighted RMSE in total variance)."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float)
    grid = np.linspace(k.min(), k.max(), 41)               # arbitrage is checked where there are quotes
    prev_w = None if prev is None else prev.w(grid)
    scale = float(np.sum(wt * w * w)) + 1e-300

    def params(x):
        m, s = x[0], math.exp(x[1])
        a, d, c = _inner(m, s, k, w, wt)
        b = max(c, 1e-12)
        return SVI(a, b, float(np.clip(d / b, -0.999, 0.999)), m, s)

    def obj(x):
        p = params(x)
        r = p.w(k) - w
        return float(np.sum(wt * r * r)) / scale + _penalty(p, grid, prev_w, arbitrage)
    best = None
    for x0 in starts or [(0.0, math.log(0.1)), (-0.1, math.log(0.2)), (0.05, math.log(0.05)), (-0.2, math.log(0.4))]:
        res = minimize(obj, np.array(x0, float), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-13, "maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    p = params(best.x)
    rmse = math.sqrt(float(np.sum(wt * (p.w(k) - w) ** 2) / np.sum(wt)))
    return p, rmse


def slice_weights(sl):
    """Hold each quote to its bid-ask spread: total-variance error per unit of half-spread, in volatility."""
    half = np.maximum(0.5 * (sl.iv_ask - np.maximum(sl.iv_bid, 0.0)), 0.002)
    return 1.0 / (2.0 * sl.iv * sl.T * half) ** 2


@dataclass
class Surface:
    ticker: str
    asof: str
    spot: float
    expiries: list
    T: np.ndarray
    F: np.ndarray
    D: np.ndarray
    svi: list

    def total_variance(self, k, T):
        """w(k, T): linear in T between expiries at fixed k; proportional to T before the first, flat in vol after the last."""
        k = np.asarray(k, float)
        if T <= self.T[0]:
            return self.svi[0].w(k) * T / self.T[0]
        if T >= self.T[-1]:
            return self.svi[-1].w(k) * T / self.T[-1]
        i = int(np.searchsorted(self.T, T)) - 1
        f = (T - self.T[i]) / (self.T[i + 1] - self.T[i])
        return (1 - f) * self.svi[i].w(k) + f * self.svi[i + 1].w(k)

    def forward(self, T):
        return float(np.interp(T, self.T, self.F))

    def vol(self, strike, T):
        """Implied volatility for an absolute strike and a maturity in years."""
        k = np.log(np.asarray(strike, float) / self.forward(T))
        return np.sqrt(np.maximum(self.total_variance(k, T), 1e-12) / T)

    def vol_moneyness(self, strike_pct, T):
        """Implied volatility for a strike as a fraction of today's spot (1.0 = at the money)."""
        return self.vol(np.asarray(strike_pct, float) * self.spot, T)

    def to_json(self):
        return {"ticker": self.ticker, "asof": self.asof, "spot": self.spot,
                "slices": [{"expiry": e, "T": float(t), "F": float(f), "D": float(d), "a": p.a, "b": p.b, "rho": p.rho, "m": p.m, "s": p.s}
                           for e, t, f, d, p in zip(self.expiries, self.T, self.F, self.D, self.svi)]}

    @classmethod
    def from_json(cls, j):
        sl = j["slices"]
        return cls(j["ticker"], j["asof"], float(j["spot"]), [x["expiry"] for x in sl], np.array([x["T"] for x in sl]),
                   np.array([x["F"] for x in sl]), np.array([x["D"] for x in sl]),
                   [SVI(x["a"], x["b"], x["rho"], x["m"], x["s"]) for x in sl])


def fit_surface(ticker, rows, spot, asof, max_expiries=None, curve=None, arbitrage=True):
    """The whole surface from one chain; returns (Surface, per-slice fit statistics, slices)."""
    slices = slices_from_chain(rows, spot, asof, curve=curve)
    if max_expiries:
        slices = slices[:max_expiries]
    if not slices:
        raise ValueError(f"no usable expiries in the {ticker} chain")
    fits, stats, prev, kept = [], [], None, []
    for sl in slices:
        p, _ = fit_svi(sl.k, sl.iv ** 2 * sl.T, slice_weights(sl), prev, arbitrage=arbitrage)
        model_iv = np.sqrt(np.maximum(p.w(sl.k), 1e-12) / sl.T)
        if np.sqrt(np.mean((model_iv - sl.iv) ** 2)) > 0.03:      # a slice the shape cannot follow: leave it out
            stats.append({"expiry": sl.expiry, "T": sl.T, "quotes": int(sl.k.size), "forward": sl.F, "discount": sl.D,
                          "rmse_vol": float(np.sqrt(np.mean((model_iv - sl.iv) ** 2))), "inside_spread": 0.0,
                          "min_g": float(p.g(np.linspace(sl.k.min(), sl.k.max(), 41)).min()), "used": False})
            continue
        inside = (model_iv >= sl.iv_bid - 1e-9) & (model_iv <= sl.iv_ask + 1e-9)
        stats.append({"expiry": sl.expiry, "T": sl.T, "quotes": int(sl.k.size), "forward": sl.F, "discount": sl.D,
                      "rmse_vol": float(np.sqrt(np.mean((model_iv - sl.iv) ** 2))), "inside_spread": float(inside.mean()),
                      "min_g": float(p.g(np.linspace(sl.k.min(), sl.k.max(), 41)).min()), "used": True})
        fits.append(p)
        kept.append(sl)
        prev = p
    if not kept:
        raise ValueError(f"no expiry of the {ticker} chain could be fitted")
    surf = Surface(ticker, asof, float(spot), [s.expiry for s in kept], np.array([s.T for s in kept]),
                   np.array([s.F for s in kept]), np.array([s.D for s in kept]), fits)
    surf.k_range = [(float(s.k.min()), float(s.k.max())) for s in kept]
    return surf, stats, kept


def check(surface, k=None):
    """Arbitrage left in a surface over each slice's quoted range (or the grid k): butterfly (points with g < 0) and
    calendar (points where total variance falls from one expiry to the next)."""
    grids = [np.linspace(lo, hi, 41) for lo, hi in getattr(surface, "k_range", [(K_GRID[0], K_GRID[-1])] * len(surface.svi))] \
        if k is None else [np.asarray(k, float)] * len(surface.svi)
    butterfly = sum(int((p.g(g) < -1e-9).sum()) for p, g in zip(surface.svi, grids))
    calendar = sum(int((surface.svi[i + 1].w(grids[i + 1]) < surface.svi[i].w(grids[i + 1]) - 1e-12).sum())
                   for i in range(len(surface.svi) - 1))
    return {"butterfly_points": butterfly, "calendar_points": calendar, "grid_points": int(sum(g.size for g in grids))}
