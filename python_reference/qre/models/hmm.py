"""Phase 32 reference: market regimes from a Gaussian hidden Markov model.

Daily returns r_t are drawn from one of K normal distributions, N(mu_k, sigma_k^2), and the hidden regime s_t follows a
Markov chain with transition matrix A (A[i, j] = P(s_t = j | s_{t-1} = i)) and initial distribution pi.

Fitting: Baum-Welch (expectation-maximisation) with the scaled forward-backward recursions (Rabiner 1989).
    forward   alpha_t(k) = b_k(r_t) sum_i alpha_{t-1}(i) A[i, k], rescaled to sum to 1 (c_t is the scale)
    backward  beta_t(i)  = sum_k A[i, k] b_k(r_{t+1}) beta_{t+1}(k) / c_{t+1}
    log L = sum_t log c_t
    M-step: pi = gamma_0, A[i, j] = sum_t xi_t(i, j) / sum_t gamma_t(i), mu_k and sigma_k^2 = gamma-weighted moments
Start: every mean at the sample mean, variances at the sample variance times a fixed spread (0.35, 1.5, 4 for three
regimes; 0.5 and 3 for two), A with 0.95 on the diagonal. There is no randomness, so the C++ version
(cpp/include/qre/models/hmm.hpp) follows the same path and lands on the same parameters. A variance floor (1e-4 of
the sample variance) stops a regime from collapsing onto a single day. Regimes are ordered by volatility, calm first.

Uses: filtered probabilities P(s_T | r_1..r_T) (what we know today), the next days' regime probabilities
P(s_{T+h}) = alpha_T A^h, the most likely path (Viterbi), BIC for choosing K, and a regime-aware VaR/ES: tomorrow's
loss is a mixture of normals, weighted by tomorrow's regime probabilities. Its VaR is found by bisection (200 halvings,
so both languages agree to the last bit) and its ES in closed form:
    E[L 1{L >= v}] for L ~ N(m, s^2)  =  m (1 - Phi(a)) + s phi(a),  a = (v - m) / s
"""
import math
from dataclasses import dataclass, field

import numpy as np

SPREAD = {1: (1.0,), 2: (0.5, 3.0), 3: (0.35, 1.5, 4.0)}
NAMES = {1: ("Normal",), 2: ("Calm", "Stormy"), 3: ("Calm", "Unsettled", "Stormy")}


@dataclass
class HMMFit:
    k: int
    pi: np.ndarray
    A: np.ndarray                   # K x K, rows sum to 1
    mu: np.ndarray                  # daily mean per regime
    sigma: np.ndarray               # daily volatility per regime, ascending
    loglik: float
    iterations: int
    converged: bool
    filtered: np.ndarray = field(repr=False)    # T x K, P(s_t | r_1..r_t)
    smoothed: np.ndarray = field(repr=False)    # T x K, P(s_t | r_1..r_T)

    @property
    def n_params(self):
        return (self.k - 1) + self.k * (self.k - 1) + 2 * self.k

    def bic(self, n):
        return -2.0 * self.loglik + self.n_params * math.log(n)

    def next_probs(self, h=1):
        p = self.filtered[-1]
        out = []
        for _ in range(h):
            p = p @ self.A
            out.append(p)
        return np.array(out)

    def expected_days(self):
        d = 1.0 - np.diag(self.A)
        return np.where(d > 0, 1.0 / np.maximum(d, 1e-300), np.inf)


def _norm_pdf(x, mu, sigma):
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def _forward_backward(x, pi, A, mu, sigma):
    T, K = x.size, mu.size
    B = _norm_pdf(x[:, None], mu[None, :], sigma[None, :])          # T x K emission densities
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = B[t] * (alpha[t - 1] @ A)
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    return B, alpha, beta, c


def fit(returns, k=3, max_iter=1000, tol=1e-8):
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1 or x.size < 10 * k or not np.all(np.isfinite(x)):
        raise ValueError("need a finite 1-D series of at least 10 returns per regime")
    if k not in SPREAD:
        raise ValueError("k must be 1, 2 or 3")
    T = x.size
    m, v = float(x.mean()), float(x.var())
    if not v > 1e-20:                                  # rounding leaves a constant series a tiny variance
        raise ValueError("the returns do not vary")
    floor = 1e-4 * v
    mu = np.full(k, m)
    sigma = np.sqrt(v * np.array(SPREAD[k]))
    A = np.full((k, k), 0.05 / (k - 1)) if k > 1 else np.ones((1, 1))
    np.fill_diagonal(A, 0.95 if k > 1 else 1.0)
    pi = np.full(k, 1.0 / k)
    prev = -np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        B, alpha, beta, c = _forward_backward(x, pi, A, mu, sigma)
        ll = float(np.log(c).sum())
        gamma = alpha * beta                                       # rows sum to 1 with this scaling
        xi_sum = A * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))      # sum over t of xi_t(i, j)
        pi = gamma[0].copy()
        g = gamma[:-1].sum(axis=0)
        A = xi_sum / g[:, None]
        A /= A.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0)
        mu = (gamma * x[:, None]).sum(axis=0) / w
        var = (gamma * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / w
        sigma = np.sqrt(np.maximum(var, floor))
        if abs(ll - prev) <= tol * max(1.0, abs(ll)):
            converged = True
            break
        prev = ll
    order = np.argsort(sigma, kind="stable")
    mu, sigma, pi, A = mu[order], sigma[order], pi[order], A[np.ix_(order, order)]
    B, alpha, beta, c = _forward_backward(x, pi, A, mu, sigma)
    return HMMFit(k=k, pi=pi, A=A, mu=mu, sigma=sigma, loglik=float(np.log(c).sum()), iterations=it,
                  converged=converged, filtered=alpha, smoothed=alpha * beta)


def choose(returns, ks=(2, 3), **kw):
    """The fit with the lowest BIC."""
    fits = [fit(returns, k, **kw) for k in ks]
    n = len(returns)
    return min(fits, key=lambda f: f.bic(n))


def viterbi(returns, f):
    x = np.asarray(returns, dtype=float)
    T, K = x.size, f.k
    logB = np.log(np.maximum(_norm_pdf(x[:, None], f.mu[None, :], f.sigma[None, :]), 1e-300))
    logA = np.log(np.maximum(f.A, 1e-300))
    d = np.log(np.maximum(f.pi, 1e-300)) + logB[0]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        s = d[:, None] + logA
        back[t] = np.argmax(s, axis=0)
        d = s[back[t], np.arange(K)] + logB[t]
    path = np.empty(T, dtype=int)
    path[-1] = int(np.argmax(d))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _phi_c(a):          # 1 - Phi(a)
    return 0.5 * math.erfc(a / math.sqrt(2.0))


def mixture_var_es(weights, mu, sigma, confidence):
    """VaR and ES of a loss that is N(-mu_k, sigma_k^2) with probability weights_k."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    q = np.asarray(weights, dtype=float)
    m = -np.asarray(mu, dtype=float)
    s = np.asarray(sigma, dtype=float)
    tail = 1.0 - confidence

    def exceed(v):
        return sum(float(q[k]) * _phi_c((v - m[k]) / s[k]) for k in range(q.size))
    lo = float(np.min(m - 40.0 * s))
    hi = float(np.max(m + 40.0 * s))
    for _ in range(200):                                     # exceed() falls from 1 to 0 as v rises
        mid = 0.5 * (lo + hi)
        if exceed(mid) > tail:
            lo = mid
        else:
            hi = mid
    v = 0.5 * (lo + hi)
    es = sum(float(q[k]) * (m[k] * _phi_c((v - m[k]) / s[k])
                            + s[k] * math.exp(-0.5 * ((v - m[k]) / s[k]) ** 2) * 0.3989422804014327)
             for k in range(q.size)) / tail
    return float(v), float(es)


def hmm_var_es(portfolio_returns, confidence, k=2):
    """The engine's regime model: fit on the window, then tomorrow's loss as a mixture over tomorrow's regimes."""
    f = fit(portfolio_returns, k)
    return mixture_var_es(f.next_probs(1)[0], f.mu, f.sigma, confidence)
