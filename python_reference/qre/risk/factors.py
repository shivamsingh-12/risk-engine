"""Phase 34 reference: where a portfolio's risk comes from, by factor.

A linear factor model of the portfolio's daily return:  r_t = alpha + sum_k beta_k f_t,k + e_t   (ordinary least
squares, solved by a QR decomposition of the design matrix for stability). Then the variance splits exactly into
    factor k:   c_k = beta_k (Sigma_f beta)_k        (Euler allocation; the c_k sum to beta' Sigma_f beta)
    specific:   the variance of the residuals e_t     (what no factor explains)
with Sigma_f the factors' sample covariance and every moment taken with ddof = 1 over the same days, so that
sum_k c_k + specific equals the sample variance of r_t exactly (the residuals are uncorrelated with the factors by
construction). A share can be negative: a factor the portfolio is short of, or one that hedges another.

sequential=True (what the app uses, Experiment 39): before fitting, each factor is replaced by what is left of it
after the factors listed before it (an OLS residual, with an intercept), so the factors are uncorrelated and every
share is non-negative and reads as "what this factor adds beyond the ones before it". The first factor (the market)
keeps its plain meaning, and its beta is the market beta. The fit, R^2 and residuals are the same either way; only
the split changes. With correlated sector factors the Euler split gave shares like +33% and -21% for two factors that
mostly cancel; the sequential split does not.

Per holding, the same regression gives each asset's betas, so the app can say which holdings carry a factor
(the portfolio's betas are the weighted sum of the holdings').

The app's factors are built nightly from stored ETF prices (qre.web.factors): the stock market, small companies,
interest rates, credit, abroad, gold, and four sector tilts. Matches cpp/include/qre/risk/factors.hpp.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FactorFit:
    names: list
    alpha: float                    # daily
    beta: np.ndarray                # K
    t_stat: np.ndarray              # K, ordinary (homoskedastic) standard errors
    r2: float
    total_var: float                # daily variance of the portfolio's returns
    specific_var: float
    contrib: np.ndarray = field(repr=False)        # K variance contributions; sum + specific_var = total_var
    asset_beta: np.ndarray = field(default=None, repr=False)   # N x K, when asset returns are given

    @property
    def shares(self):
        return self.contrib / self.total_var

    @property
    def specific_share(self):
        return self.specific_var / self.total_var


def _ols(y, X):
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)


def orthogonalize(F):
    """Each column minus its OLS projection on a constant and the columns before it."""
    F = np.asarray(F, dtype=float)
    G = F.copy()
    for k in range(1, F.shape[1]):
        X = np.column_stack([np.ones(F.shape[0]), G[:, :k]])
        G[:, k] = F[:, k] - X @ _ols(F[:, k], X)
    return G


def fit(portfolio_returns, factor_returns, names=None, asset_returns=None, sequential=False):
    y = np.asarray(portfolio_returns, dtype=float)
    F = np.asarray(factor_returns, dtype=float)
    if F.ndim != 2 or F.shape[0] != y.size:
        raise ValueError("factor returns must be T x K with one row per portfolio return")
    T, K = F.shape
    if T < K + 10:
        raise ValueError("need at least ten more days than factors")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(F))):
        raise ValueError("returns must be finite")
    X = np.column_stack([np.ones(T), F])
    if np.linalg.matrix_rank(X) < K + 1:
        raise ValueError("the factors are collinear (or one does not vary)")
    if sequential:
        F = orthogonalize(F)
        X = np.column_stack([np.ones(T), F])
    coef = _ols(y, X)
    resid = y - X @ coef
    beta = coef[1:]
    Sf = np.cov(F, rowvar=False, ddof=1).reshape(K, K)
    contrib = beta * (Sf @ beta)
    specific = float(resid.var(ddof=1))
    total = float(y.var(ddof=1))
    s2 = float(resid @ resid) / (T - K - 1)
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv)[1:] * s2, 0.0))
    t_stat = np.where(se > 0, beta / np.where(se > 0, se, 1.0), 0.0)
    ab = None
    if asset_returns is not None:
        A = np.asarray(asset_returns, dtype=float)
        ab = np.array([_ols(A[:, j], X)[1:] for j in range(A.shape[1])])
    return FactorFit(names=list(names) if names is not None else [f"f{k}" for k in range(K)], alpha=float(coef[0]),
                     beta=beta, t_stat=t_stat, r2=1.0 - specific / total if total > 0 else 0.0, total_var=total,
                     specific_var=specific, contrib=contrib, asset_beta=ab)
